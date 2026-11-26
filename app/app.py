"""PC-PLS dashboard — who blocks the passes? Reads only the run that passed the integrity gate."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE = Path(os.environ.get("PCPLS_BASE_DIR", "./analytics_cup")).resolve()
MET, DASH = BASE / "outputs" / "metrics", BASE / "dashboard"
R_DEF = 1.3
GREEN, BLUE, ORANGE, GREY, RED, YELLOW, LIME = "#3ecf8e", "#4ea8ff", "#ff9f43", "#8b95a3", "#ff6b6b", "#f3d36b", "#9bd67f"
BG, CARD, LINE = "#0e1117", "#161a20", "#2a2f38"

st.set_page_config(page_title="PC-PLS · Who blocks the passes?", page_icon="⬢", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(f"""<style>
.block-container{{padding-top:3.4rem;padding-bottom:2.5rem;max-width:1480px}}
[data-testid="stSidebar"]{{display:none}}
[data-testid="stTab"] p{{font-size:15.5px;font-weight:600}}
.hero{{display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:12px;
      border-bottom:1px solid {LINE};padding-bottom:14px;margin-bottom:6px}}
.hero h1{{font-size:30px;margin:0;padding:0;line-height:1.15}}
.hero .sub{{color:#a9b2bd;font-size:15px;margin-top:4px}}
.chips span{{background:{CARD};border:1px solid {LINE};border-radius:14px;padding:4px 11px;font-size:12.5px;
            color:#c4ccd6;margin-left:6px;white-space:nowrap}}
.kpi{{background:{CARD};border:1px solid {LINE};border-radius:12px;padding:16px 18px;height:100%}}
.kpi .big{{font-size:32px;font-weight:700;color:{GREEN};line-height:1.1}}
.kpi .lbl{{font-size:14.5px;color:#e6eaef;font-weight:600;margin-top:6px}}
.kpi .sub{{font-size:12.5px;color:#a9b2bd;margin-top:6px}}
.step{{background:{CARD};border:1px solid {LINE};border-radius:12px;padding:12px 14px;height:100%}}
.step .n{{color:{GREEN};font-weight:700;font-size:13px}}
.step .t{{font-weight:700;font-size:15px;color:#e6eaef;margin-top:2px}}
.step .d{{font-size:13px;color:#a9b2bd;margin-top:4px}}
.story{{background:#12261d;border-left:4px solid {GREEN};border-radius:8px;padding:12px 14px;font-size:14.5px;
        color:#e6f4ec;line-height:1.5;margin-bottom:10px}}
.test{{background:{CARD};border:1px solid {LINE};border-radius:12px;padding:16px;min-height:178px;display:flex;flex-direction:column}}
.test .d{{flex-grow:1}}
.test .q{{font-size:14px;color:#a9b2bd}}
.test .a{{font-size:24px;font-weight:700;color:#e6eaef;margin:6px 0 4px}}
.test .d{{font-size:13px;color:#a9b2bd}}
.chip{{display:inline-block;align-self:flex-start;padding:2px 9px;border-radius:10px;font-size:11.5px;font-weight:700;
       background:#1d3b2c;color:{GREEN};margin-top:8px}}
.check{{background:{CARD};border:1px solid {LINE};border-radius:10px;padding:10px 14px;margin-bottom:10px}}
.check .t{{font-weight:600;font-size:14px;color:#e6eaef}}
.check .d{{font-size:12.5px;color:#a9b2bd;margin-top:3px}}
.legend{{font-size:13px;color:#a9b2bd}}
.legend b{{color:#e6eaef}}
</style>""", unsafe_allow_html=True)


def _json(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return {}


GATE, VM = _json(MET / "gate_status.json"), _json(MET / "validation_metrics.json")
if not GATE.get("gate_passed"):
    st.error("The pipeline's integrity gate has not passed for the latest run. Run scripts/run_pipeline.py first.")
    st.stop()
if VM.get("run_id") != GATE.get("run_id"):
    st.error("The results file comes from a different run than the integrity gate. Re-run the pipeline.")
    st.stop()
M = VM["metrics"]
h1, h2, h3 = M["H1"], M["H2"], M["H3"]


@st.cache_data
def load():
    lanes = pd.read_parquet(MET / "pcpls_lanes.parquet")
    credits = pd.read_parquet(MET / "pcpls_credits.parquet")
    prof = pd.read_parquet(MET / "pcpls_profiles.parquet")
    players = pd.read_parquet(MET / "pcpls_players.parquet")
    pos = pd.read_parquet(DASH / "frame_positions.parquet")
    q = prof[prof["qualified"]].copy()
    q["td_other"] = (q["td"] - q[["td_high_block", "td_medium_block", "td_low_block"]].sum(axis=1)).clip(lower=0)
    q["rank_in_pos"] = q.groupby("position_group")["td_per90_adj"].rank(ascending=False, method="min").astype(int)
    q["n_in_pos"] = q.groupby("position_group")["defender_id"].transform("size")
    return lanes, credits, q, players, pos


lanes, credits, Q, players, pos = load()
NAME = players.drop_duplicates("player_id").set_index("player_id")["player_name"].to_dict()
LAY = dict(plot_bgcolor=BG, paper_bgcolor=BG, font=dict(color="#d6dbe1", size=13),
           margin=dict(l=55, r=20, t=50, b=45), hoverlabel=dict(bgcolor=CARD, font_size=13))
PLURAL = {"Centre-back": "centre-backs", "Full-back": "full-backs", "Midfield": "midfielders", "Forward": "forwards"}
PL, PW = 105 / 2, 68 / 2


@st.cache_data
def match_labels(_lanes):
    """'21 Dec 2024 · Brisbane FC 0–1 Perth Glory' from SkillCorner's match files (cached by the pipeline).
    Falls back to the two team names if the files are not available."""
    out = {}
    for mid in sorted(_lanes["match_id"].unique()):
        hits = list(BASE.glob(f"data/*/matches/{mid}/{mid}_match.json"))
        try:
            m = json.loads(hits[0].read_text())
            date = pd.to_datetime(m["date_time"]).strftime("%d %b %Y")
            out[mid] = (f"{date} · {m['home_team']['short_name']} {m.get('home_team_score', '')}–"
                        f"{m.get('away_team_score', '')} {m['away_team']['short_name']}", m["date_time"])
        except Exception:
            teams = sorted(set(_lanes.loc[_lanes["match_id"] == mid, "attacking_team"]))
            out[mid] = (" v ".join(teams) + f" ({mid})", str(mid))
    ser = pd.Series({k: v[0] for k, v in out.items()})
    return ser.loc[sorted(out, key=lambda k: out[k][1])]


def pct(x, d=0):
    return f"{x * 100:.{d}f}%"


def ordinal(n):
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def chart(fig, col=st):
    col.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def draw_pitch(fig, colour="#3a4250"):
    for x0, y0, x1, y1 in [(-PL, -PW, PL, PW), (-PL, -20.16, -PL + 16.5, 20.16), (PL - 16.5, -20.16, PL, 20.16),
                           (-PL, -9.16, -PL + 5.5, 9.16), (PL - 5.5, -9.16, PL, 9.16)]:
        fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1, line=dict(color=colour), layer="below")
    fig.add_shape(type="line", x0=0, y0=-PW, x1=0, y1=PW, line=dict(color=colour), layer="below")
    fig.add_shape(type="circle", x0=-9.15, y0=-9.15, x1=9.15, y1=9.15, line=dict(color=colour), layer="below")


def lane_colour(o):
    return GREEN if o < 0.05 else (LIME if o < 0.25 else (YELLOW if o < 0.5 else (ORANGE if o < 0.75 else RED)))


c = GATE["counts"]
st.markdown(f"""<div class='hero'><div><h1>⬢ PC-PLS · Who blocks the passes?</h1>
<div class='sub'>Measuring the defending that happens <b>before</b> the pass: the lanes defenders close.
Threat is in <b>xT</b> (expected threat): SkillCorner's estimate of how much a completed pass raises the chance of scoring.</div></div>
<div class='chips'><span>A-League 2024/25</span><span>{c['matches']} matches</span>
<span>{c['lanes']:,} passing options</span><span>{c['decisions']:,} decisions</span><span>SkillCorner open data</span></div>
</div>""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Match moments", "Player scouting", "Evidence"])

with tab1:
    s1, s2, s3 = st.columns(3)
    for col, n, t, d in [(s1, "STEP 1", "Draw every passing lane", "From the ball to each team-mate who is an option, half a second before the pass."),
                         (s2, "STEP 2", "Score how blocked it is", "0% = wide open, 100% = defenders fully in the way."),
                         (s3, "STEP 3", "Credit the defenders", "Each blocker gets a share of the threat (xT) the attack lost.")]:
        col.markdown(f"<div class='step'><div class='n'>{n}</div><div class='t'>{t}</div><div class='d'>{d}</div></div>",
                     unsafe_allow_html=True)
    st.write("")
    k1, k2, k3 = st.columns(3)
    for col, big, lbl, sub, tip in [
        (k1, f"{pct(h1['p_open'])} → {pct(h1['p_typical'])}", "Attackers avoid blocked lanes",
         f"Chance an option is picked: open vs typically blocked ({pct(h1['omega_typical'])}).",
         f"Three-option decision, everything else equal. Fully blocked: {pct(h1['p_blocked'])}. {h1['n']:,} decisions."),
        (k2, f"{pct(h2['p_fail_open'], 1)} → {pct(h2['p_fail_typical'], 1)}", "Blocked passes fail more",
         "Chance the pass is lost: open vs typically blocked lane.",
         f"Fully blocked: {pct(h2['p_fail_blocked'], 1)}. {h2['n']:,} passes played."),
        (k3, f"{h3['value']:.2f}", "A repeatable player skill",
         "Consistency of a player's score between halves of his minutes (1 = perfect).",
         f"Same position only: {h3['within_position']:.2f}. Across different matches: {h3['across_match']:.2f}."),
    ]:
        col.markdown(f"<div class='kpi' title='{tip}'><div class='big'>{big}</div><div class='lbl'>{lbl}</div>"
                     f"<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)
    st.write("")
    a, b = st.columns(2)
    cur = M["H1_curve"]
    x = [v * 100 for v in cur["omega"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x + x[::-1], y=[v * 100 for v in cur["hi"]] + [v * 100 for v in cur["lo"][::-1]],
                             fill="toself", fillcolor="rgba(62,207,142,0.18)", line=dict(width=0), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=[v * 100 for v in cur["p"]], line=dict(color=GREEN, width=3),
                             hovertemplate="%{x:.0f}% blocked → picked %{y:.1f}%<extra></extra>"))
    fig.add_hline(y=100 / 3, line_dash="dot", line_color=GREY, annotation_text="random pick",
                  annotation_position="top right", annotation_font_color=GREY)
    fig.update_layout(**LAY, height=360, showlegend=False, title="The more blocked, the less it gets picked",
                      xaxis_title="How blocked the lane is (%)", yaxis_title="Chance it's picked (%)",
                      yaxis_range=[0, 40])
    chart(fig, a)
    a.caption("Model estimate for a three-option decision; band = 95% confidence.")

    lift = [ch / cc for ch, cc in zip(cur["chosen_pct"], cur["chance_pct"])]
    labels = ["Open", "1–25%", "25–50%", "50–75%", "75–100%"][:len(lift)]
    fig = go.Figure(go.Bar(x=labels, y=lift, marker_color=[GREEN, LIME, YELLOW, ORANGE, RED][:len(lift)],
                           text=[f"{v:.2f}×" for v in lift], textposition="inside", insidetextanchor="end",
                           textfont=dict(color=BG, size=13),
                           customdata=cur["options"], hovertemplate="%{x} blocked<br>picked %{y:.2f}× as often as "
                                                                     "a random pick<br>%{customdata:,} options<extra></extra>"))
    fig.add_hline(y=1, line_dash="dot", line_color=GREY)
    fig.update_layout(**LAY, height=360, title="Same pattern in the raw data", yaxis_range=[0, max(lift) * 1.18],
                      xaxis_title="How blocked the lane was", yaxis_title="Picked vs random (×)")
    chart(fig, b)
    b.caption("1.0× = picked as often as if the passer chose at random.")

    a, b = st.columns([1, 1.15])
    top = Q.sort_values("td_per90_adj", ascending=False).head(8)
    a.markdown("#### Top lane blockers")
    a.dataframe(pd.DataFrame({"Player": top["player_name"], "Team": top["team"], "Pos": top["position_group"],
                              "Threat removed /90 (xT)": top["td_per90_adj"].round(3)}),
                hide_index=True, width="stretch", height=318)
    a.caption("Threat removed (xT) per 90 minutes, adjusted for players with few minutes.")

    av = lanes[lanes["available_at_decision"] & lanes["threat_denied"].notna()]
    team = av.groupby("defending_team").agg(td=("threat_denied", "sum"), dec=("possession_id", "nunique"),
                                            matches=("match_id", "nunique"))
    team["per100"] = team["td"] / team["dec"] * 100
    team = team.sort_values("per100")
    team["label"] = [f"{t} ({m})" for t, m in zip(team.index, team["matches"])]
    fig = go.Figure(go.Bar(x=team["per100"], y=team["label"], orientation="h", marker_color=GREEN,
                           customdata=np.c_[team["matches"], team["dec"]],
                           hovertemplate="%{y}<br>%{x:.2f} xT removed per 100 opponent decisions"
                                         "<br>%{customdata[0]} matches · %{customdata[1]:,} decisions<extra></extra>"))
    fig.update_layout(**{**LAY, "margin": dict(l=150, r=20, t=50, b=45)}, height=360,
                      title="Teams: threat removed per 100 opponent passing decisions",
                      xaxis_title="Threat removed (xT)")
    chart(fig, b)
    b.caption(f"Per opponent decision, so teams that defend more are not favoured. (n) = matches in the data "
              f"({int(team['matches'].min())}–{int(team['matches'].max())}); fewer matches = less certain.")

with tab2:
    fx = match_labels(lanes)
    c1, c2, c3 = st.columns([2.2, 1.6, 1])
    mid = c1.selectbox("Match", fx.index, format_func=lambda m: fx[m])
    order = c2.radio("Moments", ["Most threat removed", "Match order"], horizontal=True)
    zoom = c3.toggle("Zoom to action", value=True)
    dec = (lanes[(lanes["match_id"] == mid) & lanes["available_at_decision"] & lanes["threat_denied"].notna()]
           .groupby("possession_id").agg(td=("threat_denied", "sum"), n=("lane_uid", "size"),
                                         minute=("minute", "first"), period=("period", "first"),
                                         frame=("snap_frame", "first"), att=("attacking_team", "first"),
                                         chose=("targeted", "any"))
           .query("n >= 2 and chose"))
    dec = dec.sort_values("td", ascending=False).head(60) if order.startswith("Most") \
        else dec.sort_values(["period", "frame"])
    if dec.empty:
        st.info("No moments with two or more passing options in this match.")
    else:
        pid = st.selectbox("Moment", dec.index,
                           format_func=lambda p: f"{int(dec.loc[p, 'minute']) + 1}'  ·  {dec.loc[p, 'att']} on the ball  ·  "
                                                 f"{int(dec.loc[p, 'n'])} options  ·  {dec.loc[p, 'td']:.3f} xT removed")
        D = lanes[(lanes["possession_id"] == pid) & lanes["available_at_decision"]
                  & lanes["threat_denied"].notna()].sort_values("omega")
        rot = D["rot"].iat[0]
        frame = int(D.loc[D["targeted"], "snap_frame"].iat[0])     # one frame for the whole picture
        P = pos[(pos["match_id"] == mid) & (pos["frame"] == frame)].copy()
        P["x"], P["y"] = P["x"] * rot, P["y"] * rot
        def_team = D["defending_team_id"].iat[0]
        cred = credits[credits["lane_uid"].isin(D["lane_uid"])]
        passer = NAME.get(D["passer_id"].iat[0], "Player on the ball")
        # Draw each lane from the ball to where the receiver stands in the displayed frame,
        # so every line ends on its player even if the option appeared a moment later.
        _pp = P.set_index("player_id")[["x", "y"]]
        _ball = _pp.loc[-1] if -1 in _pp.index else None
        D = D.assign(
            ox=float(_ball["x"]) if _ball is not None else D["origin_x"],
            oy=float(_ball["y"]) if _ball is not None else D["origin_y"],
            tx=[_pp.loc[i, "x"] if i in _pp.index else x for i, x in zip(D["option_player_id"], D["target_x"])],
            ty=[_pp.loc[i, "y"] if i in _pp.index else y for i, y in zip(D["option_player_id"], D["target_y"])],
            late=(D["snap_frame"] - frame) / 10.0)

        left, right = st.columns([1.65, 1])
        fig = go.Figure()
        draw_pitch(fig)
        for r in D.itertuples():
            who = NAME.get(r.option_player_id, "team-mate")
            bl = cred[cred["lane_uid"] == r.lane_uid].sort_values("credit", ascending=False)
            btxt = ", ".join(NAME.get(x, "?") for x in bl["defender_id"]) or "nobody"
            fig.add_trace(go.Scatter(
                x=[r.ox, r.tx], y=[r.oy, r.ty], mode="lines", showlegend=False,
                line=dict(color=lane_colour(r.omega), width=8 if r.targeted else 3, dash="solid" if r.targeted else "dot"),
                hovertemplate=(f"<b>Pass to {who}</b>{' — chosen' if r.targeted else ''}<br>{r.omega * 100:.0f}% blocked "
                               f"by {btxt}<br>Chance picked {r.p_choose * 100:.0f}% · if lane open {r.p_choose_open * 100:.0f}%"
                               + (f"<br><i>became an option {abs(r.late):.1f} s {'later' if r.late > 0 else 'earlier'}; "
                                  f"blocking measured then</i>" if abs(r.late) > 0.05 else "") + "<extra></extra>")))
        for d_id in cred["defender_id"].unique():
            qd = P[P["player_id"] == d_id]
            if len(qd):
                fig.add_shape(type="circle", x0=qd.x.iat[0] - R_DEF, y0=qd.y.iat[0] - R_DEF, x1=qd.x.iat[0] + R_DEF,
                              y1=qd.y.iat[0] + R_DEF, line=dict(color=ORANGE, dash="dot", width=2))
        att = P[(P["team_id"] != def_team) & (P["player_id"] > 0)]
        dfd = P[P["team_id"] == def_team]
        for sel, colr, nm in [(att, BLUE, D["attacking_team"].iat[0]), (dfd, ORANGE, D["defending_team"].iat[0])]:
            fig.add_trace(go.Scatter(x=sel.x, y=sel.y, mode="markers", name=nm,
                                     marker=dict(size=13, color=colr, line=dict(color=BG, width=1)),
                                     text=[NAME.get(p, "") for p in sel.player_id], hovertemplate="%{text}<extra></extra>"))
        top_d = None
        if len(cred):   # name the defender who removed the most threat in this moment
            top_d = cred.groupby("defender_id")["threat_denied_credit"].sum().idxmax()
            qd = P[P["player_id"] == top_d]
            if len(qd):
                fig.add_trace(go.Scatter(x=[qd.x.iat[0] + 0.9], y=[qd.y.iat[0] + 1.0], mode="text", showlegend=False,
                                         textposition="top right",
                                         hoverinfo="skip", text=[NAME.get(top_d, "")],
                                         textfont=dict(color=ORANGE, size=12)))
        bb = P[P["player_id"] == -1]
        fig.add_trace(go.Scatter(x=bb.x, y=bb.y, mode="markers", name="Ball", marker=dict(size=9, color="white"),
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=D["tx"], y=D["ty"] + 1.9, mode="text", showlegend=False, hoverinfo="skip",
                                 text=[NAME.get(i, "") for i in D["option_player_id"]], textfont=dict(size=12)))
        fig.add_trace(go.Scatter(x=[D["ox"].iat[0]], y=[D["oy"].iat[0] - 2.3], mode="text", showlegend=False,
                                 text=[passer], hoverinfo="skip", textfont=dict(color="white", size=12)))
        if zoom:
            xs = list(D["ox"]) + list(D["tx"])
            ys = list(D["oy"]) + list(D["ty"])
            for d_id in cred["defender_id"].unique():
                qd = P[P["player_id"] == d_id]
                if len(qd):
                    xs.append(qd.x.iat[0]); ys.append(qd.y.iat[0])
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            hw = max((max(xs) - min(xs)) / 2 + 10, 22); hh = max((max(ys) - min(ys)) / 2 + 8, hw * 0.62)
            hw = max(hw, hh / 0.62)
            hw, hh = min(hw, PL + 2), min(hh, PW + 3)
            cx = float(np.clip(cx, -PL - 2 + hw, PL + 2 - hw)); cy = float(np.clip(cy, -PW - 3 + hh, PW + 3 - hh))
            xr, yr = [cx - hw, cx + hw], [cy - hh, cy + hh]
        else:
            xr, yr = [-PL - 2, PL + 2], [-PW - 3, PW + 3]
        for tr in fig.data:   # drop player dots that would be cut by the zoom edge
            if tr.mode == "markers" and tr.x is not None and len(tr.x) > 1:
                keep = [(x is not None and xr[0] + 1 < x < xr[1] - 1 and yr[0] + 1 < y < yr[1] - 1)
                        for x, y in zip(tr.x, tr.y)]
                tr.x = [x if k else None for x, k in zip(tr.x, keep)]
                tr.y = [y if k else None for y, k in zip(tr.y, keep)]
        fig.update_layout(**{**LAY, "margin": dict(l=5, r=5, t=45, b=5)}, height=560,
                          title=f"{int(D['minute'].iat[0]) + 1}' · {passer} on the ball · attacking →",
                          xaxis=dict(range=xr, visible=False), yaxis=dict(range=yr, visible=False, scaleanchor="x"),
                          legend=dict(orientation="h", y=-0.01, x=0.5, xanchor="center", yanchor="top",
                                      bgcolor="rgba(0,0,0,0)"))
        chart(fig, left)
        left.markdown(f"<div class='legend'>Lines = passing options: <b style='color:{GREEN}'>open</b> → "
                      f"<b style='color:{YELLOW}'>partly blocked</b> → <b style='color:{RED}'>blocked</b> · "
                      "<b>thick line</b> = pass chosen · <b style='color:#ff9f43'>dotted rings</b> = defenders credited · "
                      "snapshot 0.5 s before the pass</div>", unsafe_allow_html=True)

        ch = D[D["targeted"]].iloc[0]
        others = D[~D["targeted"]].sort_values(["omega", "xthreat"], ascending=False)
        story = (f"<b>{passer}</b> chose <b>{NAME.get(ch['option_player_id'], 'a team-mate')}</b> "
                 f"({ch['omega'] * 100:.0f}% blocked); the pass was {'<b>completed</b>' if ch['received'] else '<b>lost</b>'}.")
        if len(others) and others["omega"].iat[0] > 0.05:
            o = others.iloc[0]
            mb = cred[cred["lane_uid"] == o["lane_uid"]].sort_values("credit", ascending=False)
            by_id = mb["defender_id"].iat[0] if len(mb) else None
            by = f" mainly by <b>{NAME.get(by_id, '?')}</b>" if by_id is not None else ""
            story += (f" The lane to <b>{NAME.get(o['option_player_id'], 'a team-mate')}</b> was {o['omega'] * 100:.0f}% "
                      f"blocked{by}: picked {o['p_choose'] * 100:.0f}% of the time instead of "
                      f"{o['p_choose_open'] * 100:.0f}% if the lane were open.")
            if top_d is not None and top_d != by_id:
                story += f" Most threat removed overall: <b>{NAME.get(top_d, '?')}</b>."
        right.markdown(f"<div class='story'>{story}</div>", unsafe_allow_html=True)
        tbl = pd.DataFrame({
            "Pass to": D["option_player_id"].map(NAME),
            "Blocked": (D["omega"] * 100).round(0).astype(int).astype(str) + "%",
            "Chance picked": (D["p_choose"] * 100).round(0).astype(int).astype(str) + "%",
            "If lane open": (D["p_choose_open"] * 100).round(0).astype(int).astype(str) + "%",
            "Chosen": np.where(D["targeted"], np.where(D["received"], "✔ completed", "✔ lost"), ""),
        })
        right.dataframe(tbl, hide_index=True, width="stretch")
        cd = cred.groupby("defender_id")["threat_denied_credit"].sum().sort_values(ascending=False)
        cd = cd[cd > 0]
        if len(cd):
            fig = go.Figure(go.Bar(x=cd.values[::-1], y=[NAME.get(k, k) for k in cd.index[::-1]], orientation="h",
                                   marker_color=ORANGE, hovertemplate="%{y}: %{x:.4f} xT<extra></extra>"))
            fig.update_layout(**{**LAY, "margin": dict(l=120, r=15, t=40, b=35)}, height=60 + 32 * len(cd),
                              title=f"Who removed the threat · {cd.sum():.3f} xT", xaxis_title=None)
            chart(fig, right)
        right.caption("Chance picked: the model's chance of each option being chosen. If lane open: the same, with that "
                      "lane cleared of defenders.")

with tab3:
    c1, c2, c3 = st.columns([2, 2, 1])
    groups = c1.multiselect("Position", sorted(Q["position_group"].unique()), default=sorted(Q["position_group"].unique()))
    teams = c2.multiselect("Team", sorted(Q["team"].dropna().unique()), placeholder="All teams")
    mmin = c3.number_input("Min. minutes", 180, max(180, int(Q["minutes"].max())), 180, step=90)
    q = Q[Q["position_group"].isin(groups) & (Q["minutes"] >= mmin)]
    if teams:
        q = q[q["team"].isin(teams)]
    q = q.sort_values("td_per90_adj", ascending=False)
    if q.empty:
        st.info("No players match these filters.")
    else:
        a, b = st.columns([1.25, 1])
        a.dataframe(pd.DataFrame({
            "Player": q["player_name"], "Team": q["team"], "Pos": q["position_group"],
            "Min": q["minutes"].round(0).astype(int),
            "Threat removed /90 (xT)": q["td_per90_adj"].round(3),
            "Likely range": q["td_per90_lo"].map("{:.3f}".format) + "–" + q["td_per90_hi"].map("{:.3f}".format),
            "Rank in pos": q["rank_in_pos"].map(ordinal) + " / " + q["n_in_pos"].astype(str),
        }), hide_index=True, width="stretch", height=470)
        top = q.head(15).iloc[::-1]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=top["td_per90_hi"] - top["td_per90_lo"], y=top["player_name"], base=top["td_per90_lo"],
                             orientation="h", marker_color="rgba(62,207,142,0.25)", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=top["td_per90_adj"], y=top["player_name"], mode="markers",
                                 marker=dict(size=11, color=GREEN), customdata=np.c_[top["team"], top["minutes"].round(0)],
                                 hovertemplate="%{y} (%{customdata[0]})<br>%{x:.3f} per 90 · %{customdata[1]} min<extra></extra>"))
        fig.update_layout(**{**LAY, "margin": dict(l=10, r=15, t=50, b=45)}, height=470, showlegend=False,
                          title="Top 15 · dot = estimate, bar = likely range",
                          xaxis_title="Threat removed per 90 minutes (xT)", yaxis=dict(automargin=True))
        chart(fig, b)
        st.caption("Threat removed = expected threat (xT) taken away by blocking passing lanes. Adjusted toward the position "
                   "average for players with few minutes; likely range = 90% confidence. Qualified: ≥180 min, "
                   "≥30 contested lanes.")

        st.markdown("---")
        pick = st.selectbox("Player profile", q["player_name"])
        p = q[q["player_name"] == pick].iloc[0]
        st.markdown(f"### {p.player_name} <span style='color:#a9b2bd;font-size:16px;font-weight:400'>· {p.team} · "
                    f"{p.position} · {int(p.matches)} matches · {p.minutes:.0f} min</span>", unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Threat removed /90 (xT)", f"{p.td_per90_adj:.3f}", help=f"Likely range {p.td_per90_lo:.3f}–{p.td_per90_hi:.3f} "
                  f"xT per 90 minutes (raw, before the small-sample adjustment: {p.td_per90:.3f}).")
        m2.metric(f"Rank among {PLURAL.get(p.position_group, 'players')}", f"{ordinal(int(p.rank_in_pos))} of {int(p.n_in_pos)}")
        m3.metric("Lanes contested /90", f"{p.contests_per90:.0f}", help="Passing options he was at least partly in the way of, per 90 minutes.")
        m4.metric("Pass avoided / pass lost", f"{np.nan_to_num(p.deter_share) * 100:.0f}% / {(1 - np.nan_to_num(p.deter_share)) * 100:.0f}%",
                  help="Share of his threat removed that came from passes the attacker chose not to play, vs passes played anyway and lost.")
        a, b = st.columns([1.5, 1])
        pc = credits[credits["defender_id"] == p.defender_id].merge(
            lanes[["lane_uid", "match_id", "snap_frame", "rot"]], on=["lane_uid", "match_id"])
        pp = pc.merge(pos[pos["player_id"] == p.defender_id][["match_id", "frame", "x", "y"]],
                      left_on=["match_id", "snap_frame"], right_on=["match_id", "frame"])
        pp["dx"], pp["dy"] = -pp["x"] * pp["rot"], -pp["y"] * pp["rot"]
        fig = go.Figure()
        draw_pitch(fig)
        fig.add_trace(go.Histogram2dContour(x=pp["dx"], y=pp["dy"], z=pp["threat_denied_credit"], histfunc="sum",
                                            colorscale=[[0, "rgba(14,17,23,0)"], [0.3, "rgba(62,207,142,0.25)"],
                                                        [1, "rgba(62,207,142,0.95)"]],
                                            showscale=False, contours=dict(coloring="fill", showlines=False),
                                            ncontours=12, nbinsx=18, nbinsy=12, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=pp["dx"], y=pp["dy"], mode="markers", hoverinfo="skip",
                                 marker=dict(size=3, color="rgba(255,255,255,0.35)")))
        fig.add_annotation(x=-PL + 3, y=PW + 3.5, text="◀ his own goal", showarrow=False, font=dict(color=GREY))
        fig.update_layout(**{**LAY, "margin": dict(l=5, r=5, t=45, b=5)}, height=380, showlegend=False,
                          title="Where he blocks lanes (shading = threat removed)",
                          xaxis=dict(range=[-PL - 2, PL + 2], visible=False),
                          yaxis=dict(range=[-PW - 6, PW + 6], visible=False, scaleanchor="x"))
        chart(fig, a)
        ph = pd.Series({"Pressing high": p.td_high_block, "Mid block": p.td_medium_block,
                        "Defending deep": p.td_low_block, "Transitions, set pieces & scrambles": p.td_other})
        share = ph / max(ph.sum(), 1e-9) * 100
        fig = go.Figure(go.Bar(x=share.values, y=share.index, orientation="h",
                               marker_color=[GREEN, GREEN, GREEN, GREY], text=[f"{v:.0f}%" for v in share.values],
                               textposition="outside", hovertemplate="%{y}: %{x:.0f}% of his credit<extra></extra>"))
        fig.update_layout(**{**LAY, "margin": dict(l=10, r=40, t=45, b=40)}, height=380,
                          title="When he removes threat (share of total)", xaxis=dict(range=[0, 110], visible=False),
                          yaxis=dict(automargin=True, autorange="reversed"))
        chart(fig, b)

with tab4:
    st.markdown("Tests and pass marks were written down **before** running them. The method was built on one match "
                "and tested on the other 19.")
    t1, t2, t3 = st.columns(3)
    for col, qn, ans, det, ok in [
        (t1, "Do attackers avoid blocked lanes?", f"{pct(h1['p_open'])} → {pct(h1['p_blocked'])}",
         f"Chance an option is picked, open vs fully blocked, with pass length, direction, threat and marking held equal. "
         f"{h1['n']:,} decisions.", h1["supported"]),
        (t2, "Are blocked passes lost more?", f"{pct(h2['p_fail_open'], 1)} → {pct(h2['p_fail_blocked'], 1)}",
         f"Chance a played pass is lost, open vs fully blocked lane. {h2['n']:,} passes.", h2["supported"]),
        (t3, "Is it a stable player skill?", f"{h3['value']:.2f} consistency",
         f"Pass mark 0.50. Same position only {h3['within_position']:.2f}; team-mates only {h3['within_team']:.2f}; "
         f"different matches {h3['across_match']:.2f}.", h3["supported"]),
    ]:
        col.markdown(f"<div class='test'><div class='q'>{qn}</div><div class='a'>{ans}</div><div class='d'>{det}</div>"
                     f"<span class='chip'>{'CONFIRMED' if ok else 'NOT CONFIRMED'}</span></div>", unsafe_allow_html=True)
    st.write("")
    st.markdown("#### Robustness checks")
    tm, sens = M.get("timing", {}), M.get("sensitivity", {})
    checks = [
        ("Adds to SkillCorner's own pass model", M["H1b"]["ci_high"] < 0,
         "Still holds with SkillCorner's pass-completion estimate included, and names the defender responsible."),
        ("Same result on the design match", h1.get("dev_beta", 0) < 0, "The match used to design the method, kept out of the tests, shows the same effect."),
        ("Holds at any snapshot time", tm.get("all_negative", False), "Same direction at 0.3 s, 0.5 s and 1.0 s before the pass; strongest closest to it."),
        ("Lane size doesn't matter", sens.get("n_negative") == sens.get("n_settings"),
         f"Same result in {sens.get('n_negative')} of {sens.get('n_settings')} lane-width and reach settings."),
        ("Off-camera players don't distort it", M["S5"]["value"] > 0.99,
         f"Only {M['S5']['extrapolated_credit_share'] * 100:.0f}% of credit involves unseen players; rankings unchanged."),
        ("Matches SkillCorner's own ratings", all(M[k]["value"] * s > 0 for k, s in (("S1", -1), ("S2", 1), ("S3", 1), ("S4", 1))),
         "Blocked lanes line up with harder passes, more pressure and less time on the ball."),
        ("Fewer shots when the biggest threats are blocked", M["S6"]["ci_high"] < 0,
         "Possessions whose most dangerous options were blocked end in a shot less often."),
    ]
    if "pose" in M:
        p_ = M["pose"]
        checks.append(("Body orientation adds nothing", p_["ll_orient"] <= p_["ll_static"],
                       "Weighting defenders by which way they face did not improve the model (2 matches of pose data)."))
    cols = st.columns(2)
    for i, (t, ok, d) in enumerate(checks):
        cols[i % 2].markdown(f"<div class='check'><div class='t'>{'✔' if ok else '✖'} {t}</div><div class='d'>{d}</div></div>",
                             unsafe_allow_html=True)
    with st.expander("Limitations"):
        st.markdown("""
- **Option set comes from SkillCorner.** Lanes its model never lists are not seen, so the true effect may be larger.
- **Match data, not an experiment.** Comparing options inside the same moment removes much, not all, context.
- **Small samples per player.** Most players have 1–3 matches; rankings are adjusted and shown with ranges.
- **Positions only.** Player speed and direction of movement are not used.
- **Likely an underestimate.** Defenders who read the pass and step toward the chosen option would hide part of the effect.
""")
    with st.expander("Technical details (for analysts)"):
        rows = [("H1 choice model · β blocking", h1), ("H1 + SkillCorner xPass", M["H1b"]),
                ("H2 pass failure · β blocking", h2), ("H2 + SkillCorner xPass", M["H2b"]),
                ("S6 shot model · threat-weighted blocking", M["S6"])]
        st.dataframe(pd.DataFrame([{"Estimate": n, "β": m["value"], "95% low": m["ci_low"], "95% high": m["ci_high"],
                                    "p": m["p"]} for n, m in rows]).round(3), hide_index=True, width="stretch")
        st.caption(f"H3 split-half reliability {h3['value']:.3f} [{h3['ci_low']:.3f}, {h3['ci_high']:.3f}]; within position "
                   f"{h3['within_position']:.3f}; within team {h3['within_team']:.3f}; across matches {h3['across_match']:.3f} "
                   f"(n = {h3['n_across_match']}). p for H1/H2 is Holm-adjusted. Intervals resample whole matches "
                   "(500 replicates for H1/H2, 200 for robustness).")
        if tm.get("rows"):
            st.dataframe(pd.DataFrame(tm["rows"]).round(3).rename(columns={
                "snapshot": "Snapshot before pass", "beta": "β blocking", "ci_low": "95% low",
                "ci_high": "95% high", "decisions": "Decisions"}), hide_index=True, width="stretch")
    st.caption(f"Run {GATE['run_id']} · SkillCorner open data @ {VM.get('data_commit')} · full code and outputs in the repo.")
