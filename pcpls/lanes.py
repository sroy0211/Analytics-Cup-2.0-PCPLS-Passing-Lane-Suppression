"""Passing-lane builder, quality filters, feature engineering, and choice sets."""

import json
import math
import os

import numpy as np
import pandas as pd

from pcpls.config import CFG
from pcpls.data import load_tracking_frames, match_file
from pcpls.geometry import lane_credits_vec

PP_COLS = {
    "overall_pressure_start_id": "pressure_id",
    "time_to_impact_start_id": "tti_id",
    "space_constraint_start_id": "space_constraint_id",
    "passing_option_ease_start_id": "option_ease_id",
    "possession_epv_for_start": "possession_epv_start",
    "pass_reception_epv_for": "pass_reception_epv",
    "frame_end": "pass_frame",
    "end_type": "possession_end_type",
    "pass_outcome": "pass_outcome",
    "lead_to_shot": "possession_lead_to_shot",
    "lead_to_goal": "possession_lead_to_goal",
    "n_passing_options": "n_passing_options_pp",
}

OPT_COLS = [
    "event_id", "index", "match_id", "frame_start", "frame_end", "period", "attacking_side",
    "minute_start", "second_start",
    "player_id", "player_in_possession_id", "team_id", "x_start", "y_start",
    "associated_player_possession_event_id", "game_state", "team_out_of_possession_phase_type",
    "targeted", "received", "xthreat", "xpass_completion", "passing_option_score", "dangerous",
    "difficult_pass_target", "n_opponents_bypassed", "first_line_break", "last_line_break",
    "fully_extrapolated", "lead_to_shot", "lead_to_goal",
]


def _bool(s: pd.Series) -> pd.Series:
    return s.map(lambda v: str(v).strip().lower() in ("true", "1", "1.0"))


def _geom_kwargs(cfg: dict, geom: dict) -> dict:
    keys = ("half_angle_deg", "min_width", "max_width", "origin_half_width", "r_def", "decay_mult")
    out = {k: cfg[k] for k in keys}
    out.update(geom)
    return out


def _measure(frame_rec, opt_pid, passer_pid, att_team, team_of, rot, cfg: dict = CFG, **geom):
    """Omega and supporting geometry for one option at one frame (attack-normalised coords)."""
    if frame_rec is None or opt_pid not in frame_rec["players"]:
        return None
    pl = frame_rec["players"]
    tx, ty, _ = pl[opt_pid]
    if frame_rec["ball"] is not None:
        ox, oy = frame_rec["ball"]
    elif passer_pid in pl:
        ox, oy, _ = pl[passer_pid]
    else:
        return None
    defs = [
        (pid, x, y, det)
        for pid, (x, y, det) in pl.items()
        if team_of.get(pid) is not None and team_of[pid] != att_team
    ]
    origin, target = (ox * rot, oy * rot), (tx * rot, ty * rot)
    if not defs:
        return dict(
            omega=0.0, credits=[], origin=origin, target=target,
            marker_dist=np.nan, passer_press_dist=np.nan,
        )
    ids = [d[0] for d in defs]
    dx = np.array([d[1] for d in defs]) * rot
    dy = np.array([d[2] for d in defs]) * rot
    cred, omega = lane_credits_vec(origin, target, dx, dy, **_geom_kwargs(cfg, geom))
    credits = [(ids[i], float(cred[i]), defs[i][3]) for i in np.nonzero(cred > 0)[0]]
    return dict(
        omega=omega,
        credits=credits,
        origin=origin,
        target=target,
        marker_dist=float(np.min(np.hypot(dx - target[0], dy - target[1]))),
        passer_press_dist=float(np.min(np.hypot(dx - origin[0], dy - origin[1]))),
    )


def build_match_lanes(
    match_id: int,
    dirs: dict,
    cfg: dict = CFG,
    snapshot_offset=None,
    keep_positions: bool = True,
):
    snapshot_offset = cfg["snapshot_offset"] if snapshot_offset is None else snapshot_offset
    with open(match_file(match_id, "match.json", dirs, cfg), "r", encoding="utf-8") as f:
        meta = json.load(f)
    de = pd.read_csv(match_file(match_id, "dynamic_events.csv", dirs, cfg), low_memory=False)
    half_len = float(meta.get("pitch_length", 105)) / 2
    home_id, away_id = meta["home_team"]["id"], meta["away_team"]["id"]
    team_name = {home_id: meta["home_team"]["short_name"], away_id: meta["away_team"]["short_name"]}
    team_of = {p["id"]: p["team_id"] for p in meta["players"]}
    players = pd.DataFrame(
        [
            {
                "match_id": match_id,
                "player_id": p["id"],
                "player_name": p.get("short_name"),
                "team_id": p["team_id"],
                "team": team_name.get(p["team_id"]),
                "position": (p.get("player_role") or {}).get("acronym"),
                "position_group": (p.get("player_role") or {}).get("position_group"),
                "minutes": (((p.get("playing_time") or {}).get("total") or {}).get("minutes_played") or 0.0),
                **{
                    f"minutes_p{k}": next(
                        (
                            bp.get("minutes_played") or 0.0
                            for bp in ((p.get("playing_time") or {}).get("by_period") or [])
                            if bp.get("name") == f"period_{k}"
                        ),
                        0.0,
                    )
                    for k in (1, 2)
                },
            }
            for p in meta["players"]
        ]
    )

    pp = de[de["event_type"] == "player_possession"].set_index("event_id")
    po = de[de["event_type"] == "passing_option"][[c for c in OPT_COLS if c in de.columns]].copy()
    po = po.dropna(subset=["associated_player_possession_event_id", "frame_start", "frame_end", "player_id"])
    for src, dst in PP_COLS.items():
        po[dst] = po["associated_player_possession_event_id"].map(pp[src]) if src in pp else np.nan
    po = po.dropna(subset=["pass_frame"])
    for c in [
        "targeted", "received", "dangerous", "difficult_pass_target", "first_line_break",
        "last_line_break", "fully_extrapolated", "lead_to_shot", "lead_to_goal",
        "possession_lead_to_shot", "possession_lead_to_goal",
    ]:
        if c in po:
            po[c] = _bool(po[c])
    po["decision_frame"] = po["pass_frame"] - snapshot_offset
    po["snap_frame"] = po["decision_frame"].clip(lower=po["frame_start"], upper=po["frame_end"]).astype(int)
    po["available_at_decision"] = po["frame_end"] >= po["decision_frame"]

    trk = load_tracking_frames(
        match_id, set(po["snap_frame"]) | set(po["frame_start"].astype(int)), dirs, cfg
    )

    lanes, credit_rows = [], []
    for r in po.itertuples(index=False):
        rot = -1.0 if r.attacking_side == "right_to_left" else 1.0
        opt_pid = int(r.player_id)
        passer = int(r.player_in_possession_id) if pd.notna(r.player_in_possession_id) else None
        snap = _measure(trk.get(int(r.snap_frame)), opt_pid, passer, r.team_id, team_of, rot, cfg)
        emerge = _measure(trk.get(int(r.frame_start)), opt_pid, passer, r.team_id, team_of, rot, cfg)
        f0 = trk.get(int(r.frame_start))
        if f0 is not None and opt_pid in f0["players"]:
            px, py, _ = f0["players"][opt_pid]
            # Dynamic-event x/y are attack-normalised; rotate by rot before comparing with raw tracking
            delta = float(math.hypot(r.x_start * rot - px, r.y_start * rot - py))
        else:
            delta = np.nan
        lane_uid = f"{match_id}_{int(r.event_id)}"
        rec = {
            "lane_uid": lane_uid,
            "match_id": match_id,
            "event_id": int(r.event_id),
            "possession_id": f"{match_id}_{int(r.associated_player_possession_event_id)}",
            "period": r.period,
            "minute": r.minute_start,
            "second": r.second_start,
            "frame_start": int(r.frame_start),
            "snap_frame": int(r.snap_frame),
            "pass_frame": int(r.pass_frame),
            "rot": rot,
            "attacking_team_id": r.team_id,
            "attacking_team": team_name.get(r.team_id),
            "defending_team_id": away_id if r.team_id == home_id else home_id,
            "defending_team": team_name.get(away_id if r.team_id == home_id else home_id),
            "option_player_id": opt_pid,
            "passer_id": passer,
            "phase": r.team_out_of_possession_phase_type,
            "game_state": r.game_state,
            "available_at_decision": bool(r.available_at_decision),
            "targeted": bool(r.targeted),
            "received": bool(r.received),
            "xthreat": r.xthreat,
            "xpass_completion": r.xpass_completion,
            "passing_option_score": r.passing_option_score,
            "dangerous": bool(r.dangerous),
            "difficult_pass_target": bool(r.difficult_pass_target),
            "n_opponents_bypassed": r.n_opponents_bypassed,
            "first_line_break": bool(r.first_line_break),
            "last_line_break": bool(r.last_line_break),
            "fully_extrapolated": bool(r.fully_extrapolated),
            "target_delta_m": delta,
            "lead_to_shot": bool(r.lead_to_shot),
            "lead_to_goal": bool(r.lead_to_goal),
            **{dst: getattr(r, dst) for dst in PP_COLS.values()},
            "omega": np.nan,
            "omega_emerge": (emerge["omega"] if emerge else np.nan),
        }
        if snap is not None:
            (ox, oy), (tx, ty) = snap["origin"], snap["target"]
            rec.update(
                omega=snap["omega"],
                origin_x=ox,
                origin_y=oy,
                target_x=tx,
                target_y=ty,
                pass_distance=math.hypot(tx - ox, ty - oy),
                forward_m=tx - ox,
                target_goal_dist=math.hypot(half_len - tx, ty),
                marker_dist=snap["marker_dist"],
                passer_press_dist=snap["passer_press_dist"],
                n_blockers=len(snap["credits"]),
            )
            tot = sum(c for _, c, _ in snap["credits"])
            for pid, c, det in snap["credits"]:
                credit_rows.append(
                    {
                        "lane_uid": lane_uid,
                        "match_id": match_id,
                        "defender_id": pid,
                        "credit": c,
                        "share": c / tot if tot > 0 else 0.0,
                        "detected": det,
                    }
                )
            if snap["credits"]:
                rec["primary_blocker_id"] = max(snap["credits"], key=lambda t: t[1])[0]
        lanes.append(rec)

    lanes_df = pd.DataFrame(lanes)
    credits_df = pd.DataFrame(credit_rows)
    if not keep_positions:
        return lanes_df, credits_df, None, players, meta

    snap_frames = set(lanes_df["snap_frame"])
    pos_rows = []
    for fr in snap_frames:
        rec = trk.get(fr)
        if rec is None:
            continue
        if rec["ball"] is not None:
            pos_rows.append((match_id, fr, -1, -1, rec["ball"][0], rec["ball"][1], True))
        for pid, (x, y, det) in rec["players"].items():
            pos_rows.append((match_id, fr, pid, team_of.get(pid, -2), x, y, det))
    positions = pd.DataFrame(
        pos_rows, columns=["match_id", "frame", "player_id", "team_id", "x", "y", "detected"]
    )
    return lanes_df, credits_df, positions, players, meta


def build_or_load(match_id: int, dirs: dict, cfg: dict = CFG) -> dict:
    paths = {
        k: os.path.join(dirs["cache"], f"{match_id}_{k}.parquet")
        for k in ["lanes", "credits", "positions", "players"]
    }
    if all(os.path.exists(p) for p in paths.values()):
        return {k: pd.read_parquet(p) for k, p in paths.items()}
    lanes, credits, positions, players, _ = build_match_lanes(match_id, dirs, cfg)
    out = {"lanes": lanes, "credits": credits, "positions": positions, "players": players}
    for k, df in out.items():
        df.to_parquet(paths[k], index=False)
    return out


def quality_flags(df: pd.DataFrame, cfg: dict = CFG) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "has_geometry": df["omega"].notna(),
            "tracking_matches_event (<5 m)": df["target_delta_m"] < cfg["target_delta_max_m"],
            "not_fully_extrapolated": ~df["fully_extrapolated"],
            "not_direct_phase": ~df["phase"].isin(cfg["excluded_phases"]),
        }
    )


def finalize_lanes(df: pd.DataFrame, cfg: dict = CFG):
    """Apply quality filters and add derived xthreat_pos / stv columns."""
    df = df.copy()
    df["quality_ok"] = quality_flags(df, cfg).all(axis=1)
    df["is_dev"] = df["match_id"] == cfg["dev_match"]
    out = df[df["quality_ok"]].copy()
    out["xthreat_pos"] = out["xthreat"].fillna(0).clip(lower=0)
    out["stv"] = out["omega"] * out["xthreat_pos"]
    return df, out


def add_features(df: pd.DataFrame, xt_mean: float, xt_sd: float) -> pd.DataFrame:
    """Compute model features deterministically given explicit xt_mean and xt_sd."""
    df = df.copy()
    df["log_dist"] = np.log(df["pass_distance"].clip(lower=1.0))
    df["forward_10m"] = df["forward_m"] / 10.0
    df["xt_z"] = (df["xthreat"].fillna(0) - xt_mean) / xt_sd
    df["log_marker"] = np.log(df["marker_dist"].clip(lower=0.25))
    df["log_press"] = np.log(df["passer_press_dist"].clip(lower=0.25))
    df["bypassed"] = df["n_opponents_bypassed"].fillna(0)
    xp = df["xpass_completion"].clip(0.01, 0.99)
    df["xpass_logit"] = np.log(xp / (1 - xp))
    return df


def make_choice_sets(
    df: pd.DataFrame, omega_col: str = "omega", require_available: bool = True
) -> pd.DataFrame:
    d = df[df["available_at_decision"]] if require_available else df
    d = d.dropna(subset=[omega_col, "log_dist", "forward_10m", "xt_z", "log_marker"])
    g = d.groupby("possession_id")
    ok = (g["targeted"].transform("sum") == 1) & (g["targeted"].transform("size") >= 2)
    return d[ok].copy()


def lanes_at_offset(
    offset: int,
    match_ids: list,
    dirs: dict,
    xt_mean: float,
    xt_sd: float,
    cfg: dict = CFG,
) -> pd.DataFrame:
    """Rebuild and cache lanes at an alternative snapshot offset (post-hoc timing check)."""
    parts = []
    for mid in match_ids:
        path = os.path.join(dirs["cache"], f"{mid}_lanes_off{offset}.parquet")
        if os.path.exists(path):
            parts.append(pd.read_parquet(path))
            continue
        ln, _, _, _, _ = build_match_lanes(
            mid, dirs, cfg, snapshot_offset=offset, keep_positions=False
        )
        ln.to_parquet(path, index=False)
        parts.append(ln)
    _, good = finalize_lanes(pd.concat(parts, ignore_index=True), cfg)
    return add_features(good, xt_mean=xt_mean, xt_sd=xt_sd)
