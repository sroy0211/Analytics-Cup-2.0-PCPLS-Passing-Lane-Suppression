"""Single-command reproduction of the full PC-PLS analysis pipeline."""

import argparse
import gc
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.discrete.conditional_models import ConditionalLogit

from pcpls.attribution import build_profiles, compute_threat_denied
from pcpls.config import CFG, DATA_COMMIT, get_dirs
from pcpls.data import load_matches_index
from pcpls.geometry import build_passing_cone, evaluate_lane_obstruction, lane_credits_vec
from pcpls.lanes import (
    add_features,
    build_or_load,
    finalize_lanes,
    lanes_at_offset,
    make_choice_sets,
    quality_flags,
)
from pcpls.metrics import RunRegistry
from pcpls.models import (
    H1_X,
    H2_X,
    boot_summary,
    fit_clogit,
    fit_logit,
    holm_adjust,
    match_bootstrap,
    p_choose,
)
from pcpls.pose import run_pose_extension
from pcpls.reliability import reliability

warnings.filterwarnings("ignore", category=FutureWarning)


def run_pipeline(
    base_dir=None,
    skip_pose: bool = False,
    dev_max_matches=None,
    cfg: dict = CFG,
) -> dict:
    dirs = get_dirs(base_dir)
    reg = RunRegistry(dirs["metrics"], data_commit=DATA_COMMIT)
    print(f"BASE_DIR    : {os.path.dirname(dirs['dash'])}")
    print(f"Data commit : SkillCorner/opendata@{DATA_COMMIT}")
    print(f"RUN_ID      : {reg.run_id}")

    # 1. Matches index
    matches_index = load_matches_index(dirs, cfg)
    match_ids = sorted(m["id"] for m in matches_index)
    if dev_max_matches is not None:
        match_ids = [cfg["dev_match"]] + [
            m for m in match_ids if m != cfg["dev_match"]
        ][: max(0, int(dev_max_matches) - 1)]
    eval_matches = [m for m in match_ids if m != cfg["dev_match"]]
    print(f"Matches: {len(match_ids)} (dev={cfg['dev_match']}, eval={len(eval_matches)})")

    # 2–4. Build league lane table (exact sorted match order)
    t0 = time.time()
    parts = {"lanes": [], "credits": [], "positions": [], "players": []}
    for i, mid in enumerate(match_ids, 1):
        res = build_or_load(mid, dirs, cfg)
        for k in parts:
            parts[k].append(res[k])
        print(
            f"  [{i:2d}/{len(match_ids)}] match {mid}: {len(res['lanes']):5,} passing options"
            f"{'  (dev)' if mid == cfg['dev_match'] else ''}"
        )
    lanes_all = pd.concat(parts["lanes"], ignore_index=True)
    credits_all = pd.concat(parts["credits"], ignore_index=True)
    positions_all = pd.concat(parts["positions"], ignore_index=True)
    players_all = pd.concat(parts["players"], ignore_index=True)
    del parts
    gc.collect()
    print(f"Built in {time.time() - t0:.0f}s — {len(lanes_all):,} passing options")

    q = quality_flags(lanes_all, cfg)
    lanes_all, lanes = finalize_lanes(lanes_all, cfg)
    print(f"Quality lanes: {len(lanes):,} ({lanes_all['quality_ok'].mean() * 100:.1f}%)")

    # Geometry parity check (shapely vs vectorised)
    _pos = positions_all.set_index(["match_id", "frame"]).sort_index()
    _chk = lanes.sample(min(500, len(lanes)), random_state=cfg["seed"])
    _diff = []
    for r in _chk.itertuples():
        fr = _pos.loc[(r.match_id, r.snap_frame)]
        d = fr[fr["team_id"] == r.defending_team_id]
        defs = {int(p): (x * r.rot, y * r.rot) for p, x, y in zip(d["player_id"], d["x"], d["y"])}
        o, t = (r.origin_x, r.origin_y), (r.target_x, r.target_y)
        ref = evaluate_lane_obstruction(build_passing_cone(o, t), o, t, defs)["total_obstruction"]
        _diff.append(abs(ref - r.omega))
    _diff = np.array(_diff)
    print(f"Geometry check ({len(_diff)} lanes): max |Omega_shapely - Omega_vec| = {_diff.max():.4f}")
    reg.record_metric(
        "data",
        n_matches=int(lanes["match_id"].nunique()),
        n_options=int(len(lanes_all)),
        n_lanes=int(len(lanes)),
        quality_rate=float(lanes_all["quality_ok"].mean()),
        geometry_check_max_diff=float(_diff.max()),
    )

    # 6. Choice sets + model features (explicit xt_mean, xt_sd)
    xt_mean = float(lanes["xthreat"].fillna(0).mean())
    xt_sd = float(lanes["xthreat"].fillna(0).std())
    lanes = add_features(lanes, xt_mean=xt_mean, xt_sd=xt_sd)

    cs = make_choice_sets(lanes)
    cs_eval, cs_dev = cs[~cs["is_dev"]], cs[cs["is_dev"]]
    cs_eval = cs_eval.assign(
        set_size=cs_eval.groupby("possession_id")["targeted"].transform("size")
    )
    cs_eval["omega_band"] = pd.cut(
        cs_eval["omega"],
        [-0.01, 0.0, 0.25, 0.5, 0.75, 1.0],
        labels=["0 (open)", "0–0.25", "0.25–0.5", "0.5–0.75", "0.75–1"],
    )
    desc = cs_eval.groupby("omega_band", observed=True).apply(
        lambda g: pd.Series(
            {
                "options": len(g),
                "chosen_pct": g["targeted"].mean() * 100,
                "chance_pct": (1 / g["set_size"]).mean() * 100,
            }
        ),
        include_groups=False,
    )
    desc["lift_vs_chance"] = desc["chosen_pct"] / desc["chance_pct"]

    # 7. H1 (primary)
    h1_point, _ = fit_clogit(cs_eval, H1_X)
    _sm = ConditionalLogit(
        cs_eval["targeted"].astype(int).values,
        cs_eval[H1_X].values,
        groups=pd.factorize(cs_eval["possession_id"])[0],
    ).fit(disp=0)
    print(f"statsmodels check: max |Delta beta| = {np.max(np.abs(_sm.params - h1_point.values)):.2e}")
    h1_boot = match_bootstrap(cs_eval, lambda d: fit_clogit(d, H1_X)[0], cfg=cfg)
    H1 = boot_summary(h1_point, h1_boot, "omega")
    H1["p_open_3opt"] = float(p_choose(H1["beta"], 0.0))
    H1["p_blocked_3opt"] = float(p_choose(H1["beta"], 1.0))
    H1["odds_ratio"] = float(np.exp(H1["beta"]))
    H1["omega_typical"] = float(cs_eval.loc[cs_eval["omega"] > 0, "omega"].median())
    H1["p_typical_3opt"] = float(p_choose(H1["beta"], H1["omega_typical"]))
    H1["share_obstructed"] = float((cs_eval["omega"] > 0).mean())
    H1["n_decisions"] = int(cs_eval["possession_id"].nunique())
    H1["n_options"] = int(len(cs_eval))
    print(
        f"H1: beta = {H1['beta']:+.3f} [{H1['ci_low']:+.3f}, {H1['ci_high']:+.3f}] "
        f"(n={H1['n_decisions']:,})"
    )

    try:
        dev_point, _ = fit_clogit(cs_dev, H1_X)
        H1["dev_beta"] = float(dev_point["omega"])
    except Exception:
        pass

    rob = {}
    rob["H1b + xPass"] = fit_clogit(cs_eval, H1_X + ["xpass_logit"])[0]["omega"]
    rob["no marking control"] = fit_clogit(
        cs_eval, [c for c in H1_X if c != "log_marker"]
    )[0]["omega"]
    cs_emerge = make_choice_sets(
        lanes[~lanes["is_dev"]], omega_col="omega_emerge", require_available=False
    )
    rob["Ω at option emergence"] = fit_clogit(
        cs_emerge, ["omega_emerge"] + H1_X[1:], omega_col="omega_emerge"
    )[0]["omega"]
    h1b_boot = match_bootstrap(
        cs_eval, lambda d: fit_clogit(d, H1_X + ["xpass_logit"])[0], n_boot=200, seed=7, cfg=cfg
    )
    H1b = boot_summary(fit_clogit(cs_eval, H1_X + ["xpass_logit"])[0], h1b_boot, "omega")
    H1["robustness"] = {k: float(v) for k, v in rob.items()}
    reg.record_metric(
        "H1b",
        value=H1b["beta"],
        ci_low=H1b["ci_low"],
        ci_high=H1b["ci_high"],
        p=H1b["p_boot"],
        n=H1["n_decisions"],
    )

    # Figures: (a) original 2-panel notebook figure + (b) single-panel README figure
    grid = np.linspace(0, 1, 21)
    band = np.array([p_choose(b, grid) for b in h1_boot["omega"]])
    _lo, _hi = np.percentile(band, [2.5, 97.5], axis=0)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].fill_between(grid, _lo * 100, _hi * 100, alpha=0.25, color="#2b8a6e")
    ax[0].plot(grid, p_choose(H1["beta"], grid) * 100, color="#2b8a6e", lw=2.5)
    ax[0].axhline(100 / 3, ls=":", color="grey")
    ax[0].set_xlabel("Obstruction Ω of the option")
    ax[0].set_ylabel("P(option chosen), %")
    ax[0].set_title("Model: typical 3-option decision")
    ax[1].bar(desc.index.astype(str), desc["lift_vs_chance"], color="#2b8a6e")
    ax[1].axhline(1, ls=":", color="grey")
    ax[1].set_ylabel("chosen ÷ chance")
    ax[1].set_title("Raw: how often options are picked vs chance")
    ax[1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["figures"], "h1_choice_vs_omega.png"), dpi=160)
    plt.close(fig)

    # Single-panel figure for README (counts cleanly as 1 visual)
    fig1, ax1 = plt.subplots(figsize=(6.8, 4.2))
    ax1.fill_between(grid * 100, _lo * 100, _hi * 100, alpha=0.22, color="#2b8a6e", label="95% match-bootstrap CI")
    ax1.plot(grid * 100, p_choose(H1["beta"], grid) * 100, color="#2b8a6e", lw=2.6, label="Conditional logit estimate")
    ax1.axhline(100 / 3, ls=":", color="grey", label="Equal chance (33.3%)")
    ax1.set_xlabel("Passing-lane obstruction Ω (%)")
    ax1.set_ylabel("Probability option is chosen (%)")
    ax1.set_title("H1: Choice probability vs. lane obstruction (3-option decision)")
    ax1.set_ylim(0, 40)
    ax1.legend(frameon=False, loc="lower left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["figures"], "h1_choice_curve.png"), dpi=180)
    plt.close(fig1)

    reg.record_metric(
        "H1_curve",
        omega=grid.tolist(),
        p=p_choose(H1["beta"], grid).tolist(),
        lo=_lo.tolist(),
        hi=_hi.tolist(),
        bands=desc.index.astype(str).tolist(),
        chosen_pct=desc["chosen_pct"].tolist(),
        chance_pct=desc["chance_pct"].tolist(),
        options=desc["options"].astype(int).tolist(),
    )

    # 8. H2 (pass failure)
    played = (
        lanes[
            (~lanes["is_dev"])
            & lanes["targeted"]
            & lanes["available_at_decision"]
            & (lanes["pass_outcome"] != "offside")
        ]
        .dropna(subset=H2_X)
        .copy()
    )
    played["failed"] = (~played["received"]).astype(int)
    h2_point = fit_logit(played, H2_X)
    h2_boot = match_bootstrap(
        played.assign(possession_id=played["lane_uid"]),
        lambda d: fit_logit(d, H2_X),
        seed=11,
        cfg=cfg,
    )
    H2 = boot_summary(h2_point, h2_boot, "omega")
    H2["odds_ratio"] = float(np.exp(H2["beta"]))
    H2["n_passes"] = int(len(played))
    H2["fail_rate"] = float(played["failed"].mean())

    _base = played[H2_X].median()

    def _p_fail(omega):
        x = _base.copy()
        x["omega"] = omega
        return float(1 / (1 + np.exp(-(h2_point["const"] + (h2_point[H2_X] * x).sum()))))

    H2["p_fail_open"], H2["p_fail_blocked"] = _p_fail(0.0), _p_fail(1.0)
    H2["p_fail_typical"] = _p_fail(H1["omega_typical"])

    _h2b_boot = match_bootstrap(
        played.assign(possession_id=played["lane_uid"]),
        lambda d: fit_logit(d, H2_X + ["xpass_logit"]),
        n_boot=200,
        seed=13,
        cfg=cfg,
    )
    H2b = boot_summary(fit_logit(played, H2_X + ["xpass_logit"]), _h2b_boot, "omega")
    H2["robust_with_xpass"] = H2b["beta"]
    reg.record_metric(
        "H2b",
        value=H2b["beta"],
        ci_low=H2b["ci_low"],
        ci_high=H2b["ci_high"],
        p=H2b["p_boot"],
        n=int(len(played)),
    )

    holm = holm_adjust([("H1", H1["p_boot"]), ("H2", H2["p_boot"])])
    for k, R in (("H1", H1), ("H2", H2)):
        R["p_holm"] = holm[k]
        R["supported"] = bool(R["ci_high"] < 0 if k == "H1" else R["ci_low"] > 0) and (
            holm[k] < cfg["alpha"]
        )
    print(
        f"H2: beta = {H2['beta']:+.3f} (fail {H2['p_fail_open']*100:.1f}% -> {H2['p_fail_blocked']*100:.1f}%)"
    )

    reg.record_metric(
        "H1",
        value=H1["beta"],
        ci_low=H1["ci_low"],
        ci_high=H1["ci_high"],
        p=H1["p_holm"],
        n=H1["n_decisions"],
        odds_ratio=H1["odds_ratio"],
        p_open=H1["p_open_3opt"],
        p_blocked=H1["p_blocked_3opt"],
        dev_beta=H1.get("dev_beta"),
        omega_typical=H1["omega_typical"],
        p_typical=H1["p_typical_3opt"],
        share_obstructed=H1["share_obstructed"],
        robustness=H1["robustness"],
        supported=H1["supported"],
    )
    reg.record_metric(
        "H2",
        value=H2["beta"],
        ci_low=H2["ci_low"],
        ci_high=H2["ci_high"],
        p=H2["p_holm"],
        n=H2["n_passes"],
        odds_ratio=H2["odds_ratio"],
        p_fail_open=H2["p_fail_open"],
        p_fail_blocked=H2["p_fail_blocked"],
        p_fail_typical=H2["p_fail_typical"],
        supported=H2["supported"],
    )

    # 8b. Timing robustness (post-hoc: 0.3 s and 1.0 s)
    timing_rows = [
        {
            "snapshot": "0.5 s (main)",
            "beta": H1["beta"],
            "ci_low": H1["ci_low"],
            "ci_high": H1["ci_high"],
            "decisions": H1["n_decisions"],
        }
    ]
    for off in (3, 10):
        c_off = make_choice_sets(
            lanes_at_offset(off, match_ids, dirs, xt_mean=xt_mean, xt_sd=xt_sd, cfg=cfg)
        )
        c_off = c_off[~c_off["is_dev"]]
        pt, _ = fit_clogit(c_off, H1_X)
        bt = match_bootstrap(
            c_off, lambda d: fit_clogit(d, H1_X)[0], n_boot=200, seed=21 + off, cfg=cfg
        )
        s_ = boot_summary(pt, bt, "omega")
        timing_rows.append(
            {
                "snapshot": f"{off / 10:.1f} s",
                "beta": s_["beta"],
                "ci_low": s_["ci_low"],
                "ci_high": s_["ci_high"],
                "decisions": int(c_off["possession_id"].nunique()),
            }
        )
    timing = pd.DataFrame(timing_rows)
    reg.record_metric(
        "timing",
        rows=timing.round(4).to_dict(orient="records"),
        all_negative=bool((timing["ci_high"] < 0).all()),
    )

    # 9. Threat Denied + defender profiles
    avail = compute_threat_denied(lanes, h1_point, h2_point)
    cr, pm, dm, prof, shrink = build_profiles(avail, credits_all, players_all, match_ids, dirs, cfg)
    qual = prof["qualified"]
    _rk = stats.spearmanr(prof.loc[qual, "td_per90"], prof.loc[qual, "td_deter_per90"]).statistic
    print(f"Qualified defenders: {int(qual.sum())} / {len(prof)}")
    reg.record_metric(
        "threat_denied",
        total=float(avail["threat_denied"].sum()),
        deter_share=float(avail["td_deter"].sum() / avail["threat_denied"].sum()),
        n_defenders=int(len(prof)),
        n_qualified=int(qual.sum()),
        deter_only_rank_rho=float(_rk),
        shrink=shrink,
    )

    # 10. H3 (split-half reliability)
    rel_tab, n_def, _ = reliability(dm, prof, "unit", min_units=4, cfg=cfg)
    H3 = {
        "value": float(rel_tab.loc["Threat Denied per 90", "reliability"]),
        "ci_low": float(rel_tab.loc["Threat Denied per 90", "ci_low"]),
        "ci_high": float(rel_tab.loc["Threat Denied per 90", "ci_high"]),
        "n": int(n_def),
    }
    H3["supported"] = H3["ci_low"] > 0 and H3["value"] >= 0.5
    for k in ("position", "team"):
        row = rel_tab.loc[f"Threat Denied per 90 (within {k})"]
        H3[f"within_{k}"] = float(row["reliability"])
        H3[f"within_{k}_ci"] = [float(row["ci_low"]), float(row["ci_high"])]

    xm_tab, n_xm, _ = reliability(dm, prof, "match_id", min_units=2, seed=cfg["seed"] + 1, cfg=cfg)
    for k, lab in (
        ("Threat Denied per 90", "across_match"),
        ("Threat Denied per 90 (within position)", "across_match_within_position"),
        ("Threat Denied per 90 (within team)", "across_match_within_team"),
    ):
        H3[lab] = float(xm_tab.loc[k, "reliability"])
        H3[lab + "_ci"] = [float(xm_tab.loc[k, "ci_low"]), float(xm_tab.loc[k, "ci_high"])]
    H3["n_across_match"] = int(n_xm)
    print(f"H3: reliability = {H3['value']:.3f} (within position = {H3['within_position']:.3f})")
    reg.record_metric("H3", **H3)

    # 11. Secondary validity checks (S1–S6)
    ev = lanes[~lanes["is_dev"]]

    def _spear(a, b):
        m = a.notna() & b.notna()
        r = stats.spearmanr(a[m], b[m])
        return float(r.statistic), float(r.pvalue), int(m.sum())

    _d = (
        ev[ev["available_at_decision"]]
        .groupby("possession_id")
        .agg(
            mean_omega=("omega", "mean"),
            ease=("option_ease_id", "first"),
            pressure=("pressure_id", "first"),
            tti=("tti_id", "first"),
        )
    )
    sec = {
        "S1 Ω vs xPass completion": _spear(ev["omega"], ev["xpass_completion"]),
        "S2 mean Ω vs option-ease label": _spear(_d["mean_omega"], _d["ease"]),
        "S3 mean Ω vs pressure label": _spear(_d["mean_omega"], _d["pressure"]),
        "S4 mean Ω vs time-to-impact label": _spear(_d["mean_omega"], _d["tti"]),
    }
    for k, (r, p, n) in sec.items():
        reg.record_metric(k.split()[0], value=r, p=p, n=n, label=k)

    _ex_share = (
        credits_all.loc[credits_all["lane_uid"].isin(avail["lane_uid"])]
        .assign(w=lambda d: d["credit"])
        .groupby("detected")["w"]
        .sum()
    )
    _ex_share = float(_ex_share.get(False, 0) / _ex_share.sum())
    cr_w = cr.assign(w=np.where(cr["detected"], 1.0, 0.85))
    td_w = cr_w.assign(x=cr_w["threat_denied_credit"] * cr_w["w"]).groupby("defender_id")["x"].sum()
    _q = prof[prof["qualified"]].set_index("defender_id")
    rho_rank = stats.spearmanr(_q["td"], td_w.reindex(_q.index)).statistic
    reg.record_metric("S5", value=float(rho_rank), extrapolated_credit_share=_ex_share, n=int(len(_q)))

    _dd = ev[ev["available_at_decision"]].copy()
    _dd["xt"] = _dd["xthreat"].fillna(0).clip(lower=0)
    dec = (
        _dd.groupby("possession_id")
        .apply(
            lambda g: pd.Series(
                {
                    "match_id": g["match_id"].iat[0],
                    "tw_omega": np.average(g["omega"], weights=g["xt"] + 1e-6),
                    "log_total_xt": np.log(g["xt"].sum() + 1e-4),
                    "epv_start": g["possession_epv_start"].iat[0],
                    "shot": float(g["possession_lead_to_shot"].iat[0]),
                }
            ),
            include_groups=False,
        )
        .dropna()
        .reset_index()
    )
    _X6 = ["tw_omega", "log_total_xt", "epv_start"]
    s6_point = fit_logit(dec, _X6, y="shot")
    s6_boot = match_bootstrap(dec, lambda d: fit_logit(d, _X6, y="shot"), n_boot=200, seed=17, cfg=cfg)
    S6 = boot_summary(s6_point, s6_boot, "tw_omega")
    print(f"S6 shot model: beta = {S6['beta']:+.3f} [{S6['ci_low']:+.3f}, {S6['ci_high']:+.3f}]")
    reg.record_metric(
        "S6", value=S6["beta"], ci_low=S6["ci_low"], ci_high=S6["ci_high"], p=S6["p_boot"], n=int(len(dec))
    )

    # 12. Sensitivity grid (9 geometry settings)
    _posd = {k: g for k, g in positions_all.groupby(["match_id", "frame"])}

    def _rescore(df, **geom):
        out = np.empty(len(df))
        for i, r in enumerate(df.itertuples()):
            fr = _posd[(r.match_id, r.snap_frame)]
            d = fr[fr["team_id"] == r.defending_team_id]
            _, out[i] = lane_credits_vec(
                (r.origin_x, r.origin_y),
                (r.target_x, r.target_y),
                d["x"].to_numpy() * r.rot,
                d["y"].to_numpy() * r.rot,
                **geom,
            )
        return out

    grid_rows = []
    for ha in (5.0, 8.0, 12.0):
        for rd in (1.0, 1.3, 1.6):
            tmp = cs_eval.copy()
            tmp["omega"] = _rescore(tmp, half_angle_deg=ha, r_def=rd)
            b, _ = fit_clogit(tmp, H1_X)
            grid_rows.append(
                {
                    "half_angle_deg": ha,
                    "r_def": rd,
                    "mean_omega": tmp["omega"].mean(),
                    "beta_omega": b["omega"],
                    "p_open_vs_blocked_pp": (p_choose(b["omega"], 0) - p_choose(b["omega"], 1)) * 100,
                }
            )
    sens = pd.DataFrame(grid_rows)
    reg.record_metric(
        "sensitivity",
        n_negative=int((sens["beta_omega"] < 0).sum()),
        n_settings=9,
        beta_min=float(sens["beta_omega"].min()),
        beta_max=float(sens["beta_omega"].max()),
        grid=sens.round(4).to_dict(orient="records"),
    )

    # 13. Optional body-pose extension
    pose_res = run_pose_extension(
        lanes, avail, credits_all, positions_all, dirs, cfg=cfg, skip_pose=skip_pose
    )
    if pose_res is not None:
        reg.record_metric("pose", **pose_res)

    # 14. Exports + Integrity Gate
    out_dir = dirs["metrics"]
    lane_cols = [
        "lane_uid", "match_id", "possession_id", "event_id", "period", "minute", "snap_frame", "rot",
        "attacking_team", "defending_team", "defending_team_id", "option_player_id", "passer_id",
        "phase", "game_state", "available_at_decision", "targeted", "received", "xthreat",
        "xpass_completion", "dangerous", "omega", "omega_emerge", "origin_x", "origin_y",
        "target_x", "target_y", "pass_distance", "marker_dist", "stv", "is_dev",
    ]
    lanes_out = lanes[lane_cols].merge(
        avail[
            [
                "lane_uid", "p_choose", "p_choose_open", "p_complete", "p_complete_open",
                "threat_denied", "td_deter", "td_disrupt",
            ]
        ],
        on="lane_uid",
        how="left",
    )
    credits_out = cr[
        [
            "lane_uid", "match_id", "defender_id", "credit", "share", "detected",
            "threat_denied_credit", "td_deter_credit", "td_disrupt_credit",
        ]
    ]
    _pos_frames = set(zip(lanes_out["match_id"], lanes_out["snap_frame"]))
    positions_out = positions_all[
        [k in _pos_frames for k in zip(positions_all["match_id"], positions_all["frame"])]
    ]

    files = {
        "pcpls_lanes.parquet": lanes_out,
        "pcpls_credits.parquet": credits_out,
        "pcpls_profiles.parquet": prof,
        "pcpls_players.parquet": pm,
    }
    for fn, df_export in files.items():
        df_export.to_parquet(os.path.join(out_dir, fn), index=False)
    positions_out.to_parquet(os.path.join(dirs["dash"], "frame_positions.parquet"), index=False)

    checks = {
        "all 20 matches processed": lanes_all["match_id"].nunique() == len(matches_index),
        "geometry implementations agree": reg.metrics["data"]["geometry_check_max_diff"] < 0.01,
        "possession context coverage ≥ 90%": lanes["pressure_id"].notna().mean() >= 0.90,
        "≥ 5,000 evaluation decisions": H1["n_decisions"] >= 5000,
        "Threat Denied non-negative": bool((avail["threat_denied"] >= -1e-12).all()),
    }
    if len(match_ids) < len(matches_index):
        checks["all 20 matches processed"] = False

    gate_passed = reg.write_gate_status(
        checks=checks,
        counts={
            "matches": int(lanes_all["match_id"].nunique()),
            "lanes": int(len(lanes_out)),
            "decisions": H1["n_decisions"],
            "qualified_players": int(prof["qualified"].sum()),
        },
        rows={fn: int(len(df_export)) for fn, df_export in files.items()},
    )
    print("\nIntegrity gate:")
    for k, v in checks.items():
        print(f"  {'✓' if v else '✗'} {k}")
    print(f"\n{'PASSED' if gate_passed else 'FAILED'} — outputs in {out_dir}")
    return {"gate_passed": gate_passed, "run_id": reg.run_id, "dirs": dirs, "metrics": reg.metrics}


def main():
    parser = argparse.ArgumentParser(description="Run the full PC-PLS pipeline.")
    parser.add_argument("--base-dir", default=None, help="Output/cache directory (default: PCPLS_BASE_DIR or ./analytics_cup)")
    parser.add_argument("--skip-pose", action="store_true", help="Skip optional 3D body-pose download/evaluation")
    parser.add_argument("--dev-max-matches", type=int, default=None, help="Dev-only shortcut: limit number of matches")
    args = parser.parse_args()
    run_pipeline(
        base_dir=args.base_dir,
        skip_pose=args.skip_pose,
        dev_max_matches=args.dev_max_matches,
    )


if __name__ == "__main__":
    main()
