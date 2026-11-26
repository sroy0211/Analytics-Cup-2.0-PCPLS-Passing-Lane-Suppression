"""Offline unit tests for pcpls (no network calls, runs in CI)."""

import numpy as np
import pandas as pd
from statsmodels.discrete.conditional_models import ConditionalLogit

from pcpls.attribution import attribute_credits, compute_threat_denied
from pcpls.geometry import (
    build_passing_cone,
    evaluate_lane_obstruction,
    lane_credits_vec,
)
from pcpls.lanes import add_features
from pcpls.models import H1_X, H2_X, clogit_fit


def test_vectorised_matches_shapely_on_handmade_lanes():
    cases = [
        # (origin, target, defenders_dict)
        ((0.0, 0.0), (20.0, 0.0), {1: (10.0, 10.0)}),                       # open
        ((0.0, 0.0), (20.0, 0.0), {1: (10.0, 0.0)}),                        # dead centre
        ((0.0, 0.0), (20.0, 0.0), {1: (10.0, 1.2)}),                        # partial
        ((0.0, 0.0), (25.0, 5.0), {1: (8.0, 1.5), 2: (16.0, 3.2)}),         # multi-blocker clip
        ((0.0, 0.0), (1.0, 0.5), {1: (0.5, 0.2)}),                          # degenerate < 2m
        ((-15.0, -10.0), (12.0, 8.0), {1: (-2.0, -1.0), 2: (4.0, 3.5), 3: (20.0, -20.0)}),
    ]
    for origin, target, defs in cases:
        cone = build_passing_cone(origin, target)
        ref = evaluate_lane_obstruction(cone, origin, target, defs)
        dx = np.array([xy[0] for xy in defs.values()], float)
        dy = np.array([xy[1] for xy in defs.values()], float)
        cred, omega = lane_credits_vec(origin, target, dx, dy)
        assert abs(ref["total_obstruction"] - omega) < 0.01
        assert 0.0 <= omega <= 1.0
        assert np.all((cred >= 0.0) & (cred <= 1.0))


def test_clogit_fit_matches_statsmodels():
    rng = np.random.default_rng(42)
    rows = []
    beta_true = np.array([-0.6, -0.1, 0.25])
    for g in range(250):
        X = rng.normal(size=(3, 3))
        logits = X @ beta_true
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        chosen = rng.choice(3, p=probs)
        for j in range(3):
            rows.append(
                {
                    "possession_id": f"p_{g:04d}",
                    "omega": X[j, 0],
                    "log_dist": X[j, 1],
                    "log_marker": X[j, 2],
                    "targeted": j == chosen,
                }
            )
    df = pd.DataFrame(rows)
    xcols = ["omega", "log_dist", "log_marker"]
    beta_fast, ll_fast = clogit_fit(df, xcols)
    sm_res = ConditionalLogit(
        df["targeted"].astype(int).values,
        df[xcols].values,
        groups=pd.factorize(df["possession_id"])[0],
    ).fit(disp=0)
    assert np.max(np.abs(beta_fast.values - sm_res.params)) < 1e-4
    assert abs(ll_fast - sm_res.llf) < 1e-4


def test_threat_denied_non_negative_and_credits_sum():
    lanes = pd.DataFrame(
        [
            {
                "lane_uid": "1_1", "match_id": 1, "possession_id": "1_10", "period": 1,
                "available_at_decision": True, "omega": 0.0, "log_dist": 2.5,
                "forward_10m": 0.5, "xt_z": 0.2, "log_marker": 1.2, "bypassed": 1.0,
                "log_press": 1.0, "xthreat": 0.04, "stv": 0.0, "phase": "medium_block",
                "dangerous": True,
            },
            {
                "lane_uid": "1_2", "match_id": 1, "possession_id": "1_10", "period": 1,
                "available_at_decision": True, "omega": 0.8, "log_dist": 2.7,
                "forward_10m": 1.0, "xt_z": 1.1, "log_marker": 0.9, "bypassed": 2.0,
                "log_press": 1.0, "xthreat": 0.12, "stv": 0.096, "phase": "low_block",
                "dangerous": True,
            },
        ]
    )
    h1_pt = pd.Series(
        {"omega": -0.54, "log_dist": -0.05, "forward_10m": 0.01, "xt_z": 0.07, "log_marker": 0.29, "bypassed": 0.01}
    )
    h2_pt = pd.Series(
        {
            "const": -1.8, "omega": 0.95, "log_dist": 0.76, "forward_10m": 0.36,
            "xt_z": 0.33, "log_marker": -1.07, "bypassed": 0.0, "log_press": -0.58,
        }
    )
    avail = compute_threat_denied(lanes, h1_pt, h2_pt, h1_x=H1_X, h2_x=H2_X)
    assert (avail["threat_denied"] >= -1e-12).all()
    assert avail.loc[avail["lane_uid"] == "1_1", "threat_denied"].iat[0] == 0.0
    assert avail.loc[avail["lane_uid"] == "1_2", "threat_denied"].iat[0] > 0.0

    credits_all = pd.DataFrame(
        [
            {"lane_uid": "1_2", "match_id": 1, "defender_id": 101, "credit": 0.6, "share": 0.75, "detected": True},
            {"lane_uid": "1_2", "match_id": 1, "defender_id": 102, "credit": 0.2, "share": 0.25, "detected": True},
        ]
    )
    cr = attribute_credits(avail, credits_all)
    summed = cr.groupby("lane_uid")["threat_denied_credit"].sum()
    expected = avail.set_index("lane_uid").loc[summed.index, "threat_denied"]
    assert np.allclose(summed.values, expected.values, atol=1e-12)


def test_add_features_deterministic_given_xt_stats():
    df = pd.DataFrame(
        {
            "pass_distance": [12.0, 25.0, 0.5],
            "forward_m": [5.0, -3.0, 10.0],
            "xthreat": [0.02, np.nan, 0.15],
            "marker_dist": [3.0, 0.1, 5.0],
            "passer_press_dist": [2.0, 4.0, 0.1],
            "n_opponents_bypassed": [1.0, np.nan, 3.0],
            "xpass_completion": [0.85, 0.0, 1.0],
        }
    )
    xt_mean, xt_sd = 0.05, 0.04
    a = add_features(df, xt_mean=xt_mean, xt_sd=xt_sd)
    b = add_features(df, xt_mean=xt_mean, xt_sd=xt_sd)
    pd.testing.assert_frame_equal(a, b)
    sub = add_features(df.iloc[[2]], xt_mean=xt_mean, xt_sd=xt_sd)
    assert np.isclose(sub["xt_z"].iat[0], a["xt_z"].iat[2])
