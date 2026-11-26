"""Threat Denied computation, defender credit split, and small-sample shrinkage."""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from pcpls.config import CFG
from pcpls.data import match_file
from pcpls.models import H1_X, H2_X

POS_GROUP = {
    "CB": "Centre-back", "LCB": "Centre-back", "RCB": "Centre-back",
    "LB": "Full-back", "RB": "Full-back", "LWB": "Full-back", "RWB": "Full-back",
    "DM": "Midfield", "LDM": "Midfield", "RDM": "Midfield", "AM": "Midfield",
    "LM": "Midfield", "RM": "Midfield", "CM": "Midfield",
    "LW": "Forward", "RW": "Forward", "LF": "Forward", "RF": "Forward", "CF": "Forward",
    "GK": "Goalkeeper",
}
OUTFIELD = ["Centre-back", "Full-back", "Midfield", "Forward"]


def _mode(s: pd.Series):
    s = s.dropna()
    return s.mode().iat[0] if len(s) else None


def compute_threat_denied(
    lanes: pd.DataFrame,
    h1_point: pd.Series,
    h2_point: pd.Series,
    h1_x: list = H1_X,
    h2_x: list = H2_X,
) -> pd.DataFrame:
    """Compute per-lane Threat Denied (deterrence + disruption)."""
    avail = lanes[lanes["available_at_decision"]].dropna(subset=h2_x).copy()
    b1 = h1_point[h1_x]
    u = avail[h1_x].to_numpy(float) @ b1.values
    u0 = u - b1["omega"] * avail["omega"].to_numpy()
    avail["_eu"], avail["_eu0"] = np.exp(u), np.exp(u0)
    denom = avail.groupby("possession_id")["_eu"].transform("sum")
    avail["p_choose"] = avail["_eu"] / denom
    avail["p_choose_open"] = avail["_eu0"] / (denom - avail["_eu"] + avail["_eu0"])

    Xf = sm.add_constant(avail[h2_x].astype(float), has_constant="add")
    lin = Xf.to_numpy() @ h2_point[Xf.columns].values
    lin0 = lin - h2_point["omega"] * avail["omega"].to_numpy()
    avail["p_complete"] = 1 - 1 / (1 + np.exp(-lin))
    avail["p_complete_open"] = 1 - 1 / (1 + np.exp(-lin0))

    xt = avail["xthreat"].fillna(0).clip(lower=0)
    avail["threat_denied"] = (
        avail["p_choose_open"] * avail["p_complete_open"]
        - avail["p_choose"] * avail["p_complete"]
    ) * xt
    avail["td_deter"] = (avail["p_choose_open"] - avail["p_choose"]) * avail["p_complete_open"] * xt
    avail["td_disrupt"] = avail["threat_denied"] - avail["td_deter"]
    assert (avail["threat_denied"] >= -1e-12).all()
    return avail


def attribute_credits(avail: pd.DataFrame, credits_all: pd.DataFrame) -> pd.DataFrame:
    """Split per-lane Threat Denied and STV across obstructing defenders by credit share."""
    cr = credits_all.merge(
        avail[
            [
                "lane_uid", "match_id", "period", "threat_denied", "td_deter", "td_disrupt",
                "stv", "omega", "phase", "dangerous",
            ]
        ],
        on=["lane_uid", "match_id"],
    )
    for c in ["threat_denied", "td_deter", "td_disrupt", "stv"]:
        cr[c + "_credit"] = cr[c] * cr["share"]
    return cr


def build_profiles(
    avail: pd.DataFrame,
    credits_all: pd.DataFrame,
    players_all: pd.DataFrame,
    match_ids: list,
    dirs: dict,
    cfg: dict = CFG,
):
    """Build defender credits, match-half panel, and shrunk scouting profiles."""
    cr = attribute_credits(avail, credits_all)

    _pos_rows = []
    for mid in match_ids:
        de = pd.read_csv(
            match_file(mid, "dynamic_events.csv", dirs, cfg),
            usecols=["player_id", "player_position"],
            low_memory=False,
        ).dropna()
        m = de.groupby("player_id")["player_position"].agg(lambda s: s.mode().iat[0])
        _pos_rows.append(
            pd.DataFrame({"match_id": mid, "player_id": m.index.astype(int), "game_position": m.values})
        )
    pm = players_all.merge(pd.concat(_pos_rows), on=["match_id", "player_id"], how="left")
    pm["position_final"] = pm["game_position"].where(
        pm["game_position"].notna() & (pm["game_position"] != "SUB"), pm["position"]
    )
    pm["position_group"] = pm["position_final"].map(POS_GROUP).fillna("Other")

    _credit_units = (
        cr.groupby(["defender_id", "match_id", "period"])
        .agg(
            contests=("lane_uid", "size"),
            td=("threat_denied_credit", "sum"),
            td_deter=("td_deter_credit", "sum"),
            td_disrupt=("td_disrupt_credit", "sum"),
            stv=("stv_credit", "sum"),
        )
        .reset_index()
    )
    _pmin = pm[["match_id", "player_id", "minutes_p1", "minutes_p2"]].melt(
        id_vars=["match_id", "player_id"], var_name="period", value_name="minutes"
    )
    _pmin["period"] = _pmin["period"].str[-1].astype(int)
    dm = (
        _pmin[_pmin["minutes"] > 0]
        .rename(columns={"player_id": "defender_id"})
        .merge(_credit_units, on=["defender_id", "match_id", "period"], how="left")
        .merge(
            pm[["match_id", "player_id", "team", "player_name", "position_group", "position_final"]]
            .rename(columns={"player_id": "defender_id"}),
            on=["match_id", "defender_id"],
            how="left",
        )
    )
    for c in ["contests", "td", "td_deter", "td_disrupt", "stv"]:
        dm[c] = dm[c].fillna(0.0)
    dm = dm[dm["defender_id"].isin(cr["defender_id"])]
    dm["unit"] = dm["match_id"].astype(str) + "_" + dm["period"].astype(str)

    prof = (
        dm.groupby("defender_id")
        .agg(
            player_name=("player_name", _mode),
            team=("team", _mode),
            position_group=("position_group", _mode),
            position=("position_final", _mode),
            matches=("match_id", "nunique"),
            minutes=("minutes", "sum"),
            contests=("contests", "sum"),
            td=("td", "sum"),
            td_deter=("td_deter", "sum"),
            td_disrupt=("td_disrupt", "sum"),
            stv=("stv", "sum"),
        )
        .reset_index()
    )
    prof["td_per90"] = prof["td"] / prof["minutes"].clip(lower=1) * 90
    prof["td_deter_per90"] = prof["td_deter"] / prof["minutes"].clip(lower=1) * 90
    prof["td_per100"] = prof["td"] / prof["contests"].clip(lower=1) * 100
    prof["contests_per90"] = prof["contests"] / prof["minutes"].clip(lower=1) * 90
    prof["deter_share"] = prof["td_deter"] / prof["td"].where(prof["td"] > 0)

    ph = cr.pivot_table(
        index="defender_id", columns="phase", values="threat_denied_credit", aggfunc="sum", fill_value=0
    )
    for p in ["high_block", "medium_block", "low_block"]:
        prof[f"td_{p}"] = prof["defender_id"].map(ph[p]) if p in ph else 0.0

    prof["qualified"] = (
        (prof["contests"] >= cfg["min_contests_profile"])
        & (prof["minutes"] >= cfg["min_minutes_profile"])
        & prof["position_group"].isin(OUTFIELD)
    )

    # Small-sample adjustment (empirical Bayes shrinkage within position group)
    _u = dm[dm["defender_id"].isin(prof.loc[prof["qualified"], "defender_id"])].copy()
    _u["rate"] = _u["td"] / _u["minutes"] * 90
    _pr = prof.set_index("defender_id")
    _u["player_rate"] = _u["defender_id"].map(_pr["td_per90"])
    _u["pg"] = _u["defender_id"].map(_pr["position_group"])
    shrink = {}
    for g, gu in _u.groupby("pg"):
        n_i = gu.groupby("defender_id")["unit"].nunique()
        sigma2 = float(
            (gu["minutes"] * (gu["rate"] - gu["player_rate"]) ** 2).sum()
            / max((n_i - 1).sum(), 1)
        )
        gp = _pr.loc[n_i.index]
        mu = float(np.average(gp["td_per90"], weights=gp["minutes"]))
        tau2 = max(float(gp["td_per90"].var() - (sigma2 / gp["minutes"]).mean()), 1e-8)
        shrink[g] = {"mu": mu, "sigma2": sigma2, "tau2": tau2, "n": int(len(gp))}

    q_ = prof["qualified"]
    _g = prof.loc[q_, "position_group"].map(shrink)
    _mu = _g.map(lambda d: d["mu"])
    _t2 = _g.map(lambda d: d["tau2"])
    _se2 = _g.map(lambda d: d["sigma2"]) / prof.loc[q_, "minutes"]
    _B = _t2 / (_t2 + _se2)
    prof.loc[q_, "shrink_weight"] = _B
    prof.loc[q_, "td_per90_adj"] = _mu + _B * (prof.loc[q_, "td_per90"] - _mu)
    _sd = np.sqrt(_B * _se2)
    prof.loc[q_, "td_per90_lo"] = (prof.loc[q_, "td_per90_adj"] - 1.645 * _sd).clip(lower=0)
    prof.loc[q_, "td_per90_hi"] = prof.loc[q_, "td_per90_adj"] + 1.645 * _sd
    for col in ["td_per90_adj", "td_per90", "td_per100", "contests_per90"]:
        prof.loc[q_, col + "_pct"] = prof[q_].groupby("position_group")[col].rank(pct=True) * 100
    prof = prof.sort_values(["qualified", "td_per90_adj", "td_per90"], ascending=False).reset_index(
        drop=True
    )
    return cr, pm, dm, prof, shrink
