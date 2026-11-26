"""Split-half reliability (H3) and post-hoc stability checks."""

import numpy as np
import pandas as pd
from scipy import stats

from pcpls.attribution import OUTFIELD
from pcpls.config import CFG

RATE_NAMES = ["Threat Denied per 90", "Threat Denied per contest", "STV per 90", "Contests per 90"]


def _rates(t):
    return np.array([t[0] / t[3] * 90, t[0] / max(t[2], 1), t[1] / t[3] * 90, t[2] / t[3] * 90])


def _within(a, b, groups):
    ra, rb = pd.Series(a).rank(pct=True), pd.Series(b).rank(pct=True)
    da = ra - ra.groupby(groups).transform("mean")
    db = rb - rb.groupby(groups).transform("mean")
    return stats.pearsonr(da, db).statistic


def split_half(arrs, labels, rng, n_splits: int = 200) -> dict:
    """Compute Spearman-Brown split-half reliability over defender unit arrays."""
    out = []
    for _ in range(n_splits):
        A, B, keep = [], [], []
        for i, a in enumerate(arrs):
            idx = rng.permutation(len(a))
            h = len(a) // 2
            ta, tb = a[idx[:h]].sum(0), a[idx[h:]].sum(0)
            if ta[3] < 30 or tb[3] < 30:
                continue
            A.append(_rates(ta))
            B.append(_rates(tb))
            keep.append(i)
        A, B, keep = np.array(A), np.array(B), np.array(keep)
        r = [stats.spearmanr(A[:, k], B[:, k]).statistic for k in range(len(RATE_NAMES))]
        r += [_within(A[:, 0], B[:, 0], np.asarray(lab)[keep]) for lab in labels.values()]
        r = np.array(r)
        out.append(2 * r / (1 + r))
    names = RATE_NAMES + [f"Threat Denied per 90 (within {k})" for k in labels]
    return dict(zip(names, np.nanmean(out, axis=0)))


def reliability(
    dm: pd.DataFrame,
    prof: pd.DataFrame,
    unit_col: str,
    min_units: int,
    n_boot: int = 300,
    seed=None,
    cfg: dict = CFG,
):
    seed = cfg["seed"] if seed is None else seed
    _pg = prof.set_index("defender_id")["position_group"]
    _tm = prof.set_index("defender_id")["team"]

    U = dm[dm["minutes"] > 0].copy()
    agg = U.groupby(["defender_id", unit_col])[["td", "stv", "contests", "minutes"]].sum()
    n_u = agg.groupby(level=0).size()
    tot = agg.groupby(level=0)["contests"].sum()
    elig = [
        d
        for d in n_u.index
        if n_u[d] >= min_units
        and tot[d] >= cfg["min_contests_profile"]
        and _pg.get(d) in OUTFIELD
    ]
    arrs = [agg.loc[d].to_numpy(float) for d in elig]
    labels = {
        "position": np.array([_pg[d] for d in elig]),
        "team": np.array([_tm[d] for d in elig]),
    }
    rng = np.random.default_rng(seed)
    point = split_half(arrs, labels, rng)
    boots = []
    for _ in range(n_boot):
        ii = rng.integers(0, len(arrs), len(arrs))
        boots.append(
            split_half(
                [arrs[i] for i in ii],
                {k: v[ii] for k, v in labels.items()},
                rng,
                n_splits=40,
            )
        )
    boots_df = pd.DataFrame(boots)
    tab = pd.DataFrame(
        {
            "reliability": point,
            "ci_low": boots_df.quantile(0.025),
            "ci_high": boots_df.quantile(0.975),
        }
    )
    return tab, len(elig), float(np.median([len(a) for a in arrs]))
