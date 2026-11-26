"""Conditional logit (H1), pass-failure logit (H2), and match-cluster bootstrap."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize

from pcpls.config import CFG

H1_X = ["omega", "log_dist", "forward_10m", "xt_z", "log_marker", "bypassed"]
H2_X = ["omega", "log_dist", "forward_10m", "xt_z", "log_marker", "bypassed", "log_press"]


def _prep_groups(df: pd.DataFrame):
    d = df.sort_values("possession_id", kind="stable")
    codes, _ = pd.factorize(d["possession_id"])
    starts = np.r_[0, np.nonzero(np.diff(codes))[0] + 1]
    return d, starts


def clogit_fit(df: pd.DataFrame, xcols: list, y: str = "targeted"):
    d, starts = _prep_groups(df)
    X = d[xcols].to_numpy(float)
    yv = d[y].to_numpy(bool)
    sizes = np.diff(np.r_[starts, len(d)])
    grp = np.repeat(np.arange(len(starts)), sizes)

    def nll(b):
        u = X @ b
        m = np.maximum.reduceat(u, starts)
        e = np.exp(u - m[grp])
        s = np.add.reduceat(e, starts)
        ll = u[yv].sum() - (np.log(s) + m).sum()
        p = e / s[grp]
        grad = X[yv].sum(0) - np.add.reduceat(p[:, None] * X, starts).sum(0)
        return -ll, -grad

    res = minimize(nll, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
    return pd.Series(res.x, index=xcols), -res.fun


def fit_clogit(df: pd.DataFrame, xcols: list, omega_col: str = "omega"):
    """Conditional logit; returns (coef Series with Omega renamed to 'omega', log-likelihood)."""
    beta, ll = clogit_fit(df, xcols)
    return beta.rename({omega_col: "omega"}), ll


def fit_logit(df: pd.DataFrame, xcols: list, y: str = "failed") -> pd.Series:
    X = sm.add_constant(df[xcols].astype(float))
    return sm.Logit(df[y].values, X).fit(disp=0).params


def match_bootstrap(
    df: pd.DataFrame,
    fit_fn,
    n_boot=None,
    seed=None,
    cfg: dict = CFG,
) -> pd.DataFrame:
    """Resample whole matches with replacement; refit; return DataFrame of estimates."""
    n_boot = n_boot or cfg["n_boot"]
    rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
    mids = df["match_id"].unique()
    by_match = {m: g for m, g in df.groupby("match_id")}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(mids, size=len(mids), replace=True)
        parts = []
        for k, m in enumerate(pick):
            g = by_match[m].copy()
            g["possession_id"] = g["possession_id"] + f"_b{k}"
            parts.append(g)
        try:
            out.append(fit_fn(pd.concat(parts, ignore_index=True)))
        except Exception:
            continue
    return pd.DataFrame(out)


def boot_summary(point: pd.Series, boots: pd.DataFrame, name: str) -> dict:
    lo, hi = np.percentile(boots[name], [2.5, 97.5])
    b = boots[name].values
    p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()) + 1 / (len(b) + 1))
    return {
        "beta": float(point[name]),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_boot": float(p),
        "n_boot": int(len(b)),
    }


def p_choose(beta_omega, omega, n: int = 3):
    return np.exp(beta_omega * omega) / (np.exp(beta_omega * omega) + (n - 1))


def holm_adjust(p_items: list) -> dict:
    """Holm step-down adjustment over list of (name, p_value) tuples."""
    pv = sorted(p_items, key=lambda t: t[1])
    holm, running = {}, 0.0
    for i, (k, p) in enumerate(pv):
        running = max(running, min(1.0, (len(pv) - i) * p))
        holm[k] = running
    return holm
