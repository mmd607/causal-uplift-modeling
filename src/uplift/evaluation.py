"""Uplift evaluation (Qini, AUUC, PEHE), average-effect estimators and campaign targeting."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from .learners import dr_pseudo_outcomes


def qini_curve(score, t, y, bins: int = 100):
    """Incremental buyers when treating the top fraction by score (RCT data).

    Qini(phi) = Y_T(phi) - Y_C(phi) * N_T(phi) / N_C(phi). The random-targeting line is
    straight, and the area between them, normalised by n, is the Qini coefficient.
    """
    order = np.argsort(-score)
    t, y = t[order], y[order]
    nt, nc = np.cumsum(t), np.cumsum(1 - t)
    yt, yc = np.cumsum(y * t), np.cumsum(y * (1 - t))
    q = yt - yc * np.divide(nt, nc, out=np.zeros_like(nt, dtype=float), where=nc > 0)
    idx = np.linspace(0, len(score) - 1, bins + 1).astype(int)
    frac = (idx + 1) / len(score)
    curve = np.concatenate([[0], q[idx]])
    frac = np.concatenate([[0], frac])
    random = frac * curve[-1]
    return frac, curve, random


def qini_coefficient(score, t, y) -> float:
    frac, curve, random = qini_curve(score, t, y)
    return float(np.trapezoid(curve - random, frac) / len(y))


def uplift_at(score, t, y, top: float = 0.3) -> float:
    """Observed conversion lift (treated rate - control rate) inside the top fraction."""
    k = int(top * len(score))
    sel = np.argsort(-score)[:k]
    tt, yy = t[sel], y[sel]
    return float(yy[tt == 1].mean() - yy[tt == 0].mean())


def pehe(tau_hat, tau) -> float:
    """Precision in estimation of heterogeneous effects: RMSE against the true effect."""
    return float(np.sqrt(np.mean((tau_hat - tau) ** 2)))


# ---------- average treatment effect on observational data ----------

def ate_estimates(X, t, y, seed: int = 0, n_boot: int = 200) -> dict:
    """Naive difference, IPW and AIPW (doubly robust), each with a bootstrap 95% CI."""
    ps_model = LogisticRegression(max_iter=2000).fit(X, t)
    e = np.clip(ps_model.predict_proba(X)[:, 1], 0.02, 0.98)
    psi = dr_pseudo_outcomes(X, t, y, e, seed=seed)
    w_t, w_c = t / e, (1 - t) / (1 - e)

    def naive(idx):
        return y[idx][t[idx] == 1].mean() - y[idx][t[idx] == 0].mean()

    def ipw(idx):  # Hajek (normalised) estimator
        return (np.sum(w_t[idx] * y[idx]) / np.sum(w_t[idx])) - (np.sum(w_c[idx] * y[idx]) / np.sum(w_c[idx]))

    def aipw(idx):
        return psi[idx].mean()

    rng = np.random.default_rng(seed)
    out = {}
    all_idx = np.arange(len(y))
    for name, f in (("naive difference", naive), ("IPW (propensity weighting)", ipw), ("AIPW (doubly robust)", aipw)):
        boots = [f(rng.integers(0, len(y), len(y))) for _ in range(n_boot)]
        out[name] = {"estimate": float(f(all_idx)), "ci_low": float(np.percentile(boots, 2.5)), "ci_high": float(np.percentile(boots, 97.5))}
    out["_overlap"] = {"propensity_min": float(e.min()), "propensity_max": float(e.max())}
    return out


# ---------- targeting policy ----------

def campaign_profit(score, tau_true, p0_true, budget_frac, margin: float = 30.0, coupon_cost: float = 4.0) -> float:
    """Expected profit vs sending no coupons, using the TRUE effects (simulation oracle).

    Treating customer i changes expected profit by tau_i * margin, minus the coupon cost
    paid only when they buy, at the treated purchase probability (p0 + tau).
    """
    k = int(budget_frac * len(score))
    sel = np.argsort(-score)[:k]
    return float(np.sum(tau_true[sel] * margin - (p0_true[sel] + tau_true[sel]) * coupon_cost))
