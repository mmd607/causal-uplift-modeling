"""Synthetic coupon campaign with known individual treatment effects.

Each customer has a baseline purchase probability p0(x) and a coupon effect tau(x)
that varies across customers:

* **persuadables**: price-sensitive, lapsing customers, where the coupon lifts conversion a lot,
* **sure things**: loyal, high-frequency buyers who buy anyway (tau ≈ 0, coupon is wasted margin),
* **sleeping dogs**: customers who dislike promotions, so a coupon *lowers* conversion (tau < 0).

Because tau(x) is known, models are scored against the truth (PEHE), not only with
the proxy metrics (Qini/AUUC) used on real data.

Two datasets come from the same population:
* `rct`: randomized experiment, P(T=1) = 0.5, used to train and evaluate uplift models.
* `observational`: past campaigns where marketing *chose* who got coupons
  (mostly engaged customers), so naive treated-vs-control comparisons are biased.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FEATURES = [
    "recency_days",
    "frequency_12m",
    "monetary_avg",
    "price_sensitivity",
    "email_engagement",
    "tenure_years",
    "promo_aversion",
    "basket_diversity",
    "app_user",
    "region_urban",
]


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def population(n: int, rng) -> pd.DataFrame:
    X = pd.DataFrame(
        {
            "recency_days": rng.gamma(2.0, 30.0, n),
            "frequency_12m": rng.poisson(4, n).astype(float),
            "monetary_avg": rng.lognormal(3.5, 0.5, n),
            "price_sensitivity": rng.beta(2, 2, n),
            "email_engagement": rng.beta(2, 3, n),
            "tenure_years": rng.gamma(2, 1.5, n),
            "promo_aversion": rng.beta(1.2, 4, n),
            "basket_diversity": rng.beta(2, 2, n),
            "app_user": (rng.random(n) < 0.45).astype(float),
            "region_urban": (rng.random(n) < 0.6).astype(float),
        }
    )
    return X


def baseline_logit(X: pd.DataFrame) -> np.ndarray:
    return (-2.0 - 0.012 * (X.recency_days - 60) + 0.22 * (X.frequency_12m - 4) + 0.9 * X.email_engagement
            + 0.3 * X.app_user + 0.1 * np.log(X.monetary_avg))


def true_uplift_logit(X: pd.DataFrame) -> np.ndarray:
    """Effect on the log-odds scale: positive for price-sensitive lapsing customers,
    near zero for frequent buyers, negative for promo-averse ones."""
    lapsing = _sigmoid((X.recency_days - 50) / 15)
    return (1.6 * X.price_sensitivity * lapsing - 0.25 * np.clip(X.frequency_12m - 6, 0, None)
            - 2.2 * np.clip(X.promo_aversion - 0.35, 0, None) * 2 + 0.15 * X.app_user)


@dataclass
class Campaign:
    X: pd.DataFrame
    t: np.ndarray
    y: np.ndarray
    tau: np.ndarray  # true individual effect on purchase probability
    propensity: np.ndarray


def simulate(n: int = 40000, seed: int = 0, observational: bool = False) -> Campaign:
    rng = np.random.default_rng(seed)
    X = population(n, rng)
    b = baseline_logit(X)
    u = true_uplift_logit(X)
    p0, p1 = _sigmoid(b), _sigmoid(b + u)
    if observational:
        # Marketing targeted engaged, frequent customers: exactly those who buy anyway.
        e = _sigmoid(-1.0 + 2.5 * (X.email_engagement - 0.4) + 0.35 * (X.frequency_12m - 4) - 0.01 * (X.recency_days - 60))
        e = np.clip(e.to_numpy(), 0.03, 0.97)
    else:
        e = np.full(n, 0.5)
    t = (rng.random(n) < e).astype(int)
    y = (rng.random(n) < np.where(t == 1, p1, p0)).astype(int)
    return Campaign(X, t, y, (p1 - p0).to_numpy(), e)
