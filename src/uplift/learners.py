"""Meta-learners for heterogeneous treatment effects (CATE), built on gradient boosting.

S-learner   one model with T as a feature;   tau = f(x,1) - f(x,0)
T-learner   separate models per arm;           tau = mu1(x) - mu0(x)
X-learner   imputes individual effects with the other arm's model, then regresses them
            (Kunzel et al. 2019); good when arms are unbalanced
DR-learner  regresses doubly-robust pseudo-outcomes with cross-fitting (Kennedy 2020)
Class transformation   Z = y*t/e - y*(1-t)/(1-e) regression (Athey & Imbens 2015)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold


def _clf(seed):
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=80,
                                          l2_regularization=1.0, random_state=seed)


def _reg(seed):
    return HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=120,
                                         l2_regularization=1.0, random_state=seed)


class SLearner:
    name = "S-learner"

    def __init__(self, seed=0):
        self.m = _clf(seed)

    def fit(self, X, t, y, e=None):
        self.m.fit(X.assign(_t=t), y)
        return self

    def effect(self, X):
        return self.m.predict_proba(X.assign(_t=1))[:, 1] - self.m.predict_proba(X.assign(_t=0))[:, 1]


class TLearner:
    name = "T-learner"

    def __init__(self, seed=0):
        self.m0, self.m1 = _clf(seed), _clf(seed + 1)

    def fit(self, X, t, y, e=None):
        self.m0.fit(X[t == 0], y[t == 0])
        self.m1.fit(X[t == 1], y[t == 1])
        return self

    def effect(self, X):
        return self.m1.predict_proba(X)[:, 1] - self.m0.predict_proba(X)[:, 1]


class XLearner:
    name = "X-learner"

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, t, y, e=None):
        base = TLearner(self.seed).fit(X, t, y)
        d1 = y[t == 1] - base.m0.predict_proba(X[t == 1])[:, 1]  # treated: observed - imputed control
        d0 = base.m1.predict_proba(X[t == 0])[:, 1] - y[t == 0]  # control: imputed treated - observed
        self.g1 = _reg(self.seed + 2).fit(X[t == 1], d1)
        self.g0 = _reg(self.seed + 3).fit(X[t == 0], d0)
        self.e = float(np.mean(t)) if e is None else None
        self.prop = e
        return self

    def effect(self, X):
        w = self.e if self.e is not None else 0.5
        return w * self.g0.predict(X) + (1 - w) * self.g1.predict(X)


def dr_pseudo_outcomes(X, t, y, e, folds=5, seed=0):
    """AIPW pseudo-outcome per unit, with outcome models cross-fitted so no unit's own
    outcome is used to predict its nuisance values."""
    psi = np.zeros(len(y))
    for k, (tr, te) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(X)):
        Xtr, ttr, ytr = X.iloc[tr], t[tr], y[tr]
        m0 = _clf(seed + k).fit(Xtr[ttr == 0], ytr[ttr == 0])
        m1 = _clf(seed + k + 100).fit(Xtr[ttr == 1], ytr[ttr == 1])
        mu0, mu1 = m0.predict_proba(X.iloc[te])[:, 1], m1.predict_proba(X.iloc[te])[:, 1]
        tt, yy, ee = t[te], y[te], e[te]
        psi[te] = mu1 - mu0 + tt * (yy - mu1) / ee - (1 - tt) * (yy - mu0) / (1 - ee)
    return psi


class DRLearner:
    name = "DR-learner"

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, t, y, e=None):
        e = np.full(len(y), t.mean()) if e is None else e
        self.g = _reg(self.seed).fit(X, dr_pseudo_outcomes(X, t, y, e, seed=self.seed))
        return self

    def effect(self, X):
        return self.g.predict(X)


class ClassTransformation:
    name = "Class transformation"

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, t, y, e=None):
        e = np.full(len(y), t.mean()) if e is None else e
        z = y * t / e - y * (1 - t) / (1 - e)
        self.g = _reg(self.seed).fit(X, z)
        return self

    def effect(self, X):
        return self.g.predict(X)


class ResponseModel:
    """Not an uplift model: P(buy | treated). The common mistake of targeting 'likely buyers'."""

    name = "Response model (baseline)"

    def __init__(self, seed=0):
        self.m = _clf(seed)

    def fit(self, X, t, y, e=None):
        self.m.fit(X[t == 1], y[t == 1])
        return self

    def effect(self, X):
        return self.m.predict_proba(X)[:, 1]


LEARNERS = [SLearner, TLearner, XLearner, DRLearner, ClassTransformation, ResponseModel]


def as_frame(X) -> pd.DataFrame:
    return X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
