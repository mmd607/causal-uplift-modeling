import numpy as np
import pytest

from uplift.cli import main
from uplift.data import simulate
from uplift.evaluation import ate_estimates, campaign_profit, pehe, qini_coefficient, qini_curve, uplift_at
from uplift.learners import LEARNERS, DRLearner, SLearner, TLearner, XLearner, dr_pseudo_outcomes


@pytest.fixture(scope="module")
def rct():
    return simulate(12000, seed=5)


def test_rct_is_randomized_and_effects_are_heterogeneous(rct):
    assert abs(rct.t.mean() - 0.5) < 0.02
    assert (rct.tau < 0).mean() > 0.05 and (rct.tau > 0.05).mean() > 0.2  # sleeping dogs and persuadables
    # randomization: covariates balanced across arms
    d = rct.X[rct.t == 1].mean() - rct.X[rct.t == 0].mean()
    assert (d.abs() / rct.X.std() < 0.05).all()


def test_observational_assignment_is_confounded():
    obs = simulate(12000, seed=6, observational=True)
    assert obs.X.email_engagement[obs.t == 1].mean() > obs.X.email_engagement[obs.t == 0].mean() + 0.05


def test_qini_oracle_beats_random(rct):
    oracle = qini_coefficient(rct.tau, rct.t, rct.y)
    rand = qini_coefficient(np.random.default_rng(0).random(len(rct.y)), rct.t, rct.y)
    assert oracle > rand + 0.005
    f, c, r = qini_curve(rct.tau, rct.t, rct.y)
    assert f[0] == 0 and abs(f[-1] - 1) < 1e-9 and np.isclose(c[-1], r[-1])


def test_pehe_and_uplift_at():
    assert pehe(np.ones(5), np.ones(5)) == 0
    t = np.array([1, 0, 1, 0])
    y = np.array([1, 0, 0, 0])
    assert uplift_at(np.array([4, 3, 2, 1.0]), t, y, top=0.5) == pytest.approx(1.0)


@pytest.mark.parametrize("L", [SLearner, TLearner, XLearner, DRLearner])
def test_learners_recover_effect_ranking(rct, L):
    test = simulate(6000, seed=7)
    s = L(0).fit(rct.X, rct.t, rct.y).effect(test.X)
    assert np.corrcoef(s, test.tau)[0, 1] > 0.45  # 12k training rows; ~0.85-0.9 at 40k (see README)
    assert abs(s.mean() - test.tau.mean()) < 0.03


def test_dr_pseudo_outcome_mean_is_unbiased(rct):
    psi = dr_pseudo_outcomes(rct.X, rct.t, rct.y, np.full(len(rct.y), 0.5))
    assert abs(psi.mean() - rct.tau.mean()) < 0.02


def test_doubly_robust_ate_removes_confounding_bias():
    obs = simulate(20000, seed=8, observational=True)
    est = ate_estimates(obs.X, obs.t, obs.y, n_boot=30)
    true = obs.tau.mean()
    naive = est["naive difference"]["estimate"]
    aipw = est["AIPW (doubly robust)"]
    assert abs(naive - true) > 0.03  # biased
    assert aipw["ci_low"] - 0.005 <= true <= aipw["ci_high"] + 0.005


def test_campaign_profit_oracle_is_best(rct):
    p0 = np.full(len(rct.tau), 0.1)
    best = campaign_profit(rct.tau, rct.tau, p0, 0.3)
    worst = campaign_profit(-rct.tau, rct.tau, p0, 0.3)
    assert best > campaign_profit(np.random.default_rng(1).random(len(rct.tau)), rct.tau, p0, 0.3) > worst


def test_all_learners_have_names():
    assert len({L.name for L in LEARNERS}) == len(LEARNERS)


def test_cli_smoke(tmp_path):
    assert main(["benchmark", "--n", "4000", "--out", str(tmp_path), "--no-plot"]) == 0
    assert (tmp_path / "results.json").exists()
