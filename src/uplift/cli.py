"""Uplift modelling benchmark: meta-learners, observational ATE, and coupon targeting."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import _sigmoid, baseline_logit, simulate
from .evaluation import ate_estimates, campaign_profit, pehe, qini_coefficient, qini_curve, uplift_at
from .learners import LEARNERS


def run(n_train=40000, n_test=40000, seed=0, verbose=True):
    train = simulate(n_train, seed=seed)
    test = simulate(n_test, seed=seed + 1)
    p0_test = _sigmoid(baseline_logit(test.X)).to_numpy()
    rows, scores = {}, {}
    for L in LEARNERS:
        m = L(seed).fit(train.X, train.t, train.y)
        s = m.effect(test.X)
        scores[L.name] = s
        is_uplift = L.name != "Response model (baseline)"
        rows[L.name] = {
            "PEHE": pehe(s, test.tau) if is_uplift else np.nan,
            "corr(tau_hat, tau)": float(np.corrcoef(s, test.tau)[0, 1]),
            "Qini": qini_coefficient(s, test.t, test.y),
            "uplift@top30%": uplift_at(s, test.t, test.y, 0.3),
            "profit@30% budget": campaign_profit(s, test.tau, p0_test, 0.3),
        }
        if verbose:
            print(f"  {L.name:28s} Qini {rows[L.name]['Qini']:.4f}  corr {rows[L.name]['corr(tau_hat, tau)']:.3f}")
    oracle = test.tau
    rows["Oracle (true effect)"] = {"PEHE": 0.0, "corr(tau_hat, tau)": 1.0, "Qini": qini_coefficient(oracle, test.t, test.y),
                                    "uplift@top30%": uplift_at(oracle, test.t, test.y, 0.3),
                                    "profit@30% budget": campaign_profit(oracle, test.tau, p0_test, 0.3)}
    rng = np.random.default_rng(seed)
    rand = rng.random(n_test)
    rows["Random targeting"] = {"PEHE": np.nan, "corr(tau_hat, tau)": 0.0, "Qini": qini_coefficient(rand, test.t, test.y),
                                "uplift@top30%": uplift_at(rand, test.t, test.y, 0.3),
                                "profit@30% budget": campaign_profit(rand, test.tau, p0_test, 0.3)}
    scores["Oracle (true effect)"], scores["Random targeting"] = oracle, rand
    table = pd.DataFrame(rows).T

    obs = simulate(n_train, seed=seed + 2, observational=True)
    ate = ate_estimates(obs.X, obs.t, obs.y, seed=seed)
    ate["true ATE"] = float(obs.tau.mean())

    budgets = np.linspace(0.05, 1.0, 20)
    profit = pd.DataFrame({name: [campaign_profit(scores[name], test.tau, p0_test, b) for b in budgets]
                           for name in ("DR-learner", "T-learner", "Response model (baseline)", "Oracle (true effect)", "Random targeting")},
                          index=budgets)
    segments = {
        "share with negative true effect": float((test.tau < 0).mean()),
        "share with true effect > 2pp": float((test.tau > 0.02).mean()),
        "true ATE (RCT population)": float(test.tau.mean()),
    }
    return table, ate, profit, segments, (test, scores)


def plot(table, ate, profit, art, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    test, scores = art
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for name in ("DR-learner", "X-learner", "T-learner", "S-learner", "Response model (baseline)", "Oracle (true effect)"):
        f, c, r = qini_curve(scores[name], test.t, test.y)
        ax[0].plot(f, c, label=name, lw=2 if name in ("DR-learner", "Oracle (true effect)") else 1.2,
                   ls="--" if "Oracle" in name else "-")
    ax[0].plot(f, r, color="#999", ls=":", label="random")
    ax[0].set(xlabel="fraction of customers targeted", ylabel="incremental buyers", title="Qini curves (held-out RCT)")
    ax[0].legend(fontsize=8)

    names = ["naive difference", "IPW (propensity weighting)", "AIPW (doubly robust)"]
    est = [ate[n]["estimate"] for n in names]
    err = [[ate[n]["estimate"] - ate[n]["ci_low"] for n in names], [ate[n]["ci_high"] - ate[n]["estimate"] for n in names]]
    ax[1].errorbar(est, range(3), xerr=err, fmt="o", capsize=5, color="#2563eb")
    ax[1].axvline(ate["true ATE"], color="#16a34a", ls="--", label="true ATE")
    ax[1].set_yticks(range(3), names)
    ax[1].set(xlabel="average effect of a coupon on purchase probability", title="ATE from observational campaigns (95% CI)")
    ax[1].legend()

    for name in profit.columns:
        ax[2].plot(profit.index, profit[name] / 1000, label=name, ls="--" if "Oracle" in name else "-")
    ax[2].axhline(0, color="#999", lw=0.8)
    ax[2].set(xlabel="fraction of customers sent a coupon", ylabel="incremental profit (thousands)", title="Profit by targeting policy")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    path = out / "benchmark.png"
    fig.savefig(path, dpi=105)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="uplift", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--n", type=int, default=40000)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", type=Path, default=Path("outputs"))
    b.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    table, ate, profit, seg, art = run(a.n, a.n, a.seed)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("\nHeld-out RCT (true effects known):")
        print(table.round(4).to_string())
        print("\nAverage effect from OBSERVATIONAL (confounded) campaigns:")
        for k, v in ate.items():
            if not k.startswith("_"):
                print(f"  {k:28s} {v if isinstance(v, float) else v}")
        print(f"\nSegments: {seg}")
        best = profit.idxmax()
        print("Profit-maximizing budget per policy:", {k: round(float(v), 2) for k, v in best.items()})
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps({"learners": table.round(5).to_dict(orient="index"), "ate": ate,
                                                     "segments": seg, "profit_curve": profit.round(1).to_dict()}, indent=2, default=float))
    if not a.no_plot:
        print(f"Plot: {plot(table, ate, profit, art, a.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
