# Causal Uplift Modeling: who should get the coupon?

Most "propensity to buy" models answer the wrong question. To decide who gets a coupon, the question is **"how much more likely is this customer to buy *because* of the coupon?"** That is a causal question about the **heterogeneous treatment effect** τ(x) = P(buy | coupon, x) − P(buy | no coupon, x).

This project covers the full workflow:

1. **Estimate τ(x)** with five meta-learners on top of gradient boosting: S-, T-, X-, DR-learner and class transformation.
2. **Evaluate them like a practitioner** with Qini curves and uplift in the top 30% on a held-out experiment. Because the data is simulated, it also scores against the truth (**PEHE**, correlation with the true τ), which is impossible on real data.
3. **Estimate the average effect from confounded historical campaigns**, where marketing chose who got coupons: naive difference vs **IPW** vs **AIPW (doubly robust, cross-fitted)**, with bootstrap confidence intervals.
4. **Turn estimates into a targeting decision**: profit vs budget, uplift targeting vs the common "target likely buyers" mistake.

![Benchmark](docs/benchmark.png)

## The population

The synthetic population (40k customers in the randomized experiment) has three kinds of customer, each with a known true effect:

- **Persuadables**: price-sensitive, lapsing customers. The coupon lifts conversion strongly.
- **Sure things**: frequent buyers who buy anyway. The coupon is wasted margin.
- **Sleeping dogs**: promotion-averse customers. A coupon *lowers* conversion. This is **17% of customers**.

## Results

**Uplift models on the held-out randomized experiment**

| Model | PEHE ↓ | corr(τ̂, τ) | Qini | Uplift in top 30% | Profit @ 30% budget |
|---|---|---|---|---|---|
| Oracle (true τ) | 0 | 1.000 | 0.0132 | 16.1 pp | 39,369 |
| **X-learner** | **0.040** | **0.910** | **0.0115** | 14.8 pp | **36,608** |
| DR-learner | 0.051 | 0.857 | 0.0112 | **14.9 pp** | 35,718 |
| S-learner | 0.051 | 0.861 | 0.0109 | 14.2 pp | 34,305 |
| T-learner | 0.053 | 0.842 | 0.0106 | 13.9 pp | 32,421 |
| Class transformation | 0.061 | 0.767 | 0.0103 | 13.6 pp | 32,643 |
| *Response model ("likely buyers")* | – | 0.395 | 0.0053 | 9.7 pp | 12,403 |
| Random targeting | – | 0 | 0.0006 | 6.4 pp | 5,540 |

**Average effect from observational (confounded) campaigns.** The true effect is **+5.70 pp**.

| Estimator | Estimate | 95% CI |
|---|---|---|
| Naive treated − control | +12.60 pp | [11.8, 13.6]: **2.2× too high, and the CI misses the truth** |
| IPW (normalized) | +5.58 pp | [4.5, 6.6] ✓ |
| **AIPW (doubly robust, 5-fold cross-fitted)** | **+5.48 pp** | [4.2, 6.5] ✓ |

**Targeting policy** (margin 30 per sale, coupon cost 4 when redeemed)

| Policy | Best budget | Incremental profit |
|---|---|---|
| Oracle | 65% of customers | 47,046 |
| **DR-learner** | 60% | **44,777 (95% of oracle)** |
| T-learner | 65% | 42,779 |
| Response model | 80% | 24,417 |
| Coupon to everyone | 100% | 17,900 |

## What the numbers show

- **Targeting by uplift earns 2.5× the profit of sending everyone a coupon** and 1.8× the profit of targeting "likely buyers". The response model favours sure things, who would buy anyway, and it cannot see sleeping dogs.
- **The X-learner is the most accurate** (PEHE 0.040, correlation 0.91). It shares information across arms by imputing each unit's counterfactual with the other arm's model.
- **The T-learner is the weakest of the standard learners.** Each of its arm models fits noise on its own, and the noise does not cancel in the difference.
- **Qini curves separate the learners less than the truth does.** Qini spans 0.0103–0.0115 across learners while PEHE spans 0.040–0.061. Qini is a noisy, outcome-based proxy, so on real data a small Qini difference is not proof that one model is better.
- **Historical campaign data needs causal adjustment.** Marketing sent coupons to engaged, frequent customers, the group most likely to buy anyway, so the naive comparison doubles the effect. IPW and doubly robust AIPW both recover it, and AIPW stays consistent if *either* the propensity model or the outcome model is right.
- **The best budget is not "as many as we can afford".** Profit peaks at about 60% of customers. After that the coupon reaches sure things and sleeping dogs, and every extra coupon loses money.

## Method notes

- **DR pseudo-outcome.** ψ = μ₁(x) − μ₀(x) + T(Y − μ₁)/e − (1 − T)(Y − μ₀)/(1 − e). The outcome models are **cross-fitted**, so no unit's own outcome predicts its nuisance values. ψ is then regressed on x (DR-learner) or averaged (AIPW).
- **Qini** is computed as Y_T(φ) − Y_C(φ)·N_T(φ)/N_C(φ) over the top φ of customers, and the coefficient is the area above the random line, normalized by n.
- **Profit** is computed with the simulation's true effects, so the policy comparison carries no estimation noise from the evaluation itself.

## Quick start

```bash
pip install -e ".[dev]"
uplift benchmark --out outputs
pytest       # 13 tests
```

The tests check:

- randomization balances the covariates, and the observational data is confounded as intended,
- the Qini curve is correct and the oracle beats random,
- PEHE and uplift-at-k are computed correctly,
- each learner recovers the ranking and the mean of τ,
- the DR pseudo-outcome is unbiased,
- AIPW's confidence interval covers the true ATE while the naive estimate is biased,
- the oracle policy beats the random policy, and the CLI runs end to end.

## Layout

```
src/uplift/
  data.py         population, true effects (persuadables / sure things / sleeping dogs), RCT + observational campaigns
  learners.py     S / T / X / DR-learner, class transformation, response baseline, cross-fitted DR pseudo-outcomes
  evaluation.py   Qini curve & coefficient, uplift@k, PEHE, naive / IPW / AIPW with bootstrap CIs, campaign profit
  cli.py          `uplift benchmark`, plots
```

## License

MIT
