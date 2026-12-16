# Specification: synthetic recovery and coverage check of the frozen primary estimator

**Status.** This is a post-evaluation diagnostic, approved in principle by GPT and pending Eric's approval to run (decision log 10.54). It was written and committed before any execution apart from an execution-only smoke test. That test ran 3 repetitions per scenario, displayed no fixture or coverage result and wrote nothing.

**What it cannot do.**
- It does not satisfy the original G1 timing requirement, which called for synthetic recovery before the evaluation.
- It does not validate any secondary estimator.
- It does not establish bootstrap validity outside the scenarios below.
- No registered interval or classification will be changed in response to its results without a separately documented adjudication.

**Code and inputs.**
- `scripts/synthetic_recovery.py` fixes every fixture, scenario, parameter, seed, repetition count and threshold.
- `scripts/synthetic_calibration.py` produced `calibration.json`, the data-informed inputs.

The estimator under test is the frozen code itself. The fixtures call `seed_values` and `interval` from `scripts/evaluation_analysis.py`, and the simulation calls `interval`. The script is the version the final analysis ran, SHA-256 4292f2001e11427d3c7006b59be92dbf090ca870a39854ce7c599339fab0c6ed. Its only change since the freeze is the three-line addition to `MODULES` approved in decision log 10.37, which does not touch `seed_values` or `interval`.

## Questions

1. **Recovery.** Does the frozen estimator recover stipulated interactions exactly from constructed data? This tests computation and the identification of the intended contrast.
2. **Calibration.** Do its look-adjusted intervals for ψ_SR cover the true mean interaction at their intended rate, at each of the four planned looks and across all four together, when seed-level effects have plausible distributions?

## Part 1. Known-answer fixtures

Cell values are exact rationals, converted to floating point only when they are passed to the frozen code. The tolerance is 1e-12 on the ψ_SR and ψ_A estimates.

| Fixture | Construction | Stipulated ψ_SR |
|---|---|---|
| K1 | equal history effect under S and R | 0 |
| K2 | positive interaction carried by W4 | 1/20 |
| K3 | negative interaction carried by W5 | −1/25 |
| K4 | strong history effect (2/5) and regime effect (1/5) in both histories | 0 (and ψ_A = −1/5) |
| K5 | interaction spread over all four cells, varying by seed | 1/25 + 1/100 |
| K6 | duplicate W4 branches within a seed, which must be averaged | 0 |
| K7 | a seed lacking W5, which must be excluded | 1/20 |
| K8 | constant ψ across 20 seeds, where every interval must collapse to the value | 3/100 |

## Part 2. Coverage simulation

**Unit of simulation.** Each simulated experiment draws one sequence of 157 independent seed blocks. A block holds the G of W1, W2, W4 and W5 for one seed. The frozen `interval` function is applied to the nested prefixes of 20, 53, 100 and 157 seeds, so the four analyses have the same dependence as the real looks.

**Calibration inputs.** These come from observed evaluation data: the 157 Haiku session-tally seed blocks, computed with the production `world_row`. `calibration.json` stores:
- the blocks themselves
- the cell means, which are −0.0093, −0.0080, 0.1784 and 0.1764
- the cell covariance. Cell SDs are 0.107, 0.098, 0.071 and 0.068. The correlation is 0.95 between W1 and W2, 0.91 between W4 and W5, and 0.22 to 0.31 across histories.
- the seed-level ψ_SR SD of 0.041, skewness of −0.03 and excess kurtosis of 0.83

These inputs set dispersion and dependence only. The effect in every scenario is stipulated.

**Stipulated effect.** The true mean ψ_SR is 0.010 in every scenario, imposed by shifting the W4 mean. Percentile intervals move with a shift in location, so coverage does not depend on this value. It is set away from zero only to avoid a special case.

| Scenario | Generator |
|---|---|
| S1 Gaussian (symmetric) | multivariate normal with the observed covariance |
| S2 Empirical blocks | the observed blocks, centered by cell and resampled with replacement. This keeps the observed discreteness, tails and within-block dependence |
| S3 Heavy-tailed | multivariate t with 3 degrees of freedom, scaled to the observed covariance |
| S4 Skewed heterogeneous interaction | S1, plus a seed-specific interaction added to W4: a centered Gamma(0.5) draw with skewness 2.83 and SD equal to half the observed ψ_SR SD. The true ψ_SR is still the mean, 0.010 |

**Run parameters.**
- 2,000 repetitions per scenario.
- Generator `numpy.random.default_rng([20261208, crc32(scenario name)])`.
- The frozen `interval` seeds its own bootstrap generator from the contrast name, "psi_SR". For a given sample size it therefore draws the same 10,000 resample index sets that production drew, and that conditioning is part of the procedure under test.

**Quantities reported for each scenario.**

| Quantity | Status |
|---|---|
| Look-adjusted coverage at each look (marginal) | interpreted |
| Look-adjusted coverage at all four looks together (joint) | interpreted |
| 95% bootstrap and t coverage at each look | descriptive only |
| Mean look-adjusted half-width at each look | descriptive only |

Every coverage estimate carries its Monte Carlo SE, sqrt(p(1 − p)/2,000). That SE is about 0.0025 near 0.9875 and about 0.0057 near 0.93.

## Targets and interpretation rules

| Quantity | Nominal target | Material undercoverage |
|---|---|---|
| Marginal coverage at each look | 0.9875 | below 0.975, twice the nominal miss rate |
| Joint coverage across the four looks | at least 0.95 | below 0.93 |

**Classes.** Each estimate falls into one of four classes:
- **Material undercoverage.** The estimate is below the material threshold by more than 2 Monte Carlo SEs.
- **Near threshold.** The estimate is within 2 SEs of the material threshold. It is reported as unresolved at this precision, and the repetitions will not be increased in response.
- **Below target, not material.** Lower than the nominal target but not material.
- **Meets target.**

**Reporting and consequence.**
- Coverage estimates and their SEs are reported for every scenario, whatever their class.
- A material undercoverage would be reported with the scenario and look concerned. It would go to Eric's adjudication with the list of registered Haiku classifications whose look-adjusted endpoints lie close enough to zero, or to a class boundary, that an interval wider by the implied amount could change them.
- Fixture failures are reported as computational defects in the frozen code, with their consequence assessed in the same way.
- Expected run time is about ten minutes locally.

## Qualifications recorded before execution

GPT asked for these on approval (decision log 10.55). They change nothing in the generators, repetition count, thresholds or frozen inference procedure.

1. **Feasible outcome bounds.** The deterministic fixtures and the unbounded stochastic generators can produce cell values outside the range of G that the experiment can attain. They test the estimator's arithmetic and its interval calibration under specified abstract distributions. They do not simulate fully realizable consultation networks.
2. **Strength of skewness in S4.** The Gamma component has skewness 2.83. It is added to a Gaussian component with twice its SD, so the resulting seed-level interaction has theoretical skewness of about 0.25. S4 is therefore a modest skewness sensitivity, not an extreme one.
3. **Consequences of undercoverage.** A coverage deficit does not uniquely determine how much an interval should be widened. If material undercoverage occurs, the calibration finding is reported with its magnitude. Any examination of which registered conclusions are vulnerable is a separate, explicitly labeled sensitivity analysis.

**Authorization.** Eric authorized one run at the fixed settings by relaying GPT's approval on 2026-12-07.
