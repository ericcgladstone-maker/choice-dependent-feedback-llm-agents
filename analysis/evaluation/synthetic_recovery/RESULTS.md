# Results: synthetic recovery and coverage check (decision log 10.55)

**Run.** One run at the committed settings, on 2026-12-07, taking 2 minutes 49 seconds. No model calls.

| Item | SHA-256 |
|---|---|
| Script | a41e342c26ce0f63398a773b8d8dedf1fb976684e4df13469f80f9cfbe902d8c |
| Calibration | 26b36301dbdfa043cfb0568fad9ab66aea2e0ad4c97134921c000ed538008700 |
| Specification, with the pre-execution qualifications (commit d4b09db) | ef0dc365439411ff16f9e16423e16537ba9b96cf4449a85dbdf3ecc905c5bf62 |
| Output `results.json` | 13b5cb0a85568916078900baabc3e047ed84cadd2b8c88d61dba5701cfca8cee |

## Known-answer fixtures

All eight pass. The largest absolute error is 2.8e-17, against a tolerance of 1e-12. The frozen code therefore does all of the following correctly:
- recovers zero, positive, negative and spread interactions
- returns zero interaction under a strong history effect
- averages duplicate branches
- excludes an incomplete seed
- collapses its intervals when ψ is constant

## Look-adjusted coverage of ψ_SR

The table gives coverage in percent, with the Monte Carlo SE in parentheses. There are 2,000 repetitions per scenario.

| Scenario | 20 seeds | 53 seeds | 100 seeds | 157 seeds | Joint |
|---|---|---|---|---|---|
| S1 Gaussian | 97.90 (0.32) | 98.05 (0.31) | 98.55 (0.27) | 98.80 (0.24) | 95.05 (0.49) |
| S2 Empirical blocks | 97.85 (0.32) | 98.20 (0.30) | 98.25 (0.29) | 98.85 (0.24) | 94.35 (0.52) |
| S3 Multivariate t3 | 96.85 (0.39) | 98.20 (0.30) | 97.30 (0.36) | 98.55 (0.27) | 93.15 (0.56) |
| S4 Skewed heterogeneous | 97.25 (0.37) | 98.50 (0.27) | 98.45 (0.28) | 98.85 (0.24) | 94.05 (0.53) |

The targets are 98.75% at each look, with material undercoverage below 97.5%, and 95% joint, with material undercoverage below 93%.

**Classes under the prespecified rules.**
- **Material undercoverage.** No result in any scenario.
- **Joint coverage.**
  - S1 meets the target.
  - S2 is below the target but not materially.
  - S3 and S4 are near the 93% threshold and unresolved at this precision. S4 is 1.05 points above it, against a two-SE band of 1.06.
- **Marginal coverage at 20 seeds.** Near the material threshold in all four scenarios.
- **Marginal coverage at 157 seeds.** Meets the target in S1, S2 and S4. S3 is below the target but not materially.

## Descriptive: ordinary 95% intervals

| Scenario | 95% bootstrap at 20 seeds | 95% bootstrap at 53 to 157 seeds | t at 20 to 157 seeds |
|---|---|---|---|
| S1 | 92.35 | 93.6 to 95.1 | 94.4 to 96.0 |
| S2 | 92.75 | the same range | the same range |
| S3 | 91.70 | the same range | the same range |
| S4 | 91.85 | the same range | the same range |

The 53-to-157 and t ranges are pooled across the four scenarios.

## Reading

The frozen estimator computes the intended contrast exactly. Its look-adjusted intervals cover slightly less than their nominal rate, and the shortfall is concentrated at the 20-seed look and in the heavy-tailed scenario. Joint coverage across the four looks ranged from 93.2% to 95.1% across scenarios, against the 95% target. No result reached the prespecified material threshold, although two scenarios lie within Monte Carlo error of it.

Haiku's registered classifications use the 157-seed look. There, look-adjusted coverage was 98.55% to 98.85%, against the 98.75% target.

The percentile bootstrap at 20 seeds covered about 92% at a nominal 95%. The t interval was close to nominal. Terra's formal intervals use the union of the two, so they are at least as wide as the t interval. This is descriptive evidence under Haiku-calibrated distributions only, and Terra's own seed distribution was not simulated.

These results do not revise any registered interval or classification.
