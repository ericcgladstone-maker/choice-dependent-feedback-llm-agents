# Learner-prior sensitivity: results (bounded extension, Part 1)

Prepared 2026-12-11. This is a sensitivity analysis designed after the original results (`EXTENSION-EXECUTION-PLAN-2026-12-11.md`, Part 1, and decision log 10.82 and 10.83). It reruns the reference learners under one alternative prior, fixed before any run, and reruns the frozen analysis scripts on those learners. The original benchmark results are unchanged and remain the results of record. No model call was made. Draft 5a, the supplement and the submission package were not touched.

## 1. The alternative prior

The alternative is `beta:0.70:2` from the platform's existing prior family. It is Beta(0.8, 1.2) on the rescaled support x = (r − 0.5)/0.5, evaluated on the same 100-point grid as the original uniform prior (0.5025 to 0.9975) and normalized. It is the family member with mean 0.70 and the same concentration as the uniform prior, and it is the mean-0.70 point of the pre-study map. Its properties on the grid, computed by `scripts/prior_sensitivity.py selftest`:

| Property | Uniform (original) | beta:0.70:2 (alternative) |
|---|---|---|
| Grid mean | 0.750 | 0.7006 |
| Grid SD | 0.1443 | 0.1413 |
| P(r < 0.6) | 0.200 | 0.315 |
| P(r > 0.9) | 0.200 | 0.116 |
| Shape | Flat | Strictly decreasing, largest weight at 0.5025, ratio of largest to smallest grid weight 8.31 |

The change-aware learner mixes its posterior with the prior at rate h at the start of every round after the first, so its redraw distribution is also `beta:0.70:2` under the alternative. Support, concentration, hazards, choice rules, tie-breaking streams, tapes and release rules are unchanged.

Moving the mean from 0.75 to 0.70 within this family also changes the shape: much more prior weight lies near 0.5, and less near 0.95. This analysis therefore measures sensitivity to an alternative, baseline-centered prior. It does not identify the effect of prior location alone.

## 2. Verification

**Frozen scripts.** `scripts/evaluation_analysis.py` (SHA-256 4292f200…c6ed) and `scripts/x1_x3_diagnostics.py` (663b0d0f…f409) were executed unchanged through `scripts/prior_sensitivity.py`, which makes one substitution in each.
- In the evaluation analysis, `run_world` is replaced by a function that adds `prior` and writes to a new directory. The function refuses any output path other than the frozen script's original reference path. It recorded 3,140 redirected calls for Haiku and 400 for Terra, and the original reference directories were unchanged afterwards.
- In X1/X3, `make_prior()` with no argument returns the requested prior. The wrapper checks that the frozen script's module-level prior equals it.

**Regression under the original prior.** All 3,540 learner worlds were rerun with the uniform prior in a fresh directory before the alternative was run.
- **Haiku's seeds.** All 3,140 worlds agree with the recorded worlds in every event.
- **Terra's seeds.** 398 of 400 worlds agree. The two exceptions (`W1-s5000003-reference_greedy` and `W2-s5000003-reference_greedy`) each differ in one learner judgment event. The recorded p_A is 0.4999999999999998, the rerun gives 0.5, and the judgment is the same. Terra's recorded learner worlds were written at commit e62de83, before the judgment-tie fix of decision log 10.34. The rerun applies the fix, and Haiku's recorded copies of the same two worlds, written after the fix, agree with the rerun exactly. Learner judgments do not enter any analyzed estimand.
- **Fields excluded from the event comparison.** Three fields, all metadata, were excluded: the wall-clock time stamp of each event, the code commit in the world manifest, and the rolling hash in checkpoint and completion events. The rolling hash includes the time stamps.
- **Analysis outputs.** Rerunning the frozen scripts on the regression worlds reproduced `haiku_final157.json` and `terra_20.json` byte for byte. `x1_x3_results.json` agreed in every value. Only two fields differed: the combined hashes of the learner event files, which include the time stamps.

**Alternative-prior outputs.** Every value that differs from the recorded outputs lies in a learner-dependent or posterior-dependent block.
- **Evaluation analysis.** The `reference` block and the classifications.
- **X1/X3.** `x1_reference`, `x1_matched`, `x1_posterior_class` and `x3`.

No language-model estimand changed.

**Consistency checks.** The X1/X3 policy check (each learner's probe reply against the script's posterior code under the same prior) gives a largest absolute difference of 4.4e-16 under the alternative prior.

**Unit checks.**
- The grid weights match an independent computation to within 1e-15.
- After a hand-specified history of right, right, wrong, the platform's posterior mean is 0.674004, the same as the hand computation.
- The change-aware redraw equals the stated mixture with the prior.

**Tests.** The platform suite passes, 128 tests.

## 3. Results

Interval conventions follow the recorded results.
- **Benchmark contrasts.** Haiku uses the look-adjusted bootstrap interval. Terra uses the union of the 95% bootstrap and t intervals.
- **X1/X3 quantities.** Haiku uses the 95% bootstrap interval. Terra uses the same union.

U denotes the original uniform prior and A the alternative.

### 3.1 The learners' own ψ_SR

| Learner | Haiku seeds, U | Haiku seeds, A | Terra seeds, U | Terra seeds, A |
|---|---|---|---|---|
| Greedy | −0.0151 (−0.0281 to −0.0018) | −0.0147 (−0.0276 to −0.0016) | −0.0208 (−0.0589 to 0.0173) | −0.0199 (−0.0579 to 0.0180) |
| Thompson | −0.0235 (−0.0289 to −0.0182) | −0.0196 (−0.0246 to −0.0146) | −0.0189 (−0.0329 to −0.0050) | −0.0154 (−0.0287 to −0.0021) |
| Change-aware, h = 1/20 | −0.0168 (−0.0203 to −0.0135) | −0.0135 (−0.0170 to −0.0102) | −0.0160 (−0.0243 to −0.0078) | −0.0100 (−0.0190 to −0.0010) |
| Change-aware, h = 1/40 | −0.0213 | −0.0180 | −0.0208 | −0.0165 |
| Change-aware, h = 1/10 | −0.0091 | −0.0072 | −0.0130 | −0.0093 |

The learners' negative interactions persist under the baseline-centered prior and shrink. Greedy's estimate changes by less than 0.001. Thompson's and the change-aware learner's estimates shrink by 0.003 to 0.004 on Haiku's seeds and by 0.003 to 0.006 on Terra's seeds. Every interval that excluded zero under the uniform prior still excludes zero. Greedy's interval on Terra's 20 seeds included zero before and still does.

### 3.2 Matched configuration-minus-learner ψ_SR and the benchmark classes

| Configuration, display, learner | U | A |
|---|---|---|
| Haiku, cumulative, greedy | 0.0184 (0.0046 to 0.0318) | 0.0180 (0.0045 to 0.0313) |
| Haiku, cumulative, Thompson | 0.0268 (0.0186 to 0.0348) | 0.0229 (0.0149 to 0.0307) |
| Haiku, cumulative, change-aware | 0.0201 (0.0121 to 0.0282) | 0.0169 (0.0090 to 0.0247) |
| Haiku, segmented, greedy | 0.0600 (0.0436 to 0.0755) | 0.0596 (0.0433 to 0.0748) |
| Haiku, segmented, Thompson | 0.0684 (0.0564 to 0.0803) | 0.0645 (0.0527 to 0.0763) |
| Haiku, segmented, change-aware | 0.0617 (0.0500 to 0.0736) | 0.0584 (0.0467 to 0.0704) |
| Terra, cumulative, greedy | 0.0437 (0.0001 to 0.0873) | 0.0428 (−0.0011 to 0.0867) |
| Terra, cumulative, Thompson | 0.0418 (0.0102 to 0.0734) | 0.0383 (0.0063 to 0.0702) |
| Terra, cumulative, change-aware | 0.0389 (0.0062 to 0.0716) | 0.0328 (−0.0007 to 0.0663) |
| Terra, segmented, greedy | 0.0341 (−0.0025 to 0.0707) | 0.0332 (−0.0037 to 0.0701) |
| Terra, segmented, Thompson | 0.0322 (0.0071 to 0.0573) | 0.0287 (0.0040 to 0.0534) |
| Terra, segmented, change-aware | 0.0293 (0.0032 to 0.0554) | 0.0232 (−0.0031 to 0.0495) |

| Classification (frozen rules) | Haiku, U | Haiku, A | Terra, U | Terra, A |
|---|---|---|---|---|
| ψ_SR, cumulative | B0 | B0 | B0 | inconclusive (above Thompson only) |
| ψ_SR, segmented | A | A | inconclusive | inconclusive |
| ψ_A, cumulative | B0 | B0 | inconclusive | inconclusive |
| ψ_A, segmented | A | A | B0 | inconclusive (above Thompson only) |
| Overall persistence, every cell and display | unchanged | | unchanged | |

**Haiku.** Every matched difference stays above zero. The decreases are up to 0.004, and every benchmark class is unchanged. The departure from the learners on Haiku's seeds does not depend on the prior's mean of 0.75.

**Terra.** All matched estimates remain positive and decrease by 0.001 to 0.006. Terra's cumulative-display classification nevertheless moves from B0 to inconclusive. The formal interval against greedy now runs from −0.0011 to 0.0867, and against change-aware from −0.0007 to 0.0663. Under the uniform prior the greedy interval's lower bound was 0.0001, so this classification rested on a narrow margin. The 95% bootstrap intervals alone still exclude zero (0.0035 to 0.0835 against greedy, 0.0020 to 0.0641 against change-aware). The t interval does not, and the frozen rule uses the wider of the two. Terra's segmented-display ψ_A classification moves from B0 to inconclusive for the same reason.

Terra's benchmark result is therefore inconclusive under the alternative prior. Its estimates point in the same direction as Haiku's. On 20 seeds, the claim that Terra lay above every learner does not survive the change of prior.

Among the sensitivity hazards, Haiku's matched differences remain above zero at h = 1/40 and 1/10 in both displays. Terra's remain above zero at h = 1/40, and at h = 1/10 they include zero under both priors.

### 3.3 Avoided peers (X1, still_under, S − R pooled)

| Configuration, learner | Learner S − R, U | Learner S − R, A | Under-class share, U to A | Matched, cumulative, U | Matched, cumulative, A | Matched, segmented, U | Matched, segmented, A |
|---|---|---|---|---|---|---|---|
| Haiku, greedy | 0.137 | 0.271 (0.250 to 0.293) | 0.214 to 0.456 | 0.111 (0.090 to 0.132) | −0.014 (−0.027 to −0.001) | 0.156 (0.137 to 0.174) | 0.015 (−0.006 to 0.035) |
| Haiku, Thompson | 0.128 | 0.067 (0.053 to 0.082) | 0.214 to 0.456 | 0.121 | 0.190 (0.173 to 0.206) | 0.165 | 0.219 (0.202 to 0.236) |
| Haiku, change-aware | −0.015 | 0.016 (−0.003 to 0.035) | 0.182 to 0.344 | 0.260 | 0.240 (0.216 to 0.264) | 0.308 | 0.273 (0.250 to 0.294) |
| Terra, greedy | 0.102 | 0.263 (0.196 to 0.330) | 0.209 to 0.473 | 0.228 (0.144 to 0.313) | 0.028 (−0.077 to 0.134) | 0.228 (0.131 to 0.326) | 0.090 (−0.000 to 0.181) |
| Terra, Thompson | 0.089 | 0.062 (0.023 to 0.101) | 0.209 to 0.473 | 0.241 | 0.229 (0.145 to 0.314) | 0.241 | 0.276 (0.206 to 0.345) |
| Terra, change-aware | 0.032 | 0.041 (0.004 to 0.078) | 0.200 to 0.350 | 0.299 | 0.272 (0.211 to 0.333) | 0.299 | 0.287 (0.210 to 0.365) |

This is the result most sensitive to the prior.

**Greedy learner.** Under the alternative prior, its own S − R in still_under roughly doubles, and its under class roughly doubles in size. Haiku's matched difference against greedy reverses sign in the cumulative display, to −0.014 (−0.027 to −0.001), and includes zero in the segmented display. Terra's matched differences against greedy include zero in both displays.

**Thompson and change-aware learners.** Against these two, both configurations' avoided-side contrasts remain larger, with intervals well above zero.

The recorded statement that the configurations' S − R in still_under exceeds every learner's therefore holds against Thompson and change-aware under both priors. Against greedy it holds only under the uniform prior. The matched difference compares class-level contrasts over different sets of pairs, and the class composition changes with the prior. That is part of what moves here.

One candidate account, not tested here, involves the prior's weight near 0.5. A single wrong check then leaves a peer's posterior mean well below 0.70. A greedy learner that stops consulting that peer receives no further checks of it under selective feedback.

**Posterior-defined classes.** The language models' still_under S − R, with pairs classified by the record-implied posterior instead of the stated estimate, remains positive under the alternative prior, but its size changes with the class composition.

| Configuration, display | U | A |
|---|---|---|
| Haiku, cumulative | 0.125 (0.111 to 0.139) | 0.260 (0.242 to 0.279) |
| Haiku, segmented | 0.221 (0.203 to 0.238) | 0.287 (0.269 to 0.304) |
| Terra, cumulative | 0.362 (0.294 to 0.430) | 0.094 (0.052 to 0.135) |
| Terra, segmented | 0.367 (0.281 to 0.454) | 0.078 (0.021 to 0.135) |

### 3.4 Correction of the formerly superior source F (errF_E, S4 − R4, matched)

| Configuration, learner | Learner, A | Matched, cumulative, U | Matched, cumulative, A | Matched, segmented, U | Matched, segmented, A |
|---|---|---|---|---|---|
| Haiku, greedy | −0.051 | 0.039 (0.033 to 0.045) | 0.034 (0.029 to 0.040) | 0.040 (0.034 to 0.046) | 0.035 (0.029 to 0.041) |
| Haiku, Thompson | −0.037 | 0.024 (0.018 to 0.030) | 0.021 (0.015 to 0.027) | 0.026 (0.019 to 0.032) | 0.022 (0.016 to 0.029) |
| Haiku, change-aware | −0.022 | 0.008 (0.0001 to 0.015) | 0.006 (−0.001 to 0.013) | 0.009 (0.002 to 0.016) | 0.007 (0.0001 to 0.014) |
| Terra, greedy | −0.043 | −0.002 (−0.019 to 0.015) | −0.007 (−0.023 to 0.009) | 0.009 (−0.001 to 0.019) | 0.004 (−0.005 to 0.012) |
| Terra, Thompson | −0.031 | −0.016 (−0.035 to 0.004) | −0.019 (−0.038 to −0.001) | −0.005 (−0.019 to 0.010) | −0.008 (−0.022 to 0.005) |
| Terra, change-aware | −0.014 | −0.032 (−0.054 to −0.010) | −0.036 (−0.058 to −0.015) | −0.021 (−0.040 to −0.003) | −0.025 (−0.043 to −0.007) |

The learners' own S4 − R4 in error about F barely moves. It shifts by 0.002 to 0.005 toward zero.

**Haiku.** Its stated estimates of F were still corrected less under selective feedback than the greedy and Thompson posteriors. Against change-aware, the borderline cumulative-display difference now includes zero, and the segmented one has a lower bound of 0.0001.

**Terra.** Its correction was not distinguishable from greedy's and exceeded change-aware's under both priors. Against Thompson in the cumulative display, the difference now excludes zero on the side of greater correction by Terra. This is the same direction as before, with an interval that now just excludes zero.

### 3.5 Stated estimates of F against the record-implied posterior (X3, round 20, advantage history)

| Quantity | Haiku cumulative, U | Haiku cumulative, A | Haiku segmented, U | Haiku segmented, A |
|---|---|---|---|---|
| Stationary posterior error, S − R | −0.053 (−0.059 to −0.046) | −0.048 (−0.054 to −0.041) | −0.051 | −0.047 (−0.052 to −0.041) |
| Stated minus stationary posterior, S − R | 0.036 (0.031 to 0.041) | 0.031 (0.026 to 0.036) | 0.036 | 0.032 (0.026 to 0.037) |
| Stated minus stationary posterior, W4 and W5 | −0.009, −0.045 | 0.007, −0.024 | −0.030, −0.066 | −0.013, −0.045 |
| Share of the stationary correction absorbed by the stated estimates | 0.31 | 0.34 | 0.30 | 0.32 |

| Quantity | Terra cumulative, U | Terra cumulative, A | Terra segmented, U | Terra segmented, A |
|---|---|---|---|---|
| Stationary posterior error, S − R | −0.054 (−0.077 to −0.031) | −0.049 (−0.073 to −0.025) | −0.049 (−0.070 to −0.028) | −0.044 (−0.066 to −0.022) |
| Stated minus stationary posterior, S − R | 0.004 (−0.008 to 0.016) | −0.001 (−0.012 to 0.010) | 0.010 (0.001 to 0.018) | 0.005 (−0.002 to 0.012) |

**Haiku.** The finding that its stated estimates absorbed about a third of the correction implied by a stationary reading of the record is unchanged: 0.34 and 0.32 under the alternative, against 0.31 and 0.30.

**Terra.** Its S − R difference between the stated estimate and the stationary posterior was not distinguishable from zero under the uniform prior in the cumulative display, and it still is not. The segmented-display difference, 0.010 (0.001 to 0.018), now includes zero, at 0.005 (−0.002 to 0.012).

The levels shift with the prior because the posterior benchmark itself moves. Under random feedback, Haiku's stated estimate of F remains below the stationary posterior.

## 4. What the sensitivity shows

**Robust to the prior.**
- The learners' negative interactions.
- Haiku's departure from every learner in ψ_SR and ψ_A, with all classes unchanged.
- Haiku's under-correction of F relative to greedy and Thompson.
- Haiku's stated estimates absorbing about a third of the stationary correction.

**Not robust to the prior.**
- Terra's classification above every learner becomes inconclusive. The estimates remain positive, but the intervals against greedy and change-aware now include zero.
- The configurations' avoided-side contrast exceeds Thompson's and change-aware's under both priors, but not greedy's under the alternative. Against greedy, Haiku's cumulative-display difference reverses sign.

The learner interaction is a property of the specified learning policies and their priors, not a fixed implication of selective feedback. The avoided-peer comparison in particular depends on how the benchmark learner's prior treats rarely checked sources.

## 5. Pre-study prior map: draft text for the supplement (not inserted)

The supplement is unaltered. The following passage is proposed for the final revision by Eric and GPT.

> Before the main evaluation, the reference learners were mapped under Beta priors on the same 100-point support, with prior means 0.65, 0.70, 0.75 and 0.80 and concentrations 2, 8 and 32 (the uniform prior is mean 0.75, concentration 2). That map used a reliability shock of ±0.15, smaller than the evaluation's 0.25, ran on 400 separate learner-only seeds, and computed no matched comparisons with any language-model configuration (`docs/stage2b_mapping_report.md`, section 4, 2026-12-03). With concentration 2 and a positive shock, ψ_SR was negative for every learner at every prior mean, including 0.65, which lies below the baseline reliability of 0.70. At mean 0.70 it was −0.0051 for greedy, −0.0054 for Thompson and −0.0043 for change-aware, against −0.0057, −0.0065 and −0.0059 under the uniform prior. Prior optimism enlarged the negative interaction but did not produce it. Prior concentration mattered more than location for the exploring learners. At concentration 32 and mean 0.75, ψ_SR was −0.0010 for Thompson and −0.0001 for change-aware, a fifth or less of the weak-prior values, while greedy's was unchanged at −0.0058. At concentration 32 and mean 0.65 all three learners' ψ_SR were slightly positive (+0.0017, +0.0004 and +0.0005). The learners' negative interaction is therefore not invariant to the prior specification. It holds for weak priors across the means mapped, and concentrated priors substantially attenuate it for the exploring learners.

## 6. Files

All paths are relative to `m2m_platform/`. Learner worlds are off Drive, under `~/NonDrive_Scratch/M2M_Network_Platform/runs/prior_sensitivity/{uniform_regression,beta_0.70_2}/{haiku,terra}/`.

| File | SHA-256 |
|---|---|
| `analysis/evaluation/prior_sensitivity/beta_0.70_2/haiku_final157.json` | afabd0f7cd8668e6b86bea711650bbae85ca68863c1cdc858490fd4fb0a06079 |
| `analysis/evaluation/prior_sensitivity/beta_0.70_2/terra_20.json` | 19f522f9b64a99317102e38c23d16d045849af02b5b3d365a0d269e224e94965 |
| `analysis/evaluation/prior_sensitivity/beta_0.70_2/x1_x3_results.json` | 10c705d6b67e80de2e32de61942c72b33d1d2b7090cc5c96e64894d903816865 |
| `analysis/evaluation/prior_sensitivity/regression_uniform/haiku_final157.json` | 80f08e94…981da (identical to the recorded file) |
| `analysis/evaluation/prior_sensitivity/regression_uniform/terra_20.json` | 95ec6258…37c17 (identical to the recorded file) |
| `analysis/evaluation/prior_sensitivity/regression_uniform/x1_x3_results.json` | 32ebeea65a685793c16558775a33c34475607bff3f1a2c5a6efa8c504a352ce1 |
| `analysis/evaluation/prior_sensitivity/summary.json` | d366b6b34529ad613d954bb54e2353e855bef3b3516bccfa9355d528daadc7f1 |
| `scripts/prior_sensitivity.py` | 2ca1715038483f93efc737c7deff38df407c5dde33ee1a1a204a6d76253c4fde |
