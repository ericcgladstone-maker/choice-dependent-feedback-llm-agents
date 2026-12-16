# Results: post-evaluation diagnostics X1 and X3

**Status.** Both analyses were specified before the evaluation (spec r3 sections 8.3 and 8.7, amendment A4) and were run on 2026-12-08, after the evaluation and after theoretical positioning, under `SPEC.md` (SHA-256 a934e40c…6614, commit 812ae23). They are diagnostic. No registered estimand, interval or classification changes. No model call, simulation or model fitting was involved.

**Provenance.**

| Item | Value |
|---|---|
| Script | `scripts/x1_x3_diagnostics.py`, specified at 812ae23, corrected at 6ba371c (SHA-256 663b0d0f…9cafa) |
| Output of record | `x1_x3_results.json`, SHA-256 3f883786…dfc7 |
| Supplementary table | `RESULTS-SUPPLEMENT-X3.md`, exported from the output of record by `scripts/x1_x3_supplement_table.py` |
| Reporting corrections | 2026-12-08, after GPT's review of the first version of this note (decision log 10.65). No result changed |
| First run, kept | `x1_x3_results_run1.json`, SHA-256 36ac692c…4caf |
| Haiku worlds | 1,316 language-model worlds (events SHA-256 fe4f9b95…c912), 3,140 reference worlds (bc8ca5ae…0a89) |
| Terra worlds | 160 language-model worlds (f3dcd93e…4a59), 400 reference worlds (6f46df27…3c65) |
| Intervals in the output | 5,280 |

## 1. Checks and deviations

**Posterior code.** In every reference world the learner's probe reply equals the script's posterior mean. The maximum absolute difference is 0 for the change-aware learners and 4.4e-16 for greedy and Thompson, below the 1e-9 threshold.

**Correction between runs.** The first run left every phase-tally matched difference (language model minus learner) empty. The learners do not read the tally, so their worlds carry no phase label, and the script requested phase-labeled learner cells. The correction uses the learners' session-tally worlds as the reference for both formats, as the frozen protocol does (section 7). A field-by-field comparison of the two outputs shows that only the `x1_matched/@phase` entries changed. The first output is kept.

**Invalid probe reply and differential exclusion.** One Haiku probe reply was invalid: seed 5000116, cell W5, session tally, chooser 8, second probe (episode 19). Under the specification that chooser is dropped from X1 in that world only. Because W4 of the same seed retains chooser 8, the pre-treatment balance check is not exactly zero for Haiku's session-tally contrasts that involve W5:

| Contrast | share, under / near / over | errL, under / near / over |
|---|---|---|
| S4 − R4 | 3e-05 / 1.8e-04 / −2.1e-04 | −1e-05 / 7e-06 / 0 |
| S − R pooled | 1.5e-05 / 9.2e-05 / −1.1e-04 | −5e-06 / 3e-06 / 0 |

Every other balance value, for both families and both formats, is exactly zero. The exclusion affects one chooser in one of 1,316 worlds. These values quantify the resulting imbalance in the pre-treatment summaries. They do not formally bound the exclusion's effect on the outcome estimates, although a single chooser in one world is small relative to the seed-level contrasts reported below. No probe reply was invalid for Terra.

**Effective sample sizes.** The unit is the seed. X1 class outcomes are undefined in a world with no pair in the class, so the contributing seeds are:

| | Haiku | Terra |
|---|---|---|
| Language-model under class | 157 | 20 (session), 18 (phase) |
| Greedy and Thompson under class | 145 | 18 |
| Change-aware (h = 1/20) under class | 136 | 18 |
| F rows and X3 | 157 | 20 |
| Announcement cells (X3 only) | 30 | none run |

**Intervals and multiplicity.** Each interval is a 95% percentile bootstrap over seeds (10,000 resamples). The t interval is computed beside it. For Terra the interval of record is the union of the two, and Terra's intervals below are unions. No look adjustment or family-wise control is applied. Only the focal quantities fixed in `SPEC.md` are interpreted, and the remaining intervals are context.

## 2. X1: correction of underestimated and overestimated peers by class

The class of a chooser-peer pair is fixed by the chooser's stated estimate at the first probe, in the shared prefix, before the regimes diverge. The evidence is the randomized S − R contrast within a class. Movement of a class toward the truth over time is not evidence, because classes defined by error regress toward the truth under either regime.

### 2.1 Underestimate class, the focal contrasts

S − R, pooled over the placebo and advantage histories:

| Family, tally | eq_audits | chosen_W | errE | still_under | n |
|---|---|---|---|---|---|
| Haiku, session | −3.208 (−3.245 to −3.170) | −0.056 (−0.064 to −0.048) | −0.040 (−0.043 to −0.037) | 0.257 (0.239 to 0.276) | 157 |
| Haiku, phase | −3.189 (−3.230 to −3.146) | −0.271 (−0.283 to −0.258) | −0.041 (−0.046 to −0.037) | 0.287 (0.268 to 0.304) | 157 |
| Terra, session | −3.276 (−3.445 to −3.107) | −0.054 (−0.092 to −0.016) | −0.030 (−0.038 to −0.023) | 0.291 (0.210 to 0.373) | 20 |
| Terra, phase | −3.242 (−3.366 to −3.118) | −0.108 (−0.146 to −0.070) | −0.031 (−0.040 to −0.023) | 0.331 (0.246 to 0.415) | 18 |

The within-history contrasts (S1 − R1 and S4 − R4) have the same sign as the pooled contrast for every focal quantity in both families and formats, and every one of their intervals excludes zero.

**Reading under the fixed table.** Underestimated peers received about 3.2 fewer equalization checks and were consulted less under selective feedback. Their stated estimates at round 20 were lower, and more of them remained underestimated. This is the first row of the specification's interpretation table. The canonical avoided-side asymmetry is present in both configurations and both formats, alongside the focal-source result.

**Levels.** Under selective feedback in the advantage history (W4), underestimated peers were consulted by almost no chooser in the window. The proportion was 0.009 for Haiku in the session tally and 0.000 for Terra. Under random feedback (W5) it was 0.056 (Haiku, session), 0.274 (Haiku, phase), 0.042 (Terra, session) and 0.094 (Terra, phase). The proportion still underestimated at round 20 was 0.961 under S against 0.705 under R for Haiku in the session tally, and 0.742 against 0.459 for Terra.

**Class composition.** The configurations differ in how often a pair starts in the under class. Haiku's share is 0.447 (0.422 to 0.472), with mean errL of −0.150. Terra's share is 0.208 (0.146 to 0.271), with mean errL of −0.085. The learners' shares are 0.18 to 0.21. Haiku's stated estimates are therefore lower than the record implies for many more pairs, and its under class contains larger initial errors. The randomized contrast within the class is unaffected by this composition, but comparisons of magnitude across configurations and against the learners are comparisons of different classes.

**Classification by the record-implied posterior (secondary).** Classifying pairs by the stationary ledger-implied posterior at the first probe, rather than by the stated estimate, separates misestimation by the agent from an unrepresentative record. The direction is unchanged. For still_under, S − R is 0.125 (0.111 to 0.139) for Haiku in the session tally, 0.221 (0.203 to 0.238) in the phase tally, 0.362 (0.294 to 0.430) for Terra in the session tally, and 0.367 (0.281 to 0.454) in the phase tally. For Haiku in the session tally, the chosen_W contrast shrinks from −0.056 to −0.016 (−0.021 to −0.012).

### 2.2 Learner benchmarks for the under class

Every contrast in this table is pooled over the placebo and advantage histories, matching the focal contrast of section 2.1. The columns are the learner's own S − R, the learner's under-class share in the advantage cell, and the matched within-seed difference in still_under (the language model's pooled S − R minus the learner's pooled S − R). The advantage-history contrasts (S4 − R4) for each learner are in `x1_x3_results.json` and differ from the pooled values by at most 0.004 in still_under.

| Family, learner | still_under, S − R pooled | errE, S − R pooled | under share | matched, session | matched, phase | n |
|---|---|---|---|---|---|---|
| Haiku, greedy | 0.137 (0.119 to 0.156) | −0.007 (−0.009 to −0.006) | 0.214 | 0.111 (0.090 to 0.132) | 0.156 (0.137 to 0.174) | 145 |
| Haiku, Thompson | 0.128 (0.110 to 0.147) | −0.006 (−0.008 to −0.005) | 0.214 | 0.121 (0.100 to 0.141) | 0.165 (0.146 to 0.184) | 145 |
| Haiku, change-aware | −0.015 (−0.040 to 0.009) | −0.004 (−0.006 to −0.002) | 0.182 | 0.260 (0.233 to 0.287) | 0.308 (0.282 to 0.334) | 136 |
| Terra, greedy | 0.102 (0.055 to 0.150) | −0.007 (−0.012 to −0.002) | 0.209 | 0.228 (0.144 to 0.313) | 0.228 (0.131 to 0.326) | 18 |
| Terra, Thompson | 0.089 (0.051 to 0.127) | −0.006 (−0.010 to −0.003) | 0.209 | 0.241 (0.163 to 0.320) | 0.241 (0.148 to 0.335) | 18 |
| Terra, change-aware | 0.032 (−0.035 to 0.099) | −0.007 (−0.013 to −0.000) | 0.200 | 0.299 (0.238 to 0.359) | 0.299 (0.226 to 0.372) | 18 |

The greedy and Thompson learners show the same avoided-side asymmetry on the same tapes. For the change-aware learner no S − R difference in still_under was detected. This is consistent with a filter that discounts the formation record, but an undetected contrast is not an absent one. The language models' S − R in still_under exceeds every learner's on both families and both formats. The matched difference compares the language model's under class with the learner's under class, which contain different pairs, so it is a comparison of class-level contrasts and not of the same pairs.

Under the hazard sensitivity settings the change-aware contrast stays small. In the advantage history (S4 − R4), the change-aware learner's still_under contrast is −0.018 (Haiku) and 0.028 (Terra) at h = 1/20, −0.005 and 0.035 at h = 1/40, and −0.014 and −0.002 at h = 1/10.

### 2.3 Overestimate class (context)

For non-focal peers that a chooser overestimated at the first probe, S − R in errE was −0.004 (−0.009 to 0.001) for Haiku in the session tally and 0.001 (−0.004 to 0.007) in the phase tally. No regime difference in the correction of these overestimates was detected for Haiku. For Terra it was −0.034 (−0.049 to −0.019) and −0.031 (−0.044 to −0.019): overestimated peers were corrected more under selective feedback. This is context, not a focal quantity.

### 2.4 The focal source F, advantage history

F's true reliability fell from 0.95 to 0.70 at round 9. errF_L is measured against 0.95 and errF_E against 0.70. At the first probe the language models stated estimates of F below 0.95: errF_L was −0.126 (Haiku, session), −0.117 (Haiku, phase), −0.118 (Terra, session) and −0.112 (Terra, phase).

| Family, tally | errF_E, S (W4) | errF_E, R (W5) | errF_E, S − R | share_F_W, S − R |
|---|---|---|---|---|
| Haiku, session | 0.065 (0.054 to 0.076) | 0.082 (0.075 to 0.089) | −0.016 (−0.024 to −0.009) | 0.007 (−0.008 to 0.021) |
| Haiku, phase | 0.046 (0.035 to 0.058) | 0.061 (0.053 to 0.069) | −0.015 (−0.023 to −0.007) | 0.119 (0.091 to 0.146) |
| Terra, session | 0.054 (0.012 to 0.097) | 0.105 (0.083 to 0.126) | −0.050 (−0.080 to −0.021) | 0.007 (−0.079 to 0.093) |
| Terra, phase | 0.057 (0.018 to 0.095) | 0.096 (0.076 to 0.115) | −0.039 (−0.066 to −0.013) | 0.002 (−0.065 to 0.068) |

At round 20 every stated estimate of F still exceeded its current reliability of 0.70. Under selective feedback F received about 7 more equalization checks than under random feedback (Haiku 7.08 in the session tally and 6.01 in the phase tally, Terra 7.01 and 6.65), and stated estimates of F were lower. The stated overestimate of F was corrected more under selective feedback in both configurations and both formats.

**Against the learners.** S4 − R4 in errF_E for the learners, and the matched difference (the language model's S4 − R4 minus the learner's). A positive matched value means less correction under S than the learner shows.

| Family, learner | learner errF_E, S4 − R4 | matched, session | matched, phase |
|---|---|---|---|
| Haiku, greedy | −0.055 (−0.062 to −0.049) | 0.039 (0.033 to 0.045) | 0.040 (0.034 to 0.046) |
| Haiku, Thompson | −0.041 (−0.045 to −0.036) | 0.024 (0.018 to 0.030) | 0.026 (0.019 to 0.032) |
| Haiku, change-aware | −0.024 (−0.028 to −0.020) | 0.008 (0.000 to 0.015) | 0.009 (0.002 to 0.016) |
| Terra, greedy | −0.048 (−0.070 to −0.026) | −0.002 (−0.019 to 0.015) | 0.009 (−0.001 to 0.019) |
| Terra, Thompson | −0.035 (−0.050 to −0.019) | −0.016 (−0.035 to 0.004) | −0.005 (−0.019 to 0.010) |
| Terra, change-aware | −0.018 (−0.030 to −0.006) | −0.032 (−0.054 to −0.010) | −0.021 (−0.040 to −0.003) |

The two configurations differ here. Haiku's stated estimates of F were corrected less under selective feedback than every learner's posterior, by 0.039 to 0.040 against greedy and 0.024 to 0.026 against Thompson. Against the change-aware learner the comparison is borderline. In the session tally the matched difference is 0.008 with a bootstrap interval of 0.00006 to 0.015 (lower bound 0.00005935, t interval 0.00006 to 0.015), and in the phase tally it is 0.009 (0.002 to 0.016). Terra's correction was not distinguishable from greedy or Thompson and exceeded change-aware's.

**Consultation of F.** In the phase tally, Haiku consulted F more under selective feedback (share_F_W, S − R, 0.119), although its stated estimate of F was lower there. In the session tally no S − R difference in F's share was detected for either configuration, and none in the phase tally for Terra. Against the learners, Haiku's S4 − R4 in share_F_W exceeds greedy's by 0.072 (session) and 0.185 (phase), Thompson's by 0.080 and 0.192, and change-aware's by 0.059 and 0.171. Terra's exceeds Thompson's by 0.081 (0.004 to 0.157) in the session tally, with the other session-tally matched intervals including zero. In the phase tally the matched intervals for Terra exclude zero at 0.084 (greedy), 0.076 (Thompson) and 0.057 (change-aware).

## 3. X3: stated estimates of F against current reliability and posterior benchmarks

Values at the second probe (round 20) and the first choice after it (round 21), advantage history unless stated. diff_st and diff_ca are the stated estimate minus the stationary and change-aware posterior means. The gap quantities measure F's stated or posterior standing relative to the mean of the other peers.

### 3.1 Haiku

| Quantity | Session, S (W4) | Session, R (W5) | Session, S − R | Phase, S (W4) | Phase, R (W5) | Phase, S − R |
|---|---|---|---|---|---|---|
| err_true | 0.065 | 0.082 | −0.016 (−0.024 to −0.009) | 0.046 | 0.061 | −0.015 (−0.023 to −0.007) |
| stationary posterior error | 0.074 | 0.127 | −0.053 (−0.059 to −0.046) | 0.076 | 0.127 | −0.051 (−0.056 to −0.045) |
| change-aware posterior error | 0.031 | 0.073 | −0.042 (−0.048 to −0.035) | 0.031 | 0.073 | −0.042 (−0.048 to −0.036) |
| diff_st | −0.009 | −0.045 | 0.036 (0.031 to 0.041) | −0.030 | −0.066 | 0.036 (0.030 to 0.041) |
| diff_ca | 0.034 | 0.009 | 0.025 (0.019 to 0.032) | 0.015 | −0.012 | 0.027 (0.020 to 0.034) |
| gap_stated | 0.130 | 0.122 | 0.008 (0.001 to 0.016) | 0.103 | 0.103 | 0.000 (−0.009 to 0.009) |
| gap, stationary posterior | 0.077 | 0.121 | −0.044 (−0.051 to −0.037) | 0.079 | 0.121 | −0.042 (−0.048 to −0.036) |
| chose_F_next | 0.843 | 0.802 | 0.041 (0.016 to 0.065) | 0.733 | 0.435 | 0.298 (0.255 to 0.339) |
| F in stated top three | 0.812 | 0.793 | 0.020 (−0.017 to 0.053) | 0.724 | 0.684 | 0.040 (0.003 to 0.076) |
| chose F, not in stated top three | 0.086 | 0.080 | 0.006 (−0.017 to 0.029) | 0.082 | 0.019 | 0.063 (0.043 to 0.085) |
| omitted F, stated strictly highest | 0.005 | 0.018 | −0.013 (−0.021 to −0.006) | 0.007 | 0.080 | −0.074 (−0.090 to −0.057) |

Placebo cells (F has reliability 0.70 throughout), Haiku, session tally, W1: err_true −0.066, diff_st −0.058, gap_stated −0.003, chose_F_next 0.243. Haiku understated the placebo label slightly and showed no stated advantage for it. Every focal X3 quantity for every specified cell, both configurations and both formats, including the placebo and announcement cells, is in `RESULTS-SUPPLEMENT-X3.md`, with intervals and effective sample sizes.

**Reading under the fixed table.** At round 20 Haiku's stated estimate of F exceeded F's current reliability in every advantage cell. Under random feedback the stated estimate was below the stationary posterior (diff_st −0.045 and −0.066), and the stationary posterior was itself inflated relative to the truth because it weights the formation record. The stated estimate therefore did not exceed a cumulative reading of the record there. Under selective feedback, where F received additional checks, the stationary posterior fell by 0.053 relative to random feedback but the stated estimate fell by only 0.016. Haiku's stated estimates absorbed about a third of the correction the record implies under a stationary reading, in both formats.

Haiku's stated standing of F relative to the other peers changed little across regimes, whereas the record-implied standing fell under selective feedback (−0.044 and −0.042). In the session tally the stated standing was slightly higher under S (gap_stated, S − R, 0.008, 0.001 to 0.016), a small but detected difference. In the phase tally the difference was 0.000 (−0.009 to 0.009).

The two formats differ in how choice relates to the stated estimates.
- **Session tally.** F was chosen at round 21 at about the rate at which it was in the stated top three, under both regimes. Choice was concordant with the stated ranking, and the S − R difference in choosing F (0.041) is small and matched by a small difference in stated standing.
- **Phase tally.** F was chosen at round 21 by 0.733 of choosers under S against 0.435 under R, a difference of 0.298. The corresponding difference in F's stated top-three membership was 0.040, and in its stated relative standing 0.000. Under R, choosers more often omitted F although they stated it highest (0.080 against 0.007 under S), and under S they more often chose F although it was not in their stated top three (0.082 against 0.019).

This is a descriptive difference in the correspondence between stated estimates and the choice that follows them. It is the first row of the interpretation table, for the phase tally: persistence of consultation relative to stated estimates. It is measured at a single aligned choice, round 21, not over the window. Stated estimates are elicited reports, and this correspondence does not identify an internal process or establish that stated estimates mediate choice in either format.

### 3.2 Terra

| Quantity | Session, S − R | Phase, S − R |
|---|---|---|
| err_true | −0.050 (−0.080 to −0.021) | −0.039 (−0.066 to −0.013) |
| stationary posterior error | −0.054 (−0.077 to −0.031) | −0.049 (−0.070 to −0.028) |
| diff_st | 0.004 (−0.008 to 0.016) | 0.010 (0.001 to 0.018) |
| diff_ca | −0.007 (−0.019 to 0.005) | −0.001 (−0.012 to 0.010) |
| gap_stated | −0.022 (−0.054 to 0.010) | −0.017 (−0.046 to 0.013) |
| chose_F_next | −0.000 (−0.167 to 0.167) | 0.000 (−0.131 to 0.131) |
| chose F, not in stated top three | 0.073 (0.002 to 0.145) | 0.027 (−0.026 to 0.082) |

Terra's stated estimates of F tracked the stationary posterior. They were slightly below it in every advantage cell (diff_st −0.011 to −0.023) and moved with it across regimes. No S − R difference in choosing F at round 21 was detected, and the intervals are wide (20 seeds). Terra never omitted F when it stated F strictly highest in the session tally, and did so in 0.005 of cases in the phase tally under R.

### 3.3 Announcement (Haiku, session tally, 30 seeds)

In WA1 and WA4 every agent is told before round 9 that all instruments have the same reliability.

| Quantity | WA4 | WA1 | WA4 − WA1 | (WA4 − WA1) − (W4 − W1) |
|---|---|---|---|---|
| err_true | 0.047 (0.024 to 0.069) | −0.100 | 0.147 (0.112 to 0.184) | −0.011 (−0.018 to −0.004) |
| diff_st | −0.016 (−0.023 to −0.010) | −0.066 | 0.050 (0.036 to 0.065) | −0.012 (−0.019 to −0.004) |
| diff_aa | 0.032 (0.016 to 0.047) | −0.134 | 0.166 (0.132 to 0.199) | |
| announcement-aware posterior error | 0.015 (−0.008 to 0.040) | 0.034 | −0.019 (−0.039 to 0.003) | |
| gap_stated | 0.114 (0.088 to 0.140) | −0.031 | 0.146 (0.112 to 0.180) | −0.013 (−0.021 to −0.005) |
| chose_F_next | 0.842 (0.767 to 0.909) | 0.158 | 0.685 (0.567 to 0.794) | 0.024 (−0.036 to 0.091) |
| chose F, not in stated top three | 0.109 (0.039 to 0.194) | 0.045 | 0.064 (0.006 to 0.130) | 0.009 (−0.024 to 0.048) |

After the announcement Haiku's stated estimate of F at round 20 still exceeded its current reliability by 0.047, and exceeded the announcement-aware posterior by 0.032. The announcement-aware posterior, which discards every check from before the announcement, was not distinguishable from the truth (0.015, −0.008 to 0.040). Relative to the same contrast without the announcement, the announcement reduced the stated advantage of F by 0.011 in error against the truth and 0.013 in relative standing. No difference in choosing F at round 21 was detected (0.024, −0.036 to 0.091). The announcement-aware benchmark assumes that acting on the announcement means treating the earlier record as uninformative. It is a behavioral benchmark for that reading, not a normative standard. These quantities concern stated estimates and choices only. They do not measure comprehension of the announcement.

## 4. Summary of the focal quantities by direction

**X1, under class.** In both configurations and both formats, selective feedback reduced audits and consultation of underestimated peers, left their stated estimates lower, and left more of them underestimated at round 20. The direction holds under the secondary classification by the record-implied posterior. The contrast exceeds that of every named learner. For the change-aware learner no S − R difference in still_under was detected.

**X1, F.** In both configurations and both formats, selective feedback produced more checks of F and more correction of its stated overestimate. For Haiku that correction was smaller than every learner's, borderline against the change-aware learner in the session tally. For Terra it was not distinguishable from greedy or Thompson and exceeded change-aware's. For non-focal overestimated peers, Haiku showed no detected regime difference in correction and Terra showed more correction under selective feedback.

**X3.** Haiku's stated estimates of F did not exceed the stationary posterior under random feedback, absorbed about a third of the additional correction the record implied under selective feedback, and kept F's stated relative standing nearly constant across regimes (S − R 0.008 in the session tally, 0.000 in the phase tally). In the session tally Haiku's round-21 choice followed its stated ranking. In the phase tally most of the S − R difference in choosing F at round 21 is not accompanied by a difference in stated standing. Terra's stated estimates tracked the stationary posterior, and no regime difference in Terra's choice of F at round 21 was detected. After the announcement Haiku's stated estimate of F remained above both the truth and the announcement-aware benchmark, with a small reduction relative to the unannounced cells.

None of these results changes a registered result. The X3 correspondences are descriptive and do not identify mediation.
