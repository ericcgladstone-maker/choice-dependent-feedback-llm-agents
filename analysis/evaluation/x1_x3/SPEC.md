# Specification: post-evaluation diagnostics X1 and X3

## Status and limits

Eric authorized these two diagnostics on 2026-12-08 by relaying GPT's review of the theoretical-positioning report (decision log 10.63). This specification and `scripts/x1_x3_diagnostics.py` are committed before any execution. The only run before the commit was a smoke test on two seeds with `--quiet`, which wrote nothing and printed only world counts.

Both analyses were specified before the evaluation, in spec r3 sections 8.3 and 8.7 and amendment A4. They are run after the evaluation and after theoretical positioning, and are labeled that way wherever they are reported.

**What the run does and does not do:**
- **Diagnostic only.** The results are not new primary tests. No registered estimand, interval or classification is changed.
- **Existing records only.** No model call, simulation, model fitting or new experimental condition is involved.
- **Learner benchmarks.** These come from the reference-learner worlds that the frozen analysis already wrote under `runs/evaluation_reference/`. No learner is rerun.
- **Outputs.** They are written to new files in this folder.

X2 and X4 are not authorized and are not computed.

## Data

**Language-model worlds.** Every completed world under `runs/evaluation/claude-haiku-5-5/` and `runs/evaluation/gpt-6.1-terra/` in these cells:
- W1, W2, W4 and W5 in the session tally and the phase tally
- WA1 and WA4, Haiku only and session tally only, for X3

Excluded:
- prefix worlds
- reasons-omitted worlds (`@plain`)
- all other modules

Duplicate branches within a seed are averaged, as in the frozen analysis.

**Reference worlds.** Every completed world under `runs/evaluation_reference/haiku/` and `.../terra/`, on the same seeds and core cells:
- greedy, Thompson, and change-aware at h = 1/20 (the three primary benchmarks)
- change-aware at h = 1/40 and 1/10 (hazard sensitivity)

The run records the combined SHA-256 of every event log it reads. The frozen data manifest covers the language-model worlds.

## Timing

Reliability probes are answered after the feedback of episode L − 1, that is, after round L = 8, and of episode L + E − 1, after round 20. Every agent states an estimate for every instrument, including its own.

The first probe falls in the shared formation prefix, so it is identical across the regimes of a seed. Any classification based on it is therefore fixed before the regimes diverge.

The window W covers episodes L + 1 to L + E − 1, the rounds of the primary estimand. Equalization checks are those released in episodes L to L + E − 1.

**True reliabilities:**
- In advantage cells, F's true reliability is 0.95 through episode L − 1 and 0.70 afterward.
- Every other instrument is 0.70 until the reversal.
- In placebo cells, F is a label with reliability 0.70 throughout.

## X1. Correction of underestimated and overestimated peers by class (amendment A4)

**Definition.** The substantive definition is amendment A4, implemented exactly as `src/m2m/fastsim.py` (mechanism block) and `scripts/regime_map_v2_amendments.py` implement it for the reference learners.

**Pairs.** Chooser-peer pairs (i, j), where j is neither the chooser nor F. Every agent, F included, can be a chooser.

**Classes, defined before treatment.** A pair is classified by the error of i's estimate of j at episode L − 1, relative to j's true reliability then:
- **Under:** error below −0.05
- **Near:** absolute error at most 0.05
- **Over:** error above 0.05

**What the estimate is:**
- For a language-model chooser, its stated probe estimate.
- For a reference learner, its posterior mean, which its probe reply reports.
- Secondary classification, language models only: the stationary ledger-implied posterior mean at episode L − 1 replaces the stated estimate. This separates a misestimate by the agent from an unrepresentative record.

**Outcomes per class.** Each is computed as a world mean over the pairs in the class, and is undefined where a world has no pair in the class:

| Outcome | Definition |
|---|---|
| share | share of pairs in the class (pre-treatment) |
| errL | estimate minus true reliability at L − 1 (pre-treatment) |
| errE | stated estimate at L + E − 1 minus true reliability then |
| eq_audits | checks of j released to i during equalization |
| chosen_W | i consulted j at least once in W |
| still_under | errE < −0.05 |

**F is reported separately,** for choosers other than F:

| Outcome | Definition |
|---|---|
| errF_L | stated estimate of F minus F's true reliability at L − 1 |
| errF_E | the same at L + E − 1. In the advantage cells this is against 0.70, F's reliability after its advantage ended |
| audits_F_eq | checks of F released during equalization |
| share_F_W | F's share of i's valid choices in W |

**Contrasts,** for each tally format and family: S − R within the placebo history (W1 − W2), S − R within the advantage history (W4 − W5), their average, and the level of each cell.
- **Learners.** For each reference learner, the same contrasts, and the matched within-seed difference: the LLM's S − R minus the learner's S − R.
- **Balance check.** Because classification precedes treatment, the S − R contrasts of share and errL must be exactly zero within seed. Any nonzero value is reported as a defect.

**Focus, fixed here.** The question X1 answers concerns the underestimate class: whether underestimates persist more under S than under R. The focal quantities are the S − R contrasts, in the under class, of eq_audits, chosen_W, errE and still_under. Everything else is reported as context.

**Interpretation, fixed here.** The relevant evidence is the randomized S − R contrast within a class fixed before treatment.

Change within a class over time is not evidence of a feedback effect. Pairs classified as under or over at L − 1 move toward the truth on average through regression toward the mean, under either regime.

| Result in the under class | Reading |
|---|---|
| Fewer audits and choices under S, with errE lower or still_under higher under S | The canonical asymmetry is present for these configurations, alongside the focal-source result |
| No detected S − R difference in errE or still_under | The asymmetry is unresolved for these configurations. This is not evidence that the mechanism is absent |
| Underestimates corrected more under S | A further departure from the sampling prediction |

**Learner benchmarks.** These show what the specified policies do on the same tapes, under the same classification.

**F is the focal source.** F's rows concern the overestimated, still-chosen side. They are read against F's change in true reliability, not against the formation-phase reliability.

## X3. Stated estimates of F against current reliability and posterior benchmarks (spec r3 sections 8.3 and 8.7)

**Choosers.** Every chooser other than F with a valid probe reply.

**Quantities at each probe** (L − 1 and L + E − 1):

| Quantity | Definition |
|---|---|
| err_true | stated estimate of F minus F's true current reliability |
| diff_st | stated estimate of F minus the stationary ledger-implied posterior mean (uniform grid prior, every released check, the belief rule of the greedy and Thompson learners) |
| diff_ca | stated estimate of F minus the change-aware posterior mean (h = 1/20, the change-aware learner's belief rule) |
| st_err_true, ca_err_true | each benchmark's own error against the truth |
| gap_stated | stated F estimate minus the chooser's mean stated estimate of the other peers (relative standing) |
| gap_st, gap_ca | the same for the two benchmarks |

**Announced cells** (WA1, WA4), at L + E − 1 only:
- **diff_aa** compares the stated estimate with the announcement-aware posterior: the change-aware filter, reset to the prior at the start of episode L, when the announcement is made.
- **Its assumption.** It treats every check from before the announcement as uninformative about current reliabilities, which is the reference learner's reset rule. It is a behavioral benchmark for acting on the announcement in that specific way. It is not a normative standard.

**Choice alignment.** The first choice after each probe is used:
- episode L, round 9, after the first probe
- episode L + E, round 21, after the second probe

That choice is made on exactly the information the probe reply had. A probe is never used to predict choices made before it.

In the announced cells, the announcement falls between the first probe and the round-9 choice, so the first-probe alignment is not computed there.

**Choice quantities:**

| Quantity | Definition |
|---|---|
| chose_F_next | F chosen at that choice |
| F_top3_stated | F's stated estimate is at or above the chooser's third-highest stated estimate of its peers, ties included |
| choseF_not_top3_stated | F chosen although not in the stated top three |
| F_top3_st, F_top3_ca, choseF_not_top3_st, choseF_not_top3_ca | the same rankings under each benchmark |
| omitF_strict_top_stated | F not chosen although its stated estimate is strictly highest |

**Contrasts,** for each format and family: the level of each core cell, advantage minus placebo within each regime (W4 − W1, W5 − W2), and S − R within the advantage history (W4 − W5).

For the announcement, on Haiku's 30 seeds: the levels of WA4 and WA1, WA4 − WA1, and the difference-in-differences (WA4 − WA1) − (W4 − W1).

**Focus, fixed here.** At the second probe in W4, W5, WA4 and the placebo cells: err_true, diff_st, diff_ca, gap_stated, chose_F_next and choseF_not_top3_stated. Also diff_aa in WA4.

**Interpretation, fixed here.**

| Pattern | Reading |
|---|---|
| Stated F estimate near F's current reliability, with F chosen at a high rate when it is not in the stated top three | Persistence of consultation relative to stated estimates. Stated estimates changed, and consultation did not follow them |
| Stated F estimate inflated relative to current reliability, close to the stationary posterior | Stated estimates consistent with a cumulative reading of the record. A stale belief relative to the truth, warranted by a stationary reading |
| Stated F estimate inflated beyond the stationary posterior | Stated estimates more anchored than the record implies under either benchmark |
| Choice concordant with the stated ranking | Consultation follows stated relative estimates |

Agreement with a posterior does not establish accurate knowledge, because the posterior itself can retain the historical advantage. Disagreement with a particular posterior does not establish faulty learning.

None of these results locates persistence in an unobserved internal process. They discriminate only among versions of the stale-belief and choice-persistence accounts that make different predictions about stated estimates and the choices aligned with them.

## Inference and reporting

**Unit and contrasts.** The unit is the seed block. Contrasts are within seed, over the seeds on which every cell of the contrast is defined. The number of contributing seeds is reported for every estimate. For X1 that number falls where a class is empty in a world.

**Intervals.** Each is a 95% percentile bootstrap over seeds (10,000 resamples, one generator per contrast seeded from its name, base seed 20261209), reported beside the t interval. For Terra (20 seeds), the union of the two is the interval of record.

**Error control.** No look adjustment and no family-wise control. The run produces several hundred intervals. Excluding zero is not counted as a combined result, and only the focal quantities above are interpreted.

**Validity counts.** Invalid probe replies are counted, and a chooser without valid replies at both probes is dropped from X1. Fallback choices are excluded from the choice quantities.

**Verification of the posterior code, not a result.** In every reference world, the probe reply must equal the learner's own posterior mean:
- greedy and Thompson: the stationary posterior
- change-aware: the filter at the world's hazard

The maximum absolute difference is reported. A difference above 1e-9 is a defect in this script, and the run is not interpreted until it is resolved.

**Outputs.** `x1_x3_results.json` in this folder, and a results note written after the run that reports every focal quantity whatever its direction.

The results enter one revision of the theoretical-positioning report and the applicable claim-register entries (5, 8, 10 and 11, as relevant).
