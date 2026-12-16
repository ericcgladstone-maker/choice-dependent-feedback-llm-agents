# Feasibility report: Claude Haiku 5.5, four blocks (seeds 1001 to 1004)

Status: feasibility evidence, prepared 2026-12-04. It is not a test of the substantive hypotheses. Four seeds give rough between-seed variability and nothing more. Decision log 10.22 to 10.24.

## Design run

Each block contains the four primary contrast cells and one duplicate branch of W4. It does not contain all six main cells, because W3 and W6, under full feedback, are not run in feasibility.
- **Cells.** W1 (placebo history, selective feedback S), W2 (placebo, random fixed-volume feedback R), W4 (advantage, S) and W5 (advantage, R).
- **Shared audits.** All four cells use shared audit outcomes. Shared versus chooser-specific audits is a separate dimension (r3 section 6.3) and is not varied here.
- **Seeds.** Seeds 1001 to 1004 are reserved for feasibility and are never reused in evaluation.
- **Prefixes.** W4 and W5 branch from one advantage-history prefix, and W1 and W2 from one placebo-history prefix, on the same tape.
- **Settings.** The parameters are those of r3 section 3.2. The model is `claude-haiku-5-5` with thinking disabled, and the runner is `scripts/run_feasibility_block.py`.

## Verification

Both frozen checkers were run on all 28 worlds: 8 prefixes and 20 branches.
- **Claude's verifier** (tag `confirmation-frozen-8f8ef16`) passes every world.
- **Gemini's auditor v6.1** passes every world, with no errors and no warnings. v6.1 is v6 with three edits for contract clarification 4. Gemini's frozen v6 had reported two false errors and 12 warnings on seed 1001, none of them a defect in the data (decision log 10.22 and 10.23).

The verdict files are in `analysis/feasibility/`.

## Cost and response quality

| | Value |
|---|---|
| Cost per block | $0.479 to $0.483 |
| Cost per prefix | $0.026 to $0.027 |
| Cost per branch | $0.084 to $0.087 |
| Four blocks | $1.923 |
| Spending ledger, all stages | $3.38 of $25 |
| Wall-clock time per block | 12.8 to 13.7 minutes |
| Calls made (not reused from a prefix) | 8,449 |
| First-attempt validity, lowest world | 0.998 |
| Re-requests | 1, valid on the second attempt |
| Fallbacks | 0 |
| Truncations | 0 |
| Assessments over 100 words | 13.8% (flagged, not rejected) |
| Returned model string | `claude-haiku-5-5` in every call |

The planning figure was $0.25 per world. A branch costs about a third of that. Because there were no fallbacks, the system-level and valid-choice versions of every behavioral outcome coincide in these blocks.

## Primary interaction

G is the focal instrument's selection share above chance in the equalization window. ψ_SR = (G_W4 − G_W1) − (G_W5 − G_W2), with the two W4 branches averaged within the seed.

| Seed | ψ_SR (G) | History effect under S | History effect under R |
|---|---:|---:|---:|
| 1001 | 0.056 | 0.250 | 0.194 |
| 1002 | 0.037 | 0.208 | 0.172 |
| 1003 | 0.043 | 0.205 | 0.162 |
| 1004 | 0.004 | 0.239 | 0.235 |
| Mean (SD) | 0.035 (0.022) | 0.225 | 0.191 |

The history effect on G is large and similar across seeds. Under selective feedback it exceeds the effect under random fixed-volume feedback in every seed, by between 0.004 and 0.056. The between-seed SD of ψ_SR, 0.022, lies inside the reference learners' range (0.020 to 0.057).

**Sample size.** Under amendment B5, with h = 0.006:
- At the point SD, about 52 blocks per model family would be needed.
- At the conservative SD, the upper limit of a one-sided 80% interval with 3 degrees of freedom (0.038), about 156 blocks would be needed.
- An evaluation block without the duplicate branch would cost about $0.40 at measured prices, so these sizes come to about $21 and $62.

These figures are planning inputs and authorize nothing.

**Other outcomes.** ψ_SR for focal retention in the reversal phase (F_ret) was 0.069 (SD 0.023). For turnover in round L + 1 it was 0.052 (SD 0.124), much noisier than G.

## Duplicate branches

The two W4 branches share a formation phase and differ only in resampled replies after round L.

| Seed | G | Persistence | L + 1 turnover |
|---|---|---|---|
| 1001 | 0.222 / 0.222 | 0.987 / 0.985 | 0.833 / 0.667 |
| 1002 | 0.220 / 0.217 | 0.962 / 0.992 | 0.000 / 0.083 |
| 1003 | 0.192 / 0.222 | 0.924 / 0.899 | 0.250 / 0.417 |
| 1004 | 0.220 / 0.222 | 0.980 / 0.962 | 0.583 / 0.583 |

Resampling the replies moves G by 0.000 to 0.030. That is comparable to the spread of W4's G across seeds (0.207 to 0.222), so a single branch per cell carries noticeable within-seed noise. Turnover moves by up to 0.17 between duplicates.

## Reversal and the successor

**Successor consultation.** The successor's share of choices in the reversal phase equalled its share in the equalization phase in every one of the 20 branches, to within a few hundredths. Two examples:
- In seed 1002, the successor was in about 0.9 of choices both before and after it became the most reliable instrument.
- In seeds 1001 and 1003, it was in almost none of them, before or after.

**Displacement indicator.** Displacement occurred in seeds 1002 and 1004, but it reflects the successor's prior popularity, not a response to its improvement. As currently defined (C_S > C_F for three consecutive episodes), the indicator can be met by an instrument that was already popular. In these blocks it does not measure a response to the reversal.

**Exposure, statement and action**, across 220 choosers in the 20 branches (`scripts/successor_exposure.py`):
- **Exposure under S** depends on prior choices. 56% to 59% of choosers saw no released audit of the successor in the reversal phase. The rest saw it often, about 6 checks on average, because they were already consulting it.
- **Exposure under R** was universal: about 4.1 checks per chooser, 82% of them successes, against 70% for other peers.
- **Stated recognition** was rare. 7% of choosers named the successor in the end-of-session change probe. 83% reported that something had changed, and they named their own instrument (40%) or the focal instrument (21%) more often.
- **Action.** Consultation of the successor did not change at the reversal, in either regime.

Under S, a chooser who was not already consulting the successor got no evidence about it. Under R, the evidence arrived but was neither stated nor acted on. Four checks at 0.82 against 0.70 is weak evidence, though. Whether failing to respond departs from adequate updating requires the change-aware reference learner run on the same releases (A2 shadow replay). These data separate exposure, stated belief and action descriptively. They do not identify mediation.

## Measurement diagnostics

- **Stated 80% intervals** covered the truth in 86% to 98% of probe entries at round L + E.
- **Stated check counts** were wrong in 3% to 20% of entries under S and 32% to 38% under R, as in the gate.
- **The change probe** rarely names the successor even when a chooser consults it, so it is a weak measure of recognition.
- **Weighted judgment accuracy** was 0.65 to 0.92, from 24 elicitations per world.
