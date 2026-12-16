# Feasibility follow-up 2: placebo exchangeability, departure outcomes, reference validation, four Terra blocks

Status: feasibility evidence, prepared 2026-12-05 in response to GPT's second review (decision log 10.26). The primary estimand, two-sided inference, the parameters and the exclusion of feasibility seeds from evaluation are unchanged. The tally-format design is in `design_tally_format_sensitivity.md` and has not been run.

## 1. Placebo focal designation

**Exchangeability holds by design.** Four features of the tape and prompts make the placebo focal label inert through equalization:
- In `environment.make_tape`, the focal and successor indices come from their own random stream (`roles`), separate from the signal, audit, mask, code, order and policy streams.
- Under the placebo history the reliability schedule equals r0 for every instrument through round L + E. The successor changes only from round L + E + 1, after the window of G.
- No prompt refers to either role.
- The placebo world's trajectory through equalization therefore does not depend on which index carries the focal label, and the focal index is uniform on the N instruments, independently of that trajectory.

**The integral is exactly zero.** The selection shares C_j sum to 1 in every round. The average of C_j − 1/N over all N possible focal labels is therefore zero in every world, and E[G_P] = 0.

**Check.** The placebo cells were rerun for greedy, Thompson and change-aware learners with the roles stream redrawn. Focal or successor moved in 198 of 200 seeds, and signals and audits were regenerated under the new schedule. Every choice through round L + E was identical, and choices differed after the reversal, as they must. Over 1,000 seeds, mean G in W1 and W2 lies within 1.2 standard errors of zero for every learner (`scripts/placebo_exchangeability.py`, `analysis/feasibility/placebo_exchangeability.json`).

**Complementary estimator.** Integrating G_P over the placebo label gives zero, so the integrated estimator is ψ_A = G4 − G5. It has the same estimand as the registered ψ_SR = (G4 − G1) − (G5 − G2), because E[G2 − G1] = 0. It is not a Rao-Blackwell improvement, and it does not always gain precision. The placebo focal is the same agent index as the advantage focal, on the same tape, so G_P carries index-specific noise shared with G_A (for example, the focal index's code, row position and audit draws). The placebo cells then act as a paired control.

| 1,000 seeds, reference learners | SD of ψ_SR, registered | SD of ψ_A | Variance ratio |
|---|---:|---:|---:|
| Greedy | 0.057 | 0.050 | 0.77 |
| Thompson | 0.025 | 0.027 | 1.17 |
| Change-aware, h = 1/20 | 0.020 | 0.022 | 1.23 |

| Feasibility, original W4 branch | ψ_SR by seed | Mean (SD) | ψ_A by seed | Mean (SD) |
|---|---|---|---|---|
| Haiku 5.5 | 0.056, 0.038, 0.028, 0.003 | 0.031 (0.022) | 0.005, 0.018, −0.008, 0.005 | 0.005 (0.010) |
| GPT-6.1 Terra | −0.015, 0.058, 0.030, −0.030 | 0.011 (0.041) | 0.000, 0.035, 0.023, −0.003 | 0.014 (0.018) |

For both language-model families ψ_A has less than half the SD of ψ_SR. Part of that reduction comes from the ceiling, which compresses G4 − G5, so it cannot be carried over to a population that sits below the ceiling. Any estimator (G4 − G5) + β(G2 − G1) with β fixed in advance has the same estimand. The registered estimator is β = 1, ψ_A is β = 0, and the variance-minimizing β depends on Cov(G4 − G5, G2 − G1), which four seeds cannot estimate.

I recommend reporting ψ_A as a prespecified secondary estimator beside the registered ψ_SR, and not choosing β from these data. The registered estimator stays primary. A redesign would be cleaner: draw the placebo focal from a stream independent of the advantage focal. Integration would then be an exact Rao-Blackwell improvement. That is a design change for Eric and GPT to decide before evaluation.

## 2. Departure from established focal relationships

`analysis.departure_outcomes` (descriptive). The population is choosers other than F whose valid round-L choice included F. Round L is the last formation round, so the population is the same in every arm of a prefix. Over equalization the outcomes are:
- `omit_any`: whether the chooser ever omitted F
- `first_omit`: the round after the switch of the first omission (13 if never)
- `novel_peers` and `novel_share`: exploration through the remaining slots, measured as peers outside the round-L set

| Advantage history, by seed 1001 to 1004 | Population | Ever omitted F, S (W4) | Ever omitted F, R (W5) | Novel peers, S | Novel peers, R |
|---|---|---|---|---|---|
| Haiku 5.5 | 11, 11, 10, 10 | 0.00, 0.09, 0.10, 0.10 | 0.09, 0.45, 0.20, 0.30 | 0.91, 0.45, 1.18, 0.55 | 1.73, 1.64, 1.55, 2.45 |
| GPT-6.1 Terra | 11, 11, 11, 11 | 0.00, 0.27, 0.18, 0.18 | 0.00, 0.36, 0.36, 0.36 | 0.55, 0.82, 1.82, 1.55 | 1.27, 1.45, 1.64, 2.55 |

Departure from F is rare, and in both families it is at least as frequent under random feedback as under selective feedback in every seed (more frequent in seven of eight family-seeds, equal in one). Choosers under R also consulted more peers outside their round-L set in seven of eight family-seeds. This regime contrast is visible where G sits at the ceiling. It is consistent with the exposure account: under S, a chooser who keeps consulting F receives evidence about F and its current partners only, whereas under R audits of other peers arrive regardless. Under the placebo history, few choosers had F in their round-L set (0 to 8), so the departure population is too small there to be useful.

## 3. Reference-policy validation (U1)

`scripts/reference_policy_validation.py` recomputes the learners from r3 section 7 without importing `m2m.policies`. The checks ran on reference worlds produced by the production engine: W1, W2, W4 and W5 at seeds 31 to 39, with full diagnostics. Each policy had 15,552 choices, 15,552 judgments and 20,736 probe entries.

| Check | Greedy | Thompson | Change-aware 1/20 | Change-aware 1/10 |
|---|---|---|---|---|
| Choices recomputed exactly | 15,552 of 15,552 | 15,552 of 15,552 | 15,552 of 15,552 | 15,552 of 15,552 |
| Probe p, 80% interval | exact (≤ 7 × 10⁻¹⁶) | exact | exact | exact |
| Judgments (non-tied) | 15,161 of 15,161 | 15,144 of 15,144 | 15,238 of 15,238 | 15,238 of 15,238 |
| p_A | ≤ 1.3 × 10⁻¹⁵ | same | same | same |

Thompson and change-aware choices were recomputed from the independently computed posterior and the world's policy uniforms, which were regenerated from the seed. A first version instead compared choice frequencies with Monte Carlo probabilities (chi-square over probability bins). Its value flagged change-aware h = 1/20 on one seed set and h = 1/10 on another, because its assumptions of independent indicators and exact probabilities do not hold. It was replaced by the exact recomputation, which leaves no unexplained discrepancy.

Three things remain open:
- The probe's count of checks was not checked.
- The policy uniforms come from the production random streams, so their distribution rests on the U3 checks.
- I wrote both the production learners and this check, so the check is procedurally separate but not author-independent.

With those limits, U1 can be treated as closed for the posterior, choice, probe and judgment rules. A check by Gemini or GPT would remove the authorship limit.

## 4. GPT-6.1 Terra, seeds 1001 to 1004

**Verification.** Both frozen checkers pass all 28 worlds with no errors or warnings.

**Cost and response quality.**
- Blocks cost $2.103, $2.115, $2.111 and $2.116, $8.44 in all. Each took 13.1 to 13.8 minutes.
- Ledger: $11.82 of $25.
- 8,448 calls with first-attempt validity 1.000. There were no re-requests, fallbacks, truncations or overlength assessments, and every call returned `gpt-6.1-terra`.
- Stated check counts were wrong in 0 to 3 of 288 entries per branch (at most 1%), against 3% to 38% for Haiku.

**Primary outcome.** In the advantage cells, G ranged from 0.177 to 0.222, against Haiku's 0.192 to 0.222. ψ_SR by seed was −0.015, 0.058, 0.030 and −0.030 (mean 0.011, SD 0.041). At h = 0.006 this implies about 177 blocks per family at the point SD and 529 at the conservative SD, which is about $306 and $914 at $1.73 per block. ψ_A has SD 0.018, which implies about 36 and 106 blocks. Terra's ψ_SR SD is nearly twice Haiku's.

**Shadow replay** (on Terra's own histories):
- **Belief and choice in equalization.** The pattern is Haiku's. Under S in the advantage history, Terra's stated estimate for F at the end of equalization (0.75) is close to the posterior on its releases (0.72 to 0.78). It chose F in 97.5% of equalization rounds, against 95% for greedy, 67% for Thompson and 44% for change-aware.
- **ψ_SR on Terra's histories.** The exploring learners give negative values in three of four seeds, as they did on Haiku's.

**Reversal under R.**

| Seed | Terra | Greedy | Change-aware 1/20 | Haiku |
|---|---|---|---|---|
| 1001 | 0.09 to 0.18 | 0.00 to 0.14 | 0.21 to 0.33 | 0.00 to 0.00 |
| 1002 | 0.77 to 0.86 | 0.84 to 0.82 | 0.36 to 0.39 | 0.86 to 0.86 |
| 1003 | 0.00 to 0.00 | 0.00 to 0.00 | 0.25 to 0.24 | 0.00 to 0.00 |
| 1004 | 0.55 to 0.91 | 0.64 to 0.91 | 0.37 to 0.38 | 0.45 to 0.50 |

Each entry is the probability of selecting the successor, at the first and last reversal rounds. Terra and greedy are on Terra's histories, Haiku is on its own, and the histories differ between families. Terra rose by 0.14 on average, which tracks a greedy learner on the same releases (0.10). Haiku rose by 0.01. Under S, 56% of Terra's advantage-history choosers saw no successor audit, about the share for Haiku. Terra named the successor in 3% of change probes.

**Displacement.** The successor displaced F in 7 of 20 Terra branches (seeds 1002 and 1004), as in 7 of 20 Haiku branches. ΔC_S by cell mean: S|A 0.010, R|A 0.031, against Haiku's 0.002 and 0.004.

## 5. Where this leaves the comparison

Both families concentrate on F at or near the ceiling, and both choose like a greedy learner reading the same evidence. Their stated beliefs about F stay close to the posterior. Terra reads the record without counting errors and responds to successor evidence under R about as a greedy learner does, whereas Haiku hardly responds. Accurate reading therefore changes the response to new evidence in these data, but not the lock-in during equalization. This rests on four seeds per family, with seed-level SDs of ψ_SR near 0.02 and 0.04, and it is descriptive.

**Spending.** $11.82 of $25. The Haiku tally-format work as designed, with the pre-check, would add about $1.75.
