# Stage 2 computational regime mapping

**Date:** 2026-12-03. **Specification:** `SHARED-BUILD-SPEC-RECONCILED-r2.md`, section 9, in the Paper 1 folder. **Status:** computational results for reference policies only. No language model was called, and nothing here is evidence about LLM behavior. The report was saved before any capability-gate or feasibility call, as section 9 requires.

**Outcome.** No parameter point meets the second criterion of the section 9 selection rule, that the reference policies span a range of ψ_SR. I therefore have not selected a primary point. At the provisional core, every reference learner that explores gives ψ_SR indistinguishable from zero, and the myopic greedy learner gives a small positive value. Section 9 classes a simulator that cannot separate the treatments as a design problem. Section 5 of this report sets out the design choices this raises for Eric and GPT.

## 1. What was run

**Code.** `scripts/regime_map.py` and `scripts/regime_map_interactions.py`, at the commit that adds this report. Both use `m2m.fastsim`, which runs the same tapes, release rule and policy code as the event-logged engine. Test 7 and the engine-equivalence check confirm that both paths make identical choices for the same seed.

**Policies.** Random, greedy on the posterior mean, Thompson sampling, change-aware Thompson with hazard h ∈ {1/40, 1/20, 1/10}, announcement-aware (common-prior reset at the announcement, h = 1/20), the pooled-announcement heuristic (labeled as a heuristic), and oracle. Learners use the uniform prior on the midpoint grid. The Beta(2, 2) sensitivity prior was run at the core for greedy, Thompson and change-aware with h = 1/20.

**Points.**

1. **Core** (N = 12, k = 3, r0 = 0.70, Δ_adv = 0.20, L = 4, E = 12, P = 16, Δ_rev = 0.15). Every cell in Program B, plus the mapping-only controls, at 1,000 seeds per cell.
2. **One-at-a-time sweep** over the section 9 grid, at 200 seeds. N ∈ {8, 12, 20}, k ∈ {1, 2, 3}, r0 ∈ {0.60, 0.70, 0.80}, Δ_adv ∈ {0.10, 0.20, 0.25}, L ∈ {2, 4, 8}, E ∈ {6, 12, 18}, P ∈ {12, 16, 24}, Δ_rev ∈ {0.05, 0.10, 0.15, 0.25}. r0 = 0.80 was inadmissible with Δ_adv = 0.20, because it would put a reliability above 0.95.
3. **Reversal-gap curve.** C1, C4, C1′ and C4′ at every Δ_rev, 200 seeds.
4. **Interaction follow-up.** L ∈ {4, 8} × k ∈ {1, 2, 3} × Δ_adv ∈ {0.20, 0.25} × E ∈ {6, 12} for C1 to C6, at 400 seeds. Its parameters were chosen because they raised ψ_SR in the one-at-a-time sweep. It is therefore a post hoc search, and its maximum is optimistic.

Run time was 34 minutes for steps 1 to 3 and 7 minutes for step 4 on one machine. Summary tables are `analysis/mapping/mapping_summary.csv` and `analysis/mapping/interactions.csv`. Per-world arrays are off Drive at `~/NonDrive_Scratch/M2M_Network_Platform/runs/stage2_mapping/`.

## 2. Results at the core point

Quantities are means over seeds, with standard errors in parentheses where they matter for inference. G is the focal agent's excess share of selections in the equalization window (section 8.3). The equal-allocation share is 1/12 = 0.083.

**Manipulation.** The advantage barely moves selection of F during the advantage phase. F's excess share in episodes 1 to 4 under the selective regime is 0.024 for greedy, 0.008 for Thompson and 0.007 for change-aware with h = 1/20, against 0.222 for the oracle. Within four episodes, a learner sampling 3 of 11 peers sees about one audit of F.

**Persistence and its dependence on the regime.**

| Policy | τ_S | τ_R | τ_F | ψ_SR (SE) | SD of ψ_SR across seeds | ψ_SF |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | 0.034 | 0.029 | 0.064 | 0.0049 (0.0012) | 0.039 | −0.030 |
| Thompson | 0.015 | 0.015 | 0.041 | 0.0002 (0.0005) | 0.015 | −0.026 |
| Change-aware, h = 1/40 | 0.012 | 0.012 | 0.031 | 0.0000 (0.0004) | 0.012 | −0.019 |
| Change-aware, h = 1/20 | 0.0095 | 0.0094 | 0.024 | 0.0001 (0.0003) | 0.010 | −0.015 |
| Change-aware, h = 1/10 | 0.0061 | 0.0062 | 0.016 | −0.0001 (0.0002) | 0.007 | −0.010 |

The Beta(2, 2) prior gives the same pattern: ψ_SR of 0.009 for greedy, 0.0008 for Thompson and 0.0005 for change-aware.

Two regularities hold for every learner. First, choice-dependent feedback adds little or no persistence relative to random feedback of the same volume. Second, full feedback produces more persistence than selective feedback, so ψ_SF is negative throughout. Under full feedback, every chooser sees every audit of F during the advantage phase. The belief in F's advantage is therefore formed across the whole population and takes longer to decay.

A candidate account of the null ψ_SR, which this mapping does not test directly: under S, a chooser that formed a high estimate of F keeps consulting F, keeps receiving F's audits, and so corrects the estimate once F's reliability falls back to r0. Choosers that did not consult F never formed the estimate. Selective feedback thus limits who learns of the advantage and speeds correction among those who did. Under R, audits of F arrive at the same rate regardless of choice. For learners that explore, these forces roughly cancel.

**Where the regime contrast does appear.** Comparing placebo cells C1 (S) and C2 (R) isolates the effect of the regime without any advantage. Greedy choosers under S have at least three audits for 5.55 of their 11 peers at the end of equalization, against 9.38 under R. That gap of 3.8 peers is the undersampling that Denrell and March (2001) describe. Concentration in the equalization window rises from 0.131 to 0.152. For Thompson the coverage gap is 1.0 peer and the concentration difference is 0.002. For change-aware with h = 1/20 they are 0.4 peers and 0.001. In this design, choice-dependent feedback acts mainly on whose record a chooser keeps, not on how long an earlier advantage persists.

**Shared versus chooser-specific audits.** Making audits chooser-specific (I4 against C4) lowers mean overlap between choosers' sets in the equalization window by 0.47 for greedy and 0.09 for Thompson. It lowers concentration by 0.048 and 0.009. Tie persistence does not change (differences of −0.003 and −0.001). This matches the section 8.7 reading that shared audits act on alignment across choosers, not on individual lock-in. The module separates its process cleanly in the reference learners.

**Announcement.** The announcement-aware policy gives (A4 − A1) − (C4 − C1) in G of exactly zero across seeds. Resetting every instrument to the common prior removes all trace of the advantage before the first window episode. The pooled heuristic also gives zero, with SD 0.002. The other policies ignore the announcement, so their contrast is zero by construction. The normative benchmark is therefore that an announcement removes persistence entirely. Any LLM persistence after the announcement is a departure from that benchmark.

**Reversal.** The successor displaces F within the 16 reversal episodes in 64% of C4 worlds for greedy, 59% for Thompson and 70% for change-aware with h = 1/20. History matters. The probability of displacement is lower after an advantage history than after a placebo history, by 0.084 (0.010) for greedy, 0.068 (0.009) for Thompson and 0.025 (0.008) for change-aware. Restricted mean time to displacement is longer after an advantage, at 7.8 against 6.4 episodes for greedy and 9.3 against 8.2 for Thompson. So the reference learners themselves show history dependence at common current reliability, and an LLM result of that kind would not by itself indicate something specific to LLMs (section 8.5). The history × reversal interaction η on displacement is near zero at every gap (largest 0.03, SE about 0.02, 200 seeds). The history effect therefore appears in levels, not in the response to the reversal.

**Selection rule (section 9).**

| Criterion | Status at the core |
|---|---|
| Advantage shifts early selection of F for greedy and Thompson | Weakly. 0.024 and 0.008 above equal share |
| Reference policies span a range of ψ_SR | Not met. From −0.0001 to 0.005 |
| Change-aware discovers the successor within P in most worlds | Met. 70% |
| Reversal regret distinguishable from simulation noise | Met. 0.058 for change-aware against 0.063 for random, SE 0.0002 |

## 3. The parameter sweep

No single-parameter change gives Thompson or change-aware a ψ_SR above 0.0022 in absolute value. For greedy, ψ_SR rises with a longer advantage phase (0.020 at L = 8, SE 0.004), fewer consultations (0.016 at k = 1), a shorter equalization (0.011 at E = 6) and a larger advantage (0.011 at Δ_adv = 0.25). It turns slightly negative at r0 = 0.60. N, P and Δ_rev leave it essentially unchanged. P and Δ_rev cannot affect G, which ends before the reversal. Longer advantage phases also strengthen the manipulation, with greedy's early excess share of F rising from 0.024 to 0.053 and Thompson's from 0.008 to 0.015 at L = 8.

The interaction search raises greedy's ψ_SR to 0.064 (SE 0.006, SD across seeds 0.113) at L = 8, k = 1, Δ_adv = 0.25, E = 6. There τ_S is 0.115 against 0.051 for τ_R, so selective feedback more than doubles persistence for this learner. Across all 24 combinations, Thompson and change-aware stay between 0.000 and 0.005. Because the search targeted the parameters that raised ψ_SR, the maximum overstates what an unselected point would give.

The reference policies therefore span a range of ψ_SR only at parameter points far from the core: one consultation per round, a doubled advantage phase and a short equalization. Even there the range comes entirely from the greedy learner.

## 4. Implications for precision and cost

At the core, the SD of the four-cell difference-in-differences ψ_SR across seeds is 0.010 to 0.015 for learners that explore and 0.039 for greedy. With n = (1.96 · SD / h)², a half-width of h = 0.005 needs 16 to 35 seeds at the smaller SDs and 234 at greedy's. Telling a population whose ψ_SR is about 0.005, greedy at the core, apart from zero would need roughly 1,000 seeds per cell. That is not feasible under Program B. At the follow-up point, ψ_SR of 0.06 against an SD of 0.11 could be estimated to a half-width of 0.03 with about 55 seeds per cell. LLM between-seed variance may differ from every reference value. Only feasibility can measure it.

## 5. Design decisions this raises

These belong to Eric and GPT. I have not changed r2.

1. **Keep the core and treat ψ_SR as a test against a near-zero benchmark.** Exploring learners predict ψ_SR ≈ 0 and τ_F > τ_S. A clearly positive LLM ψ_SR would be a departure from all of them in the direction of greedy, and that would be informative. A null would be consistent with exploring learners but would not distinguish them from the small greedy effect without far more seeds. The weak manipulation at L = 4 is a separate problem, because section 15 makes failure to register the advantage a reason to revise before interpreting persistence.
2. **Move the core toward the region where the regimes separate,** for example L = 8, Δ_adv = 0.25, E = 6 to 12, with k = 1 or 2. This strengthens the manipulation and widens the reference range. The costs: k = 1 changes the task to a single consultation per round, and one chooser's record then covers few peers. Longer L raises T and the cost per world unless P is shortened. The choice was found by a targeted search, so the reference values at the chosen point should be re-estimated on fresh seeds.
3. **Reconsider which S versus R contrast is primary.** The undersampling prediction of Denrell and March concerns coverage and the reputations of avoided options. In the reference learners it appears as a large regime main effect on coverage and concentration in the placebo cells, and the learners span a wide range on it (3.8 peers for greedy, 0.4 for change-aware). ψ_SR asks a narrower question, whether choice-dependent feedback prolongs a temporary advantage. The mapping indicates that, for Bayesian-style learners, it mostly does not. Making the regime main effect primary would change Paper 1's central question, from persistence of an advantage to the structure of sampling, and it needs a decision rather than an edit.
4. **Record the τ_F > τ_S result in the framing regardless.** Any manuscript text that expects full information to reduce lock-in conflicts with every reference learner here. Full feedback spreads knowledge of the advantage across the population and lengthens persistence.

Options 1 and 2 can be combined. One could keep the core for comparability and add one strengthened point to feasibility, but that raises feasibility cost within the $25 cap.

## 6. Limits of this mapping

The sweep varies one parameter at a time, plus one targeted interaction grid, so other combinations are unexplored. Sweep points use 200 or 400 seeds. Reference policies ignore popularity, so P4-S and P4-F reproduce C4 and C6 here and carry no computational prediction for the social module. The extra-feedback module (section 5) was not mapped. The exact dynamic program was solved only in its own small environment (3 peers, k = 1, T = 15). There, optimal planning raises total expected reward from 12.470 under greedy to 12.481, so the heuristics' shortfall from optimal is small in that setting. None of these limits bears on the main result, which holds across all three prior and hazard variants and every one-at-a-time point.
