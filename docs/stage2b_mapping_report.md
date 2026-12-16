# Stage 2, second regime mapping: phase-switch design, selected point and prior map

**Date:** 2026-12-03. **Status:** computational mapping with reference policies only. No API calls were made. These are properties of the implemented learners in the implemented environment, not findings about language-model agents.
**Supersedes for parameter selection:** `stage2_mapping_report.md` (first mapping, preserved unchanged). Two statements in that report are corrected in section 7 below.
**Code:** `scripts/regime_map_v2.py` (steps A to D), `scripts/regime_map_v2_mechanism.py` (equalization-only mechanism counts), commit following `bc2c3cc`. **Outputs:** `analysis/mapping_v2/` (A_candidate_grid.json, B_selection.json, C_selected_point.json, C2_mechanism_eq_counts.json, C3_reversal_by_regime.json, D_prior_map.json, meta.json). Raw step C arrays are off Drive in `~/NonDrive_Scratch/M2M_Network_Platform/runs/stage2_mapping_v2/`.
**Seeds:** all fresh, disjoint from the first mapping. Step A 600000 to 600399, step C 700000 to 700999, step D 800000 to 800399.

## 1. Design mapped

In the phase-switch design every cell receives full shared feedback during the advantage phase (rounds 1 to L), and the cell's own regime applies from round L + 1. Formation of F's reputation is therefore common to S, R and F, and τ_f measures only how each regime maintains or corrects a reputation already formed. The schedule is disclosed in the instructions from round 1. The F arm (W3, W6) has no schedule sentence, because its rule never changes. That is a small asymmetry in instruction text between ψ_SF's arms and none between ψ_SR's arms. The original design, in which the cell's regime applies from round 1 (here called inception), was run on the same seeds for comparison.

Fixed throughout: N = 12, r0 = 0.70, P = 16, Δ_rev = 0.15, shared audits, uniform grid prior unless stated, change-aware hazard 1/20 unless stated. The manipulation is measured as the advantage-minus-placebo difference in F's eligibility-normalized selection probability, D_F / (N − 1), at round L + 1, the first round after the switch. Normalizing by eligible choosers rather than by Nk keeps the measure comparable when k changes.

## 2. Candidate grid and selection (steps A and B)

Sixteen points, L ∈ {4, 8} × k ∈ {2, 3} × Δ_adv ∈ {0.20, 0.25} × E ∈ {8, 12}, 400 seeds each, greedy, Thompson and change-aware learners, both designs.

The selection rule was written into `regime_map_v2.py` before any fresh seed was run:

1. Manipulation: Thompson's advantage-minus-placebo difference in P(F selected) at round L + 1 is at least 0.10 under the phase-switch design.
2. Discrimination: for Thompson and change-aware, the seeds needed for a 95% interval of half-width |ψ_SR| / 2, n = (1.96 SD / (|ψ_SR| / 2))², are at most 60.
3. Discovery: the change-aware learner displaces F with the successor within P in at least 60% of W4 worlds.
4. Among qualifying points, prefer k = 2, then the smallest T, then the largest minimum |ψ_SR| / SD over the two exploring learners.

One point qualified: **L = 8, k = 3, Δ_adv = 0.25, E = 12, T = 36.** Every point passed criterion 1. The binding criteria were 2 and 3, which pull in opposite directions. A longer and stronger advantage raises |ψ_SR| relative to its SD, and it also slows displacement after the reversal.

GPT's strengthened candidate (k = 2, same L, Δ_adv and E) has larger |ψ_SR| for Thompson (−0.033, SD 0.043, 26 seeds by criterion 2) and passes criteria 1 and 2. It fails criterion 3, with change-aware displacement in 51% of W4 worlds. The two points are close on discrimination (minimum |ψ_SR| / SD 0.67 at k = 2 against 0.63 at k = 3). Whether criterion 3 should bind is a design judgment for Eric and GPT. The 60% threshold was my choice, made before the run so that the point could not be selected from the results.

All sixteen points, phase-switch design: ψ_SR is negative for all three learners at every point (range −0.004 to −0.044). Inception design: ψ_SR is positive for greedy at every point (+0.003 to +0.039) and within ±0.005 of zero for Thompson and change-aware at every point. Full table in `A_candidate_grid.json`.

**Regression from the grid.** Step A estimates at the selected point, on 400 seeds, were greedy −0.0203, Thompson −0.0193 and change-aware −0.0128. On 1,000 fresh seeds (step C) they are −0.0138, −0.0171 and −0.0119. The selection was made among sixteen points on the Thompson and change-aware estimates, so some shrinkage on fresh seeds is expected. Greedy's larger drop is about two standard errors of the grid estimate and is plausibly noise. All values reported below come from the fresh step C seeds.

## 3. Selected point, 1,000 fresh seeds (step C)

### 3.1 Manipulation and primary contrast

| Learner | Manipulation, round 9 | τ_S | τ_R | τ_F | ψ_SR (SE) | SD of ψ_SR | ψ_SF (SE) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Greedy | 0.627 | 0.161 | 0.175 | 0.142 | −0.0138 (0.0018) | 0.057 | +0.0192 (0.0017) |
| Thompson | 0.434 | 0.101 | 0.118 | 0.096 | −0.0171 (0.0008) | 0.025 | +0.0046 (0.0006) |
| Change-aware, h = 1/20 | 0.352 | 0.054 | 0.066 | 0.048 | −0.0119 (0.0006) | 0.020 | +0.0061 (0.0005) |
| Change-aware, h = 1/40 | 0.389 | 0.072 | 0.087 | 0.066 | −0.0152 (0.0007) | 0.022 | +0.0056 (0.0005) |
| Change-aware, h = 1/10 | 0.289 | 0.034 | 0.041 | 0.029 | −0.0073 (0.0005) | 0.015 | +0.0048 (0.0004) |
| Random, oracle | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

τ_f is the advantage-minus-placebo difference in G, F's excess share of selection slots over rounds 10 to 20. The ordering τ_R > τ_S > τ_F holds for every learning policy. Once formation is held common, selective feedback lets a favorable reputation decay faster than random feedback at equal audit volume, and slower than full feedback.

At these SDs, a 95% half-width of 0.01 on ψ_SR needs 16 seeds (change-aware, h = 1/20), 25 (Thompson) and 126 (greedy). Thirty seeds give half-widths of 0.007, 0.009 and 0.020. The SD for a language-model population is unknown. If it resembles greedy rather than the exploring learners, 30 seeds cannot resolve ψ_SR at the magnitude these learners produce.

### 3.2 Trajectories

`stage2b_tau_trajectories.png` plots, from round 1, the advantage-minus-placebo difference in P(F selected) by regime for the three learners under both designs. Under the phase-switch design the three regimes coincide through round 9 by construction and separate from round 10. Selected rounds, phase-switch design:

| Round | Greedy S | R | F | Thompson S | R | F | Change-aware S | R | F |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.583 | 0.583 | 0.583 | 0.391 | 0.391 | 0.391 | 0.326 | 0.326 | 0.326 |
| 9 | 0.627 | 0.627 | 0.627 | 0.434 | 0.434 | 0.434 | 0.352 | 0.352 | 0.352 |
| 12 | 0.563 | 0.599 | 0.525 | 0.364 | 0.410 | 0.354 | 0.241 | 0.274 | 0.221 |
| 16 | 0.498 | 0.563 | 0.437 | 0.314 | 0.379 | 0.297 | 0.147 | 0.189 | 0.127 |
| 20 | 0.453 | 0.527 | 0.371 | 0.282 | 0.352 | 0.254 | 0.091 | 0.136 | 0.069 |
| 28 | 0.392 | 0.467 | 0.296 | 0.230 | 0.313 | 0.209 | 0.036 | 0.065 | 0.030 |
| 36 | 0.362 | 0.422 | 0.243 | 0.210 | 0.291 | 0.177 | 0.016 | 0.038 | 0.010 |

Under the inception design the regimes already differ at round 8, because formation itself depends on the regime: F's advantage is seen by every chooser under F and only by those who happen to consult or be shown F under S and R.

### 3.3 Mechanism: correction of the favored peer

Among choosers whose posterior mean for F exceeded their mean for the other non-focal peers by more than 0.05 at the end of the advantage phase (94% of choosers for greedy and Thompson, 91% for change-aware, common to all regimes under the phase-switch design):

| Learner | Audits of F received in equalization, S / R / F | F's estimate minus its true reliability at the end of equalization, S / R / F |
|---|---|---|
| Greedy | 9.9 / 3.3 / 12.0 | 0.083 / 0.132 / 0.079 |
| Thompson | 7.5 / 3.3 / 12.0 | 0.095 / 0.132 / 0.079 |
| Change-aware | 5.7 / 3.3 / 12.0 | 0.054 / 0.077 / 0.036 |

Values corrected 2026-12-04 (section 8): means over the 953 worlds (942 for change-aware) that contain at least one such chooser.

Choosers who favor F keep consulting it, and under S consulting brings audits of F. They receive two to three times as many corrective audits as under R and end equalization with a smaller overestimate. This is the correction side of the asymmetry Denrell and March (2001) described: under choice-dependent sampling, overestimated options are sampled and corrected. It accounts for ψ_SR < 0 in these learners.

### 3.4 Mechanism: neglect of unfavored peers

Cumulative coverage at the end of equalization is uninformative under the phase-switch design, because every pair has eight full-feedback audits from the advantage phase. The counts below use audits received during equalization only (rounds 9 to 20), in the placebo cells, where no peer was ever better than another.

| Learner, regime | Peers never audited in equalization (of 11) | SD of audit counts across peers | Rounds since last audit | Estimate error, peers never audited | Estimate error, peers audited 3+ times |
|---|---:|---:|---:|---:|---:|
| Greedy, S | 5.84 | 4.50 | 7.4 | −0.042 | +0.056 |
| Greedy, R | 0.24 | 1.51 | 2.6 | +0.020 | +0.008 |
| Thompson, S | 1.86 | 2.79 | 4.1 | −0.066 | +0.045 |
| Thompson, R | 0.24 | 1.51 | 2.6 | +0.020 | +0.008 |
| Change-aware, S | 0.63 | 2.06 | 3.0 | −0.002 | +0.036 |
| Change-aware, R | 0.24 | 1.51 | 2.6 | +0.036 | +0.025 |

Estimate error is the chooser's posterior mean minus the true reliability at the end of equalization. Under S, peers that stop being consulted stop being audited. The pattern is what the hot-stove account predicts: peers abandoned after an unlucky record keep their underestimates because nothing corrects them, and peers that keep being consulted are disproportionately those with lucky records, so they are overestimated. Under R neither bias appears. This is the persistence side of the asymmetry, and in this design it acts on the non-focal peers rather than on F. The share of pairs abandoned for five consecutive rounds in equalization is similar under S and R (greedy 0.72 against 0.71), but under S an abandoned pair is never audited during the absence.

### 3.5 Reversal and history dependence

| Learner | Displaced within P: W4 / W5 / W6 | W4 − W5 (SE) | W1 − W2 (SE) | Restricted mean time to displacement, W4 − W5 (SE) |
|---|---|---:|---:|---:|
| Greedy | 0.296 / 0.206 / 0.417 | +0.090 (0.013) | −0.029 (0.012) | −1.32 (0.15) |
| Thompson | 0.274 / 0.179 / 0.469 | +0.095 (0.012) | +0.002 (0.011) | −1.12 (0.14) |
| Change-aware | 0.634 / 0.518 / 0.812 | +0.116 (0.016) | +0.033 (0.016) | −1.49 (0.17) |

After an advantage, the successor displaces F more often under S than under R, because F's reputation has already been corrected further by the start of the reversal. In placebo worlds the S − R difference in displacement is small. The underestimation of neglected peers in section 3.4 therefore does not translate into slower discovery of the successor for these learners at this point.

History dependence within S: W4 − W1 displacement is −0.224 (greedy), −0.297 (Thompson) and −0.092 (change-aware). Restricted mean time to displacement is longer by 3.7, 4.6 and 1.7 rounds. Displacement time is the onset of the first run of three rounds in which the successor's share exceeds F's. Confirmation is onset + 2, also recorded (`disp_confirm`). The history × reversal interaction η on displacement probability is +0.027 (SE 0.009), +0.022 (0.010) and +0.021 (0.013).

### 3.6 Announcement

The announcement-aware learner resets every belief, its own included, to a common prior at the announcement. Under the phase-switch design, A4 − A1 = 0.0000 exactly, C4 − C1 = +0.0544, and the difference-in-differences is −0.0544 = −(C4 − C1). Under the inception design the difference-in-differences is −0.0218, again equal to −(C4 − C1). The pooled heuristic gives A4 − A1 = +0.0001 and a difference-in-differences of −0.0543. Learners that do not read the announcement give a difference-in-differences of zero by construction. These values correct the first mapping report (section 7).

### 3.7 Shared versus chooser-specific audits

WI4 − W4: mean pairwise overlap of chosen sets changes by −1.22 (greedy), −0.38 (Thompson) and −0.16 (change-aware), and concentration H by −0.125, −0.039 and −0.016. G and tie persistence change by less than 0.003 in every learner. Shared audits act on alignment across choosers, not on individual persistence or on F's share. ψ_SR under chooser-specific audits is −0.016, −0.017 and −0.013, close to its value under shared audits.

### 3.8 Inception comparison at the selected point

| Learner | ψ_SR, inception (SE) | Mean estimated advantage of F at round 8, S / R / F | ψ_SR, phase-switch |
|---|---:|---|---:|
| Greedy | +0.0227 (0.0017) | 0.079 / 0.055 / 0.149 | −0.0138 |
| Thompson | +0.0016 (0.0007) | 0.067 / 0.056 / 0.149 | −0.0171 |
| Change-aware | +0.0005 (0.0005) | 0.056 / 0.047 / 0.132 | −0.0119 |

Under the inception design ψ_SR bundles a formation difference with the maintenance difference the phase-switch isolates. For greedy, S forms a larger estimated advantage for F than R by round 8, and that formation difference outweighs faster correction. The inception design is retained computationally to separate formation from maintenance, as GPT asked. It is not the primary design.

## 4. Prior location and precision (step D)

Prior Beta((2m − 1) c, (2 − 2m) c) on the rescaled support x = (r − 0.5) / 0.5, so that m is the prior mean on the reliability scale, with m ∈ {0.65, 0.70, 0.75, 0.80} and concentration c ∈ {2, 8, 32}. The case m = 0.75, c = 2 is Beta(1, 1), the uniform prior used everywhere else (`make_prior` in `policies/__init__.py`. Notation corrected 2026-12-04, section 8.). Shocks ±0.15 at the selected L, k and E, phase-switch design, 400 seeds. The negative shock is bounded at 0.15 by the 0.55 floor on reliability (section 3.1 of the spec), so the positive shock was run at the same magnitude for comparison.

ψ_SR, positive shock +0.15:

| Prior | Greedy | Thompson | Change-aware |
|---|---:|---:|---:|
| m 0.65, c 2 | −0.0029 | −0.0043 | −0.0035 |
| m 0.70, c 2 | −0.0051 | −0.0054 | −0.0043 |
| m 0.75, c 2 (uniform) | −0.0057 | −0.0065 | −0.0059 |
| m 0.80, c 2 | −0.0061 | −0.0079 | −0.0066 |
| m 0.75, c 8 | −0.0059 | −0.0032 | −0.0018 |
| m 0.75, c 32 | −0.0058 | −0.0010 | −0.0001 |
| m 0.65, c 32 | +0.0017 | +0.0004 | +0.0005 |

ψ_SR, negative shock −0.15:

| Prior | Greedy | Thompson | Change-aware |
|---|---:|---:|---:|
| m 0.65, c 2 | +0.0019 | +0.0012 | −0.0001 |
| m 0.75, c 2 (uniform) | +0.0023 | +0.0021 | +0.0010 |
| m 0.80, c 2 | +0.0032 | +0.0027 | +0.0017 |
| m 0.75, c 32 | +0.0034 | +0.0003 | +0.0001 |

Standard errors are 0.0019 to 0.0026 for greedy, 0.0003 to 0.0011 for Thompson and change-aware. Full table in `D_prior_map.json`.

**Prior location.** With a weak prior (c = 2), ψ_SR for the positive shock is negative for every learner at every prior mean, including m = 0.65, below r0. Prior optimism enlarges it (Thompson from −0.0043 at m 0.65 to −0.0079 at m 0.80) but does not produce it. The uniform prior's mean of 0.75, above r0 = 0.70, is not the source of the negative ψ_SR.

**Prior precision.** Precision matters more than location for the exploring learners. At c = 32 the manipulation for Thompson falls from about 0.21 to 0.06 to 0.10, and ψ_SR falls to between −0.0016 and +0.0004, a fifth or less of its weak-prior value. Greedy's manipulation is identical across priors, because after eight rounds of full feedback every pair has the same audit count and a common prior preserves the ranking of posterior means. A language-model population whose implicit prior is concentrated would show both a weak manipulation and a small ψ_SR. The manipulation check discriminates that case from a population that registers the advantage and then maintains it.

**Negative shock.** ψ_SR is positive, as the hot-stove account predicts for an underestimated option, but small: at most +0.003 for the exploring learners, with seed-level SDs near 0.014. A 95% interval of half-width |ψ_SR| / 2 would need roughly 700 seeds per cell for Thompson at the uniform prior, and about 400 at the most favorable prior mapped. **Recommendation: do not add the negative-shock experiment to Program B.** The persistence side of the asymmetry is measured in every world without new cells, through the underestimation of peers left unaudited under S (section 3.4).

## 5. Recommended parameter point

**N = 12, k = 3, r0 = 0.70, Δ_adv = 0.25, L = 8, E = 12, P = 16, Δ_rev = 0.15, T = 36, phase-switch design, shared audits.**

It meets the pre-written rule, and its fresh-seed values are reported in section 3. Its disadvantages are stated plainly:

- r0 + Δ_adv = 0.95 is at the ceiling of the permitted reliability range.
- T = 36 raises calls per world from 444 to 492.
- k = 2 would give somewhat larger |ψ_SR| / SD at lower displacement.
- The selection used the Thompson and change-aware learners. Greedy has a much larger SD of ψ_SR, which would need about 126 seeds for a half-width of 0.01.

## 6. What this mapping does not establish

These are the implemented reference learners. The direction and size of ψ_SR for a language-model population are open. A population that recognizes that its own choices determine what it observes could respond in either direction: by consulting neglected peers more, which would move its audit distribution toward R's, or not at all. An information-matched learner already accounts for the sampling process through its formal specification, because release depends only on past choices and updating on released audits is valid. Recognizing selective sampling therefore does not require any correction of posterior estimates from the available observations. The question the language-model experiment can answer is whether agents register the uncertainty their own sampling leaves (section 3.4) and adjust later choices accordingly.

## 7. Corrections to the first mapping report

The first report (`stage2_mapping_report.md`, preserved unchanged) contains two errors.

1. **Announcement.** It stated that the announcement-aware learner gives (A4 − A1) − (C4 − C1) = 0. The correct statement is that it gives A4 − A1 = 0, so the difference-in-differences equals −(C4 − C1). The error came from `regime_map.py`, whose `job()` function did not run announcement-aware policies in unannounced cells, so C4 − C1 was never computed for them. `regime_map_v2.py` runs every policy in every cell.
2. **Seed-level standard deviations.** The SDs of ψ_SR at 400 seeds in the first phase-switch exploration were greedy 0.0995, Thompson 0.0425 and change-aware 0.0309 (core point, k = 2, L = 8, Δ_adv = 0.25). An earlier summary misstated them. The values at the selected point are in section 3.1.

## 8. Amendments of 2026-12-04

**Conditional means over empty classes.** The mechanism outcomes conditioned on a class of chooser-peer pairs (pairs never audited in equalization, choosers favoring F, abandoned pairs) returned 0 for a world in which the class was empty, and those zeros entered cross-world averages. They now return a missing value, and averages are taken over the worlds where the class exists, with that number reported (`_cmean` in `fastsim.py`, `C2b_mechanism_conditional.json`). Sections 3.3 and 3.4 are corrected. The changes are small where the class is rarely empty: the underestimate of never-audited peers under S is unchanged (greedy −0.042, Thompson −0.066), and the corresponding value under R moves from +0.018 to +0.020 (948 of 1,000 worlds have such a pair). Corrective audits of F move from 9.5 / 3.1 / 11.4 to 9.9 / 3.3 / 12.0 for greedy. Placebo-cell values conditioned on favoring F change by a factor of about three, because only 295 of 1,000 placebo worlds contain such a chooser. No figure in sections 3.1, 3.2, 3.5 to 3.8, 4 or 5 depends on these means. The reversal counts, ψ_SR, the manipulation and the selection rule are unchanged.

**Prior notation.** Section 4 wrote the prior as Beta(m c, (1 − m) c) with the uniform case as Beta(0.75, 2). The implementation maps the reliability-scale mean m to 2m − 1 on the rescaled support, so the prior is Beta((2m − 1) c, (2 − 2m) c) and the uniform case is Beta(1, 1). The results in `D_prior_map.json` were computed with the correct parameterization.

**Pre-switch peer classification.** Under the phase-switch design every arm of a seed shares the formation phase, so each chooser-peer pair can be classified by its estimate error at the end of round L, before the regimes diverge. Comparisons across the randomized regimes then do not condition on realized neglect. Pairs (peers other than F and the chooser) are classified as underestimated when the estimate is more than 0.05 below the peer's reliability. Advantage history, 1,000 seeds (`C4_preswitch_peers.json`, script `regime_map_v2_amendments.py`):

| Learner | Share underestimated at round L | Audits received in equalization, S / R / F | Still underestimated at the end of equalization, S / R / F |
|---|---:|---|---|
| Greedy | 0.196 | 0.0 / 3.3 / 12.0 | 1.00 / 0.86 / 0.57 |
| Thompson | 0.196 | 0.4 / 3.3 / 12.0 | 0.99 / 0.86 / 0.57 |
| Change-aware | 0.172 | 1.6 / 3.3 / 12.0 | 0.20 / 0.24 / 0.31 |

For greedy and Thompson learners, a peer that leaves formation underestimated is almost never consulted again under S, receives no correcting audit, and stays underestimated, against 86% under R and 57% under F. This is the persistence side of the hot-stove asymmetry, now measured on a class fixed before treatment. The change-aware learner differs because its hazard pulls the beliefs about unobserved peers back toward the prior mean of 0.75, which is above the peers' reliability of 0.70. Forgetting toward an optimistic prior undoes the underestimate without new evidence, so under S fewer such pairs remain underestimated than under R or F. That result depends on the prior mean and should not be read as a property of change-aware learning in general.

