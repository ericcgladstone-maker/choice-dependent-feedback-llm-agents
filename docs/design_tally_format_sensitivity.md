# Design: tally-format sensitivity on Claude Haiku 5.5

Status: design for review by Eric and GPT (decision log 10.26). Nothing is implemented or run. It is a feasibility sensitivity, separate from the primary design, and it changes no primary parameter.

## Question

Haiku's stated check counts are wrong in 3% to 20% of probe entries under selective feedback and 32% to 38% under random feedback. Terra's are never wrong on the same tape. The sensitivity asks two separate questions within one model family:
1. Does a more explicit presentation of the same record improve count comprehension?
2. If it does, does consultation behavior change?

If comprehension improves and behavior does not, counting difficulty does not explain Haiku's persistence. If behavior changes materially, the presentation of the record is a boundary condition on the main results.

## Current presentation

Each chooser sees one row per peer, and one for its own instrument. The row has one character per past round: 1 for a released success, 0 for a released failure, and . for no released check. Beside the row is a whole-session tally, successes over checks:

```
K7 11101111.1..0...1. (9/11)
```

The reliability probe after the switch asks for the number of checks from round L + 1 on. The current tally covers the whole session, so the agent must count the characters after position L itself. The gate showed that Haiku's errors concentrate in exactly this count ("checks from a given round on", 0.925 on the fresh draw). It also showed that Haiku sometimes rejects the printed whole-session tally in favor of its own wrong count.

## Proposed presentation (phase tallies)

The row is unchanged. The single tally is replaced by one tally per feedback phase, split at the switch round, with the round ranges stated:

```
K7 11101111.1..0...1. (rounds 1-8: 7 of 8 | rounds 9-18: 2 of 3)
```

Before the regime notice there is only one phase, and the tally reads `(rounds 1-7: 6 of 7)`. The own-instrument row gets the same treatment.

**Information equivalence.** Every number in the new tally is a function of the row the agent already sees, and the boundary round is already stated in the instructions (the notice gives the switch round). Nothing is added about other choosers, popularity, truths or reliabilities. No ordering changes: rows keep their per-chooser display order. Nothing ranks peers, marks a best record or recommends a choice.

**Alternatives considered and not proposed.**
- Rounds since the last check. This is derivable from the row too, but it directs attention to recency and so is closer to a cue than a presentation.
- Success rates as percentages. These invite comparison across peers with very different numbers of checks, and the rate is a transformation the agent does not currently receive.
- A tally from the switch round only, with no formation tally. This drops the whole-session total and so changes what is directly presented about formation.

## Runs

- **Model:** Claude Haiku 5.5, with every setting as in the four feasibility blocks.
- **Cells and seeds:** W1, W2, W4 and W5 at seeds 1001 to 1004, which are the existing feasibility tapes.
- **Prefixes:** new prefixes, because the format applies from round 1 and the formation views change. A duplicate branch is not needed.
- **Implementation:** a config field `tally_format` with values `session` (current) and `phase`. It enters the config hash, and so the run and prefix fingerprints. Old prefixes therefore can never be reused with the new format, and the cell labels and estimands stay the same.
- **Cost:** about $0.40 per block at measured Haiku prices, $1.60 in all. Phase tallies add about 15 tokens per row.

## Before the paid runs

1. **Contract.** Contract clarification 5 for Gemini gives the exact tally string. Gemini's auditor, if it checks view text against the record, needs the corresponding change. Claude's verifier recomputes views through `memory.render` and needs a check that the tally numbers equal the row's counts. Both checkers are run on mock and reference worlds in the new format before any paid world.
2. **Comprehension pre-check.** I recommend this, at about $0.14: rerun the gate's 200 reading and unchecked-versus-wrong items, with the reliability-probe count task, on Haiku under the new format. If counts do not improve on gate items, the behavioral blocks cannot answer question 2, and the $1.60 may be better spent elsewhere.

## Analysis

Each seed pairs the new-format block with the existing block on the same tape. The two blocks differ in format and in reply resampling, so the duplicate-branch SD (0.011 in G) is the reference for what resampling alone produces.

| Question | Outcome |
|---|---|
| Comprehension | Share of probe entries with the correct count of checks, by regime, at round L + E |
| Behavior | G, ψ_SR (registered and complementary), departure from F (`omit_any`, `first_omit`), exploration (`novel_share`, `novel_peers`), ΔC_S |
| Stated beliefs | Stated estimate for F at round L + E against the posterior on the same releases (shadow replay) |

Four seeds give a direction and a rough magnitude, not a test. All of this is descriptive feasibility evidence.
