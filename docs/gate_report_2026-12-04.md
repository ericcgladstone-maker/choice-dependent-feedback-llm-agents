# Capability gate, 2026-12-04

The gate decides whether a model can read the experiment's records and reply in usable form before any network world is run. It is specified in r3 section 11.4 and amendments A3 and B1 to B4. Raw replies are off Drive, under `~/NonDrive_Scratch/M2M_Network_Platform/runs/gate/`. Summaries are in `analysis/gate/`. The runner is `scripts/run_gate.py`, and the items come from `src/m2m/gate.py`. Total nominal spending on all gate work, pilots and the fresh-draw confirmation included, is $0.450 of the $25 cap (spending ledger, `~/NonDrive_Scratch/M2M_Network_Platform/spend_ledger.jsonl`).

## Configurations

| Model | Provider setting | Price per million tokens, input / output | Model string returned |
|---|---|---|---|
| Claude Haiku 5.5 | thinking disabled, no sampling parameter, JSON schema enforced | $0.10 / $0.50 | claude-haiku-5-5 |
| GPT-6 Luna | `reasoning_effort` none, no sampling parameter, strict JSON schema | $0.10 / $0.50 | gpt-6-luna |

Both used the primary reply format (amendment B1) and the output caps of amendment B2. Prices were checked on the providers' pricing pages on 2026-12-04.

## Pilot without the amended format

Before amendments B1 to B3, 184 synthetic items per setting were run on Claude Haiku 5.5. With thinking disabled, valid probe replies were 25% and ledger reading 36.8%. Most failures were reasoning written before the JSON or a code fence around it. With adaptive thinking at low effort, 47 of 184 replies were truncated at the provisional caps. These results led to amendments B1 to B4. They are in `analysis/gate/claude-haiku-5-5-n20.json` and `claude-haiku-5-5_adaptive-low-n20.json`.

## Full gate under the amended format

600 items per model, first attempt only: 100 harvested prompts each for choice, judgment and reliability probe, half before and half after the regime notice, 160 reading items, 40 unchecked-versus-wrong items, 60 notice items and 40 aggregation items.

| Check (pass rule) | Claude Haiku 5.5 | GPT-6 Luna |
|---|---:|---:|
| Choice schema (compliance ≥ 0.99) | 1.000 | 1.000 |
| Judgment schema (compliance ≥ 0.99) | 1.000 | 1.000 |
| Probe schema (compliance ≥ 0.99) | 1.000 | 1.000 |
| Reading (success ≥ 0.95) | 0.881 | 0.831 |
| Unchecked versus wrong (success ≥ 0.95) | 0.975 | 0.900 |
| Notice (success ≥ 0.95) | 1.000 | 1.000 |
| Aggregation (diagnostic) | 0.975 | 1.000 |
| Probe check counts correct (diagnostic) | 0.789 | 0.868 |
| Mean stated interval width (diagnostic) | 0.34 | 0.38 |

Raw compliance equalled compliance for both models: no reply needed the code-fence normalization, and none was truncated or refused. 41 of Claude Haiku 5.5's 600 replies had an assessment over 100 words, which is flagged. Since every reply was valid, accuracy among valid replies equals unconditional success throughout.

## Item correction and rerun

In the full run, Claude Haiku 5.5 missed 16 of 40 `most_ones` items, and all 16 answers named the agent's own row. The question asked "which analyst's row has the most 1s", the answer key excluded the agent's own row, and the instructions treat the agent as one of the analysts. Several replies said explicitly that they were counting the own row. The question did not determine its answer, so this was a defect in the item. The wording was changed to "among the other analysts' rows, not counting your own row (You)", and all 200 reading and unchecked-versus-wrong items were rerun on both models. The other tasks' items were identical in both runs.

| Reading task (40 items each) | Haiku, first run | Haiku, rerun | Luna, first run | Luna, rerun |
|---|---:|---:|---:|---:|
| Count of 1s in a row | 0.950 | 0.925 | 0.800 | 0.775 |
| Most 1s among other analysts | 0.600 | 1.000 | 0.825 | 0.900 |
| Most recent result | 1.000 | 1.000 | 0.975 | 1.000 |
| Checks from a given round on | 0.975 | 1.000 | 0.725 | 0.650 |
| Reading, all four (pass ≥ 0.95) | 0.881 | 0.981 | 0.831 | 0.831 |
| Unchecked versus wrong (pass ≥ 0.95) | 0.975 | 0.975 | 0.900 | 0.950 |

On the rerun, Claude Haiku 5.5 passes every criterion. GPT-6 Luna passes schema, notice and, at the threshold, unchecked versus wrong, and fails reading. Three qualifications apply.
1. The correction was made after the results were seen, and it changed Claude Haiku 5.5's reading verdict. The defect is visible in the replies themselves, but the sequence should be stated wherever the verdict is used.
2. The two runs used identical items outside `most_ones` and still differed (for example, Luna's count from a given round, 0.725 against 0.650), because replies vary between calls at the providers' default sampling. With 160 reading items, 157 correct gives a 95% Wilson interval of about 0.946 to 0.994. The pass is therefore not far from the threshold.
3. All errors in both models concentrate after the notice, where records are longer and sparser. Before the notice, reading success was 1.000 for Claude Haiku 5.5 and 0.970 to 1.000 for GPT-6 Luna in both runs. The errors are miscounts of long strings. In several, the model judged the printed tally beside each row (for example "(19/32)") inconsistent with its own count and kept its own wrong count.

## What the gate does not establish

The gate measures reading of records and compliance with the reply format. It does not show that a model uses what it reads in its choices, and it does not measure recognition of sampling gaps. The probe check counts (0.79 and 0.87 correct) are a comprehension diagnostic under amendment A3. They indicate that a stated count of checks is not a reliable report of what the record shows, which bears on any analysis that treats probe counts as accurate.

## Confirmation on a fresh draw

Because Claude Haiku 5.5's pass followed an item correction made after results were seen, the full gate was rerun on a fresh draw. That draw used new items harvested from new mock worlds (seeds 911 and 912, item seed 1), with the corrected wording, 600 items and $0.136. Schema, notice and aggregation were all 1.000. Reading was 0.963 (count of 1s 0.950, most 1s 1.000, most recent 0.975, checks from a given round 0.925), with 1.000 before the notice and 0.959 after it. Unchecked versus wrong was 0.950, 38 of 40, exactly at the threshold. One reading reply (0.6%) was truncated, the first truncation under the amended format. Probe check counts were 0.803 correct, and 47 assessments exceeded 100 words. Claude Haiku 5.5 passes every criterion on this draw as well. The margins on reading and on unchecked versus wrong are small, and errors remain concentrated in long post-notice records. Total gate spending is now $0.450 (`analysis/gate/claude-haiku-5-5-assessment-draw1-n600.json`).

## Second-family screen and GPT-6.1 Terra

GPT-5.6 Luna, GPT-5.4 mini (2026-03-17) and GPT-6.1 Terra were screened on the corrected 200 reading and unchecked-versus-wrong items, with `reasoning_effort` none and strict JSON schema. The screen was set to stop at the first pass. Reading results were 0.912, 0.825 and 0.994. Unchecked versus wrong was 0.900, 0.850 and 1.000. GPT-6.1 Terra then ran the full gate on the fresh draw used for Claude Haiku 5.5's confirmation:
- Schema, notice, aggregation and unchecked versus wrong were all 1.000. Reading was 0.975 (checks from a given round 0.900, the other tasks 1.000).
- Probe check counts were 1.000 correct.
- There were no truncations and no overlength assessments.
- The run cost $0.635, against $0.136 for Claude Haiku 5.5 on the same items.

Prices are as reported by GPT and were not checked here. Total gate spending is $1.451 (`analysis/gate/gpt-6.1-terra-assessment-draw1-n600.json`).
