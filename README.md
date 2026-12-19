# Choice-dependent feedback and reliance on a formerly superior information source in language-model agents

Code and data for the study of that title by Eric Gladstone (ORCID 0000-0003-4393-050X).

The study placed twelve language-model agents, described to the models as analysts, in a repeated task in which each analyst chose three of the other eleven to consult in every round. In the advantage history, one analyst's instrument was more reliable than the others for eight rounds and then equal to them, without disclosure. In the no-advantage history, no instrument had an initial advantage. From round 21, a different instrument became more reliable in both histories. From round 9, accuracy checks were released either for the peers an analyst had consulted or for three peers drawn at random, at equal volume. This repository holds the experimental platform, the event logs of all language-model evaluation worlds, the reference-learner and analysis code, and the analysis outputs.

## Contents

- `src/m2m/`: the platform. It covers environment tapes, the world engine, prompts and reply validation, model adapters, the reference learners and the estimators.
- `scripts/`: entry points for running worlds, the evaluation analysis, the supplementary analyses and the figures.
- `tests/`: the test suite (`python3 -m pytest -q`).
- `analysis/`: analysis outputs. `analysis/evaluation/` holds the evaluation results, including `haiku_final157.json` (Claude Haiku 5.5, 157 seeds) and `terra_20.json` (GPT-6.1 Terra, 20 seeds), the supplementary analyses, and `final_data_manifest.json`, which records the SHA-256 of every evaluation event log. `analysis/manuscript_figures/` holds the series plotted in the figures.
- `data/event_logs/`: the 2,624 evaluation event logs, one per world, gzip-compressed. Each log records the world's environment tape, every model request and reply, reply validation, choices, stated estimates and feedback deliveries.
- `data/one_step_replay/`: the one-step replay analysis. `views.json` holds the prepared prompts, `calls.jsonl` and `results.json` the model replies, and `prepare_manifest.json` the preparation record.
- `data/spend_ledger_*.jsonl.gz`: per-call cost ledgers for the evaluation runs.
- `data/DATA-MANIFEST.json`: the SHA-256 of each deposited data file, computed over its uncompressed content. The event-log values can be compared with those in `analysis/evaluation/final_data_manifest.json`.
- `docs/`: design, feasibility and mapping reports written while the platform was developed.

Adapters for providers other than Anthropic and OpenAI are included and tested with mock transports. They were not used for any reported result.

## Requirements

Python 3.9 or later and NumPy. Running new worlds against model providers also needs the `anthropic` and `openai` packages and the provider's API key in the environment. The analyses of the deposited logs make no model calls.

## Reproducing the reported analyses

Decompress the event logs into a study directory:

```
mkdir -p study
cd data/event_logs
for f in $(find . -name '*.gz'); do mkdir -p "../../study/$(dirname "$f")"; gzip -dc "$f" > "../../study/${f%.gz}"; done
cd ../..
```

Then run the evaluation analysis for each model family:

```
PYTHONPATH=src python3 scripts/evaluation_analysis.py haiku study haiku_check.json --look 157
PYTHONPATH=src python3 scripts/evaluation_analysis.py terra study terra_check.json --look 20
```

The analysis computes each seed's outcomes from the logs, runs the reference learners on the same environment tapes, and writes the estimates, intervals and planned classifications. The results should match `analysis/evaluation/haiku_final157.json` and `analysis/evaluation/terra_20.json`. Each script in `scripts/` states its inputs and usage in its header. The supplementary analyses (`x1_x3_diagnostics.py`, `prior_sensitivity.py` and `review2_supplement.py`) and the figure scripts (`figure1_series.py`, `manuscript_figures.py`) take the same study directory. The one-step replay is analyzed from the deposited replies without new model calls:

```
PYTHONPATH=src python3 scripts/one_step_replay.py analyze data/one_step_replay
```

Its output should match `analysis/evaluation/replay_analysis.json`. The script's `prepare` and `run` modes rebuild the prompts and call the model again.

The post hoc analyses, specified after the main results, run from the deposited logs without model calls. Each states its questions, criteria and regression checks in its header:

```
PYTHONPATH=src python3 scripts/posthoc_reader_review.py analysis/posthoc_reader_review
python3 scripts/replay_t_sensitivity.py
PYTHONPATH=src python3 scripts/prespecified_unreported.py analysis/prespecified_unreported
PYTHONPATH=src python3 scripts/posthoc_learner_displacement.py analysis/posthoc_learner_displacement/learner_displacement.json
```

The last computes how often the successor displaced F in the reference learners, using the criterion applied to the language models. It refuses to write results unless its regression checks pass. `tests/test_learner_displacement.py` checks that the fast learner simulator and the event-log path give the same displacement indicator.

Some stored outputs record the absolute paths of the machine on which they were produced. The paths do not affect any result.

## Licenses

Code is released under the MIT License (`LICENSE`). Data and analysis outputs are released under the Creative Commons Attribution 4.0 International License (`LICENSE-DATA`).

## Citation

See `CITATION.cff`.
