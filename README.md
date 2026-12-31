# josse-llm-effort

How much does a single LLM call add to a deterministic estimator of software effort?
This repository holds the code, prompts and per-task predictions of an experiment on
[JOSSE](https://doi.org/10.5281/zenodo.7022735), a dataset of Apache, JBoss and Spring
issues with logged effort in seconds.

A deterministic branch (ATLM and k-nearest-neighbour retrieval) is fused with one
in-context LLM call that reads the same ten retrieved issues. Under the creation-time
protocol, every exemplar and every regression fit for a task uses only issues created
before that task.

## Layout

```
josse_effort/
  config.py      repository root and .env
  dataset/       working set, embeddings, samples, work-log authors
  estimators/    ATLM, k-NN, retrieval settings, fusion
  llm/           provider clients, prompts and runs
  analysis/      metrics, intervals, sensitivity analyses, recall probe
data/            predictions, run metadata and computed metrics
```

| Files in `data/` | Content |
| --- | --- |
| `predictions_2500.csv`, `predictions_cal_2500.csv` | main run, evaluation and calibration samples (seeds 42 and 43) |
| `predictions_2500_<model>_<prompt>[_cal].csv` | additional models, no-exemplar runs, repeated run, recall probes |
| `predictions.csv`, `predictions_val*.csv` | initial 400-task samples |
| `available_det_{eval,cal}.csv` | deterministic branch on histories of known efforts |
| `run_meta_*.json` | model, settings, token counts and date of each run |
| other `*.json` | computed metrics |

## Setup

Python 3.13.

```
pip install -r requirements.txt
```

The stored predictions are enough to recompute the metrics. To rebuild the inputs,
place JOSSE under `data/raw/josse/` (`JOSSE_18092020.sqlite3` and the Jira exports in
`dataset_replication/raw_data/`) and run, from the repository root:

```
python -m josse_effort.dataset.build
python -m josse_effort.dataset.embed
python -m josse_effort.dataset.worklog
```

## Recomputing the results

These commands call no LLM.

| Result | Command |
| --- | --- |
| Accuracy of each estimator | `python -m josse_effort.analysis.metrics --predictions data/predictions_2500.csv --n-expected 2500 --fusion-meta data/fusion_meta_2500.json --out data/step3_metrics_2500.json` |
| Contribution of the LLM, project-level intervals, strata | `python -m josse_effort.analysis.intervals --predictions data/predictions_2500.csv --predictions-cal data/predictions_cal_2500.csv --n-expected 2500` |
| Other LLMs, repeated run, no exemplars | `python -m josse_effort.analysis.additional_runs` |
| Pairwise comparison of LLMs | `python -m josse_effort.analysis.paired_llm` |
| Resolution of 400-task samples | `python -m josse_effort.analysis.sample_size` |
| Stability of the fusion weight | `python -m josse_effort.analysis.weight_stability --predictions-cal data/predictions_cal_2500.csv --n-expected 2500 --out data/w_stability_2500.json` |
| Recall probe | `python -m josse_effort.analysis.recall_probe` |
| Settings of the deterministic branch * | `python -m josse_effort.analysis.deterministic_sensitivity adef` (also `b`, `c`) |
| Histories of known efforts * | `python -m josse_effort.estimators.deterministic_available` |
| Bot-logged and human-logged issues * | `python -m josse_effort.analysis.protocol_checks` |

\* needs the rebuilt inputs.

## Running the LLMs

Copy `.env.example` to `.env` and add the API keys. Runs are checkpointed and resume
where they stopped.

```
python -m josse_effort.llm.run_additional --provider OPENAI --prompt main --dry
python -m josse_effort.llm.run_additional --provider OPENAI --prompt main
```

LLM output is not deterministic even at temperature 0, so a new run gives predictions
that differ from the stored ones.

## Limits

- Issues are ordered by creation time. For 44% of the exemplars of the evaluation tasks,
  the final effort was not yet known when the task was created. The deterministic branch
  was refitted without them; the LLM calls were not rerun.
- In 65.7% of the issues every work-log entry was written by a bot (`githubbot`,
  `jira-bot`) at 600 seconds per event. Results are reported separately for these issues.
