# josse-llm-effort

Experiments on estimating logged software effort (in seconds) on the JOSSE dataset by
fusing a deterministic estimator (ATLM + k-nearest-neighbour retrieval) with a single
in-context LLM call, under a creation-time protocol: every exemplar and every regression fit
for a task uses only issues created before that task.

Two limits of this setting are measured here:

- The protocol orders issues by creation time. 44% of the exemplars retrieved for the
  evaluation tasks did not have their final effort yet when the task was created.
  `available_det.py` refits the deterministic branch on issues whose effort was already
  known; the LLM calls were not rerun on that history.
- In 65.7% of the issues every work-log entry was written by a bot (`githubbot`,
  `jira-bot`), at 600 seconds per event. `worklog.py` flags them and `protocol_checks.py`
  reports both groups separately.

## Contents

- `src/`: all scripts, run from the repository root.
  - `build_dataset.py`, `embed.py`, `split.py`: build the working set from JOSSE, embed issue
    text (`sentence-transformers/all-MiniLM-L6-v2`) and draw the evaluation and calibration
    samples (seeds 42 and 43, 2,500 tasks each).
  - `worklog.py`: resolution date, last work-log date and work-log author of every issue.
  - `pipeline.py`, `available_det.py`: deterministic branch (ATLM, k-NN, recency-weighted retrieval).
  - `run_llm.py`, `probe_providers.py`, `run_three_model.py`, `run_cross_provider.py`,
    `run_extra.py`: LLM calls (DeepSeek, OpenAI, Anthropic, Google), with checkpoint and resume.
  - `fusion.py`: weighted geometric fusion; `w` and `c` fitted by leave-one-out on the
    calibration sample.
  - `step3_metrics.py`, `revision_numbers.py`, `extra_metrics.py`, `paired_llm.py`,
    `subsample_power.py`, `w_stability.py`, `det_sensitivity.py`, `section6_numbers.py`, `error_correlation.py`,
    `stratified_coldstart.py`, `prompt_sensitivity.py`, `tune_validation.py`,
    `diagnose_knn.py`, `protocol_checks.py`, `recall_multi.py`: standardized accuracy, bootstrap and project-level intervals,
    sensitivity analyses, and the recall probe (title and logged effort asked from the issue key)
    on DeepSeek, Claude and Gemini.
- `data/`: per-task predictions (`predictions_*.csv`), run metadata with model, token counts
  and dates (`run_meta_*.json`), and every computed metric (`*.json`).

## Reproducing

1. Download JOSSE and place it under `data/raw/josse/` (the scripts expect
   `JOSSE_18092020.sqlite3` and the raw Jira exports in `dataset_replication/raw_data/`).
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and fill in the API keys for the providers to be run.
4. Run the scripts in the order listed above. Metric scripts read the CSV files in `data/`
   and do not call any LLM, so the reported numbers can be recomputed without API access.

LLM outputs are not deterministic even at temperature 0; a rerun produces different
predictions from the ones stored here.
