# josse-llm-effort

Experiments on estimating logged software effort (in seconds) on the JOSSE dataset by
fusing a deterministic estimator (ATLM + k-nearest-neighbour retrieval) with a single
in-context LLM call, under a past-only protocol: every exemplar and every regression fit
for a task uses only issues created before that task.

## Contents

- `src/`: all scripts, run from the repository root.
  - `build_dataset.py`, `embed.py`, `split.py`: build the working set from JOSSE, embed issue
    text (`sentence-transformers/all-MiniLM-L6-v2`) and draw the evaluation and calibration
    samples (seeds 42 and 43, 2,500 tasks each).
  - `pipeline.py`: deterministic branch (ATLM, k-NN, recency-weighted retrieval).
  - `run_llm.py`, `probe_providers.py`, `run_three_model.py`, `run_cross_provider.py`,
    `run_extra.py`: LLM calls (DeepSeek, OpenAI, Anthropic, Google), with checkpoint and resume.
  - `fusion.py`: weighted geometric fusion; `w` and `c` fitted by leave-one-out on the
    calibration sample.
  - `step3_metrics.py`, `revision_numbers.py`, `extra_metrics.py`, `paired_llm.py`,
    `subsample_power.py`, `w_stability.py`, `det_sensitivity.py`, `section6_numbers.py`, `error_correlation.py`,
    `stratified_coldstart.py`, `prompt_sensitivity.py`, `tune_validation.py`,
    `diagnose_knn.py`: standardized accuracy, bootstrap and project-level intervals,
    sensitivity analyses.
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
