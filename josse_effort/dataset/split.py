"""Evaluation and calibration samples. Every script takes its split from here."""
import numpy as np

# Change neither the seeds nor the order of draws: all stored results depend on them.
SEED_EVAL = 42
SEED_CAL = 43
N_TOTAL = 21644
N_EVAL_DEFAULT = 400


def make_split(n_eval=N_EVAL_DEFAULT, n_total=N_TOTAL):
    """Return sorted (evaluation, calibration) indices of the time-ordered working set.

    The calibration sample is drawn from the complement of the evaluation sample, so
    changing `n_eval` changes both."""
    eval_idx = np.sort(np.random.default_rng(SEED_EVAL).choice(
        n_total, n_eval, replace=False))
    is_eval = np.zeros(n_total, bool)
    is_eval[eval_idx] = True
    non_eval = np.flatnonzero(~is_eval)
    cal_idx = np.sort(np.random.default_rng(SEED_CAL).choice(
        non_eval, n_eval, replace=False))
    return eval_idx, cal_idx


def masks(n_eval=N_EVAL_DEFAULT, n_total=N_TOTAL):
    """Return (evaluation indices, calibration indices, evaluation mask, calibration mask)."""
    eval_idx, cal_idx = make_split(n_eval, n_total)
    is_eval = np.zeros(n_total, bool)
    is_cal = np.zeros(n_total, bool)
    is_eval[eval_idx] = True
    is_cal[cal_idx] = True
    assert not (is_eval & is_cal).any(), "evaluation and calibration samples overlap"
    return eval_idx, cal_idx, is_eval, is_cal


def for_split(split, n_eval=N_EVAL_DEFAULT, n_total=N_TOTAL):
    """Return (target indices, mask of issues excluded from the candidate pool).

    "test": the pool is every issue outside the evaluation sample.
    "val":  the pool is every issue outside both samples."""
    ev, cal, is_ev, is_cal = masks(n_eval, n_total)
    if split == "test":
        return ev, is_ev
    if split == "val":
        return cal, (is_ev | is_cal)
    raise ValueError(f"unknown split: {split!r}")
