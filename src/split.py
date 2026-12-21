"""Nguon su that DUY NHAT cho cach chia tap.

Truoc SPEC 06, `N_TEST = 400` bi nhan ban o 4 noi doc lap (pipeline.py,
run_llm.py, prompt_sensitivity.py, diagnose_knn.py). Sua thieu mot cho =
hai script sinh hai split khac nhau, va KHONG co gi bao loi.

Moi script phai import tu day. Khong khai bao lai seed hay co mau o noi khac.

Nguon chuan: model/MODEL.md §1, specs/06-scale-up.md.
"""
import numpy as np

SEED_EVAL = 42      # evaluation: default_rng(42).choice(N, n_eval, replace=False)
SEED_CAL = 43      # calibration: default_rng(43).choice(non_eval, n_eval, replace=False)
N_TOTAL = 21644   # data/working_set.parquet
N_EVAL_DEFAULT = 400     # lan chay goc; SPEC 06 nang len 2500


def make_split(n_eval=N_EVAL_DEFAULT, n_total=N_TOTAL):
    """Tra ve (eval_idx, cal_idx) da sort, tren frame DA SORT THEO timestamp.

    Giu nguyen dung ngu nghia cua ban goc trong pipeline.py: calibration rut tu
    phan bu cua evaluation, nen doi n_eval la doi CA HAI tap.
    """
    eval_idx = np.sort(np.random.default_rng(SEED_EVAL).choice(
        n_total, n_eval, replace=False))
    is_eval = np.zeros(n_total, bool)
    is_eval[eval_idx] = True
    non_eval = np.flatnonzero(~is_eval)
    cal_idx = np.sort(np.random.default_rng(SEED_CAL).choice(
        non_eval, n_eval, replace=False))
    return eval_idx, cal_idx


def masks(n_eval=N_EVAL_DEFAULT, n_total=N_TOTAL):
    """Tra ve (eval_idx, cal_idx, is_eval, is_cal) cho tien dung."""
    eval_idx, cal_idx = make_split(n_eval, n_total)
    is_eval = np.zeros(n_total, bool)
    is_cal = np.zeros(n_total, bool)
    is_eval[eval_idx] = True
    is_cal[cal_idx] = True
    assert not (is_eval & is_cal).any(), "evaluation dinh vao calibration!"
    return eval_idx, cal_idx, is_eval, is_cal


def for_split(split, n_eval=N_EVAL_DEFAULT, n_total=N_TOTAL):
    """(eval_idx_cua_split, excluded_mask) — excluded = KHONG duoc vao pool.

    split == "test" : pool = moi issue khong thuoc evaluation
    split == "val"  : pool = moi issue khong thuoc CA evaluation LAN calibration
    """
    ev, cal, is_ev, is_cal = masks(n_eval, n_total)
    if split == "test":
        return ev, is_ev
    if split == "val":
        return cal, (is_ev | is_cal)
    raise ValueError(f"split khong hop le: {split!r}")
