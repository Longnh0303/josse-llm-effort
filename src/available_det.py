"""Nhanh tat dinh voi lich su chi gom issue da biet effort luc tao task.

Lich su chinh:      created_i < tau_q
Lich su o day:      created_i < tau_q  VA  available_i <= tau_q   (data/worklog.parquet)

Dem exemplar cua luot chinh vi pham dieu kien nay, roi chay lai ATLM + kNN tren
evaluation va calibration. KHONG goi LLM. Chay song song theo khuc.
Xuat data/available_det_{eval,cal}.csv, data/available_exposure.json.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import collections
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import pipeline as P
import split as split_mod

N_EVAL, K, HL = 2500, 10, 180.0
N_PROC = 14
_G = {}


def init():
    df = pd.read_parquet("data/working_set.parquet")
    wl = pd.read_parquet("data/worklog.parquet")
    assert (df.task_id.to_numpy() == wl.task_id.to_numpy()).all()
    _G.update(df=df, emb=np.load("data/embeddings.npy"), ts=df.timestamp.to_numpy(),
              av=wl.available.to_numpy(), rs=wl.resolved.to_numpy(),
              eff=df.effort_true.to_numpy(float), proj=df.project.to_numpy(),
              typ=df.issue_type.to_numpy(), comps=df.components.tolist())


def topk(pool, t):
    g = _G
    age = (g["ts"][t] - g["ts"][pool]) / np.timedelta64(1, "D")
    s = (g["emb"][pool] @ g["emb"][t]) * np.exp(-(np.log(2.0) / HL) * age)
    k = min(K, len(pool))
    return pool[np.argpartition(-s, k - 1)[:k]]


def one(t, nz, restrict):
    g = _G
    tq = g["ts"][t]
    pool = nz[g["ts"][nz] < tq]
    r = {"task_id": g["df"].task_id.iat[t], "pool_main": len(pool)}
    if len(pool) >= P.MIN_POOL:
        top = topk(pool, t)
        # NaT <= x la False -> chua dong bi tinh la chua biet
        r["ex_k"] = len(top)
        r["ex_not_available"] = int((~(g["av"][top] <= tq)).sum())
        r["ex_not_resolved"] = int((~(g["rs"][top] <= tq)).sum())
    pool_a = pool[g["av"][pool] <= tq]
    r["pool_avail"] = len(pool_a)
    if not restrict:
        pool_a = pool
    if len(pool_a) < P.MIN_POOL:
        m = float(np.median(g["eff"][pool_a])) if len(pool_a) else np.nan
        return {**r, "pred_atlm": m, "pred_knn": m, "fallback": 1}
    pc = collections.Counter(g["proj"][pool_a])
    tc = collections.Counter(g["typ"][pool_a])
    cc = collections.Counter(c for j in pool_a for c in g["comps"][j])
    top_a = topk(pool_a, t)
    assert g["ts"][top_a].max() < tq
    if restrict:
        assert (g["av"][pool_a] <= tq).all()
    r["pred_atlm"] = P.atlm_predict(pool_a, t, g["df"], g["comps"], pc, tc, cc)[0]
    r["pred_knn"] = float(np.median(g["eff"][top_a]))
    r["fallback"] = 0
    return r


def chunk(job):
    ts_, nz, restrict = job
    return [one(t, nz, restrict) for t in ts_]


def main():
    df = pd.read_parquet("data/working_set.parquet")
    exp = {}
    with ProcessPoolExecutor(N_PROC, initializer=init) as ex:
        for name, sp, base in [("eval", "test", "data/predictions_2500.csv"),
                               ("cal", "val", "data/predictions_cal_2500.csv")]:
            idx, excl = split_mod.for_split(sp, N_EVAL, len(df))
            nz = np.flatnonzero(~excl)
            b = pd.read_csv(base, keep_default_na=False, na_values=[""])
            assert list(df.task_id.iloc[idx]) == list(b.task_id)
            # kiem tra ma: khong gioi han pool phai tai lap luot chinh (60 task dan deu)
            chk = idx[::len(idx) // 60]
            got = pd.DataFrame(sum(ex.map(chunk, [(c, nz, False) for c in
                                                  np.array_split(chk, N_PROC)]), []))
            ref = b.set_index("task_id").loc[got.task_id]
            assert np.allclose(got.pred_atlm, ref.pred_atlm.astype(float), rtol=1e-7)
            assert np.array_equal(got.pred_knn, ref.pred_knn.astype(float))
            order = np.argsort(np.random.default_rng(0).random(len(idx)))   # chia deu tai
            res = sum(ex.map(chunk, [(idx[c], nz, True) for c in
                                     np.array_split(order, N_PROC * 4)]), [])
            d = pd.DataFrame(res).set_index("task_id").loc[b.task_id].reset_index()
            d["pred_det"] = np.sqrt(d.pred_atlm * d.pred_knn)
            d.to_csv(f"data/available_det_{name}.csv", index=False)
            m = d[d.ex_k.notna()]
            e = {"n_tasks": len(m), "n_exemplars": int(m.ex_k.sum()),
                 "share_exemplars_not_available": float(m.ex_not_available.sum() / m.ex_k.sum()),
                 "share_exemplars_not_resolved": float(m.ex_not_resolved.sum() / m.ex_k.sum()),
                 "share_tasks_ge1_not_available": float((m.ex_not_available > 0).mean()),
                 "share_tasks_ge1_not_resolved": float((m.ex_not_resolved > 0).mean()),
                 "share_pool_not_available": float(1 - (d.pool_avail / d.pool_main)[d.pool_main > 0].mean()),
                 "n_fallback": int(d.fallback.sum()), "n_no_pool": int(d.pred_atlm.isna().sum())}
            exp[name] = e
            print(name, json.dumps(e, indent=1), flush=True)
    json.dump(exp, open("data/available_exposure.json", "w"), indent=2)


if __name__ == "__main__":
    main()
