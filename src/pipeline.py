"""SPEC 00 Bước 1 — pipeline tối thiểu, nhánh deterministic.

Dựng: split -> retrieval (kNN) -> ATLM -> leakage check -> SA.
KHÔNG gọi LLM. Nhánh LLM và fusion thuộc Bước 2.

Nguồn chuẩn: model/MODEL.md §1-§3, data/DATA.md.
"""
import argparse
import collections
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import skew

import split as split_mod

SEED = 42          # numpy.random.default_rng(42).choice(21644, 400, replace=False)
SEED_VAL = 43      # validation: default_rng(43).choice(non_test, 400, replace=False)
N_TEST = 400
MIN_LEVEL = 10      # level < 10 lần trong pool -> (OTHER)
MIN_POOL = 30       # pool < 30 -> fallback median
TOP_K = 10          # top-10 exemplar


# ---------------------------------------------------------------- biến đổi
def pick_transform(x):
    """ATLM gốc: chọn log / sqrt / none sao cho |skewness| nhỏ nhất."""
    x = np.asarray(x, dtype=float)
    cands = {"none": x}
    if (x >= 0).all():
        cands["sqrt"] = np.sqrt(x)
        cands["log"] = np.log1p(x)
    best, bs = "none", abs(skew(x)) if len(x) > 2 else 0.0
    for name, v in cands.items():
        if name == "none":
            continue
        s = abs(skew(v)) if len(v) > 2 else 0.0
        if s < bs:
            best, bs = name, s
    return best


def apply_tf(name, x):
    x = np.asarray(x, dtype=float)
    return {"none": x, "sqrt": np.sqrt(np.clip(x, 0, None)),
            "log": np.log1p(np.clip(x, 0, None))}[name]


def invert_tf(name, y):
    y = np.asarray(y, dtype=float)
    if name == "none":
        return y
    if name == "sqrt":
        return np.clip(y, 0, None) ** 2
    return np.expm1(np.clip(y, 0, 50))


# ---------------------------------------------------------------- metric
def sa(pred, true, rng, n_runs=1000):
    """Standardized Accuracy: 1 - MAR_pred / MAR_random (Shepperd & MacDonell)."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    mar = np.mean(np.abs(pred - true))
    n = len(true)
    tot = 0.0
    for _ in range(n_runs):
        guess = true[rng.integers(0, n, n)]
        tot += np.mean(np.abs(guess - true))
    return 1.0 - mar / (tot / n_runs), mar, tot / n_runs


# ---------------------------------------------------------------- ATLM
def atlm_predict(pool_idx, t_idx, df, comps_list, proj_c, type_c, comp_c):
    """MỘT hồi quy tuyến tính bội với dummy variables, khớp trên pool past-only."""
    pool = df.iloc[pool_idx]
    y_raw = pool.effort_true.to_numpy(float)

    keep_p = {v for v, n in proj_c.items() if n >= MIN_LEVEL}
    keep_t = {v for v, n in type_c.items() if n >= MIN_LEVEL}
    keep_c = {v for v, n in comp_c.items() if n >= MIN_LEVEL}

    pl = sorted(keep_p)
    tl = sorted(keep_t)
    cl = sorted(keep_c)
    # ba cột (OTHER) RIÊNG BIỆT
    cols = (["p=" + v for v in pl] + ["project_(OTHER)"]
            + ["t=" + v for v in tl] + ["type_(OTHER)"]
            + ["c=" + v for v in cl] + ["component_(OTHER)"]
            + ["desc_len"])
    ci = {c: i for i, c in enumerate(cols)}

    def fill(X, r, project, itype, comps, dlen_tf):
        X[r, ci["project_(OTHER)" if project not in keep_p else "p=" + project]] = 1.0
        X[r, ci["type_(OTHER)" if itype not in keep_t else "t=" + itype]] = 1.0
        hit = False
        for c in comps:
            if c in keep_c:
                X[r, ci["c=" + c]] = 1.0      # multi-hot
                hit = True
        if not hit:
            X[r, ci["component_(OTHER)"]] = 1.0
        X[r, ci["desc_len"]] = dlen_tf

    # biến đổi ước lượng TRÊN POOL
    tf_y = pick_transform(y_raw)
    dl_pool = pool.desc_len.to_numpy(float)
    tf_d = pick_transform(dl_pool)

    n = len(pool)
    X = np.zeros((n, len(cols) + 1), dtype=np.float64)
    X[:, -1] = 1.0                                   # intercept ở cột cuối
    dtf = apply_tf(tf_d, dl_pool)
    projects = pool.project.to_numpy()
    types = pool.issue_type.to_numpy()
    for r in range(n):
        fill(X, r, projects[r], types[r], comps_list[pool_idx[r]], dtf[r])

    yt = apply_tf(tf_y, y_raw)
    beta, *_ = np.linalg.lstsq(X, yt, rcond=None)

    row = df.iloc[t_idx]
    xt = np.zeros((1, len(cols) + 1))
    xt[0, -1] = 1.0
    fill(xt, 0, row.project, row.issue_type, comps_list[t_idx],
         apply_tf(tf_d, [row.desc_len])[0])
    pred = invert_tf(tf_y, xt @ beta)[0]
    return float(np.clip(pred, 1.0, None)), len(cols), tf_y, tf_d


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    # ĐÃ KHOÁ trên validation (seed 43) — xem src/tune_validation.py.
    # KHÔNG chỉnh theo kết quả test.
    ap.add_argument("--half-life", type=float, default=180.0,
                    help="nửa đời trọng số recency, đơn vị ngày (khoá: 180)")
    ap.add_argument("--split", choices=["test", "val"], default="test",
                    help="test = seed 42; val = seed 43 tren pool non-test")
    ap.add_argument("--n-eval", type=int, default=split_mod.N_EVAL_DEFAULT,
                    help="co mau moi tap (400 = lan chay goc; 2500 = SPEC 06)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--meta", default="data/step1_meta.json")
    args = ap.parse_args()
    if args.out is None:
        args.out = ("data/step1_deterministic.csv" if args.split == "test"
                    else "data/step1_deterministic_val.csv")

    df = pd.read_parquet("data/working_set.parquet")
    emb = np.load("data/embeddings.npy")
    assert len(df) == len(emb) == 21644, (len(df), len(emb))
    comps_list = df.components.tolist()
    ts = df.timestamp.to_numpy()

    # Split lay tu src/split.py — nguon su that DUY NHAT. Khong khai bao lai o day.
    eval_idx, excluded = split_mod.for_split(args.split, args.n_eval, len(df))
    test_idx = eval_idx
    print(f"Split '{args.split}': {len(eval_idx)} task; "
          f"pool = {(~excluded).sum():,} issue")

    # df đã sort theo timestamp -> pool của mỗi task là PREFIX của mảng pool
    nz = np.flatnonzero(~excluded)
    nz_ts = ts[nz]

    lam = np.log(2.0) / args.half_life
    viol_ex = viol_fit = 0
    n_fb = 0
    rows = []
    t0 = time.perf_counter()

    proj_c, type_c, comp_c = collections.Counter(), collections.Counter(), collections.Counter()
    ptr = 0  # số phần tử non-test đã đưa vào bộ đếm

    for rank, t in enumerate(test_idx):
        # mở rộng pool tới mọi non-test có timestamp < ts[t]
        while ptr < len(nz) and nz_ts[ptr] < ts[t]:
            j = nz[ptr]
            proj_c[df.project.iat[j]] += 1
            type_c[df.issue_type.iat[j]] += 1
            for c in comps_list[j]:
                comp_c[c] += 1
            ptr += 1
        pool_idx = nz[:ptr]

        # ---- leakage check
        if len(pool_idx) and ts[pool_idx].max() >= ts[t]:
            viol_fit += 1

        eff = df.effort_true.to_numpy(float)
        if len(pool_idx) < MIN_POOL:
            n_fb += 1
            pred_atlm = float(np.median(eff[pool_idx])) if len(pool_idx) else float("nan")
            pred_knn = pred_atlm
            ncol, tfy, tfd, k_used = 0, "fallback", "fallback", 0
        else:
            pred_atlm, ncol, tfy, tfd = atlm_predict(
                pool_idx, t, df, comps_list, proj_c, type_c, comp_c)
            # ---- retrieval: cosine + trọng số recency (nửa đời args.half_life)
            simv = emb[pool_idx] @ emb[t]
            age = (ts[t] - ts[pool_idx]) / np.timedelta64(1, "D")
            score = simv * np.exp(-lam * age)
            k = min(TOP_K, len(pool_idx))
            top = pool_idx[np.argpartition(-score, k - 1)[:k]]
            if ts[top].max() >= ts[t]:
                viol_ex += 1
            pred_knn = float(np.median(eff[top]))
            k_used = k

        rows.append({"task_id": df.task_id.iat[t], "timestamp": ts[t],
                     "pool_n": len(pool_idx), "n_cols": ncol, "k": k_used,
                     "tf_y": tfy, "tf_desc": tfd,
                     "effort_true": eff[t], "pred_atlm": pred_atlm,
                     "pred_knn": pred_knn})
        if (rank + 1) % 100 == 0:
            print(f"  {rank+1}/{len(test_idx)}  ({time.perf_counter()-t0:.0f}s)")

    el = time.perf_counter() - t0
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)

    print(f"\nXong {len(out)} task trong {el:.0f}s ({el/len(out):.2f}s/task)")
    print(f"Ghi {args.out}")

    print("\n=== LEAKAGE CHECK ===")
    print(f"  vi pham (du lieu fit >= timestamp task) : {viol_fit}")
    print(f"  vi pham (exemplar   >= timestamp task) : {viol_ex}")
    print(f"  TONG VI PHAM                            : {viol_fit + viol_ex}")

    print("\n=== POOL / MO HINH ===")
    print(f"  pool  : min={out.pool_n.min():,} median={int(out.pool_n.median()):,} max={out.pool_n.max():,}")
    m = out[out.n_cols > 0]
    print(f"  so cot: min={m.n_cols.min()} median={int(m.n_cols.median())} max={m.n_cols.max()}")
    print(f"  fallback median (pool<{MIN_POOL}): {n_fb}")
    print(f"  bien doi target : {out.tf_y.value_counts().to_dict()}")
    print(f"  bien doi desc_len: {out.tf_desc.value_counts().to_dict()}")

    print(f"\n=== SA (n={len(out)}) ===")
    valid = out.dropna(subset=["pred_atlm", "pred_knn"])
    print(f"  task hop le: {len(valid)}")
    res = {}
    for col, lab in [("pred_atlm", "ATLM"), ("pred_knn", "kNN (top-10)")]:
        s, mar, mar0 = sa(valid[col], valid.effort_true, np.random.default_rng(SEED))
        res[lab] = s
        print(f"  {lab:14s} SA = {s:6.3f}   MAR = {mar:12,.0f}   MAR_rand = {mar0:12,.0f}")
    # baseline rolling median (tham chieu)
    s, mar, _ = sa(np.full(len(valid), np.median(valid.effort_true)),
                   valid.effort_true, np.random.default_rng(SEED))
    print(f"  {'(median hằng)':14s} SA = {s:6.3f}   MAR = {mar:12,.0f}")

    json.dump({"seed": SEED, "split": args.split, "n_eval": args.n_eval,
               "n_test": len(out), "half_life_days": args.half_life,
               "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
               "min_level": MIN_LEVEL, "min_pool": MIN_POOL, "top_k": TOP_K,
               "knn_aggregator": "median", "leakage_violations": viol_fit + viol_ex,
               "sa": res, "runtime_s": round(el, 1),
               "run_date": datetime.now().isoformat(timespec="seconds")},
              open(args.meta, "w"), indent=2)


if __name__ == "__main__":
    main()
