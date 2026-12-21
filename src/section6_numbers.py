"""SPEC 06 — moi con so cua §6 (Analysis) ma chua nam trong CSV phan tich nao.

Chi doc du lieu da co; KHONG goi LLM. Ghi figures/data_2500/section6_numbers.json.

Gom:
  1. cosine top-10 cua retrieval + nen cap ngau nhien (cau hinh DA KHOA: half-life 180)
  2. pho spread effort cua 10 exemplar (eval 2,500 va test 400)
  3. danh sach exemplar cua worked example BEAM-3826
  4. tuong quan loi: nhanh LLM co thap nhat o ca bon ma tran khong
  5. phan tang: thu hang bin, do lech giua hai tap (LLM va Ensemble)
  6. cold-start bin 0-5: SA cua LLM kem bootstrap CI, pool toan cuc cua cac task do
  7. compression: Q1/Q5 va tinh don dieu
  8. giam MAR tuong doi cua ensemble so voi ATLM, n=400 va n=2,500

    python src/section6_numbers.py
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from split import for_split  # noqa: E402

OUT = "figures/data_2500/section6_numbers.json"
HALF_LIFE = 180.0   # DA KHOA — xem model/MODEL.md §2
TOP_K = 10
N_BOOT = 2000


def top10(df, emb, ts, split, n_eval, half_life=HALF_LIFE):
    """Tra ve dict task_idx -> (chi so exemplar, cosine) theo dung cach cua pipeline."""
    ev, excl = for_split(split, n_eval, len(df))
    nz = np.flatnonzero(~excl)
    lam = np.log(2.0) / half_life
    out = {}
    for t in ev:
        pool = nz[ts[nz] < ts[t]]
        if len(pool) < 30:
            continue
        cos = emb[pool] @ emb[t]
        sc = cos * np.exp(-lam * ((ts[t] - ts[pool]) / np.timedelta64(1, "D")))
        k = min(TOP_K, len(pool))
        sel = np.argpartition(-sc, k - 1)[:k]
        out[int(t)] = (pool[sel], cos[sel])
    return out, ev


def spread_stats(res, eff):
    sp = np.array([eff[i].max() / max(eff[i].min(), 1e-9) for i, _ in res.values()])
    return {"n": int(len(sp)),
            "p25": float(np.percentile(sp, 25)), "p50": float(np.percentile(sp, 50)),
            "p75": float(np.percentile(sp, 75)),
            "share_above_10x": float(np.mean(sp > 10))}


def sa(pred, true, rng_seed=42, runs=1000):
    r = np.random.default_rng(rng_seed)
    n = len(true)
    m0 = np.mean([np.mean(np.abs(true[r.integers(0, n, n)] - true)) for _ in range(runs)])
    return 1.0 - np.mean(np.abs(pred - true)) / m0


def boot_sa(pred, true, seed=0):
    r = np.random.default_rng(seed)
    n = len(true)
    vals = np.empty(N_BOOT)
    for i in range(N_BOOT):
        ix = r.integers(0, n, n)
        t2, p2 = true[ix], pred[ix]
        mm = np.mean(np.abs(t2[r.integers(0, n, n)] - t2))
        vals[i] = 1.0 - np.mean(np.abs(p2 - t2)) / mm
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    df = pd.read_parquet("data/working_set.parquet")
    emb = np.load("data/embeddings.npy")
    ts = df.timestamp.to_numpy()
    eff = df.effort_true.to_numpy(float)
    out = {}

    # ---------- 1 + 2. retrieval: cosine va spread ----------
    r2500, _ = top10(df, emb, ts, "test", 2500)
    r400, _ = top10(df, emb, ts, "test", 400)
    cos2500 = np.concatenate([c for _, c in r2500.values()])
    cos400 = np.concatenate([c for _, c in r400.values()])
    r400_hl365, _ = top10(df, emb, ts, "test", 400, half_life=365.0)
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, len(df), 100000), rng.integers(0, len(df), 100000)
    keep = a != b
    bg = np.sum(emb[a[keep]] * emb[b[keep]], axis=1)
    out["retrieval_cosine"] = {
        "definition": "median of all top-10 cosines pooled over evaluated tasks; "
                      "top-10 ranked by cosine x 0.5^(days/180)",
        "eval_2500": float(np.median(cos2500)),
        "test_400": float(np.median(cos400)),
        "test_400_half_life_365": float(np.median(
            np.concatenate([c for _, c in r400_hl365.values()]))),
        "note": "ban truoc ghi 0.444 — chi tai lap duoc voi half_life=365, KHONG phai 180 da khoa",
        "random_pair_background_median": float(np.median(bg)),
        "random_pairs": int(keep.sum()), "random_seed": 0}
    out["exemplar_spread"] = {"eval_2500": spread_stats(r2500, eff),
                              "test_400": spread_stats(r400, eff)}

    # ---------- 3. BEAM-3826 ----------
    t = int(df.index[df.task_id == "BEAM-3826"][0])
    idx, cos = r2500[t]
    order = np.argsort(eff[idx])
    ex = [{"task_id": df.task_id.iat[j], "project": df.project.iat[j],
           "title": df.corpus.iat[j].split("\n", 1)[0].strip(),
           "effort": int(eff[j]), "cosine": float(c),
           "age_days": int((ts[t] - ts[j]) / np.timedelta64(1, "D"))}
          for j, c in zip(idx[order], cos[order])]
    e = eff[idx]
    out["beam_3826"] = {"effort_true": int(eff[t]),
                        "title": df.corpus.iat[t].split("\n", 1)[0].strip(),
                        "exemplars": ex, "median": float(np.median(e)),
                        "spread": float(e.max() / e.min()),
                        "mean_cosine": float(np.mean(cos)),
                        "n_same_project": int(sum(x["project"] == "BEAM" for x in ex))}

    # ---------- 4. tuong quan loi ----------
    corr = {}
    for lab, f, llm in (("test_400", "figures/data/error_correlation_test_{m}.csv", "llm"),
                        ("val_400", "figures/data/error_correlation_val_{m}.csv", "llm_abs"),
                        ("eval_2500", "figures/data_2500/error_correlation_test_{m}.csv", "llm"),
                        ("cal_2500", "figures/data_2500/error_correlation_val_{m}.csv", "llm_abs")):
        row = {}
        for m in ("pearson", "spearman"):
            M = pd.read_csv(f.format(m=m), index_col=0)
            comps = ["atlm", "knn", "det", llm]
            pairs = {f"{x}-{y}": float(M.loc[x, y]) for i, x in enumerate(comps)
                     for y in comps[i + 1:]}
            # det gom atlm+knn nen cap det-* luon cao; so sanh voi cap giua cac thanh phan
            lowest = min(pairs, key=pairs.get)
            row[m] = {"llm_atlm": float(M.loc[llm, "atlm"]),
                      "atlm_knn": float(M.loc["atlm", "knn"]),
                      "lowest_pair": lowest, "lowest_value": pairs[lowest],
                      "llm_ensemble": float(M.loc[llm, "ensemble"]) if "ensemble" in M else None}
        corr[lab] = row
    out["error_correlation"] = corr

    # ---------- 5. phan tang ----------
    strat = {}
    for name, f, order_ in (("metadata", "strat_metadata.csv", ["0", "1", "2", "3"]),
                            ("history", "coldstart.csv",
                             ["0–5", "6–10", "11–20", "21–50",
                              "51–200", "200+"])):
        s = pd.read_csv(f"figures/data_2500/{f}")
        s["split"] = s["split"].str.split(" ").str[0]
        s["bin"] = s["bin"].astype(str)
        blk = {}
        for col in ("LLM-only", "Ensemble", "ATLM"):
            p = s.pivot(index="bin", columns="split", values=col).reindex(order_)
            n = s.pivot(index="bin", columns="split", values="n").reindex(order_)
            gap = (p["test"] - p["validation"])
            blk[col] = {
                "eval": {b: float(v) for b, v in p["test"].items()},
                "cal": {b: float(v) for b, v in p["validation"].items()},
                "rank_eval": list(p["test"].sort_values(ascending=False).index),
                "rank_cal": list(p["validation"].sort_values(ascending=False).index),
                "max_abs_gap": float(gap.abs().max()),
                "max_gap_bin": str(gap.abs().idxmax()),
                "signed_gap_eval_minus_cal": {b: float(v) for b, v in gap.items()}}
        blk["n_eval"] = {b: int(v) for b, v in n["test"].items()}
        blk["n_cal"] = {b: int(v) for b, v in n["validation"].items()}
        strat[name] = blk
    out["stratified"] = strat

    # ---------- 6. cold-start bin 0-5 ----------
    cold = {}
    for lab, pf, det in (("eval", "data/predictions_2500.csv", "data/step1_deterministic_2500.csv"),
                         ("cal", "data/predictions_cal_2500.csv", "data/step1_deterministic_cal_2500.csv")):
        d = pd.read_csv(pf)
        pool = pd.read_csv(det).set_index("task_id").pool_n
        m = d.n_history.to_numpy() <= 5
        t_ = d.effort_true.to_numpy(float)[m]
        p_ = d.pred_llm.to_numpy(float)[m]
        cold[lab] = {"n": int(m.sum()), "sa_llm": float(sa(p_, t_)),
                     "sa_llm_ci95": boot_sa(p_, t_),
                     "median_global_pool": float(pool.loc[d.task_id[m]].median()),
                     "min_global_pool": int(pool.loc[d.task_id[m]].min())}
    out["coldstart_0_5"] = cold

    # ---------- 7. compression ----------
    comp = {}
    for lab, f in (("n400", "figures/data/compression.csv"),
                   ("n2500", "figures/data_2500/compression.csv")):
        c = pd.read_csv(f)
        blk = {}
        for sp in ("test", "validation"):
            s = c[c.split == sp].sort_values("quintile")
            blk[sp] = {br: {"q1": float(s[br].iloc[0]), "q5": float(s[br].iloc[-1]),
                            "q1_over_q5": float(s[br].iloc[0] / s[br].iloc[-1]),
                            "monotone_decreasing": bool((s[br].diff().dropna() < 0).all())}
                       for br in ("ATLM", "LLM-only", "Ensemble", "kNN")}
        comp[lab] = blk
    out["compression"] = comp

    # ---------- 8. giam MAR tuong doi ----------
    red = {}
    for lab, f in (("n400", "data/predictions.csv"), ("n2500", "data/predictions_2500.csv")):
        d = pd.read_csv(f)
        t_ = d.effort_true.to_numpy(float)
        ma = np.mean(np.abs(d.pred_atlm - t_))
        me = np.mean(np.abs(d.pred_ensemble - t_))
        red[lab] = {"mar_atlm": float(ma), "mar_ensemble": float(me),
                    "reduction": float(1 - me / ma)}
    out["mar_reduction_vs_atlm"] = red

    pathlib.Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"Ghi {OUT}")


if __name__ == "__main__":
    main()
