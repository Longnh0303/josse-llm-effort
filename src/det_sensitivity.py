"""SPEC 09 E6a–E6f — độ nhạy nhánh tất định. KHÔNG gọi LLM.

Khai báo trước (SPEC 09 §"Khai báo cho E6"):
  E6a  k  ∈ {5, 10, 20}                     (kNN và Det; LLM giữ k=10)
  E6d  h  ∈ {180, 365, 730, 1825, ∞} ngày   (đúng grid tune_validation.py)
  E6e  embed ∈ {330 ký tự, 665 ký tự, hiện có = 256 token}
  E6f  α  ∈ {0, .25, .5, .75, 1}, Det = exp((1−α)·log ATLM + α·log kNN)
       → mỗi biến thể: SA kNN, SA Det, Det − ATLM (CI), Ens − Det (CI) với pred_llm
         12/09 giữ nguyên, w, c fit lại trên cal (thủ tục fusion.py).
  E6b  10 seed evaluation {0..9}: SA ATLM/kNN/Det, Det − ATLM (CI) mỗi seed.
  E6c  pool bỏ mọi issue cùng project: SA ATLM/kNN/Det, Det_xproj − Det (CI).

Các phần:
  python src/det_sensitivity.py embed      # tạo data/embeddings_c330.npy, _c665.npy
  python src/det_sensitivity.py adef       # E6a, E6d, E6e, E6f -> data/det_sensitivity_adef.json
  python src/det_sensitivity.py c          # E6c -> data/det_sensitivity_c.json
  python src/det_sensitivity.py b          # E6b -> data/det_sensitivity_b.json (lâu nhất)
  python src/det_sensitivity.py check-atlm # tái lập pred_atlm trên 300 task đầu (kiểm tra mã)
"""
import argparse
import collections
import datetime
import json
import time

import numpy as np
import pandas as pd

import pipeline as P
import split as split_mod
from extra_metrics import apply_wc, fit_wc
from revision_numbers import boot_dsa
from step3_metrics import mar0, sa_of

N_EVAL = 2500
SEED = 42
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
K_GRID = [5, 10, 20]
H_GRID = [180.0, 365.0, 730.0, 1825.0, np.inf]
CHAR_GRID = [330, 665]                       # + "tok256" = embeddings.npy hiện có
ALPHA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
B_SEEDS = list(range(10))
MAIN = ("tok256", 10, 180.0)                 # (embedding, k, h)
EPS = 1e-9


def emb_path(tag):
    return "data/embeddings.npy" if tag == "tok256" else f"data/embeddings_c{tag}.npy"


def load_df():
    df = pd.read_parquet("data/working_set.parquet")
    assert len(df) == split_mod.N_TOTAL and df.timestamp.is_monotonic_increasing
    return df


def hl_lab(h):
    return "inf" if np.isinf(h) else str(int(h))


# ---------------------------------------------------------------- embed
def cmd_embed(_):
    from sentence_transformers import SentenceTransformer
    df = load_df()
    m = SentenceTransformer(EMB_MODEL, device="cpu")
    m.max_seq_length = 256
    for c in CHAR_GRID:
        t0 = time.perf_counter()
        e = m.encode(df.corpus.str[:c].tolist(), batch_size=64, convert_to_numpy=True,
                     normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        np.save(emb_path(c), e)
        print(f"Ghi {emb_path(c)} {e.shape}  ({time.perf_counter()-t0:.0f}s)")


# ---------------------------------------------------------------- kNN
def knn_pred(pool, t, emb, ts, eff, k, h):
    """Đúng pipeline.py: cosine × exp(−λ·tuổi), argpartition, median top-k."""
    simv = emb[pool] @ emb[t]
    if np.isinf(h):
        score = simv
    else:
        age = (ts[t] - ts[pool]) / np.timedelta64(1, "D")
        score = simv * np.exp(-(np.log(2.0) / h) * age)
    kk = min(k, len(pool))
    top = pool[np.argpartition(-score, kk - 1)[:kk]]
    assert ts[top].max() < ts[t], "leakage exemplar"
    return float(np.median(eff[top]))


def variants():
    v = [("tok256", k, 180.0) for k in K_GRID]
    v += [("tok256", 10, h) for h in H_GRID if h != 180.0]
    v += [(str(c), 10, 180.0) for c in CHAR_GRID]
    return v


def knn_split(df, split, embs):
    eval_idx, excluded = split_mod.for_split(split, N_EVAL, len(df))
    ts = df.timestamp.to_numpy()
    eff = df.effort_true.to_numpy(float)
    nz = np.flatnonzero(~excluded)
    nz_ts = ts[nz]
    vs = variants()
    out = {v: np.empty(len(eval_idx)) for v in vs}
    n_fb = 0
    for i, t in enumerate(eval_idx):
        pool = nz[:np.searchsorted(nz_ts, ts[t], side="left")]
        if len(pool) < P.MIN_POOL:
            n_fb += 1
            fb = float(np.median(eff[pool])) if len(pool) else float("nan")
            for v in vs:
                out[v][i] = fb
            continue
        for v in vs:
            out[v][i] = knn_pred(pool, t, embs[v[0]], ts, eff, v[1], v[2])
    return eval_idx, out, n_fb


def det_alpha(atlm, knn, a):
    return np.exp((1 - a) * np.log(np.clip(atlm, EPS, None)) + a * np.log(np.clip(knn, EPS, None)))


def cmd_adef(args):
    df = load_df()
    embs = {"tok256": np.load(emb_path("tok256"))}
    for c in CHAR_GRID:
        embs[str(c)] = np.load(emb_path(c))
    base = {"eval": pd.read_csv("data/predictions_2500.csv"),
            "cal": pd.read_csv("data/predictions_cal_2500.csv")}
    knn, nfb = {}, {}
    for s, sp in [("eval", "test"), ("cal", "val")]:
        t0 = time.perf_counter()
        idx, knn[s], nfb[s] = knn_split(df, sp, embs)
        assert list(df.task_id.iloc[idx]) == list(base[s].task_id), f"{s}: thu tu task lech"
        print(f"kNN {s}: {len(idx)} task, fallback {nfb[s]}  ({time.perf_counter()-t0:.0f}s)")

    # ---- kiểm tra mã: cấu hình chính tái lập đúng CSV ----
    for s in ["eval", "cal"]:
        b = base[s]
        assert np.array_equal(knn[s][MAIN], b.pred_knn.to_numpy(float)), f"{s}: pred_knn khong tai lap"
        d0 = det_alpha(b.pred_atlm.to_numpy(float), knn[s][MAIN], 0.5)
        assert np.allclose(d0, b.pred_det.to_numpy(float), rtol=1e-12), f"{s}: pred_det khong tai lap"
    print("KIEM TRA: (tok256, k=10, h=180, alpha=.5) tai lap dung tung dong pred_knn, pred_det (eval + cal)")

    t = base["eval"].effort_true.to_numpy(float)
    tc = base["cal"].effort_true.to_numpy(float)
    m0 = mar0(t, np.random.default_rng(SEED))
    pa = base["eval"].pred_atlm.to_numpy(float)
    pac = base["cal"].pred_atlm.to_numpy(float)
    pl = base["eval"].pred_llm.to_numpy(float)
    plc = base["cal"].pred_llm.to_numpy(float)

    def row(knn_e, det_e, det_c, label):
        wc = fit_wc(det_c, plc, tc)
        pe = apply_wc(det_e, pl, wc["w"], wc["log_c"])
        r = {"sa_knn": float(sa_of(knn_e, t, m0)), "sa_det": float(sa_of(det_e, t, m0)),
             "det_minus_atlm": float(sa_of(det_e, t, m0) - sa_of(pa, t, m0)),
             "det_minus_atlm_ci95": boot_dsa(det_e, pa, t, np.random.default_rng(SEED)),
             "w": wc["w"], "c": wc["c"], "sa_ens": float(sa_of(pe, t, m0)),
             "ens_minus_det": float(sa_of(pe, t, m0) - sa_of(det_e, t, m0)),
             "ens_minus_det_ci95": boot_dsa(pe, det_e, t, np.random.default_rng(SEED))}
        print(f"  {label:<18} SA kNN {r['sa_knn']:.4f}  SA Det {r['sa_det']:.4f}  "
              f"Det-ATLM {r['det_minus_atlm']:+.4f} ({r['det_minus_atlm_ci95'][0]:+.4f},"
              f"{r['det_minus_atlm_ci95'][1]:+.4f})  w={r['w']:.2f} c={r['c']:.4f}  "
              f"Ens-Det {r['ens_minus_det']:+.4f} ({r['ens_minus_det_ci95'][0]:+.4f},"
              f"{r['ens_minus_det_ci95'][1]:+.4f})")
        return r

    res = {"spec": "09 E6a/E6d/E6e/E6f", "run_date": datetime.datetime.now().isoformat(timespec="seconds"),
           "n": N_EVAL, "seed_boot": SEED, "n_boot": 10000, "mar_p0_eval": float(m0),
           "sa_atlm": float(sa_of(pa, t, m0)), "embedding_model": EMB_MODEL,
           "pred_llm_source": "data/predictions_2500.csv + predictions_cal_2500.csv (luot 12/09, giu nguyen)",
           "fallback_pool_lt_30": nfb, "E6a_k": {}, "E6d_half_life": {}, "E6e_embed_text": {},
           "E6f_alpha": {}}
    print(f"\nSA ATLM = {res['sa_atlm']:.4f}")
    print("== E6a: k ==")
    for k in K_GRID:
        v = ("tok256", k, 180.0)
        res["E6a_k"][str(k)] = row(knn["eval"][v], det_alpha(pa, knn["eval"][v], .5),
                                   det_alpha(pac, knn["cal"][v], .5), f"k={k}")
    print("== E6d: half-life ==")
    for h in H_GRID:
        v = ("tok256", 10, h)
        res["E6d_half_life"][hl_lab(h)] = row(knn["eval"][v], det_alpha(pa, knn["eval"][v], .5),
                                              det_alpha(pac, knn["cal"][v], .5), f"h={hl_lab(h)}")
    print("== E6e: text limit khi embed ==")
    for tag in [str(c) for c in CHAR_GRID] + ["tok256"]:
        v = (tag, 10, 180.0)
        lab = "256tok (hien co)" if tag == "tok256" else f"{tag} ky tu"
        res["E6e_embed_text"][lab] = row(knn["eval"][v], det_alpha(pa, knn["eval"][v], .5),
                                         det_alpha(pac, knn["cal"][v], .5), lab)
    print("== E6f: alpha ==")
    ke, kc = knn["eval"][MAIN], knn["cal"][MAIN]
    for a in ALPHA_GRID:
        res["E6f_alpha"][str(a)] = row(ke, det_alpha(pa, ke, a), det_alpha(pac, kc, a), f"alpha={a}")
    json.dump(res, open(args.out or "data/det_sensitivity_adef.json", "w"), indent=2)
    print(f"\nGhi {args.out or 'data/det_sensitivity_adef.json'}")


# ---------------------------------------------------------------- ATLM + kNN chính (E6b, E6c)
def atlm_knn_run(df, emb, eval_idx, excluded, xproj=False, limit=None):
    """Lặp như pipeline.main: pool past-only, counter tăng dần. xproj=True bỏ issue cùng project."""
    ts = df.timestamp.to_numpy()
    eff = df.effort_true.to_numpy(float)
    projs = df.project.to_numpy()
    types = df.issue_type.to_numpy()
    comps_list = df.components.tolist()
    nz = np.flatnonzero(~excluded)
    nz_ts = ts[nz]
    proj_c, type_c, comp_c = collections.Counter(), collections.Counter(), collections.Counter()
    type_bp = collections.defaultdict(collections.Counter)
    comp_bp = collections.defaultdict(collections.Counter)
    ptr, n_fb = 0, 0
    idx = eval_idx if limit is None else eval_idx[:limit]
    atlm, knn = np.empty(len(idx)), np.empty(len(idx))
    t0 = time.perf_counter()
    for i, t in enumerate(idx):
        while ptr < len(nz) and nz_ts[ptr] < ts[t]:
            j = nz[ptr]
            proj_c[projs[j]] += 1
            type_c[types[j]] += 1
            type_bp[projs[j]][types[j]] += 1
            for c in comps_list[j]:
                comp_c[c] += 1
                comp_bp[projs[j]][c] += 1
            ptr += 1
        pool = nz[:ptr]
        pc, tc, cc = proj_c, type_c, comp_c
        if xproj:
            p = projs[t]
            pool = pool[projs[pool] != p]
            pc = proj_c.copy()
            pc.pop(p, None)
            tc = type_c - type_bp[p]
            cc = comp_c - comp_bp[p]
        if len(pool) and ts[pool].max() >= ts[t]:
            raise AssertionError("leakage pool")
        if len(pool) < P.MIN_POOL:
            n_fb += 1
            atlm[i] = knn[i] = float(np.median(eff[pool])) if len(pool) else float("nan")
        else:
            atlm[i] = P.atlm_predict(pool, t, df, comps_list, pc, tc, cc)[0]
            knn[i] = knn_pred(pool, t, emb, ts, eff, 10, 180.0)
        if (i + 1) % 500 == 0:
            print(f"    {i+1}/{len(idx)}  ({time.perf_counter()-t0:.0f}s)", flush=True)
    return idx, atlm, knn, n_fb


def summarize(t, atlm, knn):
    det = det_alpha(atlm, knn, .5)
    m0 = mar0(t, np.random.default_rng(SEED))
    return det, {"mar_p0": float(m0), "sa_atlm": float(sa_of(atlm, t, m0)),
                 "sa_knn": float(sa_of(knn, t, m0)), "sa_det": float(sa_of(det, t, m0)),
                 "det_minus_atlm": float(sa_of(det, t, m0) - sa_of(atlm, t, m0)),
                 "det_minus_atlm_ci95": boot_dsa(det, atlm, t, np.random.default_rng(SEED))}


def cmd_check_atlm(_):
    df = load_df()
    emb = np.load(emb_path("tok256"))
    b = pd.read_csv("data/predictions_2500.csv")
    ev, ex = split_mod.for_split("test", N_EVAL, len(df))
    idx, atlm, knn, _ = atlm_knn_run(df, emb, ev, ex, limit=300)
    ok_a = np.allclose(atlm, b.pred_atlm.to_numpy(float)[:300], rtol=1e-9)
    ok_k = np.array_equal(knn, b.pred_knn.to_numpy(float)[:300])
    print(f"300 task dau: pred_atlm tai lap = {ok_a}, pred_knn tai lap = {ok_k}")
    if not (ok_a and ok_k):
        raise SystemExit("KHONG tai lap — dung lai")


def cmd_c(args):
    df = load_df()
    emb = np.load(emb_path("tok256"))
    b = pd.read_csv("data/predictions_2500.csv")
    ev, ex = split_mod.for_split("test", N_EVAL, len(df))
    assert list(df.task_id.iloc[ev]) == list(b.task_id)
    _, atlm, knn, n_fb = atlm_knn_run(df, emb, ev, ex, xproj=True)
    t = b.effort_true.to_numpy(float)
    assert np.isfinite(atlm).all(), f"{np.isnan(atlm).sum()} task khong co pool"
    det, r = summarize(t, atlm, knn)
    det0 = b.pred_det.to_numpy(float)
    m0 = r["mar_p0"]
    r.update({"n": len(t), "fallback_pool_lt_30": n_fb,
              "main_sa_atlm": float(sa_of(b.pred_atlm.to_numpy(float), t, m0)),
              "main_sa_knn": float(sa_of(b.pred_knn.to_numpy(float), t, m0)),
              "main_sa_det": float(sa_of(det0, t, m0)),
              "det_xproj_minus_det": float(sa_of(det, t, m0) - sa_of(det0, t, m0)),
              "det_xproj_minus_det_ci95": boot_dsa(det, det0, t, np.random.default_rng(SEED)),
              "run_date": datetime.datetime.now().isoformat(timespec="seconds")})
    print(json.dumps(r, indent=1))
    pd.DataFrame({"task_id": b.task_id, "pred_atlm_xproj": atlm, "pred_knn_xproj": knn,
                  "pred_det_xproj": det}).to_csv("data/det_sensitivity_c.csv", index=False)
    json.dump(r, open(args.out or "data/det_sensitivity_c.json", "w"), indent=2)


def cmd_b(args):
    df = load_df()
    emb = np.load(emb_path("tok256"))
    eff = df.effort_true.to_numpy(float)
    res = {"spec": "09 E6b", "seeds": B_SEEDS, "n": N_EVAL,
           "rng": "default_rng(s).choice(21644, 2500, replace=False); pool = khong thuoc evaluation",
           "per_seed": {}}
    for s in B_SEEDS:
        ev = np.sort(np.random.default_rng(s).choice(len(df), N_EVAL, replace=False))
        ex = np.zeros(len(df), bool)
        ex[ev] = True
        print(f"seed {s}", flush=True)
        _, atlm, knn, n_fb = atlm_knn_run(df, emb, ev, ex)
        ok = np.isfinite(atlm)
        _, r = summarize(eff[ev][ok], atlm[ok], knn[ok])
        r.update({"n_valid": int(ok.sum()), "fallback_pool_lt_30": n_fb})
        res["per_seed"][str(s)] = r
        print(f"  SA ATLM {r['sa_atlm']:.4f} kNN {r['sa_knn']:.4f} Det {r['sa_det']:.4f}  "
              f"Det-ATLM {r['det_minus_atlm']:+.4f} ({r['det_minus_atlm_ci95'][0]:+.4f},"
              f"{r['det_minus_atlm_ci95'][1]:+.4f})", flush=True)
        json.dump(res, open(args.out or "data/det_sensitivity_b.json", "w"), indent=2)
    res["run_date"] = datetime.datetime.now().isoformat(timespec="seconds")
    json.dump(res, open(args.out or "data/det_sensitivity_b.json", "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["embed", "adef", "b", "c", "check-atlm"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    {"embed": cmd_embed, "adef": cmd_adef, "b": cmd_b, "c": cmd_c,
     "check-atlm": cmd_check_atlm}[args.part](args)


if __name__ == "__main__":
    main()
