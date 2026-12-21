"""SPEC 02 — Phân tầng + cold-start + magnitude compression (§6, Fig5).

Chỉ đọc CSV. KHÔNG gọi LLM.

Chạy trên CẢ test LẪN validation: sampling variance đo được là 0.064, nên mọi
con số trên một tập đều cần đối chứng ở tập kia.

Quyết định đã chốt:
- n_metadata_fields: 4 bin RIÊNG (0/1/2/3); chỉ gộp nếu bin thực tế < 30 task.
- cold-start: bin theo n_history, báo n từng bin, POINT DATA THẬT, không nội suy.
- magnitude compression: quantile của effort_true, hệ số lệch TRUNG VỊ.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import inputs

OUTDIR = "figures/data"
MIN_BIN = 30
HIST_BINS = [(0, 5), (6, 10), (11, 20), (21, 50), (51, 200), (201, 10**9)]
HIST_LBL = ["0–5", "6–10", "11–20", "21–50", "51–200", "200+"]
BRANCHES = [("pred_atlm", "ATLM"), ("pred_llm", "LLM-only"),
            ("pred_ensemble", "Ensemble"), ("pred_knn", "kNN")]


def load(path, n_expected=None, label=""):
    d = inputs.load(path, n_expected, label)
    for c in ["effort_true", "n_history", "desc_len", "n_metadata_fields",
              "pred_atlm", "pred_knn", "pred_det", "pred_llm", "pred_ensemble"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def sa(pred, true, seed=42, runs=1000):
    if len(true) < 2:
        return np.nan
    r = np.random.default_rng(seed)
    n = len(true)
    m0 = np.mean([np.mean(np.abs(true[r.integers(0, n, n)] - true)) for _ in range(runs)])
    return 1.0 - np.mean(np.abs(pred - true)) / m0


def strat(d, mask_fn, labels, title, rows_out):
    print(f"\n=== {title} ===")
    hdr = f"{'bin':<12} {'n':>5} " + " ".join(f"{l:>10}" for _, l in BRANCHES)
    print(hdr)
    print("-" * len(hdr))
    for lab in labels:
        m = mask_fn(lab)
        n = int(m.sum())
        if n == 0:
            print(f"{lab:<12} {0:>5}  (rong)")
            continue
        t = d.effort_true.to_numpy(float)[m]
        vals = [sa(d[c].to_numpy(float)[m], t) for c, _ in BRANCHES]
        flag = "  ⚠<30" if n < MIN_BIN else ""
        print(f"{lab:<12} {n:>5} " + " ".join(f"{v:>10.3f}" for v in vals) + flag)
        rows_out.append({"split": title, "bin": lab, "n": n,
                         **{l: float(v) for (_, l), v in zip(BRANCHES, vals)}})


def main():
    global OUTDIR
    ap = argparse.ArgumentParser()
    inputs.add_input_args(ap, cal=True)
    ap.add_argument("--outdir", default=OUTDIR)
    args = ap.parse_args()
    OUTDIR = args.outdir
    os.makedirs(OUTDIR, exist_ok=True)
    cold_rows, meta_rows, desc_rows, comp_rows = [], [], [], []

    for path, split in [(args.predictions, "test"),
                        (args.predictions_cal, "validation")]:
        d = load(path, args.n_expected, split)
        print(f"\n{'#'*70}\n# {split.upper()}  n = {len(d)}\n{'#'*70}")

        # ---------- 2.1 cold-start ----------
        nh = d.n_history.to_numpy(float)
        strat(d, lambda l: (nh >= HIST_BINS[HIST_LBL.index(l)][0])
              & (nh <= HIST_BINS[HIST_LBL.index(l)][1]),
              HIST_LBL, f"{split} — 2.1 COLD-START theo n_history", cold_rows)

        # ---------- 2.2a n_metadata_fields ----------
        nm = d.n_metadata_fields.to_numpy(float)
        strat(d, lambda l: nm == float(l), ["0", "1", "2", "3"],
              f"{split} — 2.2a n_metadata_fields (4 bin rieng)", meta_rows)

        # ---------- 2.2b desc_len ----------
        q = np.percentile(d.desc_len, [33.3, 66.7])
        dl = d.desc_len.to_numpy(float)
        print(f"\n  (nguong desc_len: {q[0]:.0f} / {q[1]:.0f} tu)")
        strat(d, lambda l: (dl <= q[0]) if l == "ngan" else
              ((dl > q[1]) if l == "dai" else ((dl > q[0]) & (dl <= q[1]))),
              ["ngan", "trung binh", "dai"],
              f"{split} — 2.2b desc_len", desc_rows)

        # ---------- 2.3 magnitude compression ----------
        print(f"\n=== {split} — 2.3 MAGNITUDE COMPRESSION ===")
        t = d.effort_true.to_numpy(float)
        edges = np.percentile(t, [0, 20, 40, 60, 80, 100])
        print(f"{'quintile effort_true':<24} {'n':>5} " +
              " ".join(f"{l:>12}" for _, l in BRANCHES))
        for i in range(5):
            lo, hi = edges[i], edges[i + 1]
            m = (t >= lo) & (t <= hi) if i == 4 else (t >= lo) & (t < hi)
            n = int(m.sum())
            if n == 0:
                continue
            r = [float(np.median(d[c].to_numpy(float)[m] / t[m])) for c, _ in BRANCHES]
            print(f"Q{i+1} [{lo:>7,.0f},{hi:>8,.0f}] {n:>5} " +
                  " ".join(f"{x:>11.2f}x" for x in r))
            comp_rows.append({"split": split, "quintile": f"Q{i+1}",
                              "lo": float(lo), "hi": float(hi), "n": n,
                              **{l: x for (_, l), x in zip(BRANCHES, r)}})

    for rows, name in [(cold_rows, "coldstart"), (meta_rows, "strat_metadata"),
                       (desc_rows, "strat_desclen"), (comp_rows, "compression")]:
        pd.DataFrame(rows).to_csv(f"{OUTDIR}/{name}.csv", index=False)
    print(f"\nGhi {OUTDIR}/coldstart.csv, strat_metadata.csv, "
          f"strat_desclen.csv, compression.csv")
    _stamp(args)


def _stamp(args):
    inputs.write_stamp(outdir=OUTDIR, n_expected=args.n_expected,
                       predictions=args.predictions,
                       predictions_cal=args.predictions_cal)


if __name__ == "__main__":
    main()
