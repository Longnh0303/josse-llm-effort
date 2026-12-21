"""SPEC 01 — Ma trận tương quan lỗi (Fig4). Chỉ đọc CSV, KHÔNG gọi LLM.

Dạng lỗi: log-ratio error  e = log(pred / effort_true).
Một dạng duy nhất, khai báo trước — không thử dạng khác để "ra số đẹp".

Phần A: trên TEST (cấu hình chính thức).
Phần B: trên VALIDATION, nơi có CẢ HAI biến thể LLM (tuyệt đối + tương đối)
        → định lượng vì sao tương đối mạnh hơn khi đứng một mình nhưng
          kém hơn trong ensemble.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import inputs

OUTDIR = "figures/data"
FIGDIR = "figures"
EPS = 1e-9


def err(d, col):
    return np.log(np.clip(pd.to_numeric(d[col], errors="coerce").to_numpy(float),
                          EPS, None)
                  / np.clip(d.effort_true.to_numpy(float), EPS, None))


def matrix(errs, method):
    ks = list(errs)
    m = pd.DataFrame(index=ks, columns=ks, dtype=float)
    for a in ks:
        for b in ks:
            f = pearsonr if method == "pearson" else spearmanr
            m.loc[a, b] = f(errs[a], errs[b])[0]
    return m


def show(m, title):
    print(f"\n=== {title} ===")
    print(m.round(3).to_string())


def main():
    global OUTDIR, FIGDIR
    ap = argparse.ArgumentParser()
    inputs.add_input_args(ap, cal=True, rel=True)
    ap.add_argument("--outdir", default=OUTDIR,
                    help="thu muc ghi CSV + hinh (mac dinh figures/data; n=2500 dung thu muc rieng)")
    ap.add_argument("--figdir", default=None,
                    help="noi ghi fig4; mac dinh figures/ neu outdir la figures/data, nguoc lai = outdir")
    args = ap.parse_args()
    OUTDIR = args.outdir
    FIGDIR = args.figdir or ("figures" if args.outdir == "figures/data" else args.outdir)
    os.makedirs(OUTDIR, exist_ok=True)
    out = {}

    # ---------------- A. TEST ----------------
    te = inputs.load(args.predictions, args.n_expected, "evaluation")
    eT = {"atlm": err(te, "pred_atlm"), "knn": err(te, "pred_knn"),
          "det": err(te, "pred_det"), "llm": err(te, "pred_llm"),
          "ensemble": err(te, "pred_ensemble")}
    print(f"A. TEST  n = {len(te)}   n_distinct: "
          + ", ".join(f"{k}={te['pred_'+k].nunique()}" for k in
                      ["atlm", "knn", "det", "llm"]))
    for meth in ("pearson", "spearman"):
        m = matrix(eT, meth)
        show(m, f"TEST — {meth.upper()} tren log-ratio error")
        m.to_csv(f"{OUTDIR}/error_correlation_test_{meth}.csv")
        out[f"test_{meth}"] = m.to_dict()

    print("\n--- LLM co phai tuong quan THAP NHAT voi cac nhanh metadata? ---")
    for meth in ("pearson", "spearman"):
        m = matrix(eT, meth)
        pairs = {"llm-atlm": m.loc["llm", "atlm"], "llm-knn": m.loc["llm", "knn"],
                 "llm-det": m.loc["llm", "det"], "atlm-knn": m.loc["atlm", "knn"]}
        lo = min(pairs, key=lambda k: pairs[k])
        print(f"  {meth:9s}: " + "  ".join(f"{k}={v:+.3f}" for k, v in pairs.items())
              + f"   -> thap nhat: {lo}")

    # ---------------- B. VALIDATION, hai biến thể LLM ----------------
    va = inputs.load(args.predictions_cal, args.n_expected, "calibration")
    vr = inputs.load(args.predictions_rel, args.n_expected_rel, "relative")
    # SPEC 04 giu tren val 400; neu calibration da len 2,500 thi hai tap khong
    # con cung task -> bo doi chieu tung dong thay vi assert sai.
    if len(va) == len(vr):
        assert (va.task_id.values == vr.task_id.values).all()
    else:
        print(f"  ! nhanh tuong doi do tren {len(vr)} task, calibration {len(va)} "
              f"— khong doi chieu tung dong (xem specs/06-scale-up.md)")
    same_set = len(va) == len(vr)
    eV = {"atlm": err(va, "pred_atlm"), "knn": err(va, "pred_knn"),
          "det": err(va, "pred_det"), "llm_abs": err(va, "pred_llm")}
    if same_set:
        eV["llm_rel"] = err(vr, "pred_llm")
    print(f"\n\nB. VALIDATION  n = {len(va)}   n_distinct: "
          f"llm_abs={va.pred_llm.nunique()}, "
          + (f"llm_rel={vr.pred_llm.nunique()}, " if same_set else "")
          + f"knn={va.pred_knn.nunique()}, atlm={va.pred_atlm.nunique()}")
    for meth in ("pearson", "spearman"):
        m = matrix(eV, meth)
        show(m, f"VALIDATION — {meth.upper()} tren log-ratio error")
        m.to_csv(f"{OUTDIR}/error_correlation_val_{meth}.csv")
        out[f"val_{meth}"] = m.to_dict()

    if same_set:
        print("\n--- TUYET DOI vs TUONG DOI: tuong quan voi nhanh deterministic ---")
        print(f"  {'cap':<22} {'Pearson':>9} {'Spearman':>10}")
        mp, ms = matrix(eV, "pearson"), matrix(eV, "spearman")
        for a in ("llm_abs", "llm_rel"):
            for b in ("det", "atlm", "knn"):
                print(f"  {a+' - '+b:<22} {mp.loc[a,b]:>+9.3f} {ms.loc[a,b]:>+10.3f}")
        print(f"  {'llm_abs - llm_rel':<22} {mp.loc['llm_abs','llm_rel']:>+9.3f} "
              f"{ms.loc['llm_abs','llm_rel']:>+10.3f}")
    else:
        print("\n  (bo so sanh tuyet doi vs tuong doi: nhanh tuong doi chi co tren "
              "val 400, khong cung task voi calibration nay)")

    json.dump(out, open(f"{OUTDIR}/error_correlation.json", "w"), indent=2)
    print(f"\nGhi {OUTDIR}/error_correlation_*.csv + .json")
    draw_fig4()


LBL = {"atlm": "ATLM", "knn": "kNN", "det": "Deterministic", "llm": "LLM",
       "ensemble": "Ensemble", "llm_abs": "LLM (absolute)",
       "llm_rel": "LLM (relative)"}


def draw_fig4():
    """Fig4 - heatmap hai panel. Doc lai CSV vua ghi, khong tinh lai."""
    def panel(ax, m, title):
        ks = list(m.index)
        A = m.values.astype(float)
        im = ax.imshow(A, vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(ks)))
        ax.set_yticks(range(len(ks)))
        ax.set_xticklabels([LBL[k] for k in ks], rotation=35, ha="right", fontsize=8)
        ax.set_yticklabels([LBL[k] for k in ks], fontsize=8)
        for i in range(len(ks)):
            for j in range(len(ks)):
                ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center",
                        fontsize=8, color="white" if A[i, j] < 0.72 else "black")
        ax.set_title(title, fontsize=9)
        return im

    # MOT panel (test, cau hinh chinh thuc). Panel validation da bo de tiet
    # kiem trang; so lieu validation mo ta bang mot cau trong §6.2 va van con
    # day du o figures/data/error_correlation_val_*.csv.
    # KHONG colorbar: moi o da in gia tri r, thang mau chi ton be rong.
    # Ma tran 5x5 von vuong, nen be rong quyet dinh chieu cao tren trang.
    fig, ax = plt.subplots(1, 1, figsize=(4.5, 4.0))
    mt = pd.read_csv(f"{OUTDIR}/error_correlation_test_pearson.csv", index_col=0)
    panel(ax, mt, r"Log-ratio error $e=\log(\hat{y}/y)$, evaluation set")
    # KHONG suptitle: LaTeX sinh "Fig. 4." tu \caption.
    for ext in ("png", "pdf"):
        plt.savefig(f"{FIGDIR}/fig4_error_correlation.{ext}", bbox_inches="tight",
                    **({"dpi": 200} if ext == "png" else {}))
    print(f"Ghi {FIGDIR}/fig4_error_correlation.png + .pdf")


if __name__ == "__main__":
    main()
