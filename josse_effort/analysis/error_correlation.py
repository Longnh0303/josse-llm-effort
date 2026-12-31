"""Correlation of log errors, e = log(prediction / effort), between estimators.

Reads stored predictions only. The evaluation sample gives the main matrix; the
calibration sample adds the relative-prompt variant where the tasks coincide.
"""
import argparse
import json
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from josse_effort.dataset import inputs

matplotlib.use("Agg")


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
                    help="output directory for the CSV files and the figure")
    ap.add_argument("--figdir", default=None,
                    help="figure directory; default figures/, or --outdir if that is changed")
    args = ap.parse_args()
    OUTDIR = args.outdir
    FIGDIR = args.figdir or ("figures" if args.outdir == "figures/data" else args.outdir)
    os.makedirs(OUTDIR, exist_ok=True)
    out = {}

    te = inputs.load(args.predictions, args.n_expected, "evaluation")
    eT = {"atlm": err(te, "pred_atlm"), "knn": err(te, "pred_knn"),
          "det": err(te, "pred_det"), "llm": err(te, "pred_llm"),
          "ensemble": err(te, "pred_ensemble")}
    print(f"A. TEST  n = {len(te)}   n_distinct: "
          + ", ".join(f"{k}={te['pred_'+k].nunique()}" for k in
                      ["atlm", "knn", "det", "llm"]))
    for meth in ("pearson", "spearman"):
        m = matrix(eT, meth)
        show(m, f"TEST — {meth.upper()} of log-ratio errors")
        m.to_csv(f"{OUTDIR}/error_correlation_test_{meth}.csv")
        out[f"test_{meth}"] = m.to_dict()

    print("\n--- Is the LLM the least correlated with the metadata estimators? ---")
    for meth in ("pearson", "spearman"):
        m = matrix(eT, meth)
        pairs = {"llm-atlm": m.loc["llm", "atlm"], "llm-knn": m.loc["llm", "knn"],
                 "llm-det": m.loc["llm", "det"], "atlm-knn": m.loc["atlm", "knn"]}
        lo = min(pairs, key=lambda k: pairs[k])
        print(f"  {meth:9s}: " + "  ".join(f"{k}={v:+.3f}" for k, v in pairs.items())
              + f"   -> thap nhat: {lo}")

    va = inputs.load(args.predictions_cal, args.n_expected, "calibration")
    vr = inputs.load(args.predictions_rel, args.n_expected_rel, "relative")
    if len(va) == len(vr):
        assert (va.task_id.values == vr.task_id.values).all()
    else:
        print(f"  ! relative prompt run on {len(vr)} tasks, calibration has {len(va)}: "
              f"rows not compared")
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
        show(m, f"VALIDATION — {meth.upper()} of log-ratio errors")
        m.to_csv(f"{OUTDIR}/error_correlation_val_{meth}.csv")
        out[f"val_{meth}"] = m.to_dict()

    if same_set:
        print("\n--- ABSOLUTE vs RELATIVE PROMPT: correlation with the deterministic branch ---")
        print(f"  {'pair':<22} {'Pearson':>9} {'Spearman':>10}")
        mp, ms = matrix(eV, "pearson"), matrix(eV, "spearman")
        for a in ("llm_abs", "llm_rel"):
            for b in ("det", "atlm", "knn"):
                print(f"  {a+' - '+b:<22} {mp.loc[a,b]:>+9.3f} {ms.loc[a,b]:>+10.3f}")
        print(f"  {'llm_abs - llm_rel':<22} {mp.loc['llm_abs','llm_rel']:>+9.3f} "
              f"{ms.loc['llm_abs','llm_rel']:>+10.3f}")
    else:
        print("\n  (absolute and relative prompts not compared: the relative prompt was run only on "
              "the 400 validation tasks)")

    json.dump(out, open(f"{OUTDIR}/error_correlation.json", "w"), indent=2)
    print(f"\nWrote {OUTDIR}/error_correlation_*.csv + .json")
    draw_fig4()


LBL = {"atlm": "ATLM", "knn": "kNN", "det": "Deterministic", "llm": "LLM",
       "ensemble": "Ensemble", "llm_abs": "LLM (absolute)",
       "llm_rel": "LLM (relative)"}


def draw_fig4():
    """Two-panel heatmap drawn from the CSV files written above."""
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

    fig, ax = plt.subplots(1, 1, figsize=(4.5, 4.0))
    mt = pd.read_csv(f"{OUTDIR}/error_correlation_test_pearson.csv", index_col=0)
    panel(ax, mt, r"Log-ratio error $e=\log(\hat{y}/y)$, evaluation set")
    for ext in ("png", "pdf"):
        plt.savefig(f"{FIGDIR}/fig4_error_correlation.{ext}", bbox_inches="tight",
                    **({"dpi": 200} if ext == "png" else {}))
    print(f"Wrote {FIGDIR}/fig4_error_correlation.png + .pdf")


if __name__ == "__main__":
    main()
