"""Intervals and subgroup results of the main run. Reads stored predictions only.

  1. contribution of the LLM (ensemble minus deterministic): CI, Wilcoxon, A12
  2. median absolute residual of every estimator
  3. project-level cluster bootstrap
  4. SA per stratum with 95% intervals, on both samples
  5. issues with and without an expert estimate
Bootstrap: 10,000 resamples, seed 42, MAR_P0 re-estimated in each. w and c are fixed.

Usage:
  python -m josse_effort.analysis.intervals --predictions data/predictions_2500.csv \\
      --predictions-cal data/predictions_cal_2500.csv --n-expected 2500
"""
import argparse
import datetime
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from josse_effort.analysis.metrics import a12, mar0, sa_of
from josse_effort.analysis.stratified import HIST_BINS, HIST_LBL
from josse_effort.dataset import inputs

SEED = 42
N_BOOT = 10000
BRANCHES = [("pred_rolling_median", "Rolling median"),
            ("pred_knn", "kNN (top-10)"),
            ("pred_atlm", "ATLM"),
            ("pred_det", "Deterministic"),
            ("pred_llm", "LLM-only"),
            ("pred_ensemble", "Ensemble")]
STRAT_BRANCHES = [("pred_llm", "LLM-only"), ("pred_ensemble", "Ensemble")]


def load(path, n):
    d = inputs.load(path, n).copy()
    for c in [b for b, _ in BRANCHES] + ["effort_true", "expert_est",
                                         "n_history", "n_metadata_fields"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def boot_dsa(a, b, t, rng, n_boot=N_BOOT):
    """Task bootstrap of SA(a) - SA(b), re-estimating MAR_P0 in each resample."""
    n = len(t)
    out = np.empty(n_boot)
    for i in range(n_boot):
        ix = rng.integers(0, n, n)
        t2 = t[ix]
        mm = np.mean(np.abs(t2[rng.integers(0, n, n)] - t2))
        out[i] = sa_of(a[ix], t2, mm) - sa_of(b[ix], t2, mm)
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def boot_sa(p, t, rng, n_boot=N_BOOT):
    n = len(t)
    out = np.empty(n_boot)
    for i in range(n_boot):
        ix = rng.integers(0, n, n)
        t2 = t[ix]
        mm = np.mean(np.abs(t2[rng.integers(0, n, n)] - t2))
        out[i] = sa_of(p[ix], t2, mm)
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def cluster_boot_dsa(d, col_a, col_b, rng, n_boot=N_BOOT):
    """Project bootstrap: projects are resampled with all of their tasks."""
    groups = [g.index.to_numpy() for _, g in d.groupby("project")]
    t_all = d.effort_true.to_numpy(float)
    a_all = d[col_a].to_numpy(float)
    b_all = d[col_b].to_numpy(float)
    k = len(groups)
    out = np.empty(n_boot)
    for i in range(n_boot):
        ix = np.concatenate([groups[j] for j in rng.integers(0, k, k)])
        t2 = t_all[ix]
        n = len(t2)
        mm = np.mean(np.abs(t2[rng.integers(0, n, n)] - t2))
        out[i] = sa_of(a_all[ix], t2, mm) - sa_of(b_all[ix], t2, mm)
    return [float(x) for x in np.percentile(out, [2.5, 97.5])], k


def main():
    ap = argparse.ArgumentParser()
    inputs.add_input_args(ap, cal=True)
    ap.add_argument("--out", default="data/revision_numbers.json")
    args = ap.parse_args()
    d = load(args.predictions, args.n_expected)
    dc = load(args.predictions_cal, args.n_expected)
    fm = json.load(open("data/fusion_meta_2500.json"))
    fuse = lambda x: np.exp(fm["w"] * np.log(x.pred_det.to_numpy(float))
                            + (1.0 - fm["w"]) * np.log(x.pred_llm.to_numpy(float))
                            + fm["log_c"])
    assert np.allclose(fuse(d), d.pred_ensemble.to_numpy(float), rtol=1e-9), \
        "stored pred_ensemble does not match the fixed w and c"
    dc["pred_ensemble"] = fuse(dc)
    t = d.effort_true.to_numpy(float)
    m0 = mar0(t, np.random.default_rng(SEED))
    res = {"source": args.predictions, "source_cal": args.predictions_cal,
           "n": len(d), "n_boot": N_BOOT, "seed": SEED,
           "run_date": datetime.date.today().isoformat()}

    r0 = np.random.default_rng(SEED)
    n0 = len(t)
    runs = np.array([np.mean(np.abs(t[r0.integers(0, n0, n0)] - t)) for _ in range(1000)])
    se = float(runs.std() / np.sqrt(len(runs)))
    res["mar_p0"] = {"value": float(runs.mean()), "runs": 1000, "run_sd": float(runs.std()),
                     "mc_se": se, "mc_se_relative": se / float(runs.mean())}
    print(f"=== 0. MAR_P0 = {runs.mean():,.0f}  MC se = {se:,.1f} "
          f"({100 * se / runs.mean():.2f}%) ===\n")

    pe, pdt, pa = (d[c].to_numpy(float) for c in ["pred_ensemble", "pred_det", "pred_atlm"])
    pairs = {"ensemble_minus_det": (pe, pdt), "det_minus_atlm": (pdt, pa),
             "ensemble_minus_atlm": (pe, pa)}
    res["dsa"] = {}
    print("=== 1. dSA (task bootstrap) ===")
    for name, (a, b) in pairs.items():
        obs = sa_of(a, t, m0) - sa_of(b, t, m0)
        ci = boot_dsa(a, b, t, np.random.default_rng(SEED))
        ea, eb = np.abs(a - t), np.abs(b - t)
        st, pv = wilcoxon(ea, eb)
        r = {"obs": float(obs), "ci95": ci, "wilcoxon_W": float(st),
             "wilcoxon_p": float(pv), "a12": float(a12(ea, eb)),
             "share_better": float(np.mean(ea < eb))}
        res["dsa"][name] = r
        print(f"  {name:<22} {obs:+.4f}  CI ({ci[0]:+.4f}, {ci[1]:+.4f})  "
              f"p={pv:.2e}  A12={r['a12']:.3f}")

    w_ = fm["w"]
    pe_noc = np.exp(w_ * np.log(pdt) + (1.0 - w_) * np.log(d.pred_llm.to_numpy(float)))
    obs_noc = sa_of(pe_noc, t, m0) - sa_of(pdt, t, m0)
    ci_noc = boot_dsa(pe_noc, pdt, t, np.random.default_rng(SEED))
    res["ensemble_nocal_minus_det"] = {"w": w_, "obs": float(obs_noc), "ci95": ci_noc}
    print(f"  ens(c=1)_minus_det     {obs_noc:+.4f}  CI ({ci_noc[0]:+.4f}, {ci_noc[1]:+.4f})")

    print("\n=== 2. MdAR (seconds) ===")
    res["mdar"] = {}
    for c, lab in BRANCHES:
        v = float(np.median(np.abs(d[c].to_numpy(float) - t)))
        res["mdar"][lab] = v
        print(f"  {lab:<16} {v:>9,.0f}")

    print("\n=== 3. Project-level cluster bootstrap ===")
    res["cluster_project"] = {}
    for name, (ca, cb) in {"ensemble_minus_det": ("pred_ensemble", "pred_det"),
                           "det_minus_atlm": ("pred_det", "pred_atlm"),
                           "ensemble_minus_atlm": ("pred_ensemble", "pred_atlm")}.items():
        ci, k = cluster_boot_dsa(d.reset_index(drop=True), ca, cb,
                                 np.random.default_rng(SEED))
        res["cluster_project"][name] = {"ci95": ci, "n_projects": k}
        print(f"  {name:<22} CI ({ci[0]:+.4f}, {ci[1]:+.4f})   {k} project")

    print("\n=== 4. SA per stratum, 95% CI (bootstrap within strata) ===")
    rows = []
    for dd, split in [(d, "evaluation"), (dc, "calibration")]:
        nh = dd.n_history.to_numpy(float)
        nm = dd.n_metadata_fields.to_numpy(float)
        tt = dd.effort_true.to_numpy(float)
        masks = [("n_history", lab, (nh >= lo) & (nh <= hi))
                 for (lo, hi), lab in zip(HIST_BINS, HIST_LBL)]
        masks += [("n_metadata_fields", str(k), nm == k) for k in [0, 1, 2, 3]]
        for var, lab, m in masks:
            n = int(m.sum())
            if n < 2:
                continue
            tb = tt[m]
            mb = mar0(tb, np.random.default_rng(SEED))
            row = {"split": split, "var": var, "bin": lab, "n": n}
            for c, bl in STRAT_BRANCHES:
                p = dd[c].to_numpy(float)[m]
                row[bl] = float(sa_of(p, tb, mb))
                row[bl + "_ci95"] = boot_sa(p, tb, np.random.default_rng(SEED))
            rows.append(row)
    res["strat"] = rows
    for var in ["n_history", "n_metadata_fields"]:
        print(f"  -- {var} (LLM-only) --")
        for lab in (HIST_LBL if var == "n_history" else ["0", "1", "2", "3"]):
            e = [r for r in rows if r["var"] == var and r["bin"] == lab]
            line = f"  {lab:<8}"
            for r in e:
                lo, hi = r["LLM-only_ci95"]
                line += (f" | {r['split'][:4]} n={r['n']:>4} SA={r['LLM-only']:+.3f}"
                         f" ({lo:+.3f},{hi:+.3f})")
            if len(e) == 2:
                a, b = e[0]["LLM-only_ci95"], e[1]["LLM-only_ci95"]
                line += "  overlap" if (a[0] <= b[1] and b[0] <= a[1]) else "  no overlap"
            print(line)

    res["expert_subsets"] = {}
    for dd, split in [(d, "evaluation"), (dc, "calibration")]:
        print(f"\n=== 5. With and without an expert estimate ({split}) ===")
        tt = dd.effort_true.to_numpy(float)
        ex, et = dd.expert_est, dd.effort_true
        subsets = {"expert_differs": ex.notna() & (ex != et),
                   "expert_equals": ex.notna() & (ex == et),
                   "expert_absent": ex.isna()}
        res["expert_subsets"][split] = {}
        for name, m in subsets.items():
            m = m.to_numpy()
            ts = tt[m]
            ms = mar0(ts, np.random.default_rng(SEED))
            sas = {lab: float(sa_of(dd[c].to_numpy(float)[m], ts, ms))
                   for c, lab in BRANCHES}
            pe_, pd_, pa_ = (dd[c].to_numpy(float)[m]
                             for c in ["pred_ensemble", "pred_det", "pred_atlm"])
            r = {"n": int(m.sum()), "sa": sas,
                 "dsa_ens_det": float(sas["Ensemble"] - sas["Deterministic"]),
                 "dsa_ens_det_ci95": boot_dsa(pe_, pd_, ts, np.random.default_rng(SEED)),
                 "dsa_ens_atlm": float(sas["Ensemble"] - sas["ATLM"]),
                 "dsa_ens_atlm_ci95": boot_dsa(pe_, pa_, ts, np.random.default_rng(SEED))}
            res["expert_subsets"][split][name] = r
            print(f"  {name:<15} n={r['n']:>5}  " +
                  "  ".join(f"{k}={v:.3f}" for k, v in sas.items()))
            print(f"  {'':<15} Ens-Det {r['dsa_ens_det']:+.4f} "
                  f"CI ({r['dsa_ens_det_ci95'][0]:+.4f}, {r['dsa_ens_det_ci95'][1]:+.4f})   "
                  f"Ens-ATLM {r['dsa_ens_atlm']:+.4f} "
                  f"CI ({r['dsa_ens_atlm_ci95'][0]:+.4f}, {r['dsa_ens_atlm_ci95'][1]:+.4f})")

    json.dump(res, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
