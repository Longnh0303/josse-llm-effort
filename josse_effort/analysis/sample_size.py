"""Can a sample of 400 tasks resolve an effect of this size?

Draws 2,000 subsamples of 400 evaluation tasks without replacement and reports the
distribution of the gain over ATLM with w and c fixed. Reads stored predictions only.

Usage: python -m josse_effort.analysis.sample_size
"""
import json

import numpy as np
import pandas as pd

OUT = "data/subsample_power.json"
N_SUB = 2000
SUB_N = 400
SEED = 1
REF_N400 = 0.010908017964624261


def sa_diff(pe, pa, t, m0):
    return (np.mean(np.abs(pa - t)) - np.mean(np.abs(pe - t))) / m0


def mar0(t, seed=42, runs=1000):
    r = np.random.default_rng(seed)
    n = len(t)
    return np.mean([np.mean(np.abs(t[r.integers(0, n, n)] - t)) for _ in range(runs)])


def no_c(pred_file, meta_file):
    """Gain over ATLM with the same w and c = 1."""
    d = pd.read_csv(pred_file)
    w = json.load(open(meta_file))["w"]
    t = d.effort_true.to_numpy(float)
    m0 = mar0(t)
    pa = d.pred_atlm.to_numpy(float)
    pe = d.pred_ensemble.to_numpy(float)
    pn = np.exp(w * np.log(d.pred_det.to_numpy(float))
                + (1 - w) * np.log(d.pred_llm.to_numpy(float)))
    with_c = sa_diff(pe, pa, t, m0)
    without = sa_diff(pn, pa, t, m0)
    return {"w": w, "dsa_with_c": float(with_c), "dsa_without_c": float(without),
            "share_lost_without_c": float(1 - without / with_c)}


def main():
    d = pd.read_csv("data/predictions_2500.csv")
    assert len(d) == 2500, len(d)
    t = d.effort_true.to_numpy(float)
    pe = d.pred_ensemble.to_numpy(float)
    pa = d.pred_atlm.to_numpy(float)

    rng = np.random.default_rng(SEED)
    ds = np.empty(N_SUB)
    for i in range(N_SUB):
        ix = rng.choice(len(d), SUB_N, replace=False)
        tt = t[ix]
        m0 = np.mean(np.abs(tt[rng.integers(0, SUB_N, SUB_N)] - tt))
        ds[i] = sa_diff(pe[ix], pa[ix], tt, m0)

    lo, hi = np.percentile(ds, [2.5, 97.5])
    full = json.load(open("data/step3_metrics_2500.json"))["dsa_obs"]
    out = {
        "source": "data/predictions_2500.csv (w, c fixed in data/fusion_meta_2500.json)",
        "n_subsamples": N_SUB, "subsample_size": SUB_N, "seed": SEED,
        "dsa_full_2500": float(full),
        "sub_mean": float(ds.mean()), "sub_ci95": [float(lo), float(hi)],
        "sub_ci95_width": float(hi - lo),
        "width_over_effect": float((hi - lo) / full),
        "n400_run_dsa": REF_N400,
        "n400_run_percentile": float(100 * np.mean(ds < REF_N400)),
        "share_dsa_le_0": float(np.mean(ds <= 0)),
        "no_calibration": {
            "n400": no_c("data/predictions.csv", "data/fusion_meta.json"),
            "n2500": no_c("data/predictions_2500.csv", "data/fusion_meta_2500.json")},
    }
    json.dump(out, open(OUT, "w"), indent=2)
    print(json.dumps(out, indent=2))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
