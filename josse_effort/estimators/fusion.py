"""Calibrated geometric fusion, E = c * Det^w * LLM^(1-w).

w and c are estimated on the calibration sample and then applied once to the evaluation
sample. No evaluation effort is used to choose them.
"""
import argparse
import json

import numpy as np
import pandas as pd

from josse_effort.dataset import inputs

W_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
EPS = 1e-9


def logs(d):
    f = lambda c: np.log(np.clip(pd.to_numeric(d[c], errors="coerce")
                                 .to_numpy(float), EPS, None))
    return f("pred_det"), f("pred_llm"), f("effort_true")


def main():
    ap = argparse.ArgumentParser()
    inputs.add_input_args(ap, cal=True)
    ap.add_argument("--meta", default="data/fusion_meta.json")
    args = ap.parse_args()
    val = inputs.load(args.predictions_cal, args.n_expected, "calibration")
    ld, ll, lt = logs(val)
    ok = np.isfinite(ld) & np.isfinite(ll) & np.isfinite(lt)
    ld, ll, lt = ld[ok], ll[ok], lt[ok]
    m = len(lt)
    print(f"CALIBRATION: {m} tasks used to choose the parameters\n")

    print(f"{'w':>6} {'LOO MAE (log)':>14}")
    rows = []
    best_w, best_err = None, np.inf
    for w in W_GRID:
        lgeo = w * ld + (1.0 - w) * ll
        r = lt - lgeo
        s = r.sum()
        c_loo = (s - r) / (m - 1)
        err = np.mean(np.abs(lt - (lgeo + c_loo)))
        rows.append((float(w), float(err)))
        if err < best_err:
            best_w, best_err = float(w), err
    for w, e in rows:
        mark = "  <== selected" if w == best_w else ""
        print(f"{w:>6.2f} {e:>14.4f}{mark}")

    lgeo = best_w * ld + (1.0 - best_w) * ll
    log_c = float(np.mean(lt - lgeo))
    print(f"\n=== FIXED PARAMETERS (estimated on the calibration sample) ===")
    print(f"  w      = {best_w:.2f}   (det^{best_w:.2f} x llm^{1-best_w:.2f})")
    print(f"  log_c  = {log_c:+.4f}")
    print(f"  c      = {np.exp(log_c):.4f}")

    te = inputs.load(args.predictions, args.n_expected, "evaluation")
    tld, tll, _ = logs(te)
    fin = np.isfinite(tld) & np.isfinite(tll)
    pred = np.full(len(te), np.nan)
    pred[fin] = np.exp(best_w * tld[fin] + (1.0 - best_w) * tll[fin] + log_c)

    te["pred_ensemble_raw"] = np.exp(0.5 * tld + 0.5 * tll)
    te["pred_ensemble"] = pred
    for c in ["fusion_w", "fusion_log_c"]:
        if c in te.columns:
            te = te.drop(columns=[c])
    te.to_csv(args.predictions, index=False)
    print(f"\nApplied to the evaluation sample: {int(fin.sum())}/{len(te)} tasks with both branches")
    print(f"Updated {args.predictions}")

    print("\n=== PARAMETER LEAKAGE CHECK ===")
    ids_val = set(val.task_id)
    ids_test = set(te.task_id)
    print(f"  tasks in both samples          : {len(ids_val & ids_test)}")
    print(f"  w, c estimated on              : {m} calibration tasks")
    print(f"  evaluation efforts used        : none")

    json.dump({"w": best_w, "log_c": log_c, "c": float(np.exp(log_c)),
               "fitted_on": f"calibration (seed 43), {args.predictions_cal}",
               "applied_to": args.predictions, "n_val": m,
               "w_grid": W_GRID.tolist(),
               "loo_mae_log": {str(w): e for w, e in rows},
               "val_test_overlap": len(ids_val & ids_test)},
              open(args.meta, "w"), indent=2)
    print(f"Wrote {args.meta}")


if __name__ == "__main__":
    main()
