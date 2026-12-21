"""SPEC 06 — do on dinh cua trong so fusion w (CHAN DOAN, khong doi w da khoa).

Lap lai dung thu tuc cua src/fusion.py (LOO-CV tren log-MAE, c uoc luong LOO) tren
cac mau bootstrap cua TAP CALIBRATION, ghi lai w nao duoc chon moi lan. Cho biet
vung w kha di rong hay hep — thu duong cong LOO tai cuc tieu khong cho biet duoc
vi no gan nhu phang.

Khong dung bat ky effort_true nao cua tap evaluation.

    python src/w_stability.py --predictions-cal data/predictions_cal_2500.csv \
        --n-expected 2500 --out data/w_stability_2500.json
"""
import argparse
import json

import numpy as np

import inputs
from fusion import W_GRID, logs

N_BOOT = 2000
SEED = 0


def pick_w(ld, ll, lt):
    m = len(lt)
    errs = []
    for w in W_GRID:
        g = w * ld + (1.0 - w) * ll
        r = lt - g
        c_loo = (r.sum() - r) / (m - 1)
        errs.append(np.mean(np.abs(lt - (g + c_loo))))
    return float(W_GRID[int(np.argmin(errs))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions-cal", required=True)
    ap.add_argument("--n-expected", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = inputs.load(args.predictions_cal, args.n_expected, "calibration")
    ld, ll, lt = logs(d)
    n = len(lt)
    w_full = pick_w(ld, ll, lt)

    rng = np.random.default_rng(SEED)
    picks = np.empty(N_BOOT)
    for i in range(N_BOOT):
        ix = rng.integers(0, n, n)
        picks[i] = pick_w(ld[ix], ll[ix], lt[ix])

    vals, cnt = np.unique(picks, return_counts=True)
    freq = {f"{v:.2f}": int(c) for v, c in zip(vals, cnt)}
    lo, hi = np.percentile(picks, [5, 95])
    print(f"n = {n}   w tren toan tap = {w_full:.2f}")
    print("tan suat w duoc chon (bootstrap):")
    for v, c in sorted(zip(vals, cnt), key=lambda x: -x[1]):
        print(f"  w = {v:.2f}: {c:5d}  ({100*c/N_BOOT:5.1f}%)")
    print(f"khoang 90% (p5, p95) = ({lo:.2f}, {hi:.2f})")
    print(f"so lan chon w = 0.50: {freq.get('0.50', 0)}")

    json.dump({"source": args.predictions_cal, "n": n, "n_boot": N_BOOT,
               "seed": SEED, "w_full_sample": w_full, "freq": freq,
               "interval90": [float(lo), float(hi)],
               "note": "chan doan — w da khoa KHONG doi theo ket qua nay"},
              open(args.out, "w"), indent=2)
    print(f"Ghi {args.out}")


if __name__ == "__main__":
    main()
