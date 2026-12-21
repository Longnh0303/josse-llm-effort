"""SPEC 00 Bước 3 — bảng SA, CI, kiểm định. CHỈ đọc data/predictions.csv.

Không gọi LLM. Không diễn giải. Chỉ xuất số.
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import inputs

SEED = 42
N_BOOT = 10000
BRANCHES = [("pred_rolling_median", "Rolling median"),
            ("pred_knn", "kNN (top-10)"),
            ("pred_atlm", "ATLM"),
            ("pred_det", "Deterministic (gộp)"),
            ("pred_llm", "LLM-only"),
            ("pred_ensemble", "Ensemble")]


def mar0(true, rng, runs=1000):
    """MAR của đoán ngẫu nhiên — mẫu số của SA (Shepperd & MacDonell)."""
    n = len(true)
    return np.mean([np.mean(np.abs(true[rng.integers(0, n, n)] - true))
                    for _ in range(runs)])


def sa_of(pred, true, m0):
    return 1.0 - np.mean(np.abs(pred - true)) / m0


def a12(x, y):
    """Vargha-Delaney Â₁₂: P(x < y) + 0.5·P(x = y) trên |lỗi| (nhỏ hơn = tốt hơn)."""
    n = len(x)
    gt = sum(1 for a, b in zip(x, y) if a < b)
    eq = sum(1 for a, b in zip(x, y) if a == b)
    return (gt + 0.5 * eq) / n


def main():
    ap = argparse.ArgumentParser()
    inputs.add_input_args(ap, cal=False)
    ap.add_argument("--fusion-meta", default="data/fusion_meta.json")
    ap.add_argument("--out", default="data/step3_metrics.json")
    args = ap.parse_args()
    d = inputs.load(args.predictions, args.n_expected, "evaluation").copy()
    for c in [b for b, _ in BRANCHES] + ["effort_true", "expert_est"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    true = d.effort_true.to_numpy(float)
    rng = np.random.default_rng(SEED)
    m0 = mar0(true, rng)

    print(f"n = {len(d)}   MAR_random = {m0:,.0f}\n")

    # ---------- 1. bảng SA + đối chiếu ----------
    # Cot "SA cu" DA BO: do la so cua mot lan chay co code da xoa, khong phai
    # lan chay n=400 hien tai. Doi chieu hai co mau: xem specs/06-scale-up.md.
    print("=== 1. SA ===")
    print(f"{'Nhanh':<22} {'SA':>8} {'MAR':>12} {'n_distinct':>11}")
    sa_new = {}
    for col, lab in BRANCHES:
        p = d[col].to_numpy(float)
        s = sa_of(p, true, m0)
        sa_new[lab] = s
        print(f"{lab:<22} {s:>8.3f} "
              f"{np.mean(np.abs(p-true)):>12,.0f} {d[col].nunique():>11,}")

    # ---------- 2. bootstrap CI cho dSA ----------
    print(f"\n=== 2. BOOTSTRAP 95% CI cho dSA (ensemble - ATLM), {N_BOOT:,} lan ===")
    pe = d.pred_ensemble.to_numpy(float)
    pa = d.pred_atlm.to_numpy(float)
    obs = sa_of(pe, true, m0) - sa_of(pa, true, m0)
    rb = np.random.default_rng(SEED)
    n = len(true)
    boots = np.empty(N_BOOT)
    for i in range(N_BOOT):
        ix = rb.integers(0, n, n)
        t2 = true[ix]
        mm = np.mean(np.abs(t2[rb.integers(0, n, n)] - t2))
        boots[i] = (sa_of(pe[ix], t2, mm) - sa_of(pa[ix], t2, mm))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"  dSA quan sat = {obs:+.4f}")
    print(f"  95% CI       = ({lo:+.4f}, {hi:+.4f})")
    print(f"  CI co chua 0 khong: {'CO' if lo <= 0 <= hi else 'KHONG'}")

    # ---------- 3. Wilcoxon + A12 ----------
    print("\n=== 3. WILCOXON + VARGHA-DELANEY (ensemble vs ATLM) ===")
    ae = np.abs(pe - true)
    aa = np.abs(pa - true)
    st, pv = wilcoxon(ae, aa)
    print(f"  Wilcoxon signed-rank: W = {st:,.0f}   p = {pv:.4f}")
    print(f"  A12 (ensemble tot hon ATLM) = {a12(ae, aa):.4f}   [0.5 = khong khac]")
    print(f"  so task ensemble tot hon: {(ae < aa).sum()}/{len(d)}")

    # ---------- 4. cắt 5% task lớn nhất ----------
    print("\n=== 4. SAU KHI CAT 5% TASK EFFORT LON NHAT ===")
    thr = np.percentile(true, 95)
    keep = true <= thr
    print(f"  nguong effort_true = {thr:,.0f} GIAY; giu {keep.sum()}/{len(d)} task")
    t2 = true[keep]
    m2 = mar0(t2, np.random.default_rng(SEED))
    s_e = sa_of(pe[keep], t2, m2)
    s_a = sa_of(pa[keep], t2, m2)
    print(f"  SA ATLM     = {s_a:.3f}")
    print(f"  SA Ensemble = {s_e:.3f}")
    print(f"  dSA         = {s_e - s_a:+.4f}")
    # dSA tren tap da cat doi mau so (MAR_random nho hon) — doi chieu bang MAR de
    # tach phan thay doi that khoi phan do mau so.
    rel_full = 1.0 - np.mean(np.abs(pe - true)) / np.mean(np.abs(pa - true))
    rel_trim = 1.0 - np.mean(np.abs(pe[keep] - t2)) / np.mean(np.abs(pa[keep] - t2))
    tail = ~keep
    tail_win = float(np.mean(np.abs(pe[tail] - true[tail]) < np.abs(pa[tail] - true[tail])))
    print(f"  giam MAR so voi ATLM: toan tap {100*rel_full:.1f}%  |  sau cat {100*rel_trim:.1f}%")
    print(f"  rieng {int(tail.sum())} task duoi: ensemble tot hon ATLM o {100*tail_win:.1f}%")

    # ---------- 4b. dSA KHI BO HANG SO HIEU CHINH c (giu w, dat c = 1) ----------
    print("\n=== 4b. dSA KHONG CO HANG SO HIEU CHINH (giu w, c = 1) ===")
    fm = json.load(open(args.fusion_meta))
    w_ = fm["w"]
    ld_ = np.log(np.clip(d.pred_det.to_numpy(float), 1e-9, None))
    ll_ = np.log(np.clip(d.pred_llm.to_numpy(float), 1e-9, None))
    pe_noc = np.exp(w_ * ld_ + (1.0 - w_) * ll_)
    s_noc = sa_of(pe_noc, true, m0)
    dsa_noc = s_noc - sa_of(pa, true, m0)
    print(f"  nguon w: {args.fusion_meta}  (w = {w_:.2f}, c bi bo)")
    print(f"  SA Ensemble (c=1) = {s_noc:.4f}")
    print(f"  dSA (c=1)         = {dsa_noc:+.4f}")
    print(f"  dSA (co c)        = {obs:+.4f}")

    # ---------- 5. tập con có expert_est — SPEC 03 DA HUY, giu de luu vet ----------
    print("\n=== 5. RIENG TAP CON CO expert_est (SPEC 03 DA HUY — chi luu vet) ===")
    sub = d[d.expert_est.notna()]
    ts = sub.effort_true.to_numpy(float)
    ms = mar0(ts, np.random.default_rng(SEED))
    print(f"  n = {len(sub)}   MAR_random = {ms:,.0f}")
    lab_sub, lab_all = f"SA ({len(sub)})", f"SA ({len(d)})"
    print(f"  {'Nhanh':<22} {lab_sub:>9} {lab_all:>9} {'chenh':>8}")
    for col, lab in BRANCHES:
        s = sa_of(sub[col].to_numpy(float), ts, ms)
        print(f"  {lab:<22} {s:>9.3f} {sa_new[lab]:>9.3f} {s-sa_new[lab]:>+8.3f}")
    se = sa_of(sub.expert_est.to_numpy(float), ts, ms)
    print(f"  {'Expert estimate':<22} {se:>9.3f} {'—':>9} {'—':>8}")
    print(f"\n  effort_true tren {len(sub)} task: median={np.median(ts):,.0f} "
          f"(toan bo: {np.median(true):,.0f})")

    json.dump({"n": len(d), "mar_random": m0, "sa": sa_new,
               "dsa_obs": obs, "dsa_ci95": [lo, hi],
               "wilcoxon_W": float(st), "wilcoxon_p": float(pv),
               "a12": a12(ae, aa),
               "trimmed": {"threshold": float(thr), "n": int(keep.sum()),
                           "sa_atlm": s_a, "sa_ensemble": s_e,
                           "dsa": s_e - s_a,
                           "mar_reduction_full": float(rel_full),
                           "mar_reduction_trimmed": float(rel_trim),
                           "tail_n": int(tail.sum()),
                           "tail_ensemble_better": tail_win},
               "no_calibration": {"w": w_, "sa_ensemble": s_noc, "dsa": dsa_noc},
               "source": args.predictions, "fusion_meta": args.fusion_meta,
               "n_boot": N_BOOT, "seed": SEED},
              open(args.out, "w"), indent=2)
    print(f"\nGhi {args.out}")


if __name__ == "__main__":
    main()
