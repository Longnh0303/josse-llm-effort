"""SPEC 09 checkpoint 3 — bảng số thô cho E1a, E1b, E2, E3, E4. CHỈ đọc CSV, KHÔNG gọi LLM.

Không diễn giải. Mọi định nghĩa dưới đây khai báo TRƯỚC khi thấy số:

  E1a (nhớ tiêu đề):  chuẩn hoá = chữ thường + gộp khoảng trắng.
                      exact match trên chuỗi đã chuẩn hoá.
                      token-F1 kiểu SQuAD: token = \\w+ (chữ thường), đếm đa tập.
                      abstain ("UNKNOWN") tính EM = 0, F1 = 0.
                      Đối chứng: mỗi task ghép với tiêu đề của một task KHÁC cùng
                      project trong tập evaluation, chọn ngẫu nhiên (rng seed 0).
                      Project chỉ có 1 task trong evaluation → không có đối chứng, loại
                      khỏi phép so cặp (báo số task bị loại).
  E1b (nhớ effort):   tỷ lệ abstain; trên tập có trả lời: SA của câu trả lời, của
                      rolling median và của E2 (không exemplar) trên CÙNG tập,
                      MAR_P0 ước lượng trên chính tập đó; số câu trả lời trùng khít
                      effort_true.
  E2, E3 (Δ_LLM):     w, c fit trên calibration của CHÍNH model/prompt đó bằng đúng
                      thủ tục fusion.py (LOO-CV trên lưới w, c = mean log-residual).
                      Báo SA LLM-only (CI), MdAR, SA Ens, Ens − Det (CI task + CI
                      project), Wilcoxon, Â12, tương quan lỗi log(pred/true) LLM–Det.
  E4 (chạy lại):      w, c KHOÁ = data/fusion_meta_2500.json (không có cal lượt 2).
                      Như trên + % task pred_llm trùng khít lượt 12/09.

Bootstrap: 10.000 lần, seed 42, MAR_P0 ước lượng lại mỗi lần (revision_numbers.py).

Kiểm tra mã: chạy lại thủ tục trên lượt 12/09 (predictions_2500.csv) phải ra đúng
w = 0.70 và Ens − Det = +0.0068 như data/revision_numbers.json. Số đó KHÔNG phải kết
quả mới, chỉ để chứng minh mã khớp — ghi ở khoá "check_1209".

Chạy:
  python src/extra_metrics.py
"""
import argparse
import collections
import datetime
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon

import inputs
from fusion import W_GRID, EPS
from revision_numbers import boot_dsa, boot_sa, cluster_boot_dsa
from step3_metrics import a12, mar0, sa_of

N = 2500
SEED = 42
SEED_CONTROL = 0
D = "data/"
BASE_EVAL = D + "predictions_2500.csv"
BASE_CAL = D + "predictions_cal_2500.csv"
FUSION_META = D + "fusion_meta_2500.json"

# id -> (eval csv, cal csv | None, run_meta eval, run_meta cal | None)
RUNS = {
    "E2_deepseek-v4-pro_noexemplar": (
        "predictions_2500_deepseek-v4-pro_noexemplar.csv",
        "predictions_2500_deepseek-v4-pro_noexemplar_cal.csv",
        "run_meta_deepseek-v4-pro_noexemplar_eval2500.json",
        "run_meta_deepseek-v4-pro_noexemplar_cal2500.json"),
    "E3_gpt-4.1_main": (
        "predictions_2500_gpt-4.1_main.csv",
        "predictions_2500_gpt-4.1_main_cal.csv",
        "run_meta_gpt-4.1_main_eval2500.json",
        "run_meta_gpt-4.1_main_cal2500.json"),
    # API chinh thuc, key tao 21/12/2026; ca cal va eval bi ngat mot lan vi het credit, resume.
    "E3_claude-sonnet-5_main": (
        "predictions_2500_claude-sonnet-5_main.csv",
        "predictions_2500_claude-sonnet-5_main_cal.csv",
        "run_meta_claude-sonnet-5_main_eval2500.json",
        "run_meta_claude-sonnet-5_main_cal2500.json"),
    # Gemini API chinh thuc, billing bat; khai bao SPEC 09 ngay 21/12/2026.
    "E3_gemini-3.6-flash_main": (
        "predictions_2500_gemini-3.6-flash_main.csv",
        "predictions_2500_gemini-3.6-flash_main_cal.csv",
        "run_meta_gemini-3.6-flash_main_eval2500.json",
        "run_meta_gemini-3.6-flash_main_cal2500.json"),
    "E4_deepseek-v4-pro_run2_main": (
        "predictions_2500_deepseek-v4-pro-run2_main.csv", None,
        "run_meta_deepseek-v4-pro-run2_main_eval2500.json", None),
}
E1A = D + "predictions_2500_deepseek-v4-pro_title_recall.csv"
E1B = D + "predictions_2500_deepseek-v4-pro_effort_recall.csv"
E1A_META = D + "run_meta_deepseek-v4-pro_title_recall_eval2500.json"
E1B_META = D + "run_meta_deepseek-v4-pro_effort_recall_eval2500.json"


# ---------------------------------------------------------------- helpers
def num(d, cols):
    for c in cols:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def lg(x):
    return np.log(np.clip(np.asarray(x, float), EPS, None))


def fit_wc(det, llm, true):
    """Đúng thủ tục fusion.py: chọn w bằng LOO-CV MAE(log), rồi log_c = mean residual."""
    ld, ll, lt = lg(det), lg(llm), lg(true)
    ok = np.isfinite(ld) & np.isfinite(ll) & np.isfinite(lt)
    ld, ll, lt = ld[ok], ll[ok], lt[ok]
    m = len(lt)
    best_w, best_err, grid = None, np.inf, {}
    for w in W_GRID:
        lgeo = w * ld + (1.0 - w) * ll
        r = lt - lgeo
        c_loo = (r.sum() - r) / (m - 1)
        e = float(np.mean(np.abs(lt - (lgeo + c_loo))))
        grid[str(float(w))] = e
        if e < best_err:
            best_w, best_err = float(w), e
    log_c = float(np.mean(lt - (best_w * ld + (1.0 - best_w) * ll)))
    return {"w": best_w, "log_c": log_c, "c": float(np.exp(log_c)),
            "n_fit": int(m), "loo_mae_log": grid}


def apply_wc(det, llm, w, log_c):
    return np.exp(w * lg(det) + (1.0 - w) * lg(llm) + log_c)


def check_aligned(d, base, label):
    """Cột tất định phải khớp lượt gốc từng dòng — nếu không, so sánh vô nghĩa."""
    assert list(d.task_id) == list(base.task_id), f"{label}: task_id lệch thứ tự"
    for c in ["effort_true", "pred_det", "pred_atlm", "pred_rolling_median"]:
        if c in d.columns:
            a, b = d[c].to_numpy(float), base[c].to_numpy(float)
            assert np.allclose(a, b, rtol=0, atol=1e-6), f"{label}: cột {c} lệch lượt gốc"


def delta_block(d, pe, m0):
    """Ens − Det trên tập evaluation: obs, CI task, CI project, Wilcoxon, Â12."""
    t = d.effort_true.to_numpy(float)
    pdt = d.pred_det.to_numpy(float)
    obs = sa_of(pe, t, m0) - sa_of(pdt, t, m0)
    ci_t = boot_dsa(pe, pdt, t, np.random.default_rng(SEED))
    dd = d[["project", "effort_true", "pred_det"]].reset_index(drop=True).copy()
    dd["_ens"] = pe
    ci_p, k = cluster_boot_dsa(dd, "_ens", "pred_det", np.random.default_rng(SEED))
    ee, ed = np.abs(pe - t), np.abs(pdt - t)
    st, pv = wilcoxon(ee, ed)
    return {"obs": float(obs), "ci95_task": ci_t, "ci95_project": ci_p,
            "n_projects": k, "wilcoxon_W": float(st), "wilcoxon_p": float(pv),
            "a12": float(a12(ee, ed)), "share_better": float(np.mean(ee < ed))}


def model_block(d, wc, m0, label):
    t = d.effort_true.to_numpy(float)
    pl = d.pred_llm.to_numpy(float)
    pdt = d.pred_det.to_numpy(float)
    pe = apply_wc(pdt, pl, wc["w"], wc["log_c"])
    el, edt = lg(pl) - lg(t), lg(pdt) - lg(t)
    r = {"sa_llm": float(sa_of(pl, t, m0)),
         "sa_llm_ci95": boot_sa(pl, t, np.random.default_rng(SEED)),
         "mdar_llm": float(np.median(np.abs(pl - t))),
         "n_distinct_llm": int(pd.Series(pl).nunique()),
         "sa_det": float(sa_of(pdt, t, m0)),
         "sa_ens": float(sa_of(pe, t, m0)),
         "mdar_ens": float(np.median(np.abs(pe - t))),
         "ens_minus_det": delta_block(d, pe, m0),
         "err_corr_llm_det": {"pearson": float(pearsonr(el, edt)[0]),
                              "spearman": float(spearmanr(el, edt)[0])}}
    x = r["ens_minus_det"]
    print(f"  {label:<32} w={wc['w']:.2f} c={wc['c']:.4f} | SA LLM {r['sa_llm']:+.3f} "
          f"({r['sa_llm_ci95'][0]:+.3f},{r['sa_llm_ci95'][1]:+.3f}) | "
          f"Ens-Det {x['obs']:+.4f} task({x['ci95_task'][0]:+.4f},{x['ci95_task'][1]:+.4f}) "
          f"proj({x['ci95_project'][0]:+.4f},{x['ci95_project'][1]:+.4f}) | "
          f"rho(LLM,Det) {r['err_corr_llm_det']['pearson']:.3f}")
    return r, pe


# ---------------------------------------------------------------- E1a
def norm(s):
    return re.sub(r"\s+", " ", str(s).lower()).strip()


def toks(s):
    return re.findall(r"\w+", str(s).lower())


def f1(a, b):
    ta, tb = toks(a), toks(b)
    if not ta or not tb:
        return 0.0
    common = sum((collections.Counter(ta) & collections.Counter(tb)).values())
    if common == 0:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def boot_mean_diff(x, y, rng, n_boot=10000):
    n = len(x)
    diff = x - y
    out = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return [float(v) for v in np.percentile(out, [2.5, 97.5])]


def e1a(base):
    d = inputs.load(E1A, N, "E1a")
    d = num(d, ["effort_true", "pred_det", "pred_rolling_median"])
    check_aligned(d, base, "E1a")
    ab = d.abstain.astype(str).str.lower().eq("true").to_numpy()
    ans = d.answer.fillna("").astype(str).to_numpy()
    title = d.true_title.fillna("").astype(str).to_numpy()
    em = np.array([(not a_) and norm(x) == norm(y) for x, y, a_ in zip(ans, title, ab)])
    fs = np.array([0.0 if a_ else f1(x, y) for x, y, a_ in zip(ans, title, ab)])

    # đối chứng: tiêu đề một task khác cùng project, seed 0
    rng = np.random.default_rng(SEED_CONTROL)
    ctrl = np.full(len(d), -1)
    for _, g in d.groupby("project", sort=True):
        ix = g.index.to_numpy()
        if len(ix) < 2:
            continue
        for i in ix:
            others = ix[ix != i]
            ctrl[i] = others[rng.integers(0, len(others))]
    has = ctrl >= 0
    em_c = np.array([h and (not a_) and norm(x) == norm(title[j])
                     for x, j, a_, h in zip(ans, ctrl, ab, has)])
    fs_c = np.array([0.0 if (a_ or not h) else f1(x, title[j])
                     for x, j, a_, h in zip(ans, ctrl, ab, has)])

    r = {"n": len(d), "n_abstain": int(ab.sum()),
         "exact_match": {"n": int(em.sum()), "rate": float(em.mean())},
         "token_f1_mean": float(fs.mean()),
         "token_f1_median": float(np.median(fs)),
         "share_f1_eq_1": float(np.mean(fs == 1.0)),
         "share_f1_ge_0_5": float(np.mean(fs >= 0.5)),
         "exact_match_task_ids": d.task_id[em].tolist(),
         "control": {"n_with_control": int(has.sum()),
                     "n_excluded_single_task_project": int((~has).sum()),
                     "exact_match_n": int(em_c[has].sum()),
                     "exact_match_rate": float(em_c[has].mean()),
                     "token_f1_mean": float(fs_c[has].mean()),
                     "share_f1_ge_0_5": float(np.mean(fs_c[has] >= 0.5))},
         "paired_on_control_subset": {
             "n": int(has.sum()),
             "f1_mean_true": float(fs[has].mean()),
             "f1_mean_control": float(fs_c[has].mean()),
             "f1_diff": float(fs[has].mean() - fs_c[has].mean()),
             "f1_diff_ci95": boot_mean_diff(fs[has], fs_c[has],
                                            np.random.default_rng(SEED)),
             "em_true": int(em[has].sum()), "em_control": int(em_c[has].sum())},
         "definitions": {"normalize": "lower + collapse whitespace",
                         "tokens": "regex \\w+ on lowercased text, multiset overlap",
                         "abstain": "answer UNKNOWN -> EM=0, F1=0",
                         "control": "other task, same project, eval set, rng seed 0"}}
    p = r["paired_on_control_subset"]
    print(f"\n=== E1a: nhớ tiêu đề (n={r['n']}, abstain {r['n_abstain']}) ===")
    print(f"  EM {r['exact_match']['n']}/{r['n']}   F1 mean {r['token_f1_mean']:.4f}  "
          f"median {r['token_f1_median']:.4f}  F1=1: {100*r['share_f1_eq_1']:.2f}%  "
          f"F1>=.5: {100*r['share_f1_ge_0_5']:.2f}%")
    print(f"  doi chung (n={p['n']}): F1 that {p['f1_mean_true']:.4f} vs "
          f"doi chung {p['f1_mean_control']:.4f}  diff {p['f1_diff']:+.4f} "
          f"CI ({p['f1_diff_ci95'][0]:+.4f},{p['f1_diff_ci95'][1]:+.4f})  "
          f"EM {p['em_true']} vs {p['em_control']}")
    return r


# ---------------------------------------------------------------- E1b
def e1b(base, e2_eval):
    d = inputs.load(E1B, N, "E1b")
    d = num(d, ["effort_true", "pred_det", "pred_rolling_median", "answer"])
    check_aligned(d, base, "E1b")
    ab = d.abstain.astype(str).str.lower().eq("true").to_numpy()
    m = ~ab
    t = d.effort_true.to_numpy(float)[m]
    m0 = mar0(t, np.random.default_rng(SEED))
    pa = d.answer.to_numpy(float)[m]
    prm = d.pred_rolling_median.to_numpy(float)[m]
    pe2 = e2_eval.pred_llm.to_numpy(float)[m]
    r = {"n": len(d), "n_abstain": int(ab.sum()), "abstain_rate": float(ab.mean()),
         "answered": {"n": int(m.sum()), "mar_p0": float(m0),
                      "sa_answer": float(sa_of(pa, t, m0)),
                      "sa_rolling_median": float(sa_of(prm, t, m0)),
                      "sa_e2_noexemplar": float(sa_of(pe2, t, m0)),
                      "mdar_answer": float(np.median(np.abs(pa - t))),
                      "mdar_rolling_median": float(np.median(np.abs(prm - t))),
                      "n_answer_equals_true": int(np.sum(pa == t)),
                      "n_distinct_answer": int(pd.Series(pa).nunique()),
                      "task_ids": d.task_id[m].tolist()},
         "abstain_raw_counts": d.raw_llm[ab].astype(str).str.strip()
                                .value_counts().head(10).to_dict()}
    a = r["answered"]
    print(f"\n=== E1b: nhớ effort (abstain {r['n_abstain']}/{r['n']}) ===")
    print(f"  tren {a['n']} task co tra loi: SA answer {a['sa_answer']:+.3f}  "
          f"rolling median {a['sa_rolling_median']:+.3f}  E2 {a['sa_e2_noexemplar']:+.3f}  "
          f"trung khit effort_true {a['n_answer_equals_true']}")
    return r


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=D + "extra_metrics.json")
    args = ap.parse_args()
    num_cols = ["effort_true", "pred_det", "pred_atlm", "pred_llm",
                "pred_rolling_median", "pred_ensemble"]
    base = num(inputs.load(BASE_EVAL, N, "12/09 eval"), num_cols)
    base_cal = num(inputs.load(BASE_CAL, N, "12/09 cal"), num_cols)
    fm = json.load(open(FUSION_META))
    t = base.effort_true.to_numpy(float)
    m0 = mar0(t, np.random.default_rng(SEED))
    res = {"spec": "additional-runs",
           "run_date": datetime.date.today().isoformat(),
           "n": N, "n_boot": 10000, "seed": SEED, "mar_p0_eval": float(m0)}

    # ---- kiểm tra mã trên lượt 12/09 ----
    print("\n=== KIEM TRA MA: lap lai luot 12/09 ===")
    wc0 = fit_wc(base_cal.pred_det, base_cal.pred_llm, base_cal.effort_true)
    assert abs(wc0["w"] - fm["w"]) < 1e-9 and abs(wc0["log_c"] - fm["log_c"]) < 1e-9, \
        f"fit_wc khong khop fusion_meta: {wc0['w']}, {wc0['log_c']}"
    pe0 = apply_wc(base.pred_det, base.pred_llm, wc0["w"], wc0["log_c"])
    assert np.allclose(pe0, base.pred_ensemble.to_numpy(float), rtol=1e-9), \
        "Ensemble tinh lai khong khop pred_ensemble"
    chk, _ = model_block(base, wc0, m0, "12/09 deepseek main (kiem tra)")
    res["check_1209"] = {"note": "chi de kiem tra ma; so cua luot 12/09, KHONG phai ket qua moi",
                         "w": wc0["w"], "c": wc0["c"], **chk}

    # ---- E2, E3, E4 ----
    print("\n=== E2 / E3 / E4: Delta_LLM = Ens - Det ===")
    res["runs"] = {}
    frames = {}
    for rid, (fe, fc, me, mc) in RUNS.items():
        d = num(inputs.load(D + fe, N, rid), num_cols)
        check_aligned(d, base, rid)
        assert d.pred_llm.notna().all(), f"{rid}: pred_llm co NaN"
        meta = {"eval": json.load(open(D + me))}
        if fc:
            dc = num(inputs.load(D + fc, N, rid + " cal"), num_cols)
            check_aligned(dc, base_cal, rid + " cal")
            meta["cal"] = json.load(open(D + mc))
            wc = fit_wc(dc.pred_det, dc.pred_llm, dc.effort_true)
            wc["source"] = "fit tren calibration cua chinh lan chay nay (thu tuc fusion.py)"
        else:
            wc = {"w": fm["w"], "log_c": fm["log_c"], "c": fm["c"],
                  "source": FUSION_META + " (khoa, khong co cal luot 2)"}
        r, _ = model_block(d, wc, m0, rid)
        r["fusion"] = wc
        r["model"] = meta["eval"]["llm_model"]
        r["run_date"] = {k: v.get("run_date") for k, v in meta.items()}
        r["n_err"] = {k: v.get("n_err") for k, v in meta.items()}
        r["sources"] = {"eval": D + fe, "cal": (D + fc) if fc else None}
        if rid.startswith("E4"):
            same = d.pred_llm.to_numpy(float) == base.pred_llm.to_numpy(float)
            r["identical_to_1209"] = {"n": int(same.sum()), "share": float(same.mean())}
            lr = lg(d.pred_llm) - lg(base.pred_llm)
            r["log_ratio_run2_vs_1209"] = {
                "median_abs": float(np.median(np.abs(lr))),
                "share_within_factor_2": float(np.mean(np.abs(lr) <= np.log(2)))}
            print(f"  {'':<32} trung khit luot 12/09: {same.sum()}/{N} "
                  f"({100*same.mean():.1f}%)")
        res["runs"][rid] = r
        frames[rid] = d

    # ---- E1a, E1b ----
    res["E1a_title_recall"] = e1a(base)
    res["E1a_title_recall"]["model"] = json.load(open(E1A_META))["llm_model"]
    res["E1b_effort_recall"] = e1b(base, frames["E2_deepseek-v4-pro_noexemplar"])
    res["E1b_effort_recall"]["model"] = json.load(open(E1B_META))["llm_model"]

    res["pending"] = []
    json.dump(res, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\nGhi {args.out}")


if __name__ == "__main__":
    main()
