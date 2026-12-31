"""Checks of the evaluation protocol. No LLM call; writes data/protocol_checks.json.

Run after dataset/worklog.py and estimators/deterministic_available.py.
  K1  deterministic branch on histories of known efforts, with the LLM predictions kept
  K2  LLM contribution against a deterministic branch with its own calibration constant
  K3  bot-logged issues (every entry by githubbot or jira-bot) and the others
  K4  ensemble minus LLM alone
  K5  unit conversion and error profile of each estimator
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import datetime
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from josse_effort.analysis.additional_runs import apply_wc, fit_wc, lg
from josse_effort.analysis.intervals import boot_dsa, cluster_boot_dsa
from josse_effort.analysis.metrics import mar0, sa_of

SEED, N = 42, 2500
LLMS = {"deepseek-v4-pro": ("predictions_2500.csv", "predictions_cal_2500.csv"),
        "gpt-4.1": ("predictions_2500_gpt-4.1_main.csv", "predictions_2500_gpt-4.1_main_cal.csv"),
        "claude-sonnet-5": ("predictions_2500_claude-sonnet-5_main.csv",
                            "predictions_2500_claude-sonnet-5_main_cal.csv"),
        "gemini-3.6-flash": ("predictions_2500_gemini-3.6-flash_main.csv",
                             "predictions_2500_gemini-3.6-flash_main_cal.csv")}
COLS = ["effort_true", "expert_est", "pred_det", "pred_atlm", "pred_knn", "pred_rolling_median",
        "pred_llm"]


def rd(f):
    d = pd.read_csv("data/" + f, keep_default_na=False, na_values=[""])
    assert len(d) == N, f
    for c in COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def dsa(job):
    """SA difference of `a` and `b` with task and, if given, project intervals."""
    name, a, b, t, proj = job
    m0 = mar0(t, np.random.default_rng(SEED))
    r = {"n": len(t), "obs": float(sa_of(a, t, m0) - sa_of(b, t, m0)),
         "sa_a": float(sa_of(a, t, m0)), "sa_b": float(sa_of(b, t, m0)),
         "ci95_task": boot_dsa(a, b, t, np.random.default_rng(SEED))}
    if proj is not None:
        q = pd.DataFrame({"project": proj, "effort_true": t, "a": a, "b": b})
        r["ci95_project"], r["n_projects"] = cluster_boot_dsa(q, "a", "b", np.random.default_rng(SEED))
    return name, r


def main():
    E = {k: rd(e) for k, (e, _) in LLMS.items()}
    C = {k: rd(c) for k, (_, c) in LLMS.items()}
    b, bc = E["deepseek-v4-pro"], C["deepseek-v4-pro"]
    for k in LLMS:
        assert (E[k].task_id == b.task_id).all() and (C[k].task_id == bc.task_id).all()
    t, tc = b.effort_true.to_numpy(float), bc.effort_true.to_numpy(float)
    pr, prc = b.project.to_numpy(), bc.project.to_numpy()
    det, detc = b.pred_det.to_numpy(float), bc.pred_det.to_numpy(float)
    m0 = mar0(t, np.random.default_rng(SEED))
    av = {s: pd.read_csv(f"data/available_det_{s}.csv") for s in ("eval", "cal")}
    assert (av["eval"].task_id == b.task_id).all() and (av["cal"].task_id == bc.task_id).all()
    wl = pd.read_parquet("data/worklog.parquet").set_index("task_id")
    bot = wl.bot_logged.loc[b.task_id].to_numpy()
    botc = wl.bot_logged.loc[bc.task_id].to_numpy()

    log_cdet = float(np.mean(lg(tc) - lg(detc)))
    cdet = float(np.exp(log_cdet))
    res = {"run_date": datetime.date.today().isoformat(), "n": N,
           "mar_p0": float(m0), "exposure": json.load(open("data/available_exposure.json")),
           "K2_c_det": {"log_c": log_cdet, "c": cdet, "sa_det": float(sa_of(det, t, m0)),
                        "sa_cdet": float(sa_of(cdet * det, t, m0))}, "fits": {}}
    jobs = []
    da, dac = (av[s].pred_det.to_numpy(float) for s in ("eval", "cal"))
    aa = av["eval"].pred_atlm.to_numpy(float)
    ka = av["eval"].pred_knn.to_numpy(float)
    res["K1_sa"] = {"atlm": float(sa_of(aa, t, m0)), "knn": float(sa_of(ka, t, m0)),
                    "det": float(sa_of(da, t, m0)),
                    "mdar_det": float(np.median(np.abs(da - t)))}
    jobs += [("K1|det_avail - det_main", da, det, t, pr), ("K1|det_avail - atlm_avail", da, aa, t, pr)]
    ens, ensc = {}, {}
    for k in LLMS:
        l, lc = E[k].pred_llm.to_numpy(float), C[k].pred_llm.to_numpy(float)
        f = fit_wc(detc, lc, tc)
        fa = fit_wc(dac, lc, tc)
        res["fits"][k] = {"main": {"w": f["w"], "c": f["c"]}, "avail": {"w": fa["w"], "c": fa["c"]}}
        ens[k], ensc[k] = apply_wc(det, l, f["w"], f["log_c"]), apply_wc(detc, lc, f["w"], f["log_c"])
        ea = apply_wc(da, l, fa["w"], fa["log_c"])
        jobs += [(f"K1|{k}|ens_avail - det_avail", ea, da, t, pr),
                 (f"main|{k}|ens - det", ens[k], det, t, pr),
                 (f"K2|{k}|ens - cdet*det", ens[k], cdet * det, t, pr),
                 (f"K4|{k}|ens - llm", ens[k], l, t, pr)]
        for s, tt, dd, en, bb, pp in (("eval", t, det, ens[k], bot, pr), ("cal", tc, detc, ensc[k], botc, prc)):
            for g, m in (("bot", bb), ("human", ~bb)):
                jobs.append((f"K3|{k}|{s}|{g}|ens - det", en[m], dd[m], tt[m], pp[m]))
    for s, d_, bb in (("eval", b, bot), ("cal", bc, botc)):
        for g, m in (("bot", bb), ("human", ~bb)):
            jobs.append((f"K3|det - atlm|{s}|{g}", d_.pred_det.to_numpy(float)[m],
                         d_.pred_atlm.to_numpy(float)[m], d_.effort_true.to_numpy(float)[m],
                         d_.project.to_numpy()[m]))
        ex = d_.expert_est.notna().to_numpy()
        tt, dd = d_.effort_true.to_numpy(float), d_.pred_det.to_numpy(float)
        en = ens["deepseek-v4-pro"] if s == "eval" else ensc["deepseek-v4-pro"]
        for g, m in (("human & expert", ~bb & ex), ("human & no expert", ~bb & ~ex)):
            jobs.append((f"K3x|deepseek-v4-pro|{s}|{g}|ens - det", en[m], dd[m], tt[m], None))
        res[f"K3_desc_{s}"] = {}
        for g, m in (("bot", bb), ("human", ~bb)):
            tg = tt[m]
            mg = mar0(tg, np.random.default_rng(SEED))
            q = {"n": int(m.sum()), "n_projects": int(d_.project[m].nunique()),
                 "n_expert": int((m & ex).sum()), "median_effort": float(np.median(tg)), "mar_p0": float(mg)}
            for c in ("pred_rolling_median", "pred_knn", "pred_atlm", "pred_det"):
                q["sa_" + c] = float(sa_of(d_[c].to_numpy(float)[m], tg, mg))
            for k in LLMS:
                q["sa_llm_" + k] = float(sa_of((E if s == "eval" else C)[k].pred_llm.to_numpy(float)[m], tg, mg))
                q["sa_ens_" + k] = float(sa_of((ens if s == "eval" else ensc)[k][m], tg, mg))
            res[f"K3_desc_{s}"][g] = q
    with ProcessPoolExecutor(14) as ex_:
        res["dsa"] = dict(ex_.map(dsa, jobs))

    k5 = {"mar_p0_h": m0 / 3600}
    for nm, p in [("det", det), *((f"llm_{k}", E[k].pred_llm.to_numpy(float)) for k in LLMS),
                  *((f"ens_{k}", ens[k]) for k in LLMS), ("atlm", b.pred_atlm.to_numpy(float))]:
        e = np.abs(p - t)
        q = np.sort(e)[::-1]
        over = e[(p > t)].sum() / e.sum()
        k5[nm] = {"mar_s": float(e.mean()), "mdar_s": float(np.median(e)),
                  "share_err_top5pct": float(q[:N // 20].sum() / e.sum()),
                  "share_err_from_over": float(over),
                  "pearson_log_true": float(np.corrcoef(lg(p), lg(t))[0, 1]),
                  "mean_log_ratio": float(np.mean(lg(p) - lg(t))),
                  "mae_log": float(np.mean(np.abs(lg(p) - lg(t)))),
                  "share_multiple_1800": float(np.mean(np.mod(p, 1800) == 0)),
                  "share_gt_10x": float(np.mean(p > 10 * t)), "p99_s": float(np.percentile(p, 99))}
    k5["true_share_multiple_1800"] = float(np.mean(np.mod(t, 1800) == 0))
    k5["true_share_multiple_600"] = float(np.mean(np.mod(t, 600) == 0))
    res["K5"] = k5
    json.dump(res, open("data/protocol_checks.json", "w"), indent=2)

    ci = lambda x: f"({x[0]:+.4f}, {x[1]:+.4f})"
    print(json.dumps({k: res[k] for k in ("K2_c_det", "K1_sa", "fits", "K3_desc_eval", "K3_desc_cal")}, indent=1))
    for n_, r in res["dsa"].items():
        print(f"{n_:<48} n={r['n']:>4} {r['sa_b']:.3f}->{r['sa_a']:.3f} {r['obs']:+.4f} {ci(r['ci95_task'])}"
              + (f" proj {ci(r['ci95_project'])}" if "ci95_project" in r else ""))
    for k, v in k5.items():
        print(k, {a: round(z, 3) for a, z in v.items()} if isinstance(v, dict) else round(v, 3))


if __name__ == "__main__":
    main()
