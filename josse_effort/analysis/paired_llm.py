"""Pairwise comparison of LLM contributions. Reads stored predictions only.

All LLMs are fused with the same deterministic branch, so the difference between two
contributions equals the difference in SA between the two ensembles. It is bootstrapped
directly on the same 2,500 tasks, by task and by project (10,000 resamples, seed 42).

Post hoc analysis: added on 25 December 2026, after the results of each LLM were known.

Usage: python -m josse_effort.analysis.paired_llm
"""
import datetime
import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from josse_effort.analysis.additional_runs import (BASE_CAL, BASE_EVAL, D, FUSION_META, N, RUNS, SEED,
                           apply_wc, check_aligned, fit_wc, num)
from josse_effort.analysis.intervals import boot_dsa, cluster_boot_dsa
from josse_effort.analysis.metrics import mar0, sa_of
from josse_effort.dataset import inputs

OUT = D + "paired_llm.json"
COLS = ["effort_true", "pred_det", "pred_atlm", "pred_llm", "pred_rolling_median"]
LLMS = {"deepseek-v4-pro (repeated)": "E4_deepseek-v4-pro_run2_main",
        "gpt-4.1": "E3_gpt-4.1_main",
        "claude-sonnet-5": "E3_claude-sonnet-5_main",
        "gemini-3.6-flash": "E3_gemini-3.6-flash_main"}


def one(job):
    kind, name, d = job
    f = boot_dsa if kind == "ci95_task" else None
    if f:
        ci = f(d.a.to_numpy(float), d.b.to_numpy(float), d.effort_true.to_numpy(float),
               np.random.default_rng(SEED))
    else:
        ci, _ = cluster_boot_dsa(d, "a", "b", np.random.default_rng(SEED))
    return kind, name, ci


def main():
    base = num(inputs.load(BASE_EVAL, N, "eval"), COLS)
    bcal = num(inputs.load(BASE_CAL, N, "cal"), COLS)
    t = base.effort_true.to_numpy(float)
    m0 = mar0(t, np.random.default_rng(SEED))
    fm = json.load(open(FUSION_META))
    ens = {}
    for lab, rid in LLMS.items():
        fe, fc = RUNS[rid][:2]
        e = num(inputs.load(D + fe, N, lab), COLS)
        check_aligned(e, base, lab)
        wc = fm
        if fc:
            c = num(inputs.load(D + fc, N, lab + " cal"), COLS)
            check_aligned(c, bcal, lab + " cal")
            wc = fit_wc(c.pred_det, c.pred_llm, c.effort_true)
        ens[lab] = apply_wc(e.pred_det, e.pred_llm, wc["w"], wc["log_c"])
    res = {"note": "SA(ens_A) - SA(ens_B) = contribution of A minus contribution of B; post hoc",
           "run_date": datetime.date.today().isoformat(), "n": N, "n_boot": 10000,
           "seed": SEED, "pairs": {}}
    jobs = []
    for b, a in itertools.combinations(ens, 2):
        d = base[["project", "effort_true"]].reset_index(drop=True).copy()
        d["a"], d["b"] = ens[a], ens[b]
        name = f"{a} - {b}"
        res["pairs"][name] = {"obs": float(sa_of(ens[a], t, m0) - sa_of(ens[b], t, m0))}
        jobs += [("ci95_task", name, d), ("ci95_project", name, d)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for kind, name, ci in ex.map(one, jobs):
            res["pairs"][name][kind] = ci
    for name, r in res["pairs"].items():
        print(f"{name:<45} {r['obs']:+.5f} task({r['ci95_task'][0]:+.5f},{r['ci95_task'][1]:+.5f})"
              f" project({r['ci95_project'][0]:+.5f},{r['ci95_project'][1]:+.5f})")
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
