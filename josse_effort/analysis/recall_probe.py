"""Recall probe on three LLMs with the metrics of additional_runs.

No LLM call; writes data/recall_multi.json.
"""
import datetime
import json

import numpy as np
import pandas as pd

from josse_effort.analysis import additional_runs as X
from josse_effort.dataset import inputs

MODELS = ["deepseek-v4-pro", "claude-sonnet-5", "gemini-3.6-flash"]
D = "data/"


def control_index(d):
    """For each task, another sampled issue of the same project (seed 0), or -1."""
    rng = np.random.default_rng(X.SEED_CONTROL)
    ctrl = np.full(len(d), -1)
    for _, g in d.groupby("project", sort=True):
        ix = g.index.to_numpy()
        if len(ix) < 2:
            continue
        for i in ix:
            others = ix[ix != i]
            ctrl[i] = others[rng.integers(0, len(others))]
    return ctrl


def main():
    num = ["effort_true", "pred_det", "pred_atlm", "pred_llm", "pred_rolling_median",
           "pred_ensemble"]
    base = X.num(inputs.load(X.BASE_EVAL, X.N, "main run eval"), num)
    e2 = X.num(inputs.load(D + "predictions_2500_deepseek-v4-pro_noexemplar.csv", X.N, "no exemplars"),
               ["pred_llm"])
    old = json.load(open(D + "extra_metrics.json", encoding="utf-8"))
    res = {"run_date": datetime.date.today().isoformat(), "n": X.N}
    for m in MODELS:
        print("\n#####", m)
        X.E1A = D + f"predictions_2500_{m}_title_recall.csv"
        X.E1B = D + f"predictions_2500_{m}_effort_recall.csv"
        a, b = X.e1a(base), X.e1b(base, e2)
        if m == "deepseek-v4-pro":
            for k, new in (("E1a_title_recall", a), ("E1b_effort_recall", b)):
                ref = {x: y for x, y in old[k].items() if x != "model"}
                assert json.loads(json.dumps(new)) == ref, k

        d = X.num(inputs.load(X.E1B, X.N, "effort recall"), ["effort_true", "answer"])
        t, ans = d.effort_true.to_numpy(float), d.answer.to_numpy(float)
        c = control_index(d)
        use = np.isfinite(ans) & (c >= 0)
        hit, hit_c = (ans == t)[use].astype(float), (ans == t[c])[use].astype(float)
        b["control"] = {"n": int(use.sum()), "exact_true": int(hit.sum()),
                        "exact_control": int(hit_c.sum()),
                        "diff": float(hit.mean() - hit_c.mean()),
                        "diff_ci95": X.boot_mean_diff(hit, hit_c, np.random.default_rng(X.SEED)),
                        "answers": pd.Series(ans[use]).value_counts().head(8).to_dict()}
        raw = d.raw_llm.astype(str).str.strip()
        b["n_prose"] = int((~raw.str.match(r"-?\d")).sum())
        print("  exact efforts:", b["control"])

        s = pd.read_csv(X.E1A, keep_default_na=False)
        f = np.array([0.0 if str(z).lower() == "true" else X.f1(x, y)
                      for x, y, z in zip(s.answer, s.true_title, s.abstain)])
        res[m] = {"title": a, "effort": b, "recalled_task_ids": s.task_id[f >= 0.5].tolist()}
    json.dump(res, open(D + "recall_multi.json", "w"), indent=2)
    print("\nWrote data/recall_multi.json")


if __name__ == "__main__":
    main()
