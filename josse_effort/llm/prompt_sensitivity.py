"""Sensitivity of the LLM branch to the wording of the time unit.

Four wordings that carry the same information are compared on the 400-task validation
sample. The aim is the range of the results, not the selection of a prompt: the
evaluation prompt was fixed beforehand and is not changed by the outcome.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from josse_effort.llm import run_main as R

SEED, SEED_VAL, N, TOPK, HL = 42, 43, 400, 10, 180.0

VARIANTS = {
    "seconds": ("in seconds", "in seconds", 1, 1),
    "person-seconds": ("in person-seconds", "in person-seconds", 1, 1),
    "time spent, in seconds": ("as time spent, in seconds",
                               "as time spent, in seconds", 1, 1),
    "minutes": ("in minutes", "in minutes", 60, 60),
}

TPL = """You are estimating the effort of a software maintenance task.

Below are {k} past tasks from the same issue tracker, each with the effort that
was actually spent on it, {unit_ex}.

{exemplars}

Now estimate the effort for this task:

{target}

Reply with a single integer: the estimated effort {unit_out}. No other text."""


def sa(pred, true, seed=42, runs=1000):
    r = np.random.default_rng(seed)
    n = len(true)
    m0 = np.mean([np.mean(np.abs(true[r.integers(0, n, n)] - true)) for _ in range(runs)])
    return 1.0 - np.mean(np.abs(pred - true)) / m0


def main():
    df = pd.read_parquet("data/working_set.parquet")
    emb = np.load("data/embeddings.npy")
    ts = df.timestamp.to_numpy()
    eff = df.effort_true.to_numpy(float)

    test = np.sort(np.random.default_rng(SEED).choice(len(df), N, replace=False))
    m = np.zeros(len(df), bool)
    m[test] = True
    non_test = np.flatnonzero(~m)
    val = np.sort(np.random.default_rng(SEED_VAL).choice(non_test, N, replace=False))
    mv = np.zeros(len(df), bool)
    mv[val] = True
    pool_all = np.flatnonzero(~m & ~mv)
    lam = np.log(2) / HL

    tops = []
    for t in val:
        pool = pool_all[ts[pool_all] < ts[t]]
        s = emb[pool] @ emb[t]
        sc = s * np.exp(-lam * ((ts[t] - ts[pool]) / np.timedelta64(1, "D")))
        k = min(TOPK, len(pool))
        tops.append(pool[np.argpartition(-sc, k - 1)[:k]])
    true = eff[val]

    from openai import OpenAI
    client = OpenAI(api_key=R.API_KEY, base_url=R.BASE_URL, timeout=180.0,
                    max_retries=0)

    prev = pd.read_csv("data/predictions_val.csv").set_index("task_id")
    done = {"seconds": prev.loc[df.task_id.iloc[val].tolist(),
                                "pred_llm"].to_numpy(float)}

    out = {}
    for lab, (u_ex, u_out, div, mul) in VARIANTS.items():
        if lab in done:
            preds = done[lab]
            print(f"\n=== {lab}  (from predictions_val.csv, no call) ===")
        else:
            print(f"\n=== {lab}  (400 call) ===")
            prompts = []
            for t, top in zip(val, tops):
                ex = "\n".join(
                    f"{i+1}. [{df.project.iat[j]}/{df.issue_type.iat[j]}] "
                    f"{' '.join(df.corpus.iat[j].split())[:R.CORPUS_CHARS]}\n"
                    f"   effort: {eff[j]/div:.0f}"
                    for i, j in enumerate(top))
                tgt = (f"[{df.project.iat[t]}/{df.issue_type.iat[t]}] "
                       f"{' '.join(df.corpus.iat[t].split())[:R.CORPUS_CHARS]}")
                prompts.append(TPL.format(k=len(top), unit_ex=u_ex, unit_out=u_out,
                                          exemplars=ex, target=tgt))
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=R.N_WORKERS) as exr:
                res = list(exr.map(lambda p: R.one_call(client, "x", p[1]),
                                   list(enumerate(prompts))))
            preds = np.array([r["pred"] * mul if np.isfinite(r["pred"]) else np.nan
                              for r in res], float)
            n_err = sum(1 for r in res if r["err"])
            print(f"  {time.perf_counter()-t0:.0f}s   n_err={n_err}")

        ok = np.isfinite(preds)
        out[lab] = {"sa": float(sa(preds[ok], true[ok])),
                    "n_distinct": int(len(set(np.round(preds[ok], 3)))),
                    "n_ok": int(ok.sum()),
                    "median_pred": float(np.median(preds[ok]))}
        print(f"  SA={out[lab]['sa']:.3f}  n_distinct={out[lab]['n_distinct']}  "
              f"n_ok={out[lab]['n_ok']}")

    print("\n" + "=" * 62)
    print(f"{'variant':<26} {'SA':>8} {'n_distinct':>11} {'median pred':>13}")
    print("-" * 62)
    for lab, v in out.items():
        print(f"{lab:<26} {v['sa']:>8.3f} {v['n_distinct']:>11} "
              f"{v['median_pred']:>13,.0f}")
    sas = [v["sa"] for v in out.values()]
    print("-" * 62)
    print(f"{'BIEN DO':<26} {max(sas)-min(sas):>8.3f}")
    print(f"  (validation effort_true: median={np.median(true):,.0f})")

    json.dump({"split": "validation (seed 43)", "n": N, "variants": out,
               "sa_range": max(sas) - min(sas)},
              open("data/prompt_sensitivity.json", "w"), indent=2)
    print("\nWrote data/prompt_sensitivity.json")


if __name__ == "__main__":
    main()
