"""Select the recency half-life and the k-NN aggregator on the 400-task validation sample.

The candidate pool excludes the validation and the evaluation sample. The best
combination is then fixed for all later runs.
"""
import json

import numpy as np
import pandas as pd

SEED_TEST, SEED_VAL, N = 42, 43, 400
HALF_LIVES = [180.0, 365.0, 730.0, 1825.0, np.inf]
AGGS = ["median", "mean", "wmean"]


def sa(pred, true, runs=1000, seed=0):
    r = np.random.default_rng(seed)
    n = len(true)
    mar = np.mean(np.abs(pred - true))
    m0 = np.mean([np.mean(np.abs(true[r.integers(0, n, n)] - true)) for _ in range(runs)])
    return 1.0 - mar / m0


def main():
    df = pd.read_parquet("data/working_set.parquet")
    emb = np.load("data/embeddings.npy")
    ts = df.timestamp.to_numpy()
    eff = df.effort_true.to_numpy(float)

    test = np.sort(np.random.default_rng(SEED_TEST).choice(len(df), N, replace=False))
    is_test = np.zeros(len(df), bool)
    is_test[test] = True
    nz = np.flatnonzero(~is_test)

    val = np.sort(np.random.default_rng(SEED_VAL).choice(nz, N, replace=False))
    is_val = np.zeros(len(df), bool)
    is_val[val] = True
    assert not (is_test & is_val).any(), "validation and evaluation samples overlap"
    pool_all = np.flatnonzero(~is_test & ~is_val)

    print(f"test       : {len(test):,}")
    print(f"validation : {len(val):,}  (tu non-test, seed {SEED_VAL})")
    print(f"validation pool: {len(pool_all):,} (both samples excluded)")
    print(f"tasks in both samples: {len(set(test) & set(val))}\n")

    cache = []
    for t in val:
        pool = pool_all[ts[pool_all] < ts[t]]
        if len(pool) < 30:
            cache.append(None)
            continue
        s = emb[pool] @ emb[t]
        age = (ts[t] - ts[pool]) / np.timedelta64(1, "D")
        cache.append((pool, s, age.astype(float)))
    n_fb = sum(c is None for c in cache)
    print(f"validation tasks using the fallback (pool < 30): {n_fb}\n")

    true = eff[val]
    med_const = sa(np.full(N, np.median(true)), true, seed=SEED_TEST)

    results = {}
    print(f"{'half-life':>12} | " + " | ".join(f"{a:>9}" for a in AGGS))
    print("-" * 48)
    for hl in HALF_LIVES:
        lam = 0.0 if np.isinf(hl) else np.log(2) / hl
        preds = {a: np.empty(N) for a in AGGS}
        for i, c in enumerate(cache):
            if c is None:
                for a in AGGS:
                    preds[a][i] = np.median(eff[pool_all[ts[pool_all] < ts[val[i]]]]) \
                        if (ts[pool_all] < ts[val[i]]).any() else np.median(eff)
                continue
            pool, s, age = c
            score = s * np.exp(-lam * age) if lam else s
            k = min(10, len(pool))
            top = np.argpartition(-score, k - 1)[:k]
            ids, sc = pool[top], score[top]
            preds["median"][i] = np.median(eff[ids])
            preds["mean"][i] = np.mean(eff[ids])
            w = np.clip(sc, 1e-6, None)
            preds["wmean"][i] = np.sum(w * eff[ids]) / w.sum()
        row = {a: sa(preds[a], true, seed=SEED_TEST) for a in AGGS}
        results[("inf" if np.isinf(hl) else int(hl))] = row
        lab = "none (inf)" if np.isinf(hl) else f"{int(hl)} days"
        print(f"{lab:>12} | " + " | ".join(f"{row[a]:>9.3f}" for a in AGGS))

    print("-" * 48)
    print(f"{'constant median':>12} | {med_const:>9.3f}")

    best = max(((hl, a, v) for hl, r in results.items() for a, v in r.items()),
               key=lambda x: x[2])
    print(f"\n>>> BEST ON VALIDATION: half-life={best[0]}, agg={best[1]}, "
          f"SA={best[2]:.3f}")
    print(f">>> gain over the constant median: {best[2]-med_const:+.3f}")

    json.dump({"seed_test": SEED_TEST, "seed_val": SEED_VAL,
               "rng": "numpy.random.default_rng(seed).choice(pool, 400, replace=False)",
               "grid": {str(k): v for k, v in results.items()},
               "const_median_sa": med_const,
               "chosen": {"half_life_days": best[0], "aggregator": best[1],
                          "val_sa": best[2]}},
              open("data/validation_tuning.json", "w"), indent=2)
    print("\nWrote data/validation_tuning.json")


if __name__ == "__main__":
    main()
