"""Diagnostics of the retrieval step.

Reports corpus token lengths against the model limit, the distribution of cosine
similarities among retrieved issues, and three example tasks with their exemplars.
"""
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ENCODED_AT = 256


def main():
    df = pd.read_parquet("data/working_set.parquet")
    emb = np.load("data/embeddings.npy")
    ts = df.timestamp.to_numpy()
    eff = df.effort_true.to_numpy(float)

    m = SentenceTransformer(MODEL, device="cpu")
    tok = m.tokenizer
    lens = np.array([len(tok.encode(c, add_special_tokens=True,
                                    truncation=False, verbose=False))
                     for c in df.corpus.tolist()])
    print("=== 1. CORPUS TOKEN LENGTH ===")
    print(f"  model limit (max_seq_length) : {m.max_seq_length}")
    print(f"  limit used for the embeddings: {ENCODED_AT}")
    print(f"  token: min={lens.min()} median={int(np.median(lens))} "
          f"mean={lens.mean():.0f} p90={int(np.percentile(lens,90))} max={lens.max():,}")
    for thr in (128, 256, 512):
        n = (lens > thr).sum()
        print(f"  vuot {thr:>3} token: {n:>6,} ({n/len(lens)*100:>5.2f}%)")
    keep = np.minimum(lens, ENCODED_AT).sum() / lens.sum()
    print(f"  -> share of tokens seen by the model: {keep*100:.1f}%")

    test = np.sort(np.random.default_rng(42).choice(len(df), 400, replace=False))
    mask = np.zeros(len(df), bool)
    mask[test] = True
    nz = np.flatnonzero(~mask)

    lam = np.log(2) / 365.0
    sims_pure, sims_top = [], []
    for t in test:
        pool = nz[ts[nz] < ts[t]]
        if len(pool) < 30:
            continue
        s = emb[pool] @ emb[t]
        sc = s * np.exp(-lam * ((ts[t] - ts[pool]) / np.timedelta64(1, "D")))
        top = np.argpartition(-sc, 9)[:10]
        sims_top.append(s[top])
        sims_pure.append(np.sort(s)[-10:])
    sims_top = np.concatenate(sims_top)
    sims_pure = np.concatenate(sims_pure)
    print("\n=== 2. COSINE SIMILARITY ===")
    for lab, a in [("top-10 by score (with recency)", sims_top),
                   ("top-10 by cosine only", sims_pure)]:
        print(f"  {lab:32s} min={a.min():.3f} p25={np.percentile(a,25):.3f} "
              f"median={np.median(a):.3f} p75={np.percentile(a,75):.3f} max={a.max():.3f}")
    allpair = emb[np.random.default_rng(0).choice(len(df), 3000, replace=False)]
    rnd = (allpair[:1500] * allpair[1500:]).sum(1)
    print(f"  {'random pairs':32s} min={rnd.min():.3f} "
          f"median={np.median(rnd):.3f} max={rnd.max():.3f}")

    print("\n=== 3. THREE TASKS WITH THEIR EXEMPLARS ===")
    for t in np.random.default_rng(7).choice(test, 3, replace=False):
        pool = nz[ts[nz] < ts[t]]
        s = emb[pool] @ emb[t]
        sc = s * np.exp(-lam * ((ts[t] - ts[pool]) / np.timedelta64(1, "D")))
        top = pool[np.argsort(-sc)[:10]]
        r = df.iloc[t]
        print("\n" + "=" * 100)
        print(f"TASK  {r.task_id}  [{r.project}/{r.issue_type}]  "
              f"{pd.Timestamp(r.timestamp):%Y-%m-%d}  effort_true={r.effort_true:,.0f} s")
        print(f"  {r.corpus[:230]}")
        print(f"  -- 10 exemplar (median effort = {np.median(eff[top]):,.0f}) --")
        for j in top:
            e = df.iloc[j]
            print(f"   cos={emb[j]@emb[t]:.3f} {pd.Timestamp(e.timestamp):%Y-%m-%d} "
                  f"{e.effort_true:>9,.0f}p  {e.task_id:<18} {e.corpus[:95]}")


if __name__ == "__main__":
    main()
