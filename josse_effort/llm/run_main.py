"""LLM branch of the main run: prompt, reply parser and one call per task.

  --dry-run   write the output schema without calling the API
  --smoke N   call the API for N tasks only
API keys and model names are read from .env (see .env.example).
"""
import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

import josse_effort.config  # noqa: F401  loads .env
from josse_effort.dataset import split as split_mod

LLM_MODEL = (os.environ.get("DEEPSEEK_MODEL")
             or os.environ.get("LLM_MODEL")
             or "deepseek-v4-pro")
BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
API_KEY = os.environ.get("DEEPSEEK_API_KEY")
TEMPERATURE = 0.0
MAX_TOKENS = 64

# Reasoning is on by default for this model and is switched off explicitly.
THINKING = {"type": "disabled"}

DET_COMBINE = "geomean"
N_WORKERS = 8

# Issue text shown to the LLM; matches the 256-token limit of the embedding model.
CORPUS_CHARS = 1330

TIME_WORDS = re.compile(r"\b(hour|hours|hr|hrs|day|days|week|weeks|month|months)\b",
                        re.IGNORECASE)
FIRST_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
ERR_LOG = "data/llm_parse_errors.jsonl"

SEED, SEED_VAL, N_TEST, TOP_K, HALF_LIFE = 42, 43, 400, 10, 180.0

SCHEMA = ["task_id", "project", "issue_type", "component", "timestamp",
          "n_history", "desc_len", "has_component", "has_affects_version",
          "has_labels", "n_metadata_fields", "effort_true", "expert_est",
          "pred_atlm", "pred_knn", "pred_det", "pred_llm", "pred_ensemble",
          "pred_rolling_median"]

PROMPT = """You are estimating the effort of a software maintenance task.

Below are {k} past tasks from the same issue tracker, each with the effort that
was actually spent on it, in seconds.

{exemplars}

Now estimate the effort for this task:

{target}

Reply with a single integer: the estimated effort in seconds. No other text."""


PROMPT_REL = """You are estimating the effort of a software maintenance task.

Below are {k} past tasks from the same issue tracker, each with the effort that
was actually spent on it, in seconds.

{exemplars}

Now consider this task:

{target}

Compared to the typical task among the examples above, this task takes
about N times as much effort.
Reply with a single number (e.g. 0.5, 1, 2, 4). No other text."""


class ParseError(ValueError):
    """The reply is not a single positive number. Not retried."""


def parse_estimate(txt):
    """Return the first number of a reply; a time unit is an error, not converted."""
    t = (txt or "").strip()
    if TIME_WORDS.search(t):
        raise ParseError(f"time unit, not converted: {t!r}")
    m = FIRST_NUM.search(t)
    if not m:
        raise ParseError(f"no number found: {t!r}")
    v = float(m.group(0).replace(",", ""))
    if v <= 0:
        raise ParseError(f"value not positive: {t!r}")
    return v


def build_prompt_rel(df, t, top):
    """Prompt variant asking for a factor relative to the exemplars."""
    ex = "\n".join(
        f"{i+1}. [{df.project.iat[j]}/{df.issue_type.iat[j]}] "
        f"{' '.join(df.corpus.iat[j].split())[:CORPUS_CHARS]}\n   effort: "
        f"{df.effort_true.iat[j]:.0f} seconds"
        for i, j in enumerate(top))
    tgt = (f"[{df.project.iat[t]}/{df.issue_type.iat[t]}] "
           f"{' '.join(df.corpus.iat[t].split())[:CORPUS_CHARS]}")
    return PROMPT_REL.format(k=len(top), exemplars=ex, target=tgt)


def build_prompt(df, t, top):
    ex = "\n".join(
        f"{i+1}. [{df.project.iat[j]}/{df.issue_type.iat[j]}] "
        f"{' '.join(df.corpus.iat[j].split())[:CORPUS_CHARS]}\n   effort: "
        f"{df.effort_true.iat[j]:.0f} seconds"
        for i, j in enumerate(top))
    tgt = (f"[{df.project.iat[t]}/{df.issue_type.iat[t]}] "
           f"{' '.join(df.corpus.iat[t].split())[:CORPUS_CHARS]}")
    return PROMPT.format(k=len(top), exemplars=ex, target=tgt)


def one_call(client, task_id, prompt):
    """Call the model for one task; only network and rate-limit errors are retried."""
    for attempt in range(3):
        try:
            r = client.chat.completions.create(
                model=LLM_MODEL, max_tokens=MAX_TOKENS, temperature=TEMPERATURE,
                messages=[{"role": "user", "content": prompt}],
                extra_body={"thinking": THINKING})
            raw = (r.choices[0].message.content or "").strip()
            u = r.usage
            try:
                return {"task_id": task_id, "pred": parse_estimate(raw), "raw": raw,
                        "tin": u.prompt_tokens, "tout": u.completion_tokens,
                        "finish": r.choices[0].finish_reason, "err": None}
            except ParseError as e:
                return {"task_id": task_id, "pred": np.nan, "raw": raw,
                        "tin": u.prompt_tokens, "tout": u.completion_tokens,
                        "finish": r.choices[0].finish_reason,
                        "err": {"kind": "parse", "detail": str(e)}}
        except Exception as e:
            if attempt == 2:
                return {"task_id": task_id, "pred": np.nan, "raw": None,
                        "tin": 0, "tout": 0, "finish": None,
                        "err": {"kind": "network", "detail": repr(e)[:300]}}
            time.sleep(2 ** attempt * 3)


def combine_det(atlm, knn):
    if DET_COMBINE == "geomean":
        return float(np.sqrt(max(atlm, 1e-9) * max(knn, 1e-9)))
    if DET_COMBINE == "atlm_only":
        return float(atlm)
    raise ValueError(DET_COMBINE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--mode", choices=["absolute", "relative"], default="absolute",
                    help="relative = ask for a factor relative to the exemplars")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-eval", type=int, default=split_mod.N_EVAL_DEFAULT,
                    help="size of each sample (400 = initial run, 2500 = main run)")
    ap.add_argument("--det", default=None,
                    help="predictions of the deterministic branch; default follows --split")
    ap.add_argument("--meta", default=None, help="path of the run metadata file")
    args = ap.parse_args()
    if args.out is None:
        base = ("data/predictions.csv" if args.split == "test"
                else "data/predictions_val.csv")
        args.out = base if args.mode == "absolute" else base.replace(".csv", "_rel.csv")
    if args.det is None:
        args.det = ("data/step1_deterministic.csv" if args.split == "test"
                    else "data/step1_deterministic_val.csv")

    df = pd.read_parquet("data/working_set.parquet")
    emb = np.load("data/embeddings.npy")
    ts = df.timestamp.to_numpy()
    eff = df.effort_true.to_numpy(float)

    det_by_id = pd.read_csv(args.det).set_index("task_id")

    test, excluded = split_mod.for_split(args.split, args.n_eval, len(df))
    assert len(det_by_id) == len(test), (
        f"deterministic file ({len(det_by_id)} rows) does not match the split "
        f"({len(test)} tasks); check --det and --n-eval")
    assert list(det_by_id.index) == df.task_id.iloc[test].tolist(), (
        "tasks of the deterministic file do not match the split")
    nz = np.flatnonzero(~excluded)
    lam = np.log(2) / HALF_LIFE
    if args.smoke:
        test = test[:args.smoke]
        print(f"SMOKE TEST: {len(test)} tasks")

    recs, prompts = [], []
    for t in test:
        pool = nz[ts[nz] < ts[t]]
        same_proj = pool[df.project.to_numpy()[pool] == df.project.iat[t]]
        s = emb[pool] @ emb[t]
        score = s * np.exp(-lam * ((ts[t] - ts[pool]) / np.timedelta64(1, "D")))
        k = min(TOP_K, len(pool))
        top = pool[np.argpartition(-score, k - 1)[:k]]

        d = det_by_id.loc[df.task_id.iat[t]]
        recs.append({
            "task_id": df.task_id.iat[t], "project": df.project.iat[t],
            "issue_type": df.issue_type.iat[t], "component": df.component.iat[t],
            "timestamp": pd.Timestamp(ts[t]).isoformat(),
            "n_history": int(len(same_proj)), "desc_len": int(df.desc_len.iat[t]),
            "has_component": int(df.has_component.iat[t]),
            "has_affects_version": int(df.has_affects_version.iat[t]),
            "has_labels": int(df.has_labels.iat[t]),
            "n_metadata_fields": int(df.n_metadata_fields.iat[t]),
            "effort_true": eff[t], "expert_est": df.expert_est.iat[t],
            "pred_atlm": float(d.pred_atlm), "pred_knn": float(d.pred_knn),
            "pred_rolling_median": float(np.median(eff[same_proj]))
            if len(same_proj) else float(np.median(eff[pool])),
        })
        recs[-1]["exemplar_median"] = float(np.median(eff[top]))
        prompts.append(build_prompt_rel(df, t, top) if args.mode == "relative"
                       else build_prompt(df, t, top))

    plen = np.array([len(p) for p in prompts])
    print(f"\nPrompt: median={int(np.median(plen)):,} mean={plen.mean():,.0f} "
          f"max={plen.max():,} characters")

    results = [None] * len(recs)
    tin = tout = 0
    errs = []
    el = 0.0
    if not args.dry_run:
        if not API_KEY or API_KEY.startswith("your-"):
            raise SystemExit("DEEPSEEK_API_KEY is missing: set it in .env.")
        from openai import OpenAI
        client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=180.0,
                        max_retries=0)
        print(f"LLM: {LLM_MODEL} @ {BASE_URL}  temperature={TEMPERATURE} "
              f"max_tokens={MAX_TOKENS} thinking={THINKING['type']}")
        print(f"Calling {len(prompts)} tasks with {N_WORKERS} workers...")

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            futs = [ex.submit(one_call, client, r["task_id"], p)
                    for r, p in zip(recs, prompts)]
            for i, f in enumerate(futs):
                results[i] = f.result()
                if (i + 1) % 50 == 0:
                    print(f"  {i+1}/{len(futs)}  ({time.perf_counter()-t0:.0f}s)")
        el = time.perf_counter() - t0

        for r in results:
            tin += r["tin"]
            tout += r["tout"]
            if r["err"]:
                errs.append({"task_id": r["task_id"], **r["err"],
                             "raw": r["raw"]})
        print(f"\nDone in {el:.0f}s ({el/len(results):.2f}s/task)")

    for rec, res in zip(recs, results):
        raw_pred = res["pred"] if res else np.nan
        if args.mode == "relative":
            rec["llm_ratio"] = raw_pred
            p_llm = (raw_pred * rec["exemplar_median"]
                     if np.isfinite(raw_pred) else np.nan)
        else:
            p_llm = raw_pred
        rec["pred_llm"] = p_llm
        rec["pred_det"] = combine_det(rec["pred_atlm"], rec["pred_knn"])
        rec["pred_ensemble"] = (float(np.sqrt(rec["pred_det"] * p_llm))
                                if np.isfinite(p_llm) else np.nan)

    cols = list(SCHEMA)
    if args.mode == "relative":
        cols += ["llm_ratio", "exemplar_median"]
    out = pd.DataFrame(recs)[cols]
    out.to_csv(args.out, index=False)
    print(f"\nWrote {args.out}: {len(out)} rows x {len(out.columns)} columns")

    print("\n=== SCHEMA THAT ===")
    for c in cols:
        print(f"  {c:22s} {str(out[c].dtype):10s} non-null: {out[c].notna().sum():>4}/{len(out)}")

    n_parse = sum(e["kind"] == "parse" for e in errs)
    n_net = sum(e["kind"] == "network" for e in errs)
    print(f"\n=== ERRORS ===\n  n_err = {len(errs)}  (parse: {n_parse}, network: {n_net})")
    if errs:
        with open(ERR_LOG, "w", encoding="utf-8") as fh:
            for e in errs:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(f"  Raw replies -> {ERR_LOG}")
        for e in errs[:20]:
            print(f"    {e['task_id']:<18} [{e['kind']}] raw={e['raw']!r}")

    print(f"\n=== TOKEN ===\n  vao: {tin:,}   ra: {tout:,}")

    meta_path = args.meta or (
        "data/run_meta.json" if (args.split == "test" and args.mode == "absolute")
        else f"data/run_meta_{args.split}_{args.mode}.json")
    json.dump({"seed": SEED, "n_eval": args.n_eval, "n_test": len(out),
               "dry_run": args.dry_run,
               "split": args.split, "mode": args.mode,
               "det_source": args.det,
               "prompt_style": ("relative-to-exemplar-median"
                                if args.mode == "relative" else "absolute"),
               "llm_model": LLM_MODEL, "llm_base_url": BASE_URL,
               "thinking": THINKING, "temperature": TEMPERATURE,
               "max_tokens": MAX_TOKENS, "n_workers": N_WORKERS,
               "det_combine": DET_COMBINE, "corpus_chars": CORPUS_CHARS,
               "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
               "half_life_days": HALF_LIFE, "top_k": TOP_K,
               "knn_aggregator": "median",
               "n_err": len(errs), "n_parse_err": n_parse, "n_network_err": n_net,
               "tokens_in": tin, "tokens_out": tout, "runtime_s": round(el, 1),
               "run_date": datetime.now().isoformat(timespec="seconds")},
              open(meta_path, "w"), indent=2)
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()
