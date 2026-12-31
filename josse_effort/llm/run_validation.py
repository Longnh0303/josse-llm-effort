"""Run one provider on the 400-task validation sample.

Only the endpoint differs between providers; prompt, exemplars and parser come from
run_main. Reasoning is off and the temperature is 0 where the API accepts it
(claude-sonnet-5 does not).

Usage:
  python -m josse_effort.llm.run_validation --provider OPENAI
  python -m josse_effort.llm.run_validation --provider GOOGLE --sequential
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from josse_effort.config import ROOT
from josse_effort.llm import providers as PP
from josse_effort.llm import run_main as R

VAL_CSV = os.path.join(ROOT, "data/predictions_val.csv")

REASONING_OFF = {
    "DEEPSEEK": 'thinking={"type": "disabled"}',
    "OPENAI": "gpt-4.1 has no reasoning mode",
    "ANTHROPIC": 'thinking={"type": "disabled"}',
    "GOOGLE": 'thinking_config={"thinking_level": "MINIMAL"}',
}
TEMP_SET = {"DEEPSEEK": True, "OPENAI": True, "ANTHROPIC": False, "GOOGLE": True}


def build_all_prompts(mode="absolute"):
    """Prompts of the 400 validation tasks, as built by run_main."""
    df = pd.read_parquet(os.path.join(ROOT, "data/working_set.parquet"))
    emb = np.load(os.path.join(ROOT, "data/embeddings.npy"))
    ts = df.timestamp.to_numpy()

    test = np.sort(np.random.default_rng(R.SEED).choice(
        len(df), R.N_TEST, replace=False))
    is_test = np.zeros(len(df), bool)
    is_test[test] = True
    non_test = np.flatnonzero(~is_test)
    val = np.sort(np.random.default_rng(R.SEED_VAL).choice(
        non_test, R.N_TEST, replace=False))
    is_val = np.zeros(len(df), bool)
    is_val[val] = True
    assert not (is_test & is_val).any()
    nz = np.flatnonzero(~(is_test | is_val))
    lam = np.log(2) / R.HALF_LIFE

    eff = df.effort_true.to_numpy(float)
    ids, prompts, ex_med = [], [], []
    for t in val:
        pool = nz[ts[nz] < ts[t]]
        score = (emb[pool] @ emb[t]) * np.exp(
            -lam * ((ts[t] - ts[pool]) / np.timedelta64(1, "D")))
        k = min(R.TOP_K, len(pool))
        top = pool[np.argpartition(-score, k - 1)[:k]]
        ids.append(df.task_id.iat[t])
        ex_med.append(float(np.median(eff[top])))
        prompts.append(R.build_prompt_rel(df, t, top) if mode == "relative"
                       else R.build_prompt(df, t, top))
    return ids, prompts, ex_med


def is_rate_limit(e):
    s = repr(e)
    return ("429" in s or "RESOURCE_EXHAUSTED" in s
            or "rate limit" in s.lower() or "ratelimit" in s.lower())


class ConfigError(RuntimeError):
    """Configuration error (HTTP 4xx other than 429). Not retried."""


def is_config_error(e):
    """True for HTTP 400, 401, 403 and 404: wrong model, key or parameter."""
    s = repr(e)
    if is_rate_limit(e):
        return False
    return any(c in s for c in ("400", "401", "403", "404")) or any(
        c in s for c in ("INVALID_ARGUMENT", "NOT_FOUND", "PERMISSION_DENIED",
                         "UNAUTHENTICATED", "invalid_api_key"))


def retry_after(e, attempt):
    """Retry-After given by the API, otherwise exponential backoff."""
    for attr in ("retry_after", "response"):
        v = getattr(e, attr, None)
        if attr == "response" and v is not None:
            h = getattr(v, "headers", {}) or {}
            for k in ("retry-after", "Retry-After"):
                if k in h:
                    try:
                        return float(h[k])
                    except ValueError:
                        pass
        elif isinstance(v, (int, float)):
            return float(v)
    return min(120.0, 2.0 ** attempt * 5)


def one(provider, model, key, tid, prompt, max_attempt=10):
    for a in range(max_attempt):
        try:
            raw, tin, tout, fin = PP.CALLERS[provider](model, key, prompt)
            try:
                return {"task_id": tid, "pred": R.parse_estimate(raw), "raw": raw,
                        "tin": tin, "tout": tout, "err": None}
            except R.ParseError as e:
                return {"task_id": tid, "pred": np.nan, "raw": raw,
                        "tin": tin, "tout": tout,
                        "err": {"kind": "parse", "detail": str(e)}}
        except Exception as e:
            if is_config_error(e):
                raise ConfigError(
                    f"configuration error on task {tid} (not retried): {repr(e)[:400]}")
            if a == max_attempt - 1:
                return {"task_id": tid, "pred": np.nan, "raw": None,
                        "tin": 0, "tout": 0,
                        "err": {"kind": "rate_limit" if is_rate_limit(e)
                                else "network", "detail": repr(e)[:300]}}
            time.sleep(retry_after(e, a) if is_rate_limit(e) else 2 ** a * 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True,
                    choices=["DEEPSEEK", "OPENAI", "ANTHROPIC", "GOOGLE"])
    ap.add_argument("--tag", default="", help="output suffix, e.g. 'run2' for a repeated run")
    ap.add_argument("--mode", choices=["absolute", "relative"], default="absolute",
                    help="relative = ask for a factor relative to the exemplars")
    ap.add_argument("--model", help="override <PROVIDER>_MODEL of .env")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sequential", action="store_true",
                    help="one worker, for providers with tight quotas")
    args = ap.parse_args()

    p = args.provider
    key = os.environ.get(f"{p}_API_KEY", "").strip()
    model = (args.model or os.environ.get(f"{p}_MODEL", "")).strip()
    if not key:
        sys.exit(f"{p}_API_KEY is missing in .env")
    nw = 1 if args.sequential else args.workers
    suf = (f"_{p.lower()}" + ("_rel" if args.mode == "relative" else "")
           + (f"_{args.tag}" if args.tag else ""))

    ids, prompts, ex_med = build_all_prompts(args.mode)
    base = pd.read_csv(VAL_CSV, keep_default_na=False, na_values=[""])
    assert list(base.task_id) == ids, "task order differs from predictions_val.csv"

    env_model = os.environ.get(f"{p}_MODEL", "").strip()
    print(f"{p}  model={model}  n={len(ids)}  workers={nw}  "
          f"temperature={'0.0' if TEMP_SET[p] else 'not accepted by the API'}")
    if args.model and args.model != env_model:
        print(f"  (--model overrides .env: {env_model!r} -> {model!r})")
    print(f"reasoning off: {REASONING_OFF[p]}")
    t0 = time.time()

    if nw == 1:
        res = []
        for j, (i, q) in enumerate(zip(ids, prompts), 1):
            res.append(one(p, model, key, i, q))
            if j % 25 == 0 or j == len(ids):
                el_ = time.time() - t0
                nerr_ = sum(1 for r in res if r["err"])
                eta = el_ / j * (len(ids) - j)
                print(f"  [{j:>3}/{len(ids)}] {el_:>6.0f}s  "
                      f"{el_/j:>5.1f}s/call  errors={nerr_}  "
                      f"ETA {eta/60:.0f} min", flush=True)
    else:
        with ThreadPoolExecutor(nw) as ex:
            res = list(ex.map(lambda a: one(p, model, key, *a),
                              zip(ids, prompts)))
    el = time.time() - t0

    tin = sum(r["tin"] for r in res)
    tout = sum(r["tout"] for r in res)
    errs = [r for r in res if r["err"]]
    n_parse = sum(1 for r in errs if r["err"]["kind"] == "parse")
    n_rate = sum(1 for r in errs if r["err"]["kind"] == "rate_limit")
    n_net = sum(1 for r in errs if r["err"]["kind"] == "network")

    out = base.drop(columns=[c for c in ["pred_ensemble"] if c in base]).copy()
    raw_pred = np.array([r["pred"] for r in res], float)
    if args.mode == "relative":
        out["llm_ratio"] = raw_pred
        out["exemplar_median"] = ex_med
        out["pred_llm"] = np.where(np.isfinite(raw_pred),
                                   raw_pred * np.array(ex_med, float), np.nan)
    else:
        out["pred_llm"] = raw_pred
    out["raw_llm"] = [r["raw"] for r in res]
    bad = "" if not errs else ("_INVALID_ratelimit" if n_rate
                               else "_INVALID_err")
    csv = os.path.join(ROOT, f"data/predictions_val{suf}{bad}.csv")
    out.to_csv(csv, index=False)

    meta = {
        "spec": "validation-runs", "split": "validation",
        "provider": p, "llm_model": model, "tag": args.tag or None,
        "n": len(ids), "seed": R.SEED, "seed_val": R.SEED_VAL,
        "mode": args.mode,
        "prompt_style": ("relative-to-exemplar-median" if args.mode == "relative"
                         else "absolute, 'in seconds'"),
        "corpus_chars": R.CORPUS_CHARS,
        "top_k": R.TOP_K, "half_life_days": R.HALF_LIFE,
        "knn_aggregator": "median",
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "reasoning_off": REASONING_OFF[p],
        "temperature": 0.0 if TEMP_SET[p] else "not accepted by the API",
        "max_tokens": R.MAX_TOKENS, "n_workers": nw,
        "tokens_in": tin, "tokens_out": tout,
        "valid": len(errs) == 0,
        "n_err": len(errs), "n_parse_err": n_parse,
        "n_rate_limit_err": n_rate, "n_network_err": n_net,
        "runtime_s": round(el, 1),
        "run_date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "run_date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "errors": [{"task_id": r["task_id"], **r["err"]} for r in errs][:50],
    }
    mp = os.path.join(ROOT, f"data/run_meta_val{suf}{bad}.json")
    json.dump(meta, open(mp, "w", encoding="utf-8"), indent=2)

    pred = out.pred_llm.to_numpy(float)
    true = out.effort_true.to_numpy(float)
    ok = ~np.isnan(pred)
    n = int(ok.sum())
    print(f"\nn_err = {len(errs)} (parse {n_parse}, rate {n_rate}, net {n_net})")

    if len(errs):
        print(f"\n  [!] INVALID RUN: {len(errs)}/{len(ids)} tasks missing.")
        print("      Do not report SA: failed tasks are not random.")
        print("      Check their distribution and rerun all tasks.")
        miss, got = out.loc[~ok], out.loc[ok]
        for c in ["desc_len", "effort_true"]:
            a = pd.to_numeric(miss[c], errors="coerce")
            b = pd.to_numeric(got[c], errors="coerce")
            print(f"      median {c:12s} missing={a.median():>10,.0f}  "
                  f"present={b.median():>10,.0f}")
    else:
        rng = np.random.default_rng(42)
        m0 = np.mean([np.mean(np.abs(true[rng.integers(0, n, n)] - true))
                      for _ in range(1000)])
        sa = 1 - np.mean(np.abs(pred - true)) / m0
        print(f"SA (LLM-only, n={n}) = {sa:.4f}   n_distinct = {len(set(pred))}")
        print(f"MAR = {np.mean(np.abs(pred - true)):,.0f}   "
              f"median pred = {np.median(pred):,.0f}")
    print(f"token in={tin:,} out={tout:,}   {el:.0f}s")
    print(f"Wrote {csv}\n    {mp}")


if __name__ == "__main__":
    main()
