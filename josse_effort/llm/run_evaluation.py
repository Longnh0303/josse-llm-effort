"""Run one model on the 2,500 evaluation tasks, with checkpoint and resume.

Tasks run sequentially. Every reply is appended to data/partial/*.jsonl, and a restart
calls the API only for the missing tasks. The CSV file is written once all tasks are done.

Errors:
  401, 402, no balance  stop at once, keep the checkpoint
  429                   bounded retries honouring Retry-After, then stop
  400, 403, 404         configuration error, stop at once
  other network errors  bounded retries; the task stays missing
  unparseable reply     recorded as an error, never retried

Usage:
  python -m josse_effort.llm.run_evaluation --provider OPENAI --mode absolute
  python -m josse_effort.llm.run_evaluation --provider DEEPSEEK --tag run2
"""
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from josse_effort.config import ROOT
from josse_effort.dataset import split as split_mod
from josse_effort.llm import providers as PP
from josse_effort.llm import run_main as R

N_EVAL = 2500
BASE_CSV = os.path.join(ROOT, "data/predictions_2500.csv")
PARTIAL_DIR = os.path.join(ROOT, "data/partial")
PRICING = os.path.join(ROOT, "data/pricing.json")

REASONING_OFF = {
    "DEEPSEEK": 'thinking={"type": "disabled"}',
    "OPENAI": "gpt-4.1 has no reasoning mode",
    "ANTHROPIC": 'thinking={"type": "disabled"}',
    "GOOGLE": 'thinking_config={"thinking_level": "MINIMAL"}',
}
TEMP_SET = {"DEEPSEEK": True, "OPENAI": True, "ANTHROPIC": False, "GOOGLE": True}

BALANCE_WORDS = re.compile(
    r"insufficient[_ ]?(balance|quota|funds|credit)"
    r"|exceeded your current quota"
    r"|credit balance is too low"
    r"|billing", re.IGNORECASE)


class StopClean(RuntimeError):
    """No balance, no quota or a persistent rate limit: stop and keep the checkpoint."""


class ConfigError(RuntimeError):
    """HTTP 400, 403 or 404: wrong model, key or parameter. Not retried."""


def http_status(e):
    """HTTP status of an SDK exception, or None."""
    for obj in (e, getattr(e, "response", None)):
        if obj is None:
            continue
        s = getattr(obj, "status_code", None)
        if isinstance(s, int):
            return s
    m = re.search(r"\b(400|401|402|403|404|429|5\d\d)\b", repr(e))
    return int(m.group(1)) if m else None


def retry_after(e, attempt):
    """Retry-After given by the API, otherwise exponential backoff up to 120 s."""
    r = getattr(e, "response", None)
    h = getattr(r, "headers", {}) or {} if r is not None else {}
    for k in ("retry-after", "Retry-After"):
        if k in h:
            try:
                return float(h[k])
            except (TypeError, ValueError):
                pass
    v = getattr(e, "retry_after", None)
    if isinstance(v, (int, float)):
        return float(v)
    return min(120.0, 2.0 ** attempt * 5)


class Checkpoint:
    """Append-only JSONL file, flushed and synced after every line."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.fh = None

    def load(self):
        """Return {task_id: record}, skipping a line cut off by a crash."""
        done, bad = {}, 0
        if not os.path.exists(self.path):
            return done, bad
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done[rec["task_id"]] = rec
                except (json.JSONDecodeError, KeyError):
                    bad += 1
        return done, bad

    def open(self):
        self.fh = open(self.path, "a", encoding="utf-8")
        return self

    def append(self, rec):
        self.fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.fh.flush()
        os.fsync(self.fh.fileno())

    def close(self):
        if self.fh:
            self.fh.close()
            self.fh = None


def build_eval_prompts(mode):
    """Prompts of the 2,500 evaluation tasks, as built by run_main."""
    df = pd.read_parquet(os.path.join(ROOT, "data/working_set.parquet"))
    emb = np.load(os.path.join(ROOT, "data/embeddings.npy"))
    ts = df.timestamp.to_numpy()
    eff = df.effort_true.to_numpy(float)

    test, excluded = split_mod.for_split("test", N_EVAL, len(df))
    nz = np.flatnonzero(~excluded)
    lam = np.log(2) / R.HALF_LIFE

    ids, prompts, ex_med = [], [], []
    for t in test:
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


def one_call(provider, model, key, tid, prompt, net_retries, rl_retries):
    """Return a checkpoint record, or None if a network error persists.

    Raises StopClean or ConfigError to stop the run."""
    n_rl = 0
    for a in range(net_retries):
        try:
            raw, tin, tout, _fin = PP.CALLERS[provider](model, key, prompt)
        except Exception as e:
            st = http_status(e)
            if st in (401, 402) or BALANCE_WORDS.search(repr(e)):
                raise StopClean(
                    f"no balance, no quota or invalid key "
                    f"(HTTP {st}) at task {tid}: {repr(e)[:300]}")
            if st == 429:
                n_rl += 1
                if n_rl > rl_retries:
                    raise StopClean(
                        f"persistent rate limit ({n_rl} times) at task {tid}, "
                        f"stopping: {repr(e)[:300]}")
                time.sleep(retry_after(e, n_rl - 1))
                continue
            if st in (400, 403, 404):
                raise ConfigError(
                    f"configuration error (HTTP {st}) at task {tid}: {repr(e)[:300]}")
            if a == net_retries - 1:
                print(f"    [network] task {tid} failed after {net_retries} attempts: "
                      f"{repr(e)[:200]}", flush=True)
                return None
            time.sleep(2.0 ** a * 3)
            continue

        rec = {"task_id": tid, "raw_output": raw, "pred": None,
               "tokens_in": int(tin), "tokens_out": int(tout),
               "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "err": None}
        try:
            rec["pred"] = float(R.parse_estimate(raw))
        except R.ParseError as e:
            rec["err"] = {"kind": "parse", "detail": str(e)}
        return rec
    return None


def load_pricing(provider):
    """Token prices from data/pricing.json; None if absent."""
    if not os.path.exists(PRICING):
        return None
    try:
        return json.load(open(PRICING, encoding="utf-8")).get(provider)
    except (json.JSONDecodeError, OSError):
        return None


def cost_str(price, tin, tout):
    if not price:
        return "cost: unknown (no data/pricing.json)"
    c = tin / 1e6 * price["in_per_mtok"] + tout / 1e6 * price["out_per_mtok"]
    return f"cost ~${c:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True,
                    choices=["DEEPSEEK", "OPENAI", "ANTHROPIC", "GOOGLE"])
    ap.add_argument("--mode", choices=["absolute", "relative"], default="absolute")
    ap.add_argument("--model", help="override <PROVIDER>_MODEL of .env")
    ap.add_argument("--tag", default="", help="output suffix, e.g. 'run2' for a repeated run")
    ap.add_argument("--fresh", action="store_true",
                    help="start over; the old checkpoint is renamed to .bak.<ts>")
    ap.add_argument("--smoke", type=int, default=0,
                    help="first N tasks only, not a result")
    ap.add_argument("--progress-every", type=int, default=50)
    ap.add_argument("--net-retries", type=int, default=3)
    ap.add_argument("--rate-limit-retries", type=int, default=3)
    args = ap.parse_args()

    p = args.provider
    key = os.environ.get(f"{p}_API_KEY", "").strip()
    model = (args.model or os.environ.get(f"{p}_MODEL", "")).strip()
    if not key:
        sys.exit(f"{p}_API_KEY is missing in .env")
    if not model:
        sys.exit(f"{p}_MODEL is missing in .env (or pass --model)")

    mtag = "abs" if args.mode == "absolute" else "rel"
    slug = re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-").lower()
    if args.tag:
        slug += f"-{args.tag}"
    stem = f"{slug}_{mtag}_eval2500"
    part_path = os.path.join(PARTIAL_DIR, f"{stem}.jsonl")
    out_csv = os.path.join(ROOT, f"data/predictions_2500_{slug}_{mtag}.csv")
    meta_path = os.path.join(ROOT, f"data/run_meta_{stem}.json")

    ids, prompts, ex_med = build_eval_prompts(args.mode)
    base = pd.read_csv(BASE_CSV, keep_default_na=False, na_values=[""])
    assert list(base.task_id) == ids, (
        "task order differs from predictions_2500.csv")
    if args.smoke:
        ids, prompts, ex_med = (ids[:args.smoke], prompts[:args.smoke],
                                ex_med[:args.smoke])
        base = base.head(args.smoke).reset_index(drop=True)
        print(f"SMOKE: {len(ids)} tasks, not a result", flush=True)
    n_total = len(ids)

    ck = Checkpoint(part_path)
    if args.fresh and os.path.exists(part_path):
        bak = f"{part_path}.bak.{time.strftime('%Y%m%dT%H%M%S')}"
        os.replace(part_path, bak)
        print(f"--fresh: old checkpoint renamed to {os.path.basename(bak)}", flush=True)

    done, n_bad = ck.load()
    done = {k: v for k, v in done.items() if k in set(ids)}
    todo = [(i, q, m) for i, q, m in zip(ids, prompts, ex_med) if i not in done]
    if n_bad:
        print(f"checkpoint: skipped {n_bad} incomplete lines", flush=True)
    print(f"resume: {len(done):,}/{n_total:,} done, {len(todo):,} left", flush=True)

    print(f"{p}  model={model}  mode={args.mode}  sequential  "
          f"temperature={'0.0' if TEMP_SET[p] else 'not accepted by the API'}", flush=True)
    print(f"reasoning off: {REASONING_OFF[p]}", flush=True)
    print(f"partial: {os.path.relpath(part_path, ROOT)}", flush=True)

    price = load_pricing(p)
    tin = sum(r["tokens_in"] for r in done.values())
    tout = sum(r["tokens_out"] for r in done.values())
    n_net_fail = 0
    stop_msg = None
    t0 = time.time()

    ck.open()
    try:
        for j, (tid, prompt, _m) in enumerate(todo, 1):
            try:
                rec = one_call(p, model, key, tid, prompt,
                               args.net_retries, args.rate_limit_retries)
            except (StopClean, ConfigError) as e:
                stop_msg = f"{type(e).__name__}: {e}"
                break
            if rec is None:
                n_net_fail += 1
                continue
            ck.append(rec)
            done[tid] = rec
            tin += rec["tokens_in"]
            tout += rec["tokens_out"]
            if j % args.progress_every == 0 or j == len(todo):
                el = time.time() - t0
                spc = el / j
                eta = spc * (len(todo) - j)
                print(f"  [{len(done):>5,}/{n_total:,}] +{j:,} this run  "
                      f"{spc:>5.2f}s/call  ETA {eta/60:>5.1f} min  "
                      f"token in={tin:,} out={tout:,}  "
                      f"{cost_str(price, tin, tout)}", flush=True)
    finally:
        ck.close()

    el = time.time() - t0
    n_done = len(done)
    n_parse = sum(1 for r in done.values() if r["err"])
    print(f"\nxong {n_done:,}/{n_total:,} trong {el:.0f}s   "
          f"token in={tin:,} out={tout:,}   {cost_str(price, tin, tout)}",
          flush=True)
    if n_net_fail:
        print(f"network errors: {n_net_fail} tasks; run again to resume")
    if stop_msg:
        print(f"\n[!] Stopped: {stop_msg}")
        print(f"    {n_done:,}/{n_total:,} done, checkpoint kept; "
              f"run the same command again to continue.")

    if n_done < n_total:
        print(f"\nCSV not written: {n_total - n_done:,}/{n_total:,} tasks missing.")
        sys.exit(1 if not stop_msg else 2)

    raw_pred = np.array([done[i]["pred"] if done[i]["pred"] is not None else np.nan
                         for i in ids], float)
    out = base.drop(columns=[c for c in ("pred_ensemble", "pred_ensemble_raw")
                             if c in base]).copy()
    if args.mode == "relative":
        out["llm_ratio"] = raw_pred
        out["exemplar_median"] = ex_med
        out["pred_llm"] = np.where(np.isfinite(raw_pred),
                                   raw_pred * np.array(ex_med, float), np.nan)
    else:
        out["pred_llm"] = raw_pred
    out["raw_llm"] = [done[i]["raw_output"] for i in ids]
    bad = "" if n_parse == 0 else "_INVALID_err"
    csv = out_csv.replace(".csv", f"{bad}.csv")
    out.to_csv(csv, index=False)

    json.dump({
        "spec": "evaluation-runs", "split": "evaluation",
        "n_eval": N_EVAL, "n": n_total, "smoke": args.smoke or None,
        "provider": p, "llm_model": model, "tag": args.tag or None,
        "mode": args.mode,
        "prompt_style": ("relative-to-exemplar-median" if args.mode == "relative"
                         else "absolute, 'in seconds'"),
        "seed_eval": split_mod.SEED_EVAL, "seed_cal": split_mod.SEED_CAL,
        "corpus_chars": R.CORPUS_CHARS, "top_k": R.TOP_K,
        "half_life_days": R.HALF_LIFE, "knn_aggregator": "median",
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "reasoning_off": REASONING_OFF[p],
        "temperature": 0.0 if TEMP_SET[p] else "not accepted by the API",
        "max_tokens": R.MAX_TOKENS, "n_workers": 1,
        "resumable": True, "partial_file": os.path.relpath(part_path, ROOT),
        "n_err": n_parse, "n_parse_err": n_parse,
        "n_network_unresolved": n_net_fail,
        "valid": n_parse == 0,
        "tokens_in": tin, "tokens_out": tout,
        "pricing_source": (price or {}).get("source", "not looked up"),
        "runtime_s_last_leg": round(el, 1),
        "run_date": datetime.now().isoformat(timespec="seconds"),
        "run_date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, open(meta_path, "w", encoding="utf-8"), indent=2)

    print(f"\nn_err = {n_parse}")
    if n_parse:
        print("  [!] n_err != 0: the run is not valid.")
    print(f"Wrote {os.path.relpath(csv, ROOT)}\n    "
          f"{os.path.relpath(meta_path, ROOT)}")


if __name__ == "__main__":
    main()
