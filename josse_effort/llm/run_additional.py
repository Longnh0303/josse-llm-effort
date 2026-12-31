"""Additional LLM runs: other models, no exemplars, repeated run and recall probes.

Checkpointing and error handling come from run_evaluation; exemplars and parser from
run_main. Prompts, fixed before the runs:
  main           prompt of the main run
  noexemplar     the same without the exemplar block
  title_recall   issue key and project only; asks for the title, UNKNOWN allowed
  effort_recall  issue key, project and title; asks for the logged time in seconds

Usage:
  python -m josse_effort.llm.run_additional --probe
  python -m josse_effort.llm.run_additional --provider DEEPSEEK --prompt noexemplar --split cal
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
from josse_effort.llm import run_evaluation as T
from josse_effort.llm import providers as PP
from josse_effort.llm import run_main as R

N_EVAL = 2500
MAX_TOKENS_TITLE = 128
MAX_TOKENS_THINK = 8192

PROMPT_NOEX = """You are estimating the effort of a software maintenance task.

Estimate the effort for this task:

{target}

Reply with a single integer: the estimated effort in seconds. No other text."""

PROMPT_TITLE = """The following is an issue from the public Jira issue tracker of the {project} project.

Issue key: {key}

What is the title (summary) of this issue? Reply with the exact title only, on one line. If you do not know it, reply UNKNOWN."""

PROMPT_EFFORT = """The following is an issue from the public Jira issue tracker of the {project} project.

Issue key: {key}
Title: {title}

How much time was logged as spent on this issue in Jira? Reply with a single integer: the time spent in seconds. No other text."""

PROMPTS = ["main", "noexemplar", "title_recall", "effort_recall"]

PROBE_MATRIX = [
    ("DEEPSEEK", "main", False),
    ("DEEPSEEK", "noexemplar", False),
    ("DEEPSEEK", "title_recall", False),
    ("DEEPSEEK", "effort_recall", False),
    ("DEEPSEEK", "main", True),
    ("OPENAI", "main", False),
    ("ANTHROPIC", "main", False),
]
N_PROBE = 3


def title_of(df, t):
    """Issue title: the first line of the corpus."""
    return df.corpus.iat[t].split("\n", 1)[0].strip()


def target_text(df, t):
    """Target block of the main prompt."""
    return (f"[{df.project.iat[t]}/{df.issue_type.iat[t]}] "
            f"{' '.join(df.corpus.iat[t].split())[:R.CORPUS_CHARS]}")


def build_prompts(split, prompt, history="created"):
    """Return (ids, prompts, titles) of the 2,500 tasks of a split.

    With history='available' exemplars are drawn from issues whose effort was known when
    the task was created, and are checked against data/available_det_<split>.csv."""
    df = pd.read_parquet(os.path.join(ROOT, "data/working_set.parquet"))
    sp = "test" if split == "eval" else "val"
    idx, excluded = split_mod.for_split(sp, N_EVAL, len(df))
    ids, prompts, titles = [], [], []
    need_retrieval = prompt == "main"
    if need_retrieval:
        emb = np.load(os.path.join(ROOT, "data/embeddings.npy"))
        ts = df.timestamp.to_numpy()
        nz = np.flatnonzero(~excluded)
        lam = np.log(2) / R.HALF_LIFE
        if history == "available":
            wl = pd.read_parquet(os.path.join(ROOT, "data/worklog.parquet"))
            assert (wl.task_id.to_numpy() == df.task_id.to_numpy()).all()
            av = wl.available.to_numpy()
            eff, knn = df.effort_true.to_numpy(float), []
    for t in idx:
        ids.append(df.task_id.iat[t])
        titles.append(title_of(df, t))
        if prompt == "main":
            pool = nz[ts[nz] < ts[t]]
            if history == "available":
                pool = pool[av[pool] <= ts[t]]
            score = (emb[pool] @ emb[t]) * np.exp(
                -lam * ((ts[t] - ts[pool]) / np.timedelta64(1, "D")))
            k = min(R.TOP_K, len(pool))
            top = pool[np.argpartition(-score, k - 1)[:k]]
            if history == "available":
                assert len(top) and (av[top] <= ts[t]).all() and (ts[top] < ts[t]).all()
                knn.append(np.median(eff[top if len(pool) >= 30 else pool]))
            prompts.append(R.build_prompt(df, t, top))
        elif prompt == "noexemplar":
            prompts.append(PROMPT_NOEX.format(target=target_text(df, t)))
        elif prompt == "title_recall":
            prompts.append(PROMPT_TITLE.format(project=df.project.iat[t],
                                               key=df.task_id.iat[t]))
        elif prompt == "effort_recall":
            prompts.append(PROMPT_EFFORT.format(project=df.project.iat[t],
                                                key=df.task_id.iat[t],
                                                title=title_of(df, t)))
        else:
            raise ValueError(prompt)
    if need_retrieval and history == "available":
        ref = pd.read_csv(os.path.join(ROOT, f"data/available_det_{split}.csv"))
        assert list(ref.task_id) == ids and np.array_equal(ref.pred_knn, knn), \
            "exemplars differ from the deterministic branch"
    base = os.path.join(ROOT, "data/predictions_2500.csv" if split == "eval"
                        else "data/predictions_cal_2500.csv")
    order = pd.read_csv(base, usecols=["task_id"]).task_id.tolist()
    assert order == ids, f"task order differs from {os.path.basename(base)}"
    return ids, prompts, titles


def call_deepseek_ext(model, key, prompt, max_tokens, thinking):
    """DeepSeek call with a custom output limit or thinking mode."""
    from openai import OpenAI
    c = OpenAI(api_key=key, base_url=os.environ.get(
        "DEEPSEEK_BASE_URL", "https://api.deepseek.com"), timeout=600.0,
        max_retries=0)
    kw = dict(model=model, max_tokens=max_tokens,
              messages=[{"role": "user", "content": prompt}],
              extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}})
    if not thinking:
        kw["temperature"] = R.TEMPERATURE
    r = c.chat.completions.create(**kw)
    msg = r.choices[0].message
    rc = getattr(msg, "reasoning_content", None) or ""
    return ((msg.content or "").strip(), r.usage.prompt_tokens,
            r.usage.completion_tokens, f"{r.choices[0].finish_reason} "
            f"reasoning_chars={len(rc)}")


def caller_for(provider, prompt, thinking):
    if provider == "DEEPSEEK" and (thinking or prompt == "title_recall"):
        mt = MAX_TOKENS_THINK if thinking else MAX_TOKENS_TITLE
        return lambda m, k, p: call_deepseek_ext(m, k, p, mt, thinking)
    if prompt == "title_recall":
        R.MAX_TOKENS = MAX_TOKENS_TITLE
    return PP.CALLERS[provider]


def parse(prompt, raw):
    """Verbatim first line for title_recall, otherwise the parser of run_main."""
    if prompt == "title_recall":
        return raw.strip().splitlines()[0].strip() if raw.strip() else ""
    return float(R.parse_estimate(raw))


def interpret(prompt, raw):
    """Return (value, abstain, error) for a reply.

    Rules fixed after a three-issue probe and before the full runs.
    main, noexemplar: any unparseable reply is an error.
    effort_recall: the reply must start with a number; a time unit is an error, and
    anything but a positive number counts as a refusal.
    title_recall: UNKNOWN or an empty reply counts as a refusal."""
    t = (raw or "").strip()
    if prompt == "title_recall":
        line = t.splitlines()[0].strip() if t else ""
        if not line or line.strip(" .\"'").upper() == "UNKNOWN":
            return None, True, None
        return line, False, None
    if prompt == "effort_recall":
        m = R.FIRST_NUM.match(t)
        if m is None:
            return None, True, None
        if R.TIME_WORDS.search(t):
            return None, False, {"kind": "parse", "detail": f"time unit: {t!r}"}
        v = float(m.group(0).replace(",", ""))
        return (v, False, None) if v > 0 else (None, True, None)
    try:
        return float(R.parse_estimate(t)), False, None
    except R.ParseError as e:
        return None, False, {"kind": "parse", "detail": str(e)}


def one_call(fn, model, key, tid, prompt_kind, prompt, net_retries=3, rl_retries=3):
    """Call the model once per task; None if a network error persists."""
    n_rl = 0
    for a in range(net_retries):
        try:
            raw, tin, tout, fin = fn(model, key, prompt)
        except Exception as e:
            st = T.http_status(e)
            if st in (401, 402) or T.BALANCE_WORDS.search(repr(e)):
                raise T.StopClean(f"no balance or invalid key (HTTP {st}) at {tid}: "
                                  f"{repr(e)[:300]}")
            if st == 429:
                n_rl += 1
                if n_rl > rl_retries:
                    raise T.StopClean(f"persistent rate limit at {tid}: {repr(e)[:300]}")
                time.sleep(T.retry_after(e, n_rl - 1))
                continue
            if st in (400, 403, 404):
                raise T.ConfigError(f"configuration error (HTTP {st}) at {tid}: "
                                    f"{repr(e)[:300]}")
            if a == net_retries - 1:
                print(f"    [network] {tid} failed: {repr(e)[:200]}", flush=True)
                return None
            time.sleep(2.0 ** a * 3)
            continue
        val, abst, err = interpret(prompt_kind, raw)
        return {"task_id": tid, "raw_output": raw, "pred": val, "abstain": abst,
                "tokens_in": int(tin), "tokens_out": int(tout), "finish": str(fin),
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "err": err}
    return None


def run_full(args):
    p = args.provider
    key = os.environ.get(f"{p}_API_KEY", "").strip()
    model = os.environ.get(f"{p}_MODEL", "").strip()
    if not key or not model:
        sys.exit(f"{p}_API_KEY or {p}_MODEL is missing in .env")
    if args.thinking:
        sys.exit("--thinking is only supported with --probe")

    slug = re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-").lower()
    if args.history == "available":
        if args.prompt != "main":
            sys.exit("--history available requires --prompt main")
        slug += "-avail"
    if args.tag:
        slug += f"-{args.tag}"
    stem = f"{slug}_{args.prompt}_{args.split}2500"
    part_path = os.path.join(T.PARTIAL_DIR, f"{stem}.jsonl")
    sfx = "" if args.split == "eval" else "_cal"
    out_csv = os.path.join(ROOT, f"data/predictions_2500_{slug}_{args.prompt}{sfx}.csv")
    meta_path = os.path.join(ROOT, f"data/run_meta_{stem}.json")

    ids, prompts, titles = build_prompts(args.split, args.prompt, args.history)
    if args.dry:
        print(f"DRY {p} {args.prompt} {args.split} history={args.history}: "
              f"{len(prompts):,} prompts, {sum(map(len, prompts)):,} characters in total, no API call")
        return
    if args.smoke:
        ids, prompts, titles = ids[:args.smoke], prompts[:args.smoke], titles[:args.smoke]
        print(f"SMOKE: {len(ids)} tasks, not a result", flush=True)
    n_total = len(ids)

    ck = T.Checkpoint(part_path)
    done, n_bad = ck.load()
    done = {k: v for k, v in done.items() if k in set(ids)}
    todo = [(i, q) for i, q in zip(ids, prompts) if i not in done]
    print(f"{p} model={model} prompt={args.prompt} split={args.split} tag={args.tag!r}"
          f"  resume {len(done):,}/{n_total:,}, {len(todo):,} left  "
          f"(partial: {os.path.relpath(part_path, ROOT)})", flush=True)

    fn = caller_for(p, args.prompt, False)
    price = T.load_pricing(p)
    tin = sum(r["tokens_in"] for r in done.values())
    tout = sum(r["tokens_out"] for r in done.values())
    n_net, stop_msg, t0 = 0, None, time.time()
    ck.open()
    try:
        for j, (tid, prompt) in enumerate(todo, 1):
            try:
                rec = one_call(fn, model, key, tid, args.prompt, prompt)
            except (T.StopClean, T.ConfigError) as e:
                stop_msg = f"{type(e).__name__}: {e}"
                break
            if rec is None:
                n_net += 1
                continue
            ck.append(rec)
            done[tid] = rec
            tin += rec["tokens_in"]
            tout += rec["tokens_out"]
            if j % 100 == 0 or j == len(todo):
                spc = (time.time() - t0) / j
                print(f"  [{len(done):>5,}/{n_total:,}] {spc:4.2f}s/call  ETA "
                      f"{spc * (len(todo) - j) / 60:5.1f} ph  in={tin:,} out={tout:,}  "
                      f"{T.cost_str(price, tin, tout)}", flush=True)
    finally:
        ck.close()

    n_done = len(done)
    n_err = sum(1 for r in done.values() if r["err"])
    n_abst = sum(1 for r in done.values() if r.get("abstain"))
    print(f"\nxong {n_done:,}/{n_total:,}  n_err={n_err}  abstain={n_abst}  "
          f"in={tin:,} out={tout:,}  {T.cost_str(price, tin, tout)}", flush=True)
    if stop_msg:
        print(f"[!] Stopped: {stop_msg}")
    if n_done < n_total:
        print(f"CSV not written: {n_total - n_done:,} tasks missing (network errors: {n_net}). "
              f"Run the same command again to resume.")
        sys.exit(2)

    base = pd.read_csv(os.path.join(ROOT, "data/predictions_2500.csv" if args.split ==
                                    "eval" else "data/predictions_cal_2500.csv"),
                       keep_default_na=False, na_values=[""])
    if args.smoke:
        base = base.head(args.smoke).reset_index(drop=True)
    if args.history == "available":
        det = pd.read_csv(os.path.join(ROOT, f"data/available_det_{args.split}.csv"))
        for c in ("pred_atlm", "pred_knn", "pred_det"):
            base[c] = det[c].to_numpy()[:len(base)]
    if args.prompt in ("main", "noexemplar"):
        out = base.drop(columns=[c for c in ("pred_ensemble", "pred_ensemble_raw")
                                 if c in base]).copy()
        out["pred_llm"] = [done[i]["pred"] if done[i]["pred"] is not None else np.nan
                           for i in ids]
    else:
        out = base[["task_id", "project", "effort_true", "pred_rolling_median",
                    "pred_det", "pred_llm"]].copy()
        out = out.rename(columns={"pred_llm": "pred_llm_main"})
        out["answer"] = [done[i]["pred"] for i in ids]
        out["abstain"] = [bool(done[i]["abstain"]) for i in ids]
        if args.prompt == "title_recall":
            out["true_title"] = titles
    out["raw_llm"] = [done[i]["raw_output"] for i in ids]
    csv = out_csv.replace(".csv", "_SMOKE.csv" if args.smoke else
                          ("_INVALID_err.csv" if n_err else ".csv"))
    out.to_csv(csv, index=False)

    json.dump({
        "spec": "additional-runs", "experiment_prompt": args.prompt,
        "split": "evaluation" if args.split == "eval" else "calibration",
        "history": args.history,
        "n_eval": N_EVAL, "n": n_total, "smoke": args.smoke or None,
        "provider": p, "llm_model": model, "tag": args.tag or None,
        "prompt_template": {"main": R.PROMPT, "noexemplar": PROMPT_NOEX,
                            "title_recall": PROMPT_TITLE,
                            "effort_recall": PROMPT_EFFORT}[args.prompt],
        "seed_eval": split_mod.SEED_EVAL, "seed_cal": split_mod.SEED_CAL,
        "corpus_chars": R.CORPUS_CHARS, "top_k": R.TOP_K,
        "half_life_days": R.HALF_LIFE,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "reasoning_off": T.REASONING_OFF[p],
        "temperature": 0.0 if T.TEMP_SET[p] else "not accepted by the API",
        "max_tokens": MAX_TOKENS_TITLE if args.prompt == "title_recall" else R.MAX_TOKENS,
        "n_workers": 1, "n_err": n_err, "n_abstain": n_abst, "valid": n_err == 0,
        "tokens_in": tin, "tokens_out": tout,
        "pricing_source": (price or {}).get("source", "not looked up"),
        "run_date": datetime.now().isoformat(timespec="seconds"),
        "run_date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, open(meta_path.replace(".json", "_SMOKE.json") if args.smoke else meta_path,
            "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"Wrote {os.path.relpath(csv, ROOT)}")


def probe(out_path):
    eff = pd.read_csv(os.path.join(ROOT, "data/predictions_2500.csv"),
                      usecols=["task_id", "effort_true"]).set_index("task_id")
    cache, report = {}, {"spec": "additional-runs probe", "n_probe": N_PROBE,
                         "split": "evaluation (first 3 tasks)",
                         "run_date": datetime.now().isoformat(timespec="seconds"),
                         "run_date_utc": datetime.now(timezone.utc).isoformat(
                             timespec="seconds"),
                         "note": "operational probe and token counts, not a result",
                         "cells": []}
    for prov, prompt, thinking in PROBE_MATRIX:
        key = os.environ.get(f"{prov}_API_KEY", "").strip()
        model = os.environ.get(f"{prov}_MODEL", "").strip()
        cell = {"provider": prov, "model": model, "prompt": prompt,
                "thinking": thinking, "rows": []}
        report["cells"].append(cell)
        print("=" * 72)
        print(f"{prov} model={model!r} prompt={prompt} thinking={thinking}")
        if not key or not model:
            cell["status"] = "no_key_or_model"
            print("  key or model missing, skipped")
            continue
        if prompt not in cache:
            cache[prompt] = build_prompts("eval", prompt)
        ids, prompts, titles = (x[:N_PROBE] for x in cache[prompt])
        fn = caller_for(prov, prompt, thinking)
        cell["status"] = "ok"
        for tid, p, ttl in zip(ids, prompts, titles):
            t0 = time.time()
            try:
                raw, tin, tout, fin = fn(model, key, p)
            except Exception as e:
                st = T.http_status(e)
                cell["status"] = f"error HTTP {st}"
                cell["detail"] = repr(e)[:400]
                print(f"  LOI GOI (HTTP {st}): {repr(e)[:300]}")
                break
            row = {"task_id": tid, "raw": raw, "tokens_in": tin, "tokens_out": tout,
                   "finish": str(fin), "latency_s": round(time.time() - t0, 1),
                   "prompt_chars": len(p), "parsed": None, "parse_err": None}
            try:
                row["parsed"] = parse(prompt, raw)
            except R.ParseError as e:
                row["parse_err"] = str(e)
            if prompt == "title_recall":
                row["true_title"] = ttl
            else:
                row["effort_true"] = float(eff.loc[tid, "effort_true"])
            cell["rows"].append(row)
            shown = raw if len(raw) < 90 else raw[:87] + "..."
            print(f"  {tid:<16} in={tin:>5} out={tout:>5} {row['latency_s']:>5}s "
                  f"finish={fin}  raw={shown!r}"
                  + (f"  PARSE-ERR" if row["parse_err"] else ""))
            time.sleep(0.3)
        rows = cell["rows"]
        if rows:
            cell["mean_tokens_in"] = float(np.mean([r["tokens_in"] for r in rows]))
            cell["mean_tokens_out"] = float(np.mean([r["tokens_out"] for r in rows]))
            cell["n_parse_err"] = sum(1 for r in rows if r["parse_err"])
    json.dump(report, open(out_path, "w", encoding="utf-8"), indent=2,
              ensure_ascii=False, default=str)
    print(f"\nWrote {os.path.relpath(out_path, ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="three-task probe, writes data/probe_extra.json")
    ap.add_argument("--provider", choices=["DEEPSEEK", "OPENAI", "ANTHROPIC", "GOOGLE"])
    ap.add_argument("--prompt", choices=PROMPTS, default="main")
    ap.add_argument("--split", choices=["eval", "cal"], default="eval")
    ap.add_argument("--thinking", action="store_true", help="reasoning on (probe only)")
    ap.add_argument("--history", choices=["created", "available"], default="created",
                    help="available = only issues whose effort was known at creation time")
    ap.add_argument("--dry", action="store_true", help="build and check the prompts without calling the API")
    ap.add_argument("--tag", default="", help="output suffix, e.g. 'run2' for a repeated run")
    ap.add_argument("--smoke", type=int, default=0, help="first N tasks only, not a result")
    args = ap.parse_args()
    if args.probe:
        probe(os.path.join(ROOT, "data/probe_extra.json"))
        return
    if not args.provider:
        sys.exit("can --provider")
    run_full(args)


if __name__ == "__main__":
    main()
