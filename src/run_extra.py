"""Runner các lượt chạy bổ sung (E0 probe; E1a/E1b/E2/E3/E4/E5).

Tái dùng hạ tầng SPEC 07 (`run_three_model`: checkpoint, phân loại lỗi, tuần tự)
và prompt/exemplar/parser của `run_llm` — KHÔNG viết lại khối exemplar hay target.

Prompt (khai báo TRƯỚC khi thấy số — SPEC 09 §1):
  main          PROMPT của run_llm, nguyên văn (Fig. 2).
  noexemplar    (E2) như main nhưng bỏ khối exemplar; target giữ y hệt (1,330 ký tự).
  title_recall  (E1a) chỉ issue key + project; hỏi tiêu đề. Cho phép "UNKNOWN".
  effort_recall (E1b) issue key + project + tiêu đề, không mô tả, không exemplar;
                hỏi thời gian đã log (giây).

Chế độ:
  --probe       E0: 3 task evaluation đầu × ma trận (provider, prompt, thinking)
                khai báo ở PROBE_MATRIX. Ghi data/probe_extra.json. KHÔNG phải kết quả.
  (mặc định)    chạy đủ một (provider, prompt, split[, thinking]) — có checkpoint/resume.

Ví dụ:
    python src/run_extra.py --probe
    python src/run_extra.py --provider DEEPSEEK --prompt noexemplar --split cal
"""
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import run_three_model as T     # noqa: E402  (đã load_dotenv(override=True))
import numpy as np              # noqa: E402
import pandas as pd             # noqa: E402
import probe_providers as PP    # noqa: E402
import run_llm as R             # noqa: E402
import split as split_mod       # noqa: E402

N_EVAL = 2500
MAX_TOKENS_TITLE = 128          # tiêu đề Jira tối đa 255 ký tự ~ 60–80 token
MAX_TOKENS_THINK = 8192         # E5: reasoning tính vào output token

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

# E0 — ma trận probe (SPEC 09 §2). thinking=True chỉ cho E5 (tuỳ chọn).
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
    """Tiêu đề = dòng đầu của corpus (summary), như SPEC 09 E1a."""
    return df.corpus.iat[t].split("\n", 1)[0].strip()


def target_text(df, t):
    """Y hệt khối target trong run_llm.build_prompt."""
    return (f"[{df.project.iat[t]}/{df.issue_type.iat[t]}] "
            f"{' '.join(df.corpus.iat[t].split())[:R.CORPUS_CHARS]}")


# ------------------------------------------------------------------ prompts
def build_prompts(split, prompt, history="created"):
    """(ids, prompts, titles) cho 2,500 task của split. Retrieval y hệt
    run_three_model.build_eval_prompts; split 'cal' = for_split('val').
    history='available': exemplar chi lay tu issue da biet effort luc
    tao task, doi chieu voi data/available_det_<split>.csv."""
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
            "exemplar khong khop nhanh tat dinh — DUNG LAI"
    base = os.path.join(ROOT, "data/predictions_2500.csv" if split == "eval"
                        else "data/predictions_cal_2500.csv")
    order = pd.read_csv(base, usecols=["task_id"]).task_id.tolist()
    assert order == ids, f"thu tu task lech voi {os.path.basename(base)} — DUNG LAI"
    return ids, prompts, titles


# ------------------------------------------------------------------ callers
def call_deepseek_ext(model, key, prompt, max_tokens, thinking):
    """DeepSeek với max_tokens / thinking tuỳ chỉnh (title_recall, E5).
    Prompt khác giữ nguyên PP.call_deepseek (max_tokens 64, thinking tắt)."""
    from openai import OpenAI
    c = OpenAI(api_key=key, base_url=os.environ.get(
        "DEEPSEEK_BASE_URL", "https://api.deepseek.com"), timeout=600.0,
        max_retries=0)
    kw = dict(model=model, max_tokens=max_tokens,
              messages=[{"role": "user", "content": prompt}],
              extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}})
    if not thinking:
        kw["temperature"] = R.TEMPERATURE     # thinking mode: temperature bị bỏ qua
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
    if prompt == "title_recall":              # cung tran token voi DeepSeek
        R.MAX_TOKENS = MAX_TOKENS_TITLE
    return PP.CALLERS[provider]


def parse(prompt, raw):
    """title_recall: giữ nguyên văn. Còn lại: parser của run_llm, không retry."""
    if prompt == "title_recall":
        return raw.strip().splitlines()[0].strip() if raw.strip() else ""
    return float(R.parse_estimate(raw))


def interpret(prompt, raw):
    """(value, abstain, err) theo quy tắc khai báo ở SPEC 09 'Quyết định sau E0'.

    main / noexemplar : parser run_llm; lỗi -> err (n_err phải = 0).
    effort_recall     : câu trả lời phải BẮT ĐẦU bằng số; kèm đơn vị thời gian -> err;
                        không phải số dương -> abstain.
    title_recall      : 'UNKNOWN' hoặc rỗng -> abstain; còn lại giữ dòng đầu.
    """
    t = (raw or "").strip()
    if prompt == "title_recall":
        line = t.splitlines()[0].strip() if t else ""
        if not line or line.strip(" .\"'").upper() == "UNKNOWN":
            return None, True, None
        return line, False, None
    if prompt == "effort_recall":
        m = R.FIRST_NUM.match(t)              # chi nhan so o DAU cau tra loi
        if m is None:                         # cau chu (vd tu choi co nhac ma issue)
            return None, True, None
        if R.TIME_WORDS.search(t):
            return None, False, {"kind": "parse", "detail": f"don vi thoi gian: {t!r}"}
        v = float(m.group(0).replace(",", ""))
        return (v, False, None) if v > 0 else (None, True, None)
    try:
        return float(R.parse_estimate(t)), False, None
    except R.ParseError as e:
        return None, False, {"kind": "parse", "detail": str(e)}


def one_call(fn, model, key, tid, prompt_kind, prompt, net_retries=3, rl_retries=3):
    """Như run_three_model.one_call (cùng phân loại lỗi), thêm abstain.
    Trả bản ghi, hoặc None nếu lỗi mạng chưa dứt. Ném StopClean / ConfigError."""
    n_rl = 0
    for a in range(net_retries):
        try:
            raw, tin, tout, fin = fn(model, key, prompt)
        except Exception as e:                       # noqa: BLE001
            st = T.http_status(e)
            if st in (401, 402) or T.BALANCE_WORDS.search(repr(e)):
                raise T.StopClean(f"het tien / key hong (HTTP {st}) o {tid}: "
                                  f"{repr(e)[:300]}")
            if st == 429:
                n_rl += 1
                if n_rl > rl_retries:
                    raise T.StopClean(f"rate-limit lien tuc o {tid}: {repr(e)[:300]}")
                time.sleep(T.retry_after(e, n_rl - 1))
                continue
            if st in (400, 403, 404):
                raise T.ConfigError(f"loi cau hinh (HTTP {st}) o {tid}: "
                                    f"{repr(e)[:300]}")
            if a == net_retries - 1:
                print(f"    [mang] {tid} that bai: {repr(e)[:200]}", flush=True)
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
        sys.exit(f"thieu {p}_API_KEY / {p}_MODEL trong .env")
    if args.thinking:
        sys.exit("E5 da bo (SPEC 09, quyet dinh sau E0)")

    slug = re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-").lower()
    if args.history == "available":
        if args.prompt != "main":
            sys.exit("--history available chi dung voi --prompt main")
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
              f"{len(prompts):,} prompt, tong {sum(map(len, prompts)):,} ky tu — KHONG goi API")
        return
    if args.smoke:
        ids, prompts, titles = ids[:args.smoke], prompts[:args.smoke], titles[:args.smoke]
        print(f"SMOKE: {len(ids)} task — KHONG dung lam ket qua", flush=True)
    n_total = len(ids)

    ck = T.Checkpoint(part_path)
    done, n_bad = ck.load()
    done = {k: v for k, v in done.items() if k in set(ids)}
    todo = [(i, q) for i, q in zip(ids, prompts) if i not in done]
    print(f"{p} model={model} prompt={args.prompt} split={args.split} tag={args.tag!r}"
          f"  resume {len(done):,}/{n_total:,}, con {len(todo):,}  "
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
        print(f"[!] DUNG SACH: {stop_msg}")
    if n_done < n_total:
        print(f"CHUA GHI CSV: thieu {n_total - n_done:,} task (mang chua dut: {n_net}). "
              f"Chay lai lenh cu de resume.")
        sys.exit(2)

    base = pd.read_csv(os.path.join(ROOT, "data/predictions_2500.csv" if args.split ==
                                    "eval" else "data/predictions_cal_2500.csv"),
                       keep_default_na=False, na_values=[""])
    if args.smoke:
        base = base.head(args.smoke).reset_index(drop=True)
    if args.history == "available":            # thay nhanh tat dinh tuong ung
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
        "temperature": 0.0 if T.TEMP_SET[p] else "KHONG DAT DUOC",
        "max_tokens": MAX_TOKENS_TITLE if args.prompt == "title_recall" else R.MAX_TOKENS,
        "n_workers": 1, "n_err": n_err, "n_abstain": n_abst, "valid": n_err == 0,
        "tokens_in": tin, "tokens_out": tout,
        "pricing_source": (price or {}).get("source", "chua tra gia"),
        "run_date": datetime.now().isoformat(timespec="seconds"),
        "run_date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, open(meta_path.replace(".json", "_SMOKE.json") if args.smoke else meta_path,
            "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"Ghi {os.path.relpath(csv, ROOT)}")


# ------------------------------------------------------------------ E0 probe
def probe(out_path):
    eff = pd.read_csv(os.path.join(ROOT, "data/predictions_2500.csv"),
                      usecols=["task_id", "effort_true"]).set_index("task_id")
    cache, report = {}, {"spec": "09-E0", "n_probe": N_PROBE,
                         "split": "evaluation (3 task dau)",
                         "run_date": datetime.now().isoformat(timespec="seconds"),
                         "run_date_utc": datetime.now(timezone.utc).isoformat(
                             timespec="seconds"),
                         "note": "probe van hanh + do token — KHONG phai ket qua",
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
            print("  thieu key/model -> bo qua")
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
            except Exception as e:                          # noqa: BLE001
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
    print(f"\nGhi {os.path.relpath(out_path, ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="E0, ghi data/probe_extra.json")
    ap.add_argument("--provider", choices=["DEEPSEEK", "OPENAI", "ANTHROPIC", "GOOGLE"])
    ap.add_argument("--prompt", choices=PROMPTS, default="main")
    ap.add_argument("--split", choices=["eval", "cal"], default="eval")
    ap.add_argument("--thinking", action="store_true", help="E5 — da bo")
    ap.add_argument("--history", choices=["created", "available"], default="created",
                    help="available = chi issue da biet effort luc tao task")
    ap.add_argument("--dry", action="store_true", help="dung va kiem prompt, KHONG goi API")
    ap.add_argument("--tag", default="", help="vd 'run2' cho E4")
    ap.add_argument("--smoke", type=int, default=0, help="N task dau, KHONG phai ket qua")
    args = ap.parse_args()
    if args.probe:
        probe(os.path.join(ROOT, "data/probe_extra.json"))
        return
    if not args.provider:
        sys.exit("can --provider")
    run_full(args)


if __name__ == "__main__":
    main()
