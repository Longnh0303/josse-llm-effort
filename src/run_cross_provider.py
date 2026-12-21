"""SPEC 05 Bước 1 — chạy 400 task validation trên MỘT provider.

Một lần chạy = một provider. KHÔNG chạy hết một mạch: user duyệt sau mỗi lượt.

🔴 Ràng buộc:
  #1 CHỈ validation, không chạm test.
  #2 Chỉ đổi endpoint. Prompt / exemplar / parser lấy thẳng từ run_llm.
  #3 Reasoning tắt — cơ chế theo từng provider, xem specs/05.
  #4 temperature=0 nơi đặt được; claude-sonnet-5 KHÔNG đặt được (đã khai báo).
  #6 Định dạng lạ -> parse error, KHÔNG sửa prompt riêng.
  #7 load_dotenv(..., override=True).

Ví dụ:
    python src/run_cross_provider.py --provider OPENAI
    python src/run_cross_provider.py --provider ANTHROPIC --tag run2
    python src/run_cross_provider.py --provider GOOGLE --sequential
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, ".env"), override=True)

sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np                                        # noqa: E402
import pandas as pd                                       # noqa: E402
import probe_providers as PP                              # noqa: E402
import run_llm as R                                       # noqa: E402

VAL_CSV = os.path.join(ROOT, "data/predictions_val.csv")

# Cơ chế tắt reasoning, để ghi vào run_meta
REASONING_OFF = {
    "DEEPSEEK": 'thinking={"type": "disabled"}',
    "OPENAI": "khong co reasoning mode tren gpt-4.1",
    "ANTHROPIC": 'thinking={"type": "disabled"}',
    "GOOGLE": 'thinking_config={"thinking_level": "MINIMAL"}',
}
TEMP_SET = {"DEEPSEEK": True, "OPENAI": True, "ANTHROPIC": False, "GOOGLE": True}


def build_all_prompts(mode="absolute"):
    """400 task validation, y hệt run_llm --split val --mode <mode>."""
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
    """Loi cau hinh (4xx khong phai 429). KHONG retry — dung ca luot chay."""


def is_config_error(e):
    """400/401/403/404 = model sai, key sai, tham so sai.

    Retry vo nghia va NGUY HIEM: mot 404 tung bi phan loai nham thanh network
    error, backoff 25.6 phut/task, chay 176 phut ma khong ra ket qua nao.
    """
    s = repr(e)
    if is_rate_limit(e):
        return False
    return any(c in s for c in ("400", "401", "403", "404")) or any(
        c in s for c in ("INVALID_ARGUMENT", "NOT_FOUND", "PERMISSION_DENIED",
                         "UNAUTHENTICATED", "invalid_api_key"))


def retry_after(e, attempt):
    """Lấy Retry-After nếu API cung cấp, không thì backoff mũ."""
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
                # Ràng buộc #6: KHÔNG retry, KHÔNG sửa prompt.
                return {"task_id": tid, "pred": np.nan, "raw": raw,
                        "tin": tin, "tout": tout,
                        "err": {"kind": "parse", "detail": str(e)}}
        except Exception as e:
            if is_config_error(e):
                # Cau hinh sai -> no NGAY, khong retry, khong backoff.
                raise ConfigError(
                    f"loi cau hinh o task {tid} (khong retry): {repr(e)[:400]}")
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
    ap.add_argument("--tag", default="", help="hau to, vd 'run2' cho luot hai")
    ap.add_argument("--mode", choices=["absolute", "relative"], default="absolute",
                    help="relative = SPEC 04, hoi HE SO so voi median exemplar")
    ap.add_argument("--model", help="ghi de <PROVIDER>_MODEL trong .env")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sequential", action="store_true",
                    help="1 luong — dung cho provider co quota chat")
    args = ap.parse_args()

    p = args.provider
    key = os.environ.get(f"{p}_API_KEY", "").strip()
    model = (args.model or os.environ.get(f"{p}_MODEL", "")).strip()
    if not key:
        sys.exit(f"khong co {p}_API_KEY trong .env")
    nw = 1 if args.sequential else args.workers
    suf = (f"_{p.lower()}" + ("_rel" if args.mode == "relative" else "")
           + (f"_{args.tag}" if args.tag else ""))

    ids, prompts, ex_med = build_all_prompts(args.mode)
    base = pd.read_csv(VAL_CSV, keep_default_na=False, na_values=[""])
    assert list(base.task_id) == ids, "thu tu task lech voi predictions_val.csv"

    env_model = os.environ.get(f"{p}_MODEL", "").strip()
    print(f"{p}  model={model}  n={len(ids)}  workers={nw}  "
          f"temperature={'0.0' if TEMP_SET[p] else 'KHONG DAT DUOC'}")
    if args.model and args.model != env_model:
        print(f"  (--model ghi de .env: {env_model!r} -> {model!r})")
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
                      f"{el_/j:>5.1f}s/call  loi={nerr_}  "
                      f"con ~{eta/60:.0f} phut", flush=True)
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
        # y het run_llm: pred = ratio * exemplar_median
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
        "spec": "05-cross-provider Buoc 1", "split": "validation",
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
        "temperature": 0.0 if TEMP_SET[p] else "KHONG DAT DUOC (da go khoi API)",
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
        # Nguong CUNG: thieu du chi mot task -> tap khong hop le.
        # Task that bai KHONG ngau nhien (rate limit loai task prompt dai), nen
        # SA tren phan con lai la so cua mot tap da thien lech. Khong in no ra
        # nhu mot con so dung duoc — da co mot luot suyt lot vi in binh thuong.
        print(f"\n  [!] TAP KHONG HOP LE: thieu {len(errs)}/{len(ids)} task.")
        print("      KHONG bao cao SA. Task that bai khong ngau nhien —")
        print("      kiem phan bo cua chung roi CHAY LAI du 400.")
        miss, got = out.loc[~ok], out.loc[ok]
        for c in ["desc_len", "effort_true"]:
            a = pd.to_numeric(miss[c], errors="coerce")
            b = pd.to_numeric(got[c], errors="coerce")
            print(f"      median {c:12s} thieu={a.median():>10,.0f}  "
                  f"co={b.median():>10,.0f}")
    else:
        rng = np.random.default_rng(42)
        m0 = np.mean([np.mean(np.abs(true[rng.integers(0, n, n)] - true))
                      for _ in range(1000)])
        sa = 1 - np.mean(np.abs(pred - true)) / m0
        print(f"SA (LLM-only, n={n}) = {sa:.4f}   n_distinct = {len(set(pred))}")
        print(f"MAR = {np.mean(np.abs(pred - true)):,.0f}   "
              f"median pred = {np.median(pred):,.0f}")
    print(f"token in={tin:,} out={tout:,}   {el:.0f}s")
    print(f"Ghi {csv}\n    {mp}")


if __name__ == "__main__":
    main()
