"""SPEC 07 — chạy MỘT model trên evaluation 2,500, có checkpoint/resume (§4.7).

Một lần chạy = một (provider, mode). Tuần tự, 1 luồng (§4.2).

🔴 Ràng buộc §4:
  #1 load_dotenv(..., override=True).
  #2 Tuần tự cho MỌI model — không ThreadPool.
  #3 n_err phải = 0; thiếu task -> KHÔNG ghi CSV.
  #4 Không sửa prompt cho từng model.
  #5 Retry chỉ khi lỗi mạng/rate-limit. Parse lỗi -> bỏ, đếm n_err.
  #6 Ghi model version + ngày chạy vào run_meta.
  #7 Checkpoint/resume — xem §4.7.

Prompt / exemplar / parser lấy THẲNG từ run_llm, không viết lại.

Ví dụ:
    python src/run_three_model.py --provider OPENAI --mode absolute
    python src/run_three_model.py --provider ANTHROPIC --mode relative
    python src/run_three_model.py --provider DEEPSEEK --tag run2   # Bước 3
    python src/run_three_model.py --provider OPENAI --fresh        # cố ý chạy lại

Mặc định LUÔN resume: khởi động đọc data/partial/*.jsonl, chỉ gọi API cho task
còn thiếu.

⚠ Diễn giải §4.7 mục 5 vs §4 mục 5 — hai chỗ nói khác nhau về 429:
  401 / 402 / "insufficient balance"  -> DỪNG SẠCH NGAY, không retry lần nào.
  429                                 -> retry CÓ CHẶN (--rate-limit-retries,
                                         mặc định 3, tôn trọng Retry-After) rồi
                                         DỪNG SẠCH. Không retry vô hạn.
  400 / 403 / 404                     -> lỗi cấu hình, dừng ngay.
  lỗi mạng khác                       -> retry có chặn; hết lượt thì KHÔNG ghi
                                         partial (task vẫn còn thiếu, lượt sau
                                         gọi lại), đếm và chạy tiếp.
"""
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone

from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, ".env"), override=True)   # <- §4.1, PHẢI có override

sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np                                        # noqa: E402
import pandas as pd                                       # noqa: E402
import probe_providers as PP                              # noqa: E402
import run_llm as R                                       # noqa: E402
import split as split_mod                                 # noqa: E402

N_EVAL = 2500
BASE_CSV = os.path.join(ROOT, "data/predictions_2500.csv")
PARTIAL_DIR = os.path.join(ROOT, "data/partial")
PRICING = os.path.join(ROOT, "data/pricing.json")

# Cơ chế tắt reasoning — ghi vào run_meta, xem SPEC 07 §3.
REASONING_OFF = {
    "DEEPSEEK": 'thinking={"type": "disabled"}',
    "OPENAI": "khong co reasoning mode tren gpt-4.1",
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
    """Hết tiền / hết quota / rate-limit dai dẳng — dừng sạch, giữ partial."""


class ConfigError(RuntimeError):
    """400/403/404 — model sai, key sai, tham số sai. Retry vô nghĩa."""


# ------------------------------------------------------------------ phân loại lỗi
def http_status(e):
    """Mã HTTP nếu SDK cung cấp; None nếu không."""
    for obj in (e, getattr(e, "response", None)):
        if obj is None:
            continue
        s = getattr(obj, "status_code", None)
        if isinstance(s, int):
            return s
    m = re.search(r"\b(400|401|402|403|404|429|5\d\d)\b", repr(e))
    return int(m.group(1)) if m else None


def retry_after(e, attempt):
    """Retry-After nếu API cung cấp; không thì backoff mũ, trần 120s."""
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


# ------------------------------------------------------------------ checkpoint
class Checkpoint:
    """JSONL append-only, flush + fsync mỗi dòng (§4.7 mục 1)."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.fh = None

    def load(self):
        """task_id -> bản ghi. Dòng cuối rách (crash giữa lúc ghi) thì bỏ."""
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
                    done[rec["task_id"]] = rec       # dòng sau thắng dòng trước
                except (json.JSONDecodeError, KeyError):
                    bad += 1
        return done, bad

    def open(self):
        self.fh = open(self.path, "a", encoding="utf-8")
        return self

    def append(self, rec):
        self.fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.fh.flush()
        os.fsync(self.fh.fileno())               # sống sót qua kill -9

    def close(self):
        if self.fh:
            self.fh.close()
            self.fh = None


# ------------------------------------------------------------------ prompt
def build_eval_prompts(mode):
    """2,500 task evaluation — y hệt run_llm --split test --n-eval 2500.

    Không sao chép logic retrieval: dùng chung split.for_split và
    run_llm.build_prompt* để không có đường nào lệch khỏi lần chạy DeepSeek.
    """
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


# ------------------------------------------------------------------ một call
def one_call(provider, model, key, tid, prompt, net_retries, rl_retries):
    """Trả bản ghi partial, hoặc None nếu lỗi mạng chưa dứt điểm.

    Ném StopClean / ConfigError để vòng ngoài dừng.
    """
    n_rl = 0
    for a in range(net_retries):
        try:
            raw, tin, tout, _fin = PP.CALLERS[provider](model, key, prompt)
        except Exception as e:                       # noqa: BLE001
            st = http_status(e)
            if st in (401, 402) or BALANCE_WORDS.search(repr(e)):
                raise StopClean(
                    f"het tien / het quota / key khong hop le "
                    f"(HTTP {st}) o task {tid}: {repr(e)[:300]}")
            if st == 429:
                n_rl += 1
                if n_rl > rl_retries:
                    raise StopClean(
                        f"rate-limit lien tuc ({n_rl} lan) o task {tid} — "
                        f"dung sach, KHONG retry vo han: {repr(e)[:300]}")
                time.sleep(retry_after(e, n_rl - 1))
                continue                              # không tính vào net_retries
            if st in (400, 403, 404):
                raise ConfigError(
                    f"loi cau hinh (HTTP {st}) o task {tid}: {repr(e)[:300]}")
            if a == net_retries - 1:
                print(f"    [mang] task {tid} that bai sau {net_retries} lan: "
                      f"{repr(e)[:200]}", flush=True)
                return None                           # để thiếu -> lượt sau gọi lại
            time.sleep(2.0 ** a * 3)
            continue

        rec = {"task_id": tid, "raw_output": raw, "pred": None,
               "tokens_in": int(tin), "tokens_out": int(tout),
               "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "err": None}
        try:
            rec["pred"] = float(R.parse_estimate(raw))   # §4.4: không sửa prompt
        except R.ParseError as e:
            rec["err"] = {"kind": "parse", "detail": str(e)}
        return rec
    return None


# ------------------------------------------------------------------ giá
def load_pricing(provider):
    """Giá điền tay ở Bước 0. KHÔNG đoán giá (SPEC 07 §5)."""
    if not os.path.exists(PRICING):
        return None
    try:
        return json.load(open(PRICING, encoding="utf-8")).get(provider)
    except (json.JSONDecodeError, OSError):
        return None


def cost_str(price, tin, tout):
    if not price:
        return "chi phi: CHUA CO GIA (data/pricing.json) — khong doan"
    c = tin / 1e6 * price["in_per_mtok"] + tout / 1e6 * price["out_per_mtok"]
    return f"chi phi ~${c:.2f}"


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True,
                    choices=["DEEPSEEK", "OPENAI", "ANTHROPIC", "GOOGLE"])
    ap.add_argument("--mode", choices=["absolute", "relative"], default="absolute")
    ap.add_argument("--model", help="ghi de <PROVIDER>_MODEL trong .env")
    ap.add_argument("--tag", default="", help="hau to, vd 'run2' cho Buoc 3")
    ap.add_argument("--fresh", action="store_true",
                    help="co y chay lai tu dau; partial cu doi ten thanh .bak.<ts>")
    ap.add_argument("--smoke", type=int, default=0,
                    help="chi N task dau — dung de kiem resume, KHONG phai ket qua")
    ap.add_argument("--progress-every", type=int, default=50)
    ap.add_argument("--net-retries", type=int, default=3)
    ap.add_argument("--rate-limit-retries", type=int, default=3)
    args = ap.parse_args()

    p = args.provider
    key = os.environ.get(f"{p}_API_KEY", "").strip()
    model = (args.model or os.environ.get(f"{p}_MODEL", "")).strip()
    if not key:
        sys.exit(f"khong co {p}_API_KEY trong .env")
    if not model:
        sys.exit(f"khong co {p}_MODEL trong .env (hoac --model)")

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
        "thu tu task lech voi predictions_2500.csv — DUNG LAI")
    if args.smoke:
        ids, prompts, ex_med = (ids[:args.smoke], prompts[:args.smoke],
                                ex_med[:args.smoke])
        base = base.head(args.smoke).reset_index(drop=True)
        print(f"SMOKE: chi {len(ids)} task — KHONG dung lam ket qua", flush=True)
    n_total = len(ids)

    # ---- §4.7 mục 3: --fresh là cố ý; mặc định LUÔN resume ----
    ck = Checkpoint(part_path)
    if args.fresh and os.path.exists(part_path):
        bak = f"{part_path}.bak.{time.strftime('%Y%m%dT%H%M%S')}"
        os.replace(part_path, bak)
        print(f"--fresh: doi ten partial cu -> {os.path.basename(bak)}", flush=True)

    done, n_bad = ck.load()
    done = {k: v for k, v in done.items() if k in set(ids)}
    todo = [(i, q, m) for i, q, m in zip(ids, prompts, ex_med) if i not in done]
    if n_bad:
        print(f"partial: bo {n_bad} dong rach (crash giua luc ghi)", flush=True)
    print(f"resume: {len(done):,}/{n_total:,} da co, con {len(todo):,}", flush=True)

    print(f"{p}  model={model}  mode={args.mode}  tuan tu 1 luong  "
          f"temperature={'0.0' if TEMP_SET[p] else 'KHONG DAT DUOC'}", flush=True)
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
            ck.append(rec)                       # §4.7 mục 1
            done[tid] = rec
            tin += rec["tokens_in"]
            tout += rec["tokens_out"]
            if j % args.progress_every == 0 or j == len(todo):
                el = time.time() - t0
                spc = el / j
                eta = spc * (len(todo) - j)
                print(f"  [{len(done):>5,}/{n_total:,}] +{j:,} luot nay  "
                      f"{spc:>5.2f}s/call  ETA {eta/60:>5.1f} phut  "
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
        print(f"loi mang chua dut diem: {n_net_fail} task — chay lai de resume")
    if stop_msg:
        print(f"\n[!] DUNG SACH: {stop_msg}")
        print(f"    da xong {n_done:,}/{n_total:,}. Partial giu nguyen — "
              f"chay lai lenh cu de tiep tuc.")

    # ---- §4.7 mục 4: chỉ gộp CSV khi ĐỦ ----
    if n_done < n_total:
        print(f"\nCHUA GHI CSV: con thieu {n_total - n_done:,}/{n_total:,} task.")
        sys.exit(1 if not stop_msg else 2)

    raw_pred = np.array([done[i]["pred"] if done[i]["pred"] is not None else np.nan
                         for i in ids], float)
    out = base.drop(columns=[c for c in ("pred_ensemble", "pred_ensemble_raw")
                             if c in base]).copy()
    if args.mode == "relative":
        # y hệt run_llm: pred = ratio × median(effort 10 exemplar)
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
        "spec": "07-three-model-comparison", "split": "evaluation",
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
        "temperature": 0.0 if TEMP_SET[p] else "KHONG DAT DUOC (da go khoi API)",
        "max_tokens": R.MAX_TOKENS, "n_workers": 1,
        "resumable": True, "partial_file": os.path.relpath(part_path, ROOT),
        "n_err": n_parse, "n_parse_err": n_parse,
        "n_network_unresolved": n_net_fail,
        "valid": n_parse == 0,
        "tokens_in": tin, "tokens_out": tout,
        "pricing_source": (price or {}).get("source", "chua tra gia"),
        "runtime_s_last_leg": round(el, 1),
        "run_date": datetime.now().isoformat(timespec="seconds"),
        "run_date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, open(meta_path, "w", encoding="utf-8"), indent=2)

    print(f"\nn_err = {n_parse}")
    if n_parse:
        print("  [!] n_err != 0 — §4.3: tap KHONG hop le, phai chay lai.")
    print(f"Ghi {os.path.relpath(csv, ROOT)}\n    "
          f"{os.path.relpath(meta_path, ROOT)}")


if __name__ == "__main__":
    main()
