"""SPEC 05 Bước 0 — probe 3 task cho mỗi provider có key.

KHÔNG chạy 400 call. Chỉ xác minh: model string dùng được, tắt reasoning được,
temperature=0 đặt được, output parse được, và đo token in/out thật.

🔴 Ràng buộc #7: load_dotenv(..., override=True). Không có override thì một
OPENAI_API_KEY rác trong biến hệ thống sẽ thắng dòng trong .env.
🔴 Ràng buộc #2: cùng prompt, cùng 10 exemplar, cùng parser như bản DeepSeek —
tái dùng trực tiếp run_llm.build_prompt / run_llm.parse_estimate, không viết lại.
🔴 Ràng buộc #6: model trả định dạng lạ -> ghi parse error, KHÔNG sửa prompt.
"""
import json
import os
import sys
import time

from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, ".env"), override=True)   # <- PHẢI có override

sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np                                        # noqa: E402
import pandas as pd                                       # noqa: E402
import run_llm as R                                       # noqa: E402

N_PROBE = 3
PROVIDERS = ["DEEPSEEK", "OPENAI", "ANTHROPIC", "GOOGLE"]


# ---------------------------------------------------------------- exemplar
def build_probe_prompts(n=N_PROBE):
    """Dựng lại y hệt run_llm --split val --mode absolute, lấy n task đầu."""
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
    excluded = is_test | is_val
    nz = np.flatnonzero(~excluded)
    lam = np.log(2) / R.HALF_LIFE

    out = []
    for t in val[:n]:
        pool = nz[ts[nz] < ts[t]]
        s = emb[pool] @ emb[t]
        score = s * np.exp(-lam * ((ts[t] - ts[pool]) / np.timedelta64(1, "D")))
        k = min(R.TOP_K, len(pool))
        top = pool[np.argpartition(-score, k - 1)[:k]]
        out.append({"task_id": df.task_id.iat[t],
                    "effort_true": float(df.effort_true.to_numpy(float)[t]),
                    "prompt": R.build_prompt(df, t, top)})
    return out


# ---------------------------------------------------------------- providers
def call_deepseek(model, key, prompt):
    from openai import OpenAI
    c = OpenAI(api_key=key, base_url=os.environ.get(
        "DEEPSEEK_BASE_URL", "https://api.deepseek.com"), timeout=180.0)
    r = c.chat.completions.create(
        model=model, max_tokens=R.MAX_TOKENS, temperature=R.TEMPERATURE,
        messages=[{"role": "user", "content": prompt}],
        extra_body={"thinking": {"type": "disabled"}})
    return ((r.choices[0].message.content or "").strip(),
            r.usage.prompt_tokens, r.usage.completion_tokens,
            r.choices[0].finish_reason)


def call_openai(model, key, prompt):
    from openai import OpenAI
    c = OpenAI(api_key=key, timeout=180.0)
    r = c.chat.completions.create(
        model=model, max_tokens=R.MAX_TOKENS, temperature=R.TEMPERATURE,
        messages=[{"role": "user", "content": prompt}])
    return ((r.choices[0].message.content or "").strip(),
            r.usage.prompt_tokens, r.usage.completion_tokens,
            r.choices[0].finish_reason)


def call_anthropic(model, key, prompt):
    import anthropic
    c = anthropic.Anthropic(api_key=key, timeout=180.0)
    # Tắt reasoning tường minh, cùng shape với DeepSeek.
    # ⚠ temperature ĐÃ BỊ GỠ khỏi API này — không đặt được, xem báo cáo.
    r = c.messages.create(
        model=model, max_tokens=R.MAX_TOKENS,
        thinking={"type": "disabled"},
        messages=[{"role": "user", "content": prompt}])
    txt = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    return (txt.strip(), r.usage.input_tokens, r.usage.output_tokens,
            r.stop_reason)


def call_google(model, key, prompt):
    from google import genai
    from google.genai import types
    c = genai.Client(api_key=key)
    r = c.models.generate_content(
        model=model, contents=prompt,
        config=types.GenerateContentConfig(
            temperature=R.TEMPERATURE, max_output_tokens=R.MAX_TOKENS,
            thinking_config=types.ThinkingConfig(
                thinking_level=os.environ.get("GOOGLE_THINKING", "MINIMAL"))))
    um = r.usage_metadata
    fin = r.candidates[0].finish_reason if r.candidates else None
    # XAC MINH reasoning that su tat: thoughts_token_count phai = 0/None.
    # Khong bao loi != da tat — API co the lang le bo qua thinking_config.
    th = getattr(um, "thoughts_token_count", None)
    return ((r.text or "").strip(), um.prompt_token_count,
            um.candidates_token_count or 0, f"{fin} thoughts={th}")


CALLERS = {"DEEPSEEK": call_deepseek, "OPENAI": call_openai,
           "ANTHROPIC": call_anthropic, "GOOGLE": call_google}


# ---------------------------------------------------------------- main
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="chi probe provider nay (DEEPSEEK/OPENAI/...)")
    ap.add_argument("--model", help="ghi de model string, KHONG sua .env")
    ap.add_argument("--repeat", type=int, default=1,
                    help="chay lai N lan de do variance noi tai")
    ap.add_argument("--out", default="data/probe_providers.json")
    args = ap.parse_args()

    tasks = build_probe_prompts()
    plen = [len(t["prompt"]) for t in tasks]
    print(f"Prompt {N_PROBE} task probe: {plen} ky tu "
          f"(validation, mode=absolute, top-{R.TOP_K}, half-life {R.HALF_LIFE:.0f}d)")
    print(f"temperature={R.TEMPERATURE}  max_tokens={R.MAX_TOKENS}\n")

    report = {}
    plist = [args.only.upper()] if args.only else PROVIDERS
    for p in plist:
        key = os.environ.get(f"{p}_API_KEY", "").strip()
        model = (args.model or os.environ.get(f"{p}_MODEL", "")).strip()
        print("=" * 72)
        if not key:
            print(f"{p}: KHONG CO KEY -> bo qua")
            report[p] = {"status": "no_key"}
            continue
        print(f"{p}: model={model!r}  key len={len(key)}")
        rows, tin, tout = [], 0, 0
        fatal = None
        for t in tasks:
            try:
                raw, i, o, fin = CALLERS[p](model, key, t["prompt"])
                tin += i
                tout += o
                try:
                    pred = R.parse_estimate(raw)
                    perr = None
                except R.ParseError as e:
                    pred, perr = None, str(e)
                rows.append({"task_id": t["task_id"], "true": t["effort_true"],
                             "raw": raw, "pred": pred, "parse_err": perr,
                             "tin": i, "tout": o, "finish": fin})
            except Exception as e:
                fatal = f"{type(e).__name__}: {str(e)[:300]}"
                print(f"  LOI GOI: {fatal}")
                break
            time.sleep(0.3)

        if fatal:
            report[p] = {"status": "error", "model": model, "detail": fatal}
            continue
        for r in rows:
            ok = "OK" if r["pred"] is not None else f"PARSE-ERR ({r['parse_err']})"
            print(f"  {r['task_id']:<18} raw={r['raw']!r:<12} "
                  f"pred={r['pred']}  true={r['true']:.0f}  "
                  f"in={r['tin']} out={r['tout']} finish={r['finish']}  {ok}")
        print(f"  TONG 3 call: in={tin:,} out={tout:,}  "
              f"-> uoc 400 call: in={tin/3*400:,.0f} out={tout/3*400:,.0f}")
        report[p] = {"status": "ok", "model": model, "rows": rows,
                     "tin_3": tin, "tout_3": tout,
                     "tin_400_est": tin / 3 * 400, "tout_400_est": tout / 3 * 400}

    out = os.path.join(ROOT, args.out)
    json.dump(report, open(out, "w", encoding="utf-8"), indent=2, default=str)
    print("\n" + "=" * 72)
    print(f"Ghi {out}")


if __name__ == "__main__":
    main()
