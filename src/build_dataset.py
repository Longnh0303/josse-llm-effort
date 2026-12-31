"""SPEC 00 Bước 1 — gom tập làm việc 21,644 issue từ SQLite + 24 CSV thô.

Xuất: data/working_set.parquet
Nguồn chuẩn cho định nghĩa: data/DATA.md
"""
import collections
import csv
import glob
import sqlite3
import sys
from datetime import datetime

import pandas as pd

csv.field_size_limit(10**9)

DB = "data/raw/josse/JOSSE_18092020.sqlite3"
RAW = "data/raw/josse/dataset_replication/raw_data/*.csv"
OUT = "data/working_set.parquet"

FMTS = ("%d/%b/%y %H:%M", "%d/%b/%Y %H:%M", "%Y-%m-%d %H:%M:%S",
        "%d/%b/%y %I:%M %p", "%d/%b/%Y %I:%M %p", "%m/%d/%y %H:%M", "%d/%b/%y")


def parse_ts(s):
    s = (s or "").strip()
    if not s:
        return None
    for f in FMTS:
        try:
            return datetime.strptime(s, f)
        except ValueError:
            pass
    return None


def main():
    db = sqlite3.connect(DB)
    base = {}
    for i, corpus, ae, ee in db.execute(
            'SELECT id, corpus, actual_effort, expert_estimated_effort FROM "case"'):
        base[i] = {"corpus": corpus or "", "effort_true": float(ae),
                   "expert_est": float(ee) if ee and ee > 0 else None}
    print(f"SQLite: {len(base):,} issue")

    rows = {}
    for path in sorted(glob.glob(RAW)):
        with open(path, encoding="utf-8", errors="replace", newline="") as fh:
            rd = csv.reader(fh)
            hdr = next(rd)
            g = collections.defaultdict(list)
            for idx, h in enumerate(hdr):
                g[h].append(idx)
            if "Issue key" not in g:
                continue
            ki = g["Issue key"][0]

            def cell(row, name):
                ix = g.get(name)
                if not ix or ix[0] >= len(row):
                    return ""
                return row[ix[0]].strip()

            def multi(row, name):
                return [row[i].strip() for i in g.get(name, [])
                        if i < len(row) and row[i].strip()]

            for row in rd:
                if len(row) <= ki:
                    continue
                k = row[ki]
                if k not in base or k in rows:
                    continue
                ts = parse_ts(cell(row, "Created"))
                if ts is None:
                    continue
                comps = sorted(set(multi(row, "Component/s")))
                rows[k] = {
                    "task_id": k,
                    "timestamp": ts,
                    "project": cell(row, "Project key"),
                    "issue_type": cell(row, "Issue Type"),
                    "component": "|".join(comps),
                    "components": comps,
                    "has_component": int(bool(comps)),
                    "has_affects_version": int(bool(multi(row, "Affects Version/s"))),
                    "has_labels": int(bool(multi(row, "Labels"))),
                }
    print(f"Join CSV + parse timestamp: {len(rows):,} issue")

    recs = []
    for k, r in rows.items():
        b = base[k]
        r = dict(r)
        r["corpus"] = b["corpus"]
        r["desc_len"] = len(b["corpus"].split())
        r["effort_true"] = b["effort_true"]
        r["expert_est"] = b["expert_est"]
        r["n_metadata_fields"] = (r["has_component"] + r["has_affects_version"]
                                  + r["has_labels"])
        recs.append(r)

    df = pd.DataFrame(recs).sort_values("timestamp").reset_index(drop=True)
    if len(df) != 21644:
        print(f"CANH BAO: mong doi 21,644 dong, co {len(df):,}", file=sys.stderr)

    df.to_parquet(OUT, index=False)
    print(f"\nDa ghi {OUT}: {len(df):,} dong x {len(df.columns)} cot")
    print(f"  khoang thoi gian : {df.timestamp.min():%Y-%m-%d} -> {df.timestamp.max():%Y-%m-%d}")
    ee = df[df.expert_est.notna()]
    print(f"  co expert_est    : {len(ee):,}, trong do bang effort_true: "
          f"{(ee.expert_est == ee.effort_true).mean():.1%}")
    print(f"  n_metadata_fields: {df.n_metadata_fields.value_counts().sort_index().to_dict()}")
    print(f"  effort_true      : min={df.effort_true.min():,.0f} "
          f"median={df.effort_true.median():,.0f} max={df.effort_true.max():,.0f}")
    print(f"  desc_len         : median={df.desc_len.median():.0f}")


if __name__ == "__main__":
    main()
