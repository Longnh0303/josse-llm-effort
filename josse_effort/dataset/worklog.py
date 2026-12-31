"""Resolution date, last work-log date and work-log authors from the raw Jira exports.

Writes data/worklog.parquet, one row per issue of the working set:
  resolved    resolution date
  last_log    date of the last work-log entry
  available   max(resolved, last_log), missing without a resolution date
  n_logs, n_bot_logs, sec_logs, sec_bot
  bot_logged  has entries, all written by a bot (githubbot for pull-request events,
              jira-bot for commits; both always log 600 s)

A "Log Work" cell has the form text;date;author;seconds.
"""
import collections
import csv
import glob

import pandas as pd

from josse_effort.dataset.build import RAW, parse_ts

csv.field_size_limit(10**9)
BOTS = {"githubbot", "jira-bot"}


def parse_log(cell):
    q = cell.rsplit(";", 3)
    if len(q) < 4:
        return None
    t = parse_ts(q[1])
    try:
        return (t, q[2].strip(), float(q[3])) if t is not None else None
    except ValueError:
        return None


def main():
    ws = pd.read_parquet("data/working_set.parquet")
    want, rows, n_bad = set(ws.task_id), {}, 0
    for path in sorted(glob.glob(RAW)):
        with open(path, encoding="utf-8", errors="replace", newline="") as fh:
            rd = csv.reader(fh)
            g = collections.defaultdict(list)
            for i, h in enumerate(next(rd)):
                g[h].append(i)
            ki = g["Issue key"][0]

            def cell(row, name):
                ix = g.get(name)
                return row[ix[0]].strip() if ix and ix[0] < len(row) else ""

            for row in rd:
                if len(row) <= ki or row[ki] not in want or row[ki] in rows:
                    continue
                if parse_ts(cell(row, "Created")) is None:
                    continue
                cells = [row[i] for i in g["Log Work"] if i < len(row) and row[i].strip()]
                logs = [x for x in map(parse_log, cells) if x]
                n_bad += len(cells) - len(logs)
                bot = [x for x in logs if x[1].lower() in BOTS]
                assert all(x[2] == 600 for x in bot)
                rows[row[ki]] = {
                    "task_id": row[ki], "resolved": parse_ts(cell(row, "Resolved")),
                    "last_log": max((x[0] for x in logs), default=None),
                    "n_logs": len(logs), "n_bot_logs": len(bot),
                    "sec_logs": sum(x[2] for x in logs), "sec_bot": sum(x[2] for x in bot)}
    d = ws[["task_id"]].merge(pd.DataFrame(rows.values()), on="task_id", how="left",
                              validate="one_to_one")
    assert len(d) == len(ws) and d.n_logs.notna().all()
    d["resolved"] = pd.to_datetime(d.resolved)
    d["last_log"] = pd.to_datetime(d.last_log)
    d["available"] = d[["resolved", "last_log"]].max(axis=1).where(d.resolved.notna())
    d["bot_logged"] = (d.n_logs > 0) & (d.n_bot_logs == d.n_logs)
    d.to_parquet("data/worklog.parquet", index=False)
    print(f"{len(d):,} issues; unreadable work-log cells: {n_bad}")
    print(f"  without resolution date: {d.resolved.isna().sum()}")
    print(f"  without work log       : {(d.n_logs == 0).sum()}")
    print(f"  bot_logged        : {d.bot_logged.sum():,} ({100 * d.bot_logged.mean():.1f}%)")


if __name__ == "__main__":
    main()
