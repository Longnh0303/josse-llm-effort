"""Load prediction files for the analysis scripts.

`--n-expected` is mandatory: a file with another number of rows stops the script, so
results of the 400-task and 2,500-task samples cannot be mixed by accident.
"""
import json
import pathlib

import pandas as pd

STAMP = "figures/data/_source.json"


def add_input_args(ap, cal=True, rel=False):
    """Add the --predictions* and --n-expected options to a parser."""
    ap.add_argument("--predictions", default="data/predictions.csv",
                    help="predictions of the evaluation sample")
    if cal:
        ap.add_argument("--predictions-cal", default="data/predictions_val.csv",
                        help="predictions of the calibration sample")
    if rel:
        ap.add_argument("--predictions-rel", default="data/predictions_val_rel.csv",
                        help="predictions with the relative prompt (400 validation tasks)")
        ap.add_argument("--n-expected-rel", type=int, default=400,
                        help="expected rows of the relative-prompt file (default 400)")
    ap.add_argument("--n-expected", type=int, required=True,
                    help="required number of rows of every file (400 = initial run, "
                         "2500 = main run); the script stops on a mismatch")
    return ap


def load(path, n_expected, label=""):
    """Read a CSV file and stop if its row count differs from `n_expected`."""
    p = pathlib.Path(path)
    if not p.exists():
        raise SystemExit(f"file not found: {path}")
    d = pd.read_csv(p, keep_default_na=False, na_values=[""])
    if len(d) != n_expected:
        raise SystemExit(
            f"{path} has {len(d):,} rows, expected {n_expected:,}.\n"
            f"  Wrong file? The 400-task and 2,500-task samples "
            f"must not be mixed.\n"
            f"  Make --predictions/--predictions-cal agree with --n-expected.")
    print(f"  read {path}  ({len(d):,} rows)" + (f"  [{label}]" if label else ""))
    return d


def write_stamp(outdir="figures/data", **kw):
    """Record the source files of the derived CSV files."""
    path = pathlib.Path(outdir) / "_source.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(kw, open(path, "w"), indent=2)
    print(f"Wrote {path}: {kw}")


def check_stamp(n_expected, data_dir="figures/data"):
    """Check that the derived CSV files come from a sample of the expected size."""
    p = pathlib.Path(data_dir) / "_source.json"
    if not p.exists():
        raise SystemExit(
            f"{p} not found. Run analysis/stratified.py first: "
            f"the sample size behind the CSV files in {data_dir}/ is unknown.")
    s = json.load(open(p))
    if s.get("n_expected") != n_expected:
        raise SystemExit(
            f"{data_dir}/ was built from n = {s.get('n_expected'):,} "
            f"but n = {n_expected:,} was requested.\n"
            f"  Rerun analysis/stratified.py with --n-expected {n_expected}.")
    print(f"  nguon {data_dir}/ khop: n = {n_expected:,}  ({s})")
    return s
