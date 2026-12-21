"""Nguon vao chung cho cac script phan tich (SPEC 06).

Truoc day moi script hard-code `data/predictions.csv`. Sau khi nang co mau len
2,500, chay nham file 400 task se cho ra ket qua SAI MA KHONG BAO LOI — dung loai
loi da hai lan de lot so loi thoi vao ket qua.

Quy uoc moi: duong dan la THAM SO, va `--n-expected` la BAT BUOC. Sai so dong thi
DUNG, khong chay tiep.
"""
import json
import pathlib

import pandas as pd

STAMP = "figures/data/_source.json"   # mac dinh; check/write_stamp nhan data_dir


def add_input_args(ap, cal=True, rel=False):
    """Gan --predictions / --predictions-cal / --n-expected vao mot ArgumentParser."""
    ap.add_argument("--predictions", default="data/predictions.csv",
                    help="CSV cua tap evaluation")
    if cal:
        ap.add_argument("--predictions-cal", default="data/predictions_val.csv",
                        help="CSV cua tap calibration")
    if rel:
        ap.add_argument("--predictions-rel", default="data/predictions_val_rel.csv",
                        help="CSV nhanh tuong doi (SPEC 04 — giu tren val 400)")
        ap.add_argument("--n-expected-rel", type=int, default=400,
                        help="so dong ky vong cua file tuong doi (mac dinh 400)")
    ap.add_argument("--n-expected", type=int, required=True,
                    help="SO DONG BAT BUOC cua moi file (400 = lan chay goc, "
                         "2500 = SPEC 06). Sai la DUNG.")
    return ap


def load(path, n_expected, label=""):
    """Doc CSV va CHAN CUNG neu so dong khong khop ky vong."""
    p = pathlib.Path(path)
    if not p.exists():
        raise SystemExit(f"DUNG LAI: khong tim thay {path}")
    d = pd.read_csv(p, keep_default_na=False, na_values=[""])
    if len(d) != n_expected:
        raise SystemExit(
            f"DUNG LAI: {path} co {len(d):,} dong nhung ky vong {n_expected:,}.\n"
            f"  Chay nham file? Vi du dung file 400 task cu trong khi dang lam "
            f"SPEC 06 (2,500), hoac nguoc lai.\n"
            f"  Sua bang --predictions/--predictions-cal va --n-expected cho khop.")
    print(f"  doc {path}  ({len(d):,} dong)" + (f"  [{label}]" if label else ""))
    return d


def write_stamp(outdir="figures/data", **kw):
    """Ghi dau vet nguon de cac script ve hinh phia sau kiem lai duoc."""
    path = pathlib.Path(outdir) / "_source.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(kw, open(path, "w"), indent=2)
    print(f"Ghi {path}: {kw}")


def check_stamp(n_expected, data_dir="figures/data"):
    """Doi chieu <data_dir>/*.csv duoc sinh tu dung co mau hay khong."""
    p = pathlib.Path(data_dir) / "_source.json"
    if not p.exists():
        raise SystemExit(
            f"DUNG LAI: khong co {p}. Chay stratified_coldstart.py truoc — "
            f"cac CSV trong {data_dir}/ chua biet sinh tu co mau nao.")
    s = json.load(open(p))
    if s.get("n_expected") != n_expected:
        raise SystemExit(
            f"DUNG LAI: {data_dir}/ sinh tu n = {s.get('n_expected'):,} "
            f"nhung dang ve hinh cho n = {n_expected:,}.\n"
            f"  Chay lai stratified_coldstart.py voi --n-expected {n_expected}.")
    print(f"  nguon {data_dir}/ khop: n = {n_expected:,}  ({s})")
    return s
