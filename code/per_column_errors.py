"""Per-column error distribution from oof_dynamic.npz (no retraining).

Usage (PowerShell, from the project folder):
    python per_column_errors.py outputs_full415\\spatial\\oof_dynamic.npz

Writes per_column_summary.csv and per_column_errors.csv next to the npz.
A 'column' is one (i, j) location. NRMSE follows cnn_dynamic_spe9.py:
    NRMSE = sqrt( mean over valid channels of  MSE_c / sigma2_c )
with sigma2_c the variance of channel c over all rows. Optional 3rd argument:
comma-separated channel indices to use (default all four), e.g.  0,1,2,3
The script also prints the pooled value with the same formula so you can
compare it with metrics_dynamic.csv (cnn_resid 0.4988, extratrees_resid 0.4112).
"""
import csv
import os
import sys

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else r"outputs_full415\spatial\oof_dynamic.npz"
level = sys.argv[2] if len(sys.argv) > 2 else "0.0"
out_dir = os.path.dirname(os.path.abspath(path))

d = np.load(path, allow_pickle=True)
Y = d["Y"].astype(np.float64)
var = Y.var(axis=0)
valid = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(range(Y.shape[1]))
print("valid channels:", valid)
key = d["i"].astype(np.int64) * 100000 + d["j"].astype(np.int64)
ukeys, inv = np.unique(key, return_inverse=True)
cnt = np.bincount(inv).astype(np.float64)
print(f"rows={len(Y)}  columns(i,j)={len(ukeys)}  rows/column: min={int(cnt.min())} max={int(cnt.max())}")

methods = ["persistence", "rate_persistence", "extratrees_prev", "hgb_prev",
           "hgb_hist", "extratrees_resid", "hgb_resid",
           "cnn_prev", "cnn_resid", "cnn_resid_no_hist", "cnn_resid_no_aug", "cnn_resid_no_phys"]


def per_column(P):
    nm = np.zeros(len(ukeys))
    for c in valid:
        sse = np.bincount(inv, weights=(P[:, c] - Y[:, c]) ** 2, minlength=len(ukeys))
        nm += (sse / cnt) / var[c]
    return np.sqrt(nm / len(valid))


def pooled(P):
    mse = ((P - Y) ** 2).mean(axis=0)
    return float(np.sqrt(np.mean(mse[valid] / var[valid])))


cols = {}
rows = []
for m in methods:
    k = f"{m}@{level}"
    if k not in d.files:
        continue
    P = d[k].astype(np.float64)
    nr = per_column(P)
    cols[m] = nr
    rows.append([m, len(nr), pooled(P), np.mean(nr), np.median(nr),
                 np.percentile(nr, 10), np.percentile(nr, 90)])
    print(f"{m:20s} pooled={rows[-1][2]:.4f}  col-mean={rows[-1][3]:.4f}  "
          f"median={rows[-1][4]:.4f}  P10={rows[-1][5]:.4f}  P90={rows[-1][6]:.4f}")

with open(os.path.join(out_dir, "per_column_summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "n_columns", "nrmse_pooled", "nrmse_column_mean",
                "nrmse_column_median", "nrmse_column_p10", "nrmse_column_p90"])
    w.writerows(rows)

names = list(cols)
with open(os.path.join(out_dir, "per_column_errors.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["i_j_key"] + names)
    for r in range(len(ukeys)):
        w.writerow([int(ukeys[r])] + [cols[n][r] for n in names])

if "cnn_resid" in cols:
    for ref in ("extratrees_resid", "hgb_resid", "hgb_hist"):
        if ref in cols:
            share = float(np.mean(cols["cnn_resid"] < cols[ref]))
            print(f"share of columns where cnn_resid beats {ref}: {share:.3f}")
print("written:", os.path.join(out_dir, "per_column_summary.csv"))