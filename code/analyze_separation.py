#!/usr/bin/env python3
"""Analysis of the spatial separation-generalisation study (outputs of run_separation_study.py).

Reads <root>/{budget,sweep,curve}/... and writes, into <root>/analysis/:
  distance_profile.csv / .png   Step 1  error (macro NRMSE) of each model vs J-distance to the nearest training column
  coverage_by_distance.csv / .png   Step 4  empirical coverage of the split-conformal 90% intervals vs the same distance
  sweep_summary.csv / .png      Step 2  error vs buffer between blocks (fixed number of training columns)
  curve_summary.csv / .png      Step 3  error vs number of training columns (strict buffer)
  budget_summary.csv            Step 0  --fast vs --medium on identical test samples
  REPORT.md                     the same tables as text, with the caveats

Macro NRMSE is computed exactly as in cnn_dynamic_spe9.py: sqrt(mean over valid channels of MSE / sigma^2), where
sigma is the standard deviation of the target over the whole dataset (the `Y` stored in oof_dynamic.npz).
Distances are in J columns between a test centre and the nearest TRAINING centre of its own fold (strict separation
means distance >= 5 for patch 5). Nothing here trains a model; it only post-processes stored predictions.

  python analyze_separation.py --root outputs_separation
  python analyze_separation.py --root outputs_separation --profile-dirs outputs_separation/budget/fast_spatial/spatial
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["rate_persistence", "hgb_hist", "extratrees_resid", "cnn_resid"]      # highlighted in figures


def load_run(d: Path):
    """d = <setting>/spatial. Returns dict with Y, j, sel, preds{method: (N,4)}, hit{method: (N,4)}, folds, metrics."""
    o = np.load(d / "oof_dynamic.npz")
    r = {"Y": o["Y"], "j": o["j"], "sel": o["sel"], "folds": json.loads((d / "folds.json").read_text())}
    r["preds"] = {k.split("@")[0]: o[k] for k in o.files if "@" in k and k.endswith("@0.0")}
    h = d / "hit_dynamic.npz"
    r["hit"] = {k.split("@")[0]: np.load(h)[k] for k in np.load(h).files if k.endswith("@0.0")} if h.exists() else {}
    m = d / "metrics_dynamic.csv"
    r["metrics"] = pd.read_csv(m) if m.exists() else None
    return r


def dist_to_train(r):
    """J-distance from each selected sample to the nearest training column of the fold where it is a test sample."""
    j = r["j"]
    dist = np.full(len(j), -1, int)
    for f in r["folds"]:
        te = np.isin(j, f["test"])
        tr = np.array(f["train"])
        dist[te] = np.abs(j[te][:, None] - tr[None, :]).min(1)
    return dist


def macro_nrmse(Y, P, sigma, valid):
    mse = ((P - Y) ** 2).mean(0)
    return float(np.sqrt((mse[valid] / sigma[valid] ** 2).mean()))


def bins_of(dist, width):
    return (dist // width) * width


def profile(r, width=1):
    sigma = r["Y"].std(0)
    valid = sigma > 1e-9
    sel = r["sel"]
    dist = dist_to_train(r)[sel]
    Y = r["Y"][sel]
    rows = []
    b = bins_of(dist, width)
    for m, P in r["preds"].items():
        P = P[sel]
        for v in sorted(set(b)):
            s = b == v
            if s.sum() < 50:
                continue
            row = {"method": m, "dist_lo": int(v), "dist_hi": int(v + width - 1), "n": int(s.sum()),
                   "n_columns": int(len(np.unique(r["j"][sel][s]))), "nrmse": macro_nrmse(Y[s], P[s], sigma, valid)}
            if m in r["hit"]:
                hh = r["hit"][m][sel][s]
                row["coverage"] = float(hh[:, valid].mean())
            rows.append(row)
    return pd.DataFrame(rows)


def setting_info(name: str):
    m = re.match(r"buf(\d+)_cap(\d+)_s(\d+)", name)
    if m:
        return dict(buf=int(m[1]), cap=int(m[2]), seed=int(m[3]))
    m = re.match(r"cap(\d+)_s(\d+)", name)
    if m:
        return dict(cap=int(m[1]), seed=int(m[2]))
    return {}


def summarize(root: Path, stage: str) -> pd.DataFrame:
    rows = []
    for d in sorted((root / stage).glob("*/spatial")):
        if not (d / "metrics_dynamic.csv").exists():
            continue
        info = setting_info(d.parent.name)
        fj = json.loads((d / "folds.json").read_text())
        ntr = float(np.mean([len(f["train"]) for f in fj]))
        met = pd.read_csv(d / "metrics_dynamic.csv")
        met = met[met.level == met.level.min()]
        for _, x in met.iterrows():
            rows.append({**info, "setting": d.parent.name, "n_train_cols": ntr, "method": x["method"],
                         "nrmse": x["nrmse"], "dP_r2": x.get("dP_r2", np.nan), "dSW_r2": x.get("dSW_r2", np.nan),
                         "cov_abs": x.get("cov_abs", np.nan), "n": x["n"]})
    return pd.DataFrame(rows)


def agg(df, by):
    g = df.groupby(by + ["method"], as_index=False).agg(nrmse=("nrmse", "mean"), nrmse_sd=("nrmse", "std"),
                                                       seeds=("nrmse", "size"), n_train_cols=("n_train_cols", "mean"),
                                                       dSW_r2=("dSW_r2", "mean"), cov=("cov_abs", "mean"))
    g["nrmse_sd"] = g["nrmse_sd"].fillna(0.0)
    return g


def plot_lines(df, x, ylab, xlab, title, path, ycol="nrmse", sdcol="nrmse_sd"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ms = [m for m in KEY if m in set(df.method)] or sorted(set(df.method))[:4]
    for m in ms:
        s = df[df.method == m].sort_values(x)
        ax.plot(s[x], s[ycol], marker="o", label=m)
        if sdcol in s and (s[sdcol] > 0).any():
            ax.fill_between(s[x], s[ycol] - s[sdcol], s[ycol] + s[sdcol], alpha=0.15)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def paired_buffer(root: Path, ref_buf: int = 5, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Paired comparison of each buffer against the strict one on IDENTICAL test samples: change of NMSE per model with a
    cluster bootstrap over the test J columns (columns are the independent units, so the intervals are wide)."""
    runs = {}
    for d in sorted((root / "sweep").glob("buf*_cap*_s*/spatial")):
        info = setting_info(d.parent.name)
        if (d / "oof_dynamic.npz").exists():
            runs[(info["buf"], info["seed"])] = load_run(d)
    rows = []
    rng = np.random.default_rng(seed)
    for seed_ in sorted({k[1] for k in runs}):
        if (ref_buf, seed_) not in runs:
            continue
        R = runs[(ref_buf, seed_)]
        for (b, sd), Q in sorted(runs.items()):
            if sd != seed_ or b == ref_buf:
                continue
            sel = np.intersect1d(R["sel"], Q["sel"])
            if len(sel) == 0:
                continue
            Y = R["Y"][sel]
            sigma = R["Y"].std(0)
            valid = sigma > 1e-9
            jj = R["j"][sel]
            cols = np.unique(jj)
            idx = [np.where(jj == c)[0] for c in cols]
            for m in R["preds"]:
                if m not in Q["preds"]:
                    continue
                e_r = (R["preds"][m][sel] - Y) ** 2
                e_q = (Q["preds"][m][sel] - Y) ** 2
                sr = np.array([e_r[i].sum(0) for i in idx])          # (columns, 4)
                sq = np.array([e_q[i].sum(0) for i in idx])
                n = np.array([len(i) for i in idx], float)

                def nm(S, w):
                    return ((w @ S) / (w @ n))[valid] / sigma[valid] ** 2

                w1 = np.ones(len(cols))
                d_pt = float(nm(sq, w1).mean() - nm(sr, w1).mean())
                bs = []
                for _ in range(n_boot):
                    w = np.bincount(rng.integers(0, len(cols), len(cols)), minlength=len(cols)).astype(float)
                    bs.append(nm(sq, w).mean() - nm(sr, w).mean())
                nq, nr = float(np.sqrt(nm(sq, w1).mean())), float(np.sqrt(nm(sr, w1).mean()))
                rows.append({"seed": seed_, "method": m, "buf": b, "ref_buf": ref_buf, "n": len(sel),
                             "n_test_columns": len(cols), "nrmse_buf": nq, "nrmse_ref": nr,
                             "pct_change_nrmse": 100 * (nq / nr - 1), "delta_nmse": d_pt,
                             "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="outputs_separation")
    ap.add_argument("--profile-dirs", nargs="*", default=None,
                    help="spatial run directories for the distance profile (default: the strict sweep runs and budget/fast_spatial)")
    ap.add_argument("--bin-width", type=int, default=1)
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    rep = ["# Spatial separation study: analysis", ""]

    # ---- Step 1 and 4: distance profile and coverage by distance ----
    dirs = [Path(p) for p in a.profile_dirs] if a.profile_dirs else \
        sorted((root / "sweep").glob("buf5_*/spatial")) + sorted((root / "budget").glob("fast_spatial/spatial"))
    prof = []
    for d in dirs:
        if not (d / "oof_dynamic.npz").exists():
            continue
        p = profile(load_run(d), a.bin_width)
        p["run"] = d.parent.name
        prof.append(p)
    if prof:
        P = pd.concat(prof)
        P.to_csv(out / "distance_profile.csv", index=False)
        G = P.groupby(["method", "dist_lo"], as_index=False).agg(nrmse=("nrmse", "mean"), n=("n", "sum"),
                                                                  coverage=("coverage", "mean"))
        G["nrmse_sd"] = 0.0
        plot_lines(G, "dist_lo", "macro NRMSE", "J-distance to nearest training column",
                   "Step 1: error vs distance from the training region", out / "distance_profile.png")
        if "coverage" in G and G.coverage.notna().any():
            plot_lines(G, "dist_lo", "coverage of nominal 90% interval", "J-distance to nearest training column",
                       "Step 4: conformal coverage vs distance", out / "coverage_by_distance.png",
                       ycol="coverage", sdcol="nrmse_sd")
            G.to_csv(out / "coverage_by_distance.csv", index=False)
        rep += ["## Step 1 and 4: error and coverage by distance (pooled over the listed runs)", "",
                G[G.method.isin(KEY)].round(3).to_markdown(index=False), ""]

    # ---- Step 2: buffer sweep ----
    sw = summarize(root, "sweep")
    if len(sw):
        S = agg(sw, ["buf"])
        S.to_csv(out / "sweep_summary.csv", index=False)
        plot_lines(S, "buf", "macro NRMSE", "buffer between blocks (J columns; 5 = strict)",
                   "Step 2: error vs buffer (fixed number of training columns)", out / "sweep_summary.png")
        rep += ["## Step 2: buffer sweep (nearest training columns, fixed count)", "",
                S[S.method.isin(KEY)].round(3).to_markdown(index=False), ""]

    pb = paired_buffer(root)
    if len(pb):
        pb.to_csv(out / "paired_buffer.csv", index=False)
        rep += ["## Step 2b: paired change vs the strict buffer (same test samples; cluster bootstrap over test columns)", "",
                "delta_nmse = NMSE(buffer) - NMSE(strict). A negative value means the leaky split reports a LOWER error than the strict one (optimism); pct_change_nrmse is the same in NRMSE per cent.", "",
                pb[pb.method.isin(KEY + ["hgb_prev", "extratrees_hist", "hgb", "extratrees"])].round(4).to_markdown(index=False), ""]

    # ---- Step 3: learning curve ----
    cu = summarize(root, "curve")
    if len(cu):
        C = agg(cu, ["cap"])
        C.to_csv(out / "curve_summary.csv", index=False)
        plot_lines(C, "cap", "macro NRMSE", "training columns per fold (strict buffer)",
                   "Step 3: learning curve", out / "curve_summary.png")
        rep += ["## Step 3: learning curve", "", C[C.method.isin(KEY)].round(3).to_markdown(index=False), ""]

    # ---- Step 0: budget on identical test samples ----
    bu = []
    for d in sorted((root / "budget").glob("*/spatial*")):
        if (d / "metrics_dynamic.csv").exists():
            m = pd.read_csv(d / "metrics_dynamic.csv")
            m = m[m.level == m.level.min()]
            m["run"] = d.parent.name
            bu.append(m[["run", "method", "nrmse", "nrmse_ci_lo", "nrmse_ci_hi", "n"]])
    if bu:
        B = pd.concat(bu)
        B.to_csv(out / "budget_summary.csv", index=False)
        rep += ["## Step 0: budgets on the same test samples", "",
                B[B.method.isin(KEY)].round(3).to_markdown(index=False), ""]

    rep += ["## Caveats", "",
            "- 21 interior J columns and five test blocks: few independent units. Treat curves as a sensitivity analysis, not as proof.",
            "- In the sweep the number of training columns is capped (nearest to the test block) so that buffer is not confounded with data size; "
            "validation columns also move with the buffer.",
            "- Buffers below 5 columns are deliberately leaky (patch supports overlap).",
            "- Distance bins pool samples of several folds; bins with fewer than 50 samples are dropped."]
    (out / "REPORT.md").write_text("\n".join(rep), encoding="utf-8")
    print(f"written to {out}")


if __name__ == "__main__":
    main()