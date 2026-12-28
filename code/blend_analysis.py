"""Post-hoc blend of a tree model and a CNN from the saved out-of-fold predictions (no retraining, a few seconds).

Usage (project folder, any protocol directory that contains oof_dynamic.npz):
  python blend_analysis.py outputs_dynamic/spatial/oof_dynamic.npz            # or outputs_dynamic/oof_dynamic.npz
  python blend_analysis.py <oof_dynamic.npz> --level 0.0 --n-boot 2000

What it does. For every pair (tree model, CNN) it forms the FIXED equal-weight average 0.5*tree + 0.5*CNN of the
saved out-of-fold predictions (the weight is NOT fitted on anything, so there is no selection on the test data) and
reports, with the same macro NRMSE and the same cluster bootstrap over J columns as the main analysis:
  * NRMSE of the tree, of the CNN and of the blend;
  * delta NMSE = NMSE(blend) - NMSE(better of the two members) with a 95% bootstrap interval (negative = the blend helps).
All pairs are reported (nothing is picked), so treat this as EXPLORATORY: a blend that beats both members in every pair
and every protocol would be a result; one pair in one protocol would not.
Writes blend_results.csv next to the input file.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TREES = ["extratrees_prev", "extratrees_hist", "hgb_prev", "hgb_hist"]
CNNS = ["cnn_resid", "cnn_prev", "cnn_hist", "cnn_full"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--level", type=float, default=0.0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    z = np.load(a.npz)
    Y, sel, j = z["Y"], z["sel"], z["j"]
    sigma = Y.std(0)                                   # same normalisation as the main analysis (all samples)
    valid = sigma > 1e-9
    L = f"{a.level}"
    get = lambda m: z[f"{m}@{L}"][sel].astype(np.float64) if f"{m}@{L}" in z.files else None
    y, g = Y[sel].astype(np.float64), j[sel]
    order = np.argsort(g, kind="stable")
    gs = g[order]
    starts = np.r_[0, np.flatnonzero(np.diff(gs)) + 1]
    n_g = np.diff(np.r_[starts, len(gs)]).astype(np.float64)
    G = len(starts)
    rng = np.random.default_rng(a.seed)
    W = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(a.n_boot)]).astype(np.float64)

    def sse(p):                                         # (G, 4) per-column sums of squared error
        return np.add.reduceat(((p - y) ** 2)[order], starts, axis=0)

    def nmse(S, w):                                     # macro NMSE for column weights w (rows)
        n = w @ n_g
        return ((w @ S)[:, valid] / n[:, None] / sigma[valid] ** 2).mean(1)

    W1 = np.ones((1, G))
    rows = []
    for t in TREES:
        pt = get(t)
        if pt is None:
            continue
        St = sse(pt)
        for c in CNNS:
            pc = get(c)
            if pc is None:
                continue
            Sc, Sb = sse(pc), sse(0.5 * pt + 0.5 * pc)
            nt, nc, nb = (nmse(S, W1)[0] for S in (St, Sc, Sb))
            best_S = St if nt <= nc else Sc
            d_boot = nmse(Sb, W) - nmse(best_S, W)
            rows.append({"tree": t, "cnn": c, "nrmse_tree": np.sqrt(nt), "nrmse_cnn": np.sqrt(nc),
                         "nrmse_blend": np.sqrt(nb), "better_member": t if nt <= nc else c,
                         "delta_nmse_blend_vs_better_member": nb - min(nt, nc),
                         "ci_lo": float(np.percentile(d_boot, 2.5)), "ci_hi": float(np.percentile(d_boot, 97.5))})
    if not rows:
        raise SystemExit(f"No tree/CNN pairs found at level {L} in {a.npz}; keys: {[k for k in z.files if '@' in k][:12]}")
    df = pd.DataFrame(rows).sort_values("nrmse_blend")
    out = Path(a.npz).with_name("blend_results.csv")
    df.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    print(f"\nwritten: {out}\n(negative delta = the 50/50 blend is better than its better member; "
          f"interval excluding 0 = detectable; exploratory, all pairs shown)")


if __name__ == "__main__":
    main()