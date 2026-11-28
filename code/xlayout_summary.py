"""Cross-layout summary: NRMSE per method on held-out scenarios of the ORIGINAL layout vs the NEW layout, scenario-cluster
bootstrap of the CNN-minus-comparator difference, and the transient-step split.
Usage: python xlayout_summary.py outputs_xlayout/xlayout [main=cnn_resid] [level=0.0]"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

d = Path(sys.argv[1])
main = sys.argv[2] if len(sys.argv) > 2 else "cnn_resid"
level = sys.argv[3] if len(sys.argv) > 3 else "0.0"
G = json.load(open(d / "groups.json"))
Tl = G["T_loc"]
z = np.load(d / "oof_dynamic.npz")
Y, sel = z["Y"], z["sel"]
var = Y.var(0)
valid = var > 1e-9
methods = [k[:-len("@" + level)] for k in z.files if k.endswith("@" + level)]
sc = (z["ti"][sel] // Tl)
st = (z["ti"][sel] % Tl)
y = Y[sel]
rng = np.random.default_rng(0)


def per_scen_nmse(m, mask_rows=None):
    p = z[f"{m}@{level}"][sel]
    e2 = (p - y) ** 2
    out = {}
    for s in np.unique(sc):
        r = (sc == s) if mask_rows is None else ((sc == s) & mask_rows)
        if r.sum() == 0:
            continue
        out[s] = (float((e2[r][:, valid].mean(0) / var[valid]).mean()), int(r.sum()))
    return out


# transient steps: mean squared normalised target of a step > 3x the median over the steps of its scenario, plus the next step
ev = np.zeros(len(sel), bool)
for s in np.unique(sc):
    ms = np.array([((y[(sc == s) & (st == t)][:, valid] ** 2 / var[valid]).mean() if ((sc == s) & (st == t)).any() else np.nan)
                   for t in range(Tl)])
    hot = np.where(ms > 3 * np.nanmedian(ms))[0]
    flag = set(hot.tolist()) | {h + 1 for h in hot}
    ev[(sc == s)] = np.isin(st[sc == s], list(flag))

rows = []
for gname in ("heldout_same_layout", "new_layout"):
    scs = G[gname]
    for part, mk in (("all", None), ("quiet", ~ev), ("event", ev)):
        for m in methods:
            ps = per_scen_nmse(m, mk)
            ps = {s: v for s, v in ps.items() if s in scs}
            if not ps:
                continue
            n = np.array([v[1] for v in ps.values()], float)
            nm = np.array([v[0] for v in ps.values()])
            rows.append(dict(group=gname, part=part, method=m, nrmse=float(np.sqrt((nm * n).sum() / n.sum())), n_scen=len(ps)))
R = pd.DataFrame(rows)
piv = R[R.part == "all"].pivot(index="method", columns="group", values="nrmse")
piv["layout_penalty_%"] = 100 * (piv["new_layout"] / piv["heldout_same_layout"] - 1)
print("\nNRMSE (all rows)\n", piv.sort_values("new_layout").round(4).to_string())
for part in ("quiet", "event"):
    pv = R[R.part == part].pivot(index="method", columns="group", values="nrmse")
    print(f"\nNRMSE ({part} steps)\n", pv.sort_values("new_layout").round(4).to_string())
print(f"\nShare of rows in transient steps: held-out original {ev[np.isin(sc, G['heldout_same_layout'])].mean():.3f}, "
      f"new layout {ev[np.isin(sc, G['new_layout'])].mean():.3f}")

print(f"\nPaired difference of NMSE, {main} - comparator (positive = CNN worse); scenario-cluster bootstrap 95% CI")
out_rows = []
for gname in ("heldout_same_layout", "new_layout"):
    scs = G[gname]
    a = per_scen_nmse(main)
    for o in methods:
        if o == main or not (o.startswith("extratrees") or o.startswith("hgb") or o in ("rate_persistence", "time_layer_mean")):
            continue
        b = per_scen_nmse(o)
        ss = [s for s in scs if s in a and s in b]
        dd = np.array([a[s][0] - b[s][0] for s in ss])
        nn = np.array([a[s][1] for s in ss], float)
        bs = []
        for _ in range(4000):
            ix = rng.integers(0, len(ss), len(ss))
            bs.append((dd[ix] * nn[ix]).sum() / nn[ix].sum())
        out_rows.append(dict(group=gname, vs=o, delta_nmse=float((dd * nn).sum() / nn.sum()),
                             lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                             n_scen=len(ss), cnn_worse_in=int((dd > 0).sum())))
O = pd.DataFrame(out_rows)
print(O.round(4).to_string(index=False))
R.to_csv(d / "xlayout_nrmse.csv", index=False)
O.to_csv(d / "xlayout_paired.csv", index=False)
print("\nwritten:", d / "xlayout_nrmse.csv", d / "xlayout_paired.csv")
