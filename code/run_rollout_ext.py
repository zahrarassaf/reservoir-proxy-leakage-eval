"""
Extended roll-out for the SPATIAL protocol: more start times, longer horizon, spread over start times.
No change to cnn_dynamic_spe9.py (it is imported; run_rollout is wrapped to keep the per-start results).

  # 1. copy the main run, so that the CNN checkpoints are reused and nothing is retrained (PowerShell):
  #      Copy-Item outputs_full415 outputs_rollout20 -Recurse
  # 2. python run_rollout_ext.py --src outputs_rollout20 --horizon 20 --starts 12

Settings (hyper-parameters, models, folds, seed) come from <src>/config.json, so the models are exactly the ones
of the main run; only rollout_horizon and rollout_starts change (the model cache key does not contain them).
The residual tree models (ExtraTrees and gradient boosting on the same residual target as the main CNN) are rolled out
too, so the comparison is not confounded by the target formulation. Previous roll-out caches in <src> are deleted.
Writes into <src>:  rollout_by_start.csv   (method, start, horizon, channel, rmse)
                    rollout_start_summary.csv (mean, sd, min, max over starts; horizons 1, 2, 5, 10, 20)
and prints the summary. The usual rollout_rmse.csv (pooled over starts) is rewritten by the main code.
"""
import argparse, json, sys, dataclasses, importlib
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.cwd()))
m = importlib.import_module("cnn_dynamic_spe9")

REC = {}                                   # start t0 -> {"n": int, "sse": {method: (H,4) array}}
RESID = {}                                 # residual tree models of the current fold (rebuilt with the fold's own seed)
_orig = m.run_rollout
_orig_bb = m.build_baselines


def _bb(data, src, st, tr, va_sub, cfg, levels, fold_seed, **kw):
    """build_baselines is called once per fold when the roll-out is computed (the models are not in the checkpoints);
    build the residual tree models there too, with the same fold seed as the main run, so they can be rolled out."""
    out = _orig_bb(data, src, st, tr, va_sub, cfg, levels, fold_seed, **kw)
    if not kw.get("only"):
        RESID.clear()
        RESID.update(m.build_tree_resid(data, src, st, tr, va_sub, cfg, levels, fold_seed))
    return out


def _wrapped(data, st, test_js, t0, H, preds, n_lag_max):
    preds = dict(preds)
    preds.update(RESID)                    # extratrees_resid, hgb_resid: same target as the main CNN
    res = _orig(data, st, test_js, t0, H, preds, n_lag_max)
    r = REC.setdefault(int(t0), {"n": 0, "sse": {}})
    r["n"] += int(res["_n"][0])
    for k, v in res.items():
        if k != "_n":
            r["sse"][k] = r["sse"].get(k, 0) + np.array(v, dtype=np.float64)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="COPY of the main run folder (with config.json and checkpoints)")
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--starts", type=int, default=12)
    ap.add_argument("--data-dir", default="data")
    a = ap.parse_args()

    src = Path(a.src).resolve()
    raw = json.load(open(src / "config.json"))
    raw = raw.get("config", raw)
    fields = {f.name for f in dataclasses.fields(m.Config)}
    cfg = m.Config(**{k: v for k, v in raw.items() if k in fields})
    cfg.out_dir = str(src)
    cfg.data_dir = str(Path(a.data_dir).resolve())
    cfg.protocols = ["spatial"]
    cfg.resume = True
    cfg.rollout_horizon = a.horizon
    cfg.rollout_starts = a.starts
    for p in src.rglob("*rollout_h*_s*"):          # old roll-out caches (other horizon/starts or without residual trees)
        if p.is_file() and p.suffix != ".csv":
            p.unlink()
    m.run_rollout = _wrapped
    m.build_baselines = _bb
    m.set_seed(cfg.seed)
    m.run_experiment(cfg)

    rows = []
    for t0, r in sorted(REC.items()):
        for name, sse in r["sse"].items():
            for h in range(sse.shape[0]):
                for c in range(4):
                    rows.append(dict(method=name, start=t0, horizon=h + 1, channel=m.CHANNELS_OUT[c],
                                     rmse=float(np.sqrt(sse[h, c] / r["n"]))))
    df = pd.DataFrame(rows)
    df.to_csv(src / "rollout_by_start.csv", index=False)
    hs = [h for h in (1, 2, 5, 10, 20) if h <= a.horizon]
    g = df[df.horizon.isin(hs)].groupby(["method", "channel", "horizon"])["rmse"]
    summ = g.agg(mean="mean", sd="std", min="min", max="max", n_starts="count").reset_index()
    summ.to_csv(src / "rollout_start_summary.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 400)
    print("\nRoll-out RMSE over start times (mean, sd across starts); starts =", sorted(REC))
    print(summ.pivot_table(index=["channel", "method"], columns="horizon", values="mean").round(4))
    print(summ.pivot_table(index=["channel", "method"], columns="horizon", values="sd").round(4).add_prefix("sd_h"))


if __name__ == "__main__":
    main()
