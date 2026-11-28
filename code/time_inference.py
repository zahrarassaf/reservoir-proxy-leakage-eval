"""
Inference-time table: surrogates vs OPM Flow on the SPE9 benchmark.
Run in the project folder (where cnn_dynamic_spe9.py lives):
  python time_inference.py [--config outputs_full415/config.json] [--run outputs_full415/spatial]
         [--opm-sim 8.16] [--opm-wall 8.70] [--reps 5] [--threads 0] [--skip-cnn] [--data path.npz]
What is timed: ONE report step (10 days) for ALL interior cells (the cells the surrogates predict), including
feature/patch construction (`gather`), model evaluation and de-normalisation, on the same CPU as the benchmark.
The 90-step figure is 90 x the median per-step time (one-step predictions from the true state; a closed-loop
rollout costs the same per step). Training cost is NOT included (CNN fit times are in the run logs; tree fit times are measured here).
Trees are not stored in the checkpoints, so they are re-fitted on fold 0 with the main-run settings (fit time reported).
"""
import argparse, json, sys, time, dataclasses, importlib, os, glob
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.cwd()))
m = importlib.import_module("cnn_dynamic_spe9")


def med_time(fn, reps):
    fn()                                  # warm-up
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), float(np.min(ts)), float(np.max(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="outputs_full415/config.json")
    ap.add_argument("--run", default="outputs_full415/spatial")
    ap.add_argument("--data", default=None)
    ap.add_argument("--opm-sim", type=float, default=8.16)
    ap.add_argument("--opm-wall", type=float, default=8.70)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--skip-cnn", action="store_true")
    ap.add_argument("--out", default="timing_inference.csv")
    a = ap.parse_args()

    raw = json.load(open(a.config))
    raw = raw.get("config", raw)
    fields = {f.name for f in dataclasses.fields(m.Config)}
    cfg = m.Config(**{k: v for k, v in raw.items() if k in fields})
    if a.threads > 0:
        cfg.threads = a.threads
    if m.HAS_TORCH and cfg.threads > 0:
        m.torch.set_num_threads(cfg.threads)
    npz = Path(a.data) if a.data else Path(cfg.data_dir) / cfg.npz_names[0]
    data = m.DynData(npz, cfg.patch, cfg.seed, cfg.sub_per_scen)
    folds = m.make_folds(data.centers_j, cfg.n_folds, cfg.val_width, data.h,
                         col_weight=None if data.active is None else data.col_n,
                         buf=cfg.buf, train_cap=cfg.train_cap, cap_seed=cfg.seed, cap_mode=cfg.cap_mode)
    f = folds[0]
    _, tr, va, te = m.protocol_indices(data, f, "spatial", cfg.t_cut_frac)
    rng_master = np.random.default_rng(cfg.seed)
    va_sub = np.sort(rng_master.choice(va, size=min(len(va), cfg.max_val), replace=False))
    st = m.compute_stats(data, f["train"], data.T - 1, tr)
    src = m.Source.from_full(data, st)
    m.add_resid_stats(st, data, src, tr)
    levels = [float(x) for x in cfg.sparsity]

    # evaluation set: all interior cells at several steps
    steps = [s for s in (10, 30, 31, 60) if s < data.T_loc - 1]
    sets = []
    for s in steps:
        ix = np.where(data.ti == s)[0]
        sets.append((s, ix))
    n_cells = len(sets[0][1])
    print(f"\ninterior cells per step: {n_cells} (grid cells total: {data.K * data.J * data.I}); steps timed: {steps}; "
          f"threads torch={getattr(m.torch, 'get_num_threads', lambda: None)() if m.HAS_TORCH else None}, cpu_count={os.cpu_count()}")

    def runner(pred):
        def go():
            for s, ix in sets[:1]:
                pred(src, data.ti[ix], data.tl[ix], data.k[ix], data.j[ix], data.i[ix], data.no_hidden(len(ix), True))
        return go

    rows = []

    def record(name, pred, fit_s=None, n_members=None):
        tm, lo, hi = med_time(runner(pred), a.reps)
        rows.append(dict(method=name, sec_per_step_all_cells=tm, min=lo, max=hi, sec_90_steps=90 * tm,
                         speedup_vs_opm_sim=a.opm_sim / (90 * tm), fit_seconds=fit_s, members=n_members))
        print(f"  {name:28s} {tm * 1000:9.1f} ms / step ({n_cells} cells)  -> 90 steps {90 * tm:7.2f} s   fit={fit_s}")

    base = m.build_baselines(data, src, st, tr, va_sub, cfg, levels, cfg.seed, only=[])
    record("persistence", base["persistence"])
    record("rate_persistence", base["rate_persistence"])

    t0 = time.time()
    trees = m.build_tree_resid(data, src, st, tr, va_sub, cfg, levels, cfg.seed)
    fit_all = time.time() - t0
    print(f"  (both residual tree models fitted in {fit_all:.0f} s)")
    for name, tm_ in trees.items():
        record(name, tm_, fit_s=round(fit_all / 2, 1))
        ix = sets[0][1]
        hid = data.no_hidden(len(ix), True)
        tf, _, _ = med_time(lambda: tm_._feat_many(src, data.ti[ix], data.k[ix], data.j[ix], data.i[ix], hid), a.reps)
        print(f"     of which feature construction: {tf * 1000:.1f} ms")
        rows[-1]["feature_ms"] = tf * 1000

    if m.HAS_TORCH and not a.skip_cnn:
        import re
        cks = sorted([q for q in glob.glob(str(Path(a.run) / "ckpt" / "spatial_f0_cnn_resid_*.pt"))
                      if re.fullmatch(r"spatial_f0_cnn_resid_[0-9a-f]{10}\.pt", Path(q).name)], key=os.path.getmtime)
        # (the pattern must not match the ablations cnn_resid_no_phys / _no_hist / _no_aug)
        if not cks:
            print("  no cnn_resid checkpoint found in", a.run, "-> CNN skipped")
        else:
            device = m.get_device()
            spec = m.resolve_spec("resid", cfg)
            models = m.load_models(Path(cks[-1]), spec, data, cfg, device)
            st_t = m.stats_tensors(st, device)
            project = bool(cfg.enforce_sum and data.sat_ok and spec["phys"])
            ens = m.CNNEnsemble(models, spec, st_t, data.h, cfg, device, project)
            ens1 = m.CNNEnsemble(models[:1], spec, st_t, data.h, cfg, device, project)
            nparam = sum(p.numel() for p in models[0].parameters())
            print(f"  loaded {Path(cks[-1]).name}: {len(models)} members, {nparam} parameters each, device={device}")
            # consistency check against the stored out-of-fold predictions of the benchmark run
            oofp = Path(a.run) / "oof_dynamic.npz"
            if oofp.exists():
                z = np.load(oofp)
                key = f"cnn_resid@{levels[0]}"
                if key in z.files:
                    ii = te[:2000]
                    p = ens(src, data.ti[ii], data.tl[ii], data.k[ii], data.j[ii], data.i[ii], data.no_hidden(len(ii), True))
                    d = np.abs(p - z[key][ii]).max()
                    print(f"  consistency vs stored OOF predictions (2000 test samples): max |diff| = {d:.2e}")
            record(f"cnn_resid ({len(models)}-member ens.)", ens, n_members=len(models))
            record("cnn_resid (1 member)", ens1, n_members=1)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.insert(0, "opm_sim_s", a.opm_sim)
    df.insert(1, "opm_wall_s", a.opm_wall)
    df.to_csv(a.out, index=False)
    print(f"\nOPM Flow (same machine, 1 run of the 900-day SPE9 deck, {data.K * data.J * data.I} cells): "
          f"simulation {a.opm_sim:.2f} s, wall {a.opm_wall:.2f} s")
    print(df.drop(columns=["min", "max"]).round(3).to_string(index=False))
    print("\nwritten", a.out)


if __name__ == "__main__":
    main()
