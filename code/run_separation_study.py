#!/usr/bin/env python3
"""Spatial separation-generalisation study (uses cnn_dynamic_spe9.py v3.1).

Stages (all resumable; each setting has its own checkpoint folder):
  plan    list the settings and the feasible buffers, run nothing
  budget  Step 0: --fast and --medium budgets scored on the SAME test samples (spatial and spatial_temporal)
  sweep   Step 2: buffer sweep (J-distance between blocks 1,2,3,4,5; 5 = strict) with a FIXED number of training
          columns (the eligible ones nearest to the test block), same test columns and same test samples in every setting
  curve   Step 3: learning curve, strict buffer, number of training columns 2,3,4,5,7, several seeds
  all     budget + sweep + curve

Step 1 (distance profile) and Step 4 (coverage by distance) are computed afterwards by analyze_separation.py from the
strict run of the sweep (it stores per-sample predictions, `hit_dynamic.npz` and `folds.json`).

Examples
  python run_separation_study.py --stage plan
  python run_separation_study.py --stage sweep --preset fast --npz-name spe9_dynamic_dataset.npz
  python run_separation_study.py --stage all   --preset fast --seeds 42 43 44
  python run_separation_study.py --stage sweep --toy --skip-cnn          # pipeline test, no torch needed
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import sys
import time
from pathlib import Path

import cnn_dynamic_spe9 as C


def make_cfg(a, out: Path, **over) -> "C.Config":
    cfg = C.Config(data_dir=str(Path(a.data_dir).resolve()), npz_names=[a.npz_name], out_dir=str(out),
                   protocols=["spatial"], toy=a.toy, skip_cnn=a.skip_cnn,
                   fast=(a.preset == "fast"), medium=(a.preset == "medium"), seed=a.seed)
    cfg = C.apply_presets(cfg)
    # lean configuration for the study: main CNN (residual) + residual trees + the usual baselines, one sparsity level
    cfg.sparsity = [0.0]
    cfg.ablations = ["resid"]
    cfg.tree_resid = True
    cfg.rollout_horizon = 0
    cfg.main = "cnn_resid"
    cfg.test_max = a.test_max
    cfg.resume = True
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def run(cfg: "C.Config", label: str) -> bool:
    t0 = time.time()
    print(f"\n########## {label}  ->  {cfg.out_dir}", flush=True)
    try:
        C.set_seed(cfg.seed)
        C.run_experiment(cfg)
    except RuntimeError as e:                      # e.g. no valid fold at this buffer
        print(f"   SKIPPED ({e})", flush=True)
        gc.collect()
        return False
    finally:
        gc.collect()                                   # free the dataset before the next run (RAM on laptops)
    print(f"   done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return True


def stage_plan(a):
    cj = list(range(2, 23))
    print("Feasible designs on 21 interior J columns (patch 5, h = 2, 5 test blocks, validation width 2):")
    for b in range(1, 8):
        try:
            fs = C.make_folds(cj, 5, 2, 2, buf=b)
            print(f"  buffer {b}{' (strict)' if b == 5 else ''}: training columns per fold {[len(f['train']) for f in fs]}")
        except RuntimeError as e:
            print(f"  buffer {b}: infeasible ({e})")
    for c in a.caps:
        fs = C.make_folds(cj, 5, 2, 2, buf=5, train_cap=c)
        print(f"  strict, cap {c}: {[len(f['train']) for f in fs]}")
    n_sweep = len(a.buffers) * len(a.seeds)
    n_curve = len(a.caps) * len(a.seeds)
    print(f"\nRuns: sweep {n_sweep}, curve {n_curve}, budget 4 (2 budgets x 2 protocols)."
          " Each run = one `--fast`-sized spatial run with 5 folds, ONE CNN variant (no ablations, one sparsity level).")


def stage_budget(a):
    root = Path(a.out_root) / "budget"
    for preset in a.budget_presets:
        for proto in a.budget_protocols:
            aa = argparse.Namespace(**vars(a))
            aa.preset = preset
            cfg = make_cfg(aa, root / f"{preset}_{proto}", protocols=[proto])
            cfg.test_max = a.budget_test_max            # identical test_max => identical test samples in both budgets
            run(cfg, f"budget {preset} / {proto} (test_max={cfg.test_max})")


def stage_sweep(a):
    root = Path(a.out_root) / "sweep"
    for seed in a.seeds:
        for b in a.buffers:
            aa = argparse.Namespace(**vars(a))
            aa.seed = seed
            cfg = make_cfg(aa, root / f"buf{b}_cap{a.sweep_cap}_s{seed}", buf=b, train_cap=a.sweep_cap, cap_mode="near")
            run(cfg, f"sweep buffer={b} cap={a.sweep_cap} seed={seed}")


def stage_curve(a):
    root = Path(a.out_root) / "curve"
    for seed in a.seeds:
        for c in a.caps:
            aa = argparse.Namespace(**vars(a))
            aa.seed = seed
            cfg = make_cfg(aa, root / f"cap{c}_s{seed}", buf=0, train_cap=c)
            run(cfg, f"curve cap={c} seed={seed}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["plan", "budget", "sweep", "curve", "all"], default="plan")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--npz-name", default=C.NPZ_NAME)
    ap.add_argument("--out-root", default="outputs_separation")
    ap.add_argument("--preset", choices=["fast", "medium"], default="fast")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--buffers", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--caps", nargs="+", type=int, default=[2, 3, 4, 5, 7])
    ap.add_argument("--sweep-cap", type=int, default=3, help="training columns per fold in the buffer sweep (3 = feasible at every buffer up to the strict one)")
    ap.add_argument("--test-max", type=int, default=20000)
    ap.add_argument("--budget-test-max", type=int, default=20000)
    ap.add_argument("--budget-presets", nargs="+", choices=["fast", "medium"], default=["fast", "medium"])
    ap.add_argument("--budget-protocols", nargs="+", choices=["spatial", "spatial_temporal"],
                    default=["spatial", "spatial_temporal"])
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--skip-cnn", action="store_true")
    a = ap.parse_args()
    a.seed = a.seeds[0]
    if a.stage in ("plan",):
        stage_plan(a)
        return
    if a.stage in ("budget", "all"):
        stage_budget(a)
    if a.stage in ("sweep", "all"):
        stage_sweep(a)
    if a.stage in ("curve", "all"):
        stage_curve(a)
    print("\nNext: python analyze_separation.py --root", a.out_root)


if __name__ == "__main__":
    main()