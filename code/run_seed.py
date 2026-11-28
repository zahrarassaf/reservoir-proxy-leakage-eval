"""
Repeat a finished run with another seed, with every other setting taken from its config.json.

  python run_seed.py --config outputs_repeat/budget/fast_spatial_temporal/config.json --seed 43 --out outputs_st_seed43

Used for the space-time protocol (CNN seed-to-seed spread): the seed changes the CNN initialisation and training order
AND the subsamples/hyper-parameter choices of the tree baselines. Nothing in cnn_dynamic_spe9.py is changed.
"""
import argparse, json, sys, dataclasses, importlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.cwd()))
m = importlib.import_module("cnn_dynamic_spe9")

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--data-dir", default="data")
a = ap.parse_args()

raw = json.load(open(a.config))
raw = raw.get("config", raw)
fields = {f.name for f in dataclasses.fields(m.Config)}
cfg = m.Config(**{k: v for k, v in raw.items() if k in fields})
cfg.seed = a.seed
cfg.out_dir = str(Path(a.out).resolve())
cfg.data_dir = str(Path(a.data_dir).resolve())
cfg.resume = True
m.set_seed(cfg.seed)
m.run_experiment(cfg)
