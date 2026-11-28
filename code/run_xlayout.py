"""
Cross-layout test: train on scenarios of the ORIGINAL SPE9 well layout, test on scenarios of a NEW well layout
(and, in the same run, on held-out scenarios of the original layout with the same training set, as the control).

  python run_xlayout.py --a lay_original_00.npz ... --b lay_mirror_ij_00.npz ... --out outputs_xlayout_mirror

Design (no change to cnn_dynamic_spe9.py; it is imported):
  * scenarios are staged without well_mask/well_type: the models only see the operating controls `ctrl`.
  * train = first (nA-1-n_heldout) scenarios of A; validation = last scenario of A;
    test = the n_heldout scenarios of A in between (SAME layout) + all scenarios of B (NEW layout). One training run.
  * hyper-parameters and the model list come from --config (default: the main run).
"""
import argparse, json, sys, dataclasses, importlib
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.cwd()))
m = importlib.import_module("cnn_dynamic_spe9")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--config", default="outputs_full415/config.json")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="outputs_xlayout")
    ap.add_argument("--n-heldout-a", type=int, default=0)
    ap.add_argument("--sub-per-scen", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--skip-cnn", action="store_true")
    a = ap.parse_args()

    raw = json.load(open(a.config))
    raw = raw.get("config", raw)
    fields = {f.name for f in dataclasses.fields(m.Config)}
    cfg = m.Config(**{k: v for k, v in raw.items() if k in fields})
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    stage = out / "_staged"
    stage.mkdir(exist_ok=True)
    names = list(a.a) + list(a.b)
    for n in names:
        src = Path(a.data_dir) / n
        d = np.load(src)
        if "ctrl" not in d.files:
            raise SystemExit(f"{n}: no ctrl in the npz")
        np.savez_compressed(stage / n, **{k: d[k] for k in d.files if k not in ("well_mask", "well_type")})
    nA, nB = len(a.a), len(a.b)
    held = a.n_heldout_a or nB
    n_tr = nA - 1 - held
    if n_tr < 3:
        raise SystemExit(f"need at least 3 training scenarios: nA={nA}, held-out={held} -> {n_tr}")
    cfg.protocols = ["loso"]
    cfg.npz_names = names
    cfg.data_dir = str(stage)
    cfg.out_dir = str(out)
    cfg.sub_per_scen = a.sub_per_scen
    cfg.loso_folds = 0
    cfg.tree_resid = True
    cfg.skip_cnn = a.skip_cnn or cfg.skip_cnn
    if a.seed is not None:
        cfg.seed = a.seed
    cfg.rollout_horizon = 0
    m.set_seed(cfg.seed)
    if m.HAS_TORCH and cfg.threads > 0:
        m.torch.set_num_threads(cfg.threads)
    device = m.get_device()
    env = {"python": sys.version, "numpy": np.__version__, "torch": getattr(m.torch, "__version__", None) if m.HAS_TORCH else None}
    odir = out / "xlayout"
    odir.mkdir(parents=True, exist_ok=True)
    paths = [stage / n for n in names]
    m._write_manifest(odir, paths, cfg, env)
    data = m.DynData(paths, cfg.patch, cfg.seed, cfg.sub_per_scen)
    train = list(range(n_tr))
    val = [nA - 1]
    heldA = list(range(n_tr, nA - 1))
    newB = list(range(nA, nA + nB))
    fold = {"train": train, "val": val, "test": heldA + newB}
    groups = {"train": train, "val": val, "heldout_same_layout": heldA, "new_layout": newB, "T_loc": int(data.T_loc), "names": names}
    (odir / "groups.json").write_text(json.dumps(groups, indent=1))
    print("train", train, "| val", val, "| held-out original layout", heldA, "| NEW layout", newB)
    tag = "xlayout_" + str(nA) + "_" + str(nB) + f"_h{held}"
    m.run_protocol(data, cfg, odir, "loso", [fold], device, tag)
    print("\nDone. Next: python xlayout_summary.py", odir)


if __name__ == "__main__":
    main()
