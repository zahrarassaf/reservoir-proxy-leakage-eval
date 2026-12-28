"""
Give every SPE9 scenario its OWN geology (permeability field), on top of the different well controls.

Why: the 13-scenario study (make_spe9_scenarios.py) keeps grid/rock fixed, so "leave-one-scenario-out" tests new
operations on the SAME reservoir. This script writes, for every scenario folder, a perturbed PERMVALUES.DATA:
    PERMX_new = PERMX_original * exp(sigma * Z),  Z = unit-variance, spatially correlated Gaussian field
(PERMY/PERMZ follow from the deck's own relations, porosity is unchanged). Flow + build_dataset.py then
produce an npz whose `permx` differs per scenario, so leave-one-scenario-out becomes leave-one-GEOLOGY-out.

Usage (in the project folder, after make_spe9_scenarios.py created scen_geo/SCEN_xx):
    python make_spe9_geology.py PERMVALUES.DATA scen_geo [sigma=0.5] [seed=0] [nx=24 ny=25 nz=15]
It writes scen_geo/SCEN_xx/PERMVALUES.DATA (do NOT copy the original one over it afterwards) and geology.json.
"""
import sys, os, re, json
import numpy as np
from scipy.ndimage import gaussian_filter


def _locate(lines):
    """first non-comment keyword line (letters only) -> (start, end) line indices of its '<KW> ... /' block"""
    for i, l in enumerate(lines):
        c = l.split("--")[0].strip()
        if re.fullmatch(r"[A-Za-z]+", c):
            for j in range(i + 1, len(lines)):
                if "/" in lines[j].split("--")[0]:
                    return i, j, c
            raise SystemExit("no closing '/' for " + c)
    raise SystemExit("no keyword block found")


def read_block(path):
    lines = open(path).read().splitlines()
    i, j, key = _locate(lines)
    body = " ".join(l.split("--")[0] for l in lines[i + 1:j + 1]).replace("/", " ")
    vals = []
    for t in body.split():
        if "*" in t:
            n, v = t.split("*")
            vals += [float(v)] * int(n)
        else:
            vals.append(float(t))
    return key, np.array(vals), lines, i, j


def write_block(path, key, arr, lines, i, j):
    """replace ONLY the numeric block of the first keyword; everything else in the file (COPY/MULTIPLY/PERMY/PERMZ ...) is kept"""
    blk = [key] + ["  " + " ".join(f"{v:.6g}" for v in arr[s:s + 6]) for s in range(0, len(arr), 6)] + ["/"]
    open(path, "w").write("\n".join(lines[:i] + blk + lines[j + 1:]) + "\n")


def field(shape, sigma_log, corr, rng):
    z = gaussian_filter(rng.standard_normal(shape), sigma=corr, mode="wrap")
    z = (z - z.mean()) / z.std()
    return sigma_log * z


def main():
    perm_file, root = sys.argv[1], sys.argv[2]
    sig = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    nx, ny, nz = (int(a) for a in sys.argv[5:8]) if len(sys.argv) >= 8 else (24, 25, 15)
    key, vals, lines, bi, bj = read_block(perm_file)
    if vals.size != nx * ny * nz:
        raise SystemExit(f"{key}: {vals.size} values but nx*ny*nz = {nx*ny*nz}; pass nx ny nz")
    base = vals.reshape(nz, ny, nx)                       # Eclipse order: I fastest, then J, then K
    scen = sorted(d for d in os.listdir(root) if d.startswith("SCEN_"))
    meta = []
    for n, d in enumerate(scen):
        rng = np.random.default_rng(seed * 1000 + n)
        z = field(base.shape, sig, corr=(1.0, 3.0, 3.0), rng=rng)
        new = base * np.exp(z)
        write_block(os.path.join(root, d, "PERMVALUES.DATA"), key, new.ravel(), lines, bi, bj)
        meta.append(dict(scenario=d, sigma_log=sig, seed=seed * 1000 + n,
                         mean_ratio=float(new.mean() / base.mean())))
    json.dump(meta, open(os.path.join(root, "geology.json"), "w"), indent=1)
    print(f"wrote perturbed {key} for {len(scen)} scenarios (sigma_log={sig}) in {root}")


if __name__ == "__main__":
    main()