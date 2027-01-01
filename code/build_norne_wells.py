"""
Add well locations and well operating controls to the Norne dataset (second field, with well information).
Usage (Ubuntu, venv with resdata, project folder):
  python build_norne_wells.py norne_run/out norne.npz norne_w.npz [case_stem]
Needs: norne.npz (from build_norne.py) and the Flow output (<stem>.UNRST, <stem>.UNSMRY/.SMSPEC).
Writes norne_w.npz = norne.npz + keys
  well_mask (K,J,I)  1 at cells that are connections of any well (from the restart ICON arrays)
  ctrl (T,K,J,I,3)   operating controls, value at step t = AVERAGE rate over the interval t -> t+1, written at the
                     connection cells of each well (same value in every perforated layer, as for SPE9):
                       ch0 water injection / WIN_NORM, ch1 gas injection / GIN_NORM, ch2 oil production / OPR_NORM
                     Rates are cumulative-volume differences (WWIT, WGIT, WOPT) divided by the step length, so they
                     match the report steps of the restart file exactly. The last step repeats the previous interval.
  ctrl_norm (3,)     the fixed constants used (round numbers above the largest observed rate; not fitted per fold)
Well connections for interval t -> t+1 are taken from the restart written at t+1 (the wells that operate in it).
NOTE: the array layout (INTEHEAD/IWEL/ICON/ZWEL) follows the Eclipse restart convention; the script checks index
ranges and prints a diagnostic table. Run it, then send me the printed output.
"""
import sys
from pathlib import Path
import numpy as np

# INTEHEAD item positions (0-based) in the Eclipse restart convention
I_NWELLS, I_NCWMAX, I_NIWELZ, I_NZWELZ, I_NICONZ = 16, 17, 24, 27, 32
IW_NCON, IW_TYPE = 4, 6
IC_I, IC_J, IC_K, IC_STATUS = 1, 2, 3, 5


def nice_ceiling(x):
    """Smallest of 1, 2, 5 x 10^n that is >= x (x > 0)."""
    if x <= 0:
        return 1.0
    p = 10.0 ** np.floor(np.log10(x))
    for m in (1, 2, 5, 10):
        if m * p >= x:
            return float(m * p)


def parse_wells(intehead, iwel, icon, zwel, shape):
    """One restart block -> {well name: [(k, j, i) 0-based, ...]} (open and shut connections with valid I, J, K)."""
    nz, ny, nx = shape
    ih = np.asarray(intehead, dtype=np.int64)
    nw, ncw, niw, nzw, nic = (int(ih[a]) for a in (I_NWELLS, I_NCWMAX, I_NIWELZ, I_NZWELZ, I_NICONZ))
    iw, ic = np.asarray(iwel, dtype=np.int64), np.asarray(icon, dtype=np.int64)
    wells = {}
    for w in range(nw):
        ncon = int(iw[w * niw + IW_NCON])
        name = str(zwel[w * nzw]).strip()
        cells = []
        for c in range(ncon):
            o = (w * ncw + c) * nic
            i_, j_, k_ = int(ic[o + IC_I]), int(ic[o + IC_J]), int(ic[o + IC_K])
            if not (1 <= i_ <= nx and 1 <= j_ <= ny and 1 <= k_ <= nz):
                raise ValueError(f"well {name}: connection {c} has (I,J,K)=({i_},{j_},{k_}) outside the grid; "
                                 f"the ICON/IWEL layout assumption is wrong for this file")
            cells.append((k_ - 1, j_ - 1, i_ - 1))
        wells[name] = cells
    return wells


def interval_rates(times, sum_time, cum):
    """Average rate over each report interval from a cumulative-volume vector sampled on the summary time axis."""
    t_s, c_s = np.asarray(sum_time, np.float64), np.asarray(cum, np.float64)
    if t_s[0] > 0:                                    # cumulative volumes are zero at time 0 (summary starts after day 0)
        t_s, c_s = np.concatenate([[0.0], t_s]), np.concatenate([[0.0], c_s])
    c = np.interp(np.asarray(times, np.float64), t_s, c_s)
    return np.diff(c) / np.diff(np.asarray(times, np.float64))


def build_ctrl(per_step_wells, rates, T, shape, norms):
    """per_step_wells[t] = {name: cells} for the interval t -> t+1 (t = 0..T-2); rates[ch][name] = (T-1,) array."""
    nz, ny, nx = shape
    ctrl = np.zeros((T, nz, ny, nx, 3), np.float32)
    for t in range(T - 1):
        for name, cells in per_step_wells[t].items():
            for ch in range(3):
                r = rates[ch].get(name)
                if r is None:
                    continue
                v = np.float32(max(float(r[t]), 0.0) / norms[ch])
                for (k, j, i) in cells:
                    ctrl[t, k, j, i, ch] = v
    ctrl[T - 1] = ctrl[T - 2]
    return ctrl


def main(outdir, npz_in, npz_out, stem="NORNE_ATW2013"):
    from resdata.resfile import ResdataFile
    from resdata.summary import Summary
    d = Path(outdir)
    base = dict(np.load(npz_in))
    shape = tuple(int(x) for x in base["grid_shape"])
    times = base["times"].astype(np.float64)
    T = len(times)
    rst = ResdataFile(str(d / f"{stem}.UNRST"))
    ih = [np.asarray(rst["INTEHEAD"][k].numpy_view(), dtype=np.int64) for k in range(len(rst["INTEHEAD"]))]
    if len(ih) != T:
        raise ValueError(f"npz has T={T} but the restart file has {len(ih)} blocks")
    nwells = [int(x[I_NWELLS]) for x in ih]
    print("wells per report step (first 10):", nwells[:10], "| last:", nwells[-1])
    n_icon = len(rst["ICON"])
    step_wells, idx = {}, 0
    for k in range(T):
        if nwells[k] > 0:
            zw = rst["ZWEL"][idx]
            names = [str(zw[i]) for i in range(len(zw))]
            step_wells[k] = parse_wells(ih[k], rst["IWEL"][idx].numpy_view(), rst["ICON"][idx].numpy_view(), names, shape)
            idx += 1
    if idx != n_icon:
        raise ValueError(f"matched {idx} restart blocks with wells but ICON has {n_icon} blocks")
    last = step_wells[max(step_wells)]
    print(f"{len(last)} wells in the last report step; connections per well (first 12):",
          {n: len(c) for n, c in list(last.items())[:12]})
    # summary: cumulative volumes -> interval rates
    s = Summary(str(d / f"{stem}.UNSMRY"))
    keys = set(s.keys())
    try:
        st = np.asarray(s.numpy_vector("TIME"), np.float64)
    except Exception:
        st = np.asarray(s.days, np.float64)
    print(f"summary: {len(st)} time points, days {st[0]} to {st[-1]}; nearest-summary-time mismatch of report steps: "
          f"max {np.abs(times[:, None] - st[None, :]).min(axis=1).max():.3f} d")
    chan = [("WWIT", "WWIR"), ("WGIT", "WGIR"), ("WOPT", "WOPR")]
    rates, names_all = [dict(), dict(), dict()], sorted({n for sw in step_wells.values() for n in sw})
    for ch, (cum_key, rate_key) in enumerate(chan):
        for n in names_all:
            if f"{cum_key}:{n}" in keys:
                cum = np.asarray(s.numpy_vector(f"{cum_key}:{n}"), np.float64)
            elif f"{rate_key}:{n}" in keys:
                r = np.asarray(s.numpy_vector(f"{rate_key}:{n}"), np.float64)
                cum = np.concatenate([[0.0], np.cumsum(0.5 * (r[1:] + r[:-1]) * np.diff(st))])
            else:
                continue
            rates[ch][n] = interval_rates(times, st, cum)
    norms = []
    for ch in range(3):
        mx = max([float(np.max(v)) for v in rates[ch].values()] + [0.0])
        norms.append(nice_ceiling(mx))
        print(f"channel {ch} ({['water injection', 'gas injection', 'oil production'][ch]}): {len(rates[ch])} wells, "
              f"max interval rate {mx:.4g} -> norm {norms[-1]:g}")
    per_step = [step_wells.get(t + 1, last) for t in range(T - 1)]
    ctrl = build_ctrl(per_step, rates, T, shape, norms)
    wm = np.zeros(shape, np.float32)
    for sw in step_wells.values():
        for cells in sw.values():
            for (k, j, i) in cells:
                wm[k, j, i] = 1
    base.update(well_mask=wm, ctrl=ctrl, ctrl_norm=np.array(norms))
    np.savez_compressed(npz_out, **base)
    act = base["active"]
    print("wrote", npz_out, "| well cells:", int(wm.sum()), "| inactive well cells:", int((wm[~act] > 0).sum()),
          "| ctrl nonzero fraction per channel:", [round(float((ctrl[..., c] != 0).mean()), 6) for c in range(3)],
          "| ctrl max:", [round(float(ctrl[..., c].max()), 3) for c in range(3)])


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], *(a[3:4] if len(a) > 3 else ()))