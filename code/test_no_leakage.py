"""Leakage / causality unit tests for cnn_dynamic_spe9.py (numpy only, no torch needed).

Run:  python test_no_leakage.py          (takes well under a minute)
Every test fails loudly if information from validation/test columns or from future times can reach training
or the model inputs.
"""
import importlib
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
m = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "cnn_dynamic_spe9")

tmp = Path(tempfile.mkdtemp())
npz = tmp / "toy.npz"
m.make_toy_npz(npz, T=14, seed=1)


def fresh(patch=5):
    return m.DynData(npz, patch, 0)


def test_folds_disjoint_and_complete():
    for patch in (3, 5):
        d = fresh(patch)
        folds = m.make_folds(d.centers_j, 5, 2, d.h)
        seen = []
        for f in folds:
            s_tr, s_va, s_te = (m._union(f[k], d.h) for k in ("train", "val", "test"))
            assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "support overlap"
            assert not (set(f["train"]) & set(f["test"])) and not (set(f["val"]) & set(f["test"]))
            seen += f["test"]
        assert sorted(seen) == sorted(d.centers_j), "each centre must be tested exactly once"
    print("ok  folds: supports disjoint, every sample tested once (patch 3/5)")


def test_inputs_are_causal():
    d = fresh()
    f = m.make_folds(d.centers_j, 5, 2, d.h)[0]
    tr = d.idx_for(f["train"], 0, d.T - 2)
    st = m.compute_stats(d, f["train"], d.T - 1, tr)
    src = m.Source.from_full(d, st)
    t0 = 6
    idx = np.where(d.ti == t0)[0][:500]
    hid = d.no_hidden(len(idx), True)
    a = m.gather(src, d.ti[idx], d.k[idx], d.j[idx], d.i[idx], hid, d.h, 2)
    D2 = d.D.copy()
    D2[t0 + 1:] += 123.0                                    # destroy everything strictly after the input time
    d2 = fresh()
    d2.D = D2
    src2 = m.Source.from_full(d2, st)
    b = m.gather(src2, d2.ti[idx], d2.k[idx], d2.j[idx], d2.i[idx], hid, d2.h, 2)
    for key in ("static", "dyn", "prev"):
        assert np.array_equal(a[key], b[key]), f"future information leaked into '{key}'"
    print("ok  model inputs at time t do not depend on any state after t")


def test_stats_use_train_columns_only():
    d = fresh()
    f = m.make_folds(d.centers_j, 5, 2, d.h)[0]
    tr = d.idx_for(f["train"], 0, d.T - 2)
    s1 = m.compute_stats(d, f["train"], d.T - 1, tr)
    keep = m._union(f["train"], d.h)
    other = [c for c in range(d.J) if c not in keep]
    assert other, "need columns outside the training support"
    d.D = d.D.copy()
    d.D[:, :, other] *= 3.0
    d.static_raw = d.static_raw.copy()
    d.static_raw[:, other] *= 3.0
    s2 = m.compute_stats(d, f["train"], d.T - 1, tr)
    for a, b in ((s1.st_m, s2.st_m), (s1.st_s, s2.st_s), (s1.dy_m, s2.dy_m), (s1.dy_s, s2.dy_s),
                 (s1.ym, s2.ym), (s1.ys, s2.ys)):
        assert np.allclose(a, b), "normalisation statistics depend on non-training columns"
    print("ok  normalisation statistics are independent of val/test columns")


def test_spatial_temporal_boundary():
    d = fresh()
    for f in m.make_folds(d.centers_j, 5, 2, d.h):
        t_cut, tr, va, te = m.protocol_indices(d, f, "spatial_temporal", 0.7)
        assert d.ti[tr].max() <= t_cut - 1 and d.ti[va].max() <= t_cut - 1
        assert d.ti[te].min() >= t_cut + 1
        # largest time index touched by training targets (ti+1) is strictly before the first test input time
        assert d.ti[tr].max() + 1 < d.ti[te].min()
        assert not (set(d.j[tr]) & set(d.j[te])) and not (set(d.j[va]) & set(d.j[te]))
    print("ok  spatial_temporal: training targets end before the first test input; columns disjoint")


def test_masks_do_not_depend_on_labels():
    d = fresh()
    h1 = d.hidden(np.arange(100), 0.3, True)
    d.Y = d.Y + 1.0
    h2 = d.hidden(np.arange(100), 0.3, True)
    assert np.array_equal(h1, h2)
    print("ok  sparsity masks are independent of targets")


def test_oof_each_sample_once():
    d = fresh()
    folds = m.make_folds(d.centers_j, 5, 2, d.h)
    counts = np.zeros(d.N, int)
    for f in folds:
        _, tr, va, te = m.protocol_indices(d, f, "spatial", 0.7)
        counts[te] += 1
        assert not (set(tr) & set(te)) and not (set(va) & set(te)) and not (set(tr) & set(va))
    assert np.all(counts == 1), "every sample must be a test sample in exactly one fold"
    print("ok  train/val/test index sets are disjoint and cover every sample exactly once")


# ---------------- multi-scenario / leave-one-scenario-out tests ----------------
mpaths = m.make_toy_multi(tmp / "multi", n_scen=4, T=10, seed=3)


def multi(sub=0):
    return m.DynData(mpaths, 5, 0, sub)


def test_loso_scenarios_disjoint_and_complete():
    for n_s in (3, 4, 6, 12):
        folds = m.make_loso_folds(n_s)
        assert sorted(f["test"][0] for f in folds) == list(range(n_s)), "each scenario held out exactly once"
        for f in folds:
            assert not (set(f["train"]) & set(f["test"])) and not (set(f["val"]) & set(f["test"]))
            assert not (set(f["train"]) & set(f["val"]))
            assert len(f["train"]) == n_s - 2
    d = multi()
    counts = np.zeros(d.N, int)
    for f in m.make_loso_folds(d.nS):
        _, tr, va, te = m.protocol_indices(d, f, "loso", 0.7)
        assert not (set(tr) & set(te)) and not (set(va) & set(te)) and not (set(tr) & set(va))
        counts[te] += 1
    assert np.all(counts == 1)
    print("ok  loso: scenarios disjoint across train/val/test; every sample tested exactly once")


def test_no_transition_crosses_scenarios():
    d = multi()
    assert np.all(d.tl <= d.T_loc - 2), "a sample uses the last step of a scenario as input"
    assert np.all((d.ti + 1) // d.T_loc == d.ti // d.T_loc), "target step lies in another scenario"
    j0 = 7
    for s_ in range(d.nS):                                   # target equals the increment inside its own scenario
        idx = np.where((d.sc == s_) & (d.tl == 3) & (d.j == j0))[0][:50]
        D_s = np.load(mpaths[s_])
        ref = np.stack([D_s["pressure"], D_s["so"], D_s["sg"], D_s["sw"]], -1)
        want = ref[4, d.k[idx], d.j[idx], d.i[idx]] - ref[3, d.k[idx], d.j[idx], d.i[idx]]
        assert np.allclose(d.Y[idx], want)
    print("ok  no sample/target pair crosses a scenario boundary; targets come from their own scenario")


def test_history_lags_stay_inside_scenario():
    d = multi()
    f = m.make_loso_folds(d.nS)[0]
    _, tr, va, te = m.protocol_indices(d, f, "loso", 0.7)
    st = m.compute_stats(d, d.centers_j, d.T - 1, tr, steps=np.where(np.isin(d.sc_of_step, f["train"]))[0])
    src = m.Source.from_full(d, st)
    for s_ in (1, 2, 3):
        for first in (0, 1):                                 # first / second step of scenario s_
            idx = np.where((d.sc == s_) & (d.tl == first))[0][:300]
            hid = d.no_hidden(len(idx), True)
            a = m.gather(src, d.ti[idx], d.k[idx], d.j[idx], d.i[idx], hid, d.h, 3)
            D2 = d.D.copy()
            D2[(s_ - 1) * d.T_loc:s_ * d.T_loc] += 77.0       # destroy the PRECEDING scenario completely
            d2 = multi()
            d2.D = D2
            src2 = m.Source.from_full(d2, st)
            b = m.gather(src2, d2.ti[idx], d2.k[idx], d2.j[idx], d2.i[idx], hid, d2.h, 3)
            for key in ("prev", "dyn", "static"):
                assert np.array_equal(a[key], b[key]), f"scenario {s_} input '{key}' depends on scenario {s_ - 1}"
    # scenario s>0, first step: the lag channels must be exactly zero (no increment arrived), independent of s-1
    idx = np.where((d.tl == 0) & (d.sc > 0))[0][:300]
    a = m.gather(src, d.ti[idx], d.k[idx], d.j[idx], d.i[idx], d.no_hidden(len(idx), True), d.h, 3)
    assert np.all(a["prev"] == 0.0), "lag channels at a scenario's first step must not contain data of another scenario"
    assert np.all(src.ratio[[s_ * d.T_loc for s_ in range(d.nS)]] == 0.0)
    print("ok  history/lag channels and dt-ratio never read steps of another scenario")


def test_loso_stats_exclude_test_and_val_scenarios():
    d = multi()
    f = m.make_loso_folds(d.nS)[0]
    _, tr, va, te = m.protocol_indices(d, f, "loso", 0.7)
    steps = np.where(np.isin(d.sc_of_step, f["train"]))[0]
    s1 = m.compute_stats(d, d.centers_j, d.T - 1, tr, steps=steps)
    d.D = d.D.copy()
    for s_ in f["val"] + f["test"]:
        d.D[s_ * d.T_loc:(s_ + 1) * d.T_loc] *= 5.0
    d.Y = d.Y.copy()
    d.Y[va] *= 5.0
    d.Y[te] *= 5.0
    s2 = m.compute_stats(d, d.centers_j, d.T - 1, tr, steps=steps)
    for a, b in ((s1.dy_m, s2.dy_m), (s1.dy_s, s2.dy_s), (s1.ym, s2.ym), (s1.ys, s2.ys)):
        assert np.allclose(a, b), "normalisation statistics depend on validation/test scenarios"
    print("ok  loso normalisation statistics use training scenarios only")


def test_controls_causal_and_same_step():
    d = multi()
    assert d.ctrl is not None and d.n_ctrl == 2
    f = m.make_loso_folds(d.nS)[0]
    _, tr, va, te = m.protocol_indices(d, f, "loso", 0.7)
    st = m.compute_stats(d, d.centers_j, d.T - 1, tr, steps=np.where(np.isin(d.sc_of_step, f["train"]))[0])
    src = m.Source.from_full(d, st)
    idx = np.where((d.sc == 1) & (d.tl == 4))[0][:200]
    a = m.gather(src, d.ti[idx], d.k[idx], d.j[idx], d.i[idx], d.no_hidden(len(idx), True), d.h, 1)
    c0 = np.load(mpaths[1])["ctrl"]
    h = d.h
    for n_ in range(5):
        k_, j_, i_ = d.k[idx[n_]], d.j[idx[n_]], d.i[idx[n_]]
        assert np.array_equal(a["ctrl"][n_], c0[4, k_ - h:k_ + h + 1, j_ - h:j_ + h + 1, i_ - h:i_ + h + 1])
    # controls are inputs, not labels: changing the targets must not change them
    Y0 = d.Y.copy()
    d.Y = d.Y + 5.0
    b = m.gather(src, d.ti[idx], d.k[idx], d.j[idx], d.i[idx], d.no_hidden(len(idx), True), d.h, 1)
    d.Y = Y0
    assert np.array_equal(a["ctrl"], b["ctrl"])
    # and a CNN/tree input built from them has the expected channel count
    spec = m.resolve_spec("resid", m.Config())
    a = m.gather(src, d.ti[idx], d.k[idx], d.j[idx], d.i[idx], d.no_hidden(len(idx), True), d.h, spec["prev"])
    x = m.build_x(a, spec)
    assert x.shape[1] == m.n_channels(spec, d.well is not None, d.n_ctrl), (x.shape, spec)
    print("ok  controls enter the model as same-step inputs and the channel bookkeeping is consistent")


def test_single_scenario_path_unchanged():
    d = fresh()
    assert d.nS == 1 and d.T_loc == d.T and np.array_equal(d.tl, d.ti) and np.all(d.start == 0)
    assert np.array_equal(d.sc, np.zeros(d.N, int))
    print("ok  single-scenario data behaves exactly as before (local step == global step)")


# ---------------- inactive cells (ACTNUM, e.g. Norne) ----------------
npz_in = tmp / "toy_inactive.npz"
m.make_toy_npz(npz_in, T=9, seed=5, inactive=True)


def test_inactive_cells_never_samples_and_never_inputs():
    d = m.DynData(npz_in, 5, 0)
    assert d.active is not None and d.active[d.k, d.j, d.i].all(), "an inactive cell is used as a sample"
    f = m.make_folds(d.centers_j, 5, 2, d.h)[0]
    _, tr, va, te = m.protocol_indices(d, f, "spatial", 0.7)
    st = m.compute_stats(d, f["train"], d.T - 1, tr)
    src = m.Source.from_full(d, st)
    idx = np.arange(0, min(d.N, 4000), 3)
    hid = d.no_hidden(len(idx), True)
    a = m.gather(src, d.ti[idx], d.k[idx], d.j[idx], d.i[idx], hid, d.h, 2)
    inact = a["act"][..., 0] == 0
    assert inact.any(), "test needs inactive neighbours"
    for key in ("dyn", "prev", "static"):
        assert np.all(a[key][inact] == 0.0), f"inactive cell leaks values into '{key}'"
    # the filler values stored in the file must have no influence at all
    d2 = m.DynData(npz_in, 5, 0)
    d2.D = d2.D.copy()
    d2.D[:, ~d2.active] = 1234.5
    d2.static_raw = d2.static_raw.copy()
    d2.static_raw[~d2.active] = 77.0
    st2 = m.compute_stats(d2, f["train"], d2.T - 1, tr)
    for x_, y_ in ((st.st_m, st2.st_m), (st.st_s, st2.st_s), (st.dy_m, st2.dy_m), (st.dy_s, st2.dy_s)):
        assert np.allclose(x_, y_), "statistics depend on inactive-cell filler values"
    src2 = m.Source.from_full(d2, st2)
    b = m.gather(src2, d2.ti[idx], d2.k[idx], d2.j[idx], d2.i[idx], hid, d2.h, 2)
    for key in ("dyn", "prev", "static"):
        assert np.array_equal(a[key], b[key]), f"inactive filler values reach '{key}'"
    print("ok  inactive cells: never sampled, never visible (zeroed + flagged), filler values have no influence")


def test_subsampling_is_consistent():
    d_full = multi()
    d_sub = m.DynData(mpaths, 5, 0, 5000)
    assert d_sub.N == 4 * 5000
    # every kept sample is a genuine sample of the full set with the same target
    key_full = {(int(a), int(b), int(c), int(e)): n for n, (a, b, c, e) in
                enumerate(zip(d_full.ti, d_full.k, d_full.j, d_full.i))}
    for n in range(0, d_sub.N, 997):
        q = key_full[(int(d_sub.ti[n]), int(d_sub.k[n]), int(d_sub.j[n]), int(d_sub.i[n]))]
        assert np.array_equal(d_sub.Y[n], d_full.Y[q])
    assert np.all(np.diff(d_sub.ti.astype(np.int64) // d_sub.T_loc) >= 0), "scenario ordering broken"
    assert all((d_sub.sc == s_).sum() == 5000 for s_ in range(4))
    d_a = m.DynData(npz, 5, 0)
    d_b = m.DynData(npz, 5, 0, 0)
    assert np.array_equal(d_a.ti, d_b.ti) and np.array_equal(d_a.Y, d_b.Y) and np.array_equal(d_a.U, d_b.U)
    print("ok  per-scenario subsampling keeps real samples/targets and does not alter the default path")


def test_random_reference_protocol_is_a_partition_and_is_naive():
    """The NAIVE random split must be a clean partition (each sample tested once, no sample in two roles) and must
    actually be leaky in the sense it is meant to measure (some train patches overlap test patches)."""
    d = fresh(5)
    folds = m.make_random_folds(d.N, 5, 0)
    seen = np.concatenate([f["test_idx"] for f in folds])
    assert len(seen) == d.N and len(np.unique(seen)) == d.N
    for f in folds:
        tr, va, te = (set(f[k].tolist()) for k in ("train_idx", "val_idx", "test_idx"))
        assert not (tr & va) and not (tr & te) and not (va & te)
        assert len(tr) + len(va) + len(te) == d.N
    f0 = folds[0]
    j_tr, j_te = set(d.j[f0["train_idx"]].tolist()), set(d.j[f0["test_idx"]].tolist())
    assert len(j_tr & j_te) > 0, "random split should share columns between train and test (that is the point)"
    f1 = m.make_random_folds(d.N, 5, 0)
    assert all(np.array_equal(a["test_idx"], b["test_idx"]) for a, b in zip(folds, f1)), "not reproducible"


def test_separation_sweep_folds():
    """buf = 0 and buf = 2h+1 are the strict design (supports disjoint); a larger buffer is never smaller than asked;
    train_cap never exceeds the cap and the test blocks do not depend on buf or cap."""
    cj = list(range(2, 23))
    strict = m.make_folds(cj, 5, 2, 2)
    assert m.make_folds(cj, 5, 2, 2, buf=5) == strict
    for f in strict:
        sup = lambda cs: {x for c in cs for x in range(c - 2, c + 3)}
        assert not (sup(f["train"]) & sup(f["test"])) and not (sup(f["train"]) & sup(f["val"]))
    for buf in range(1, 7):
        for mode in ("near", "random"):
            fs = m.make_folds(cj, 5, 2, 2, buf=buf, train_cap=3, cap_seed=1, cap_mode=mode)
            assert [f["test"] for f in fs] == [f["test"] for f in strict], "test blocks must not move"
            for f in fs:
                assert len(f["train"]) <= 3
                assert all(min(abs(c - t) for t in f["test"]) >= buf for c in f["train"] + f["val"])
                assert all(min(abs(c - v) for v in f["val"]) >= buf for c in f["train"])
    print("ok  separation sweep folds (buf, train_cap)")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("\nALL LEAKAGE TESTS PASSED")
