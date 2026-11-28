"""
Generate SPE9 scenario decks with a NEW WELL LAYOUT (same grid, rock and fluids; different well positions).
Usage:
  python make_spe9_layouts.py <SPE9.DATA> <outdir> <layout> [N=6] [seed=100]
  layout = original | mirror_i | mirror_j | mirror_ij | random
    original  : unchanged SPE9 layout (use seed 0 to regenerate the training set of the standard scenarios)
    mirror_i  : every well i -> 25-i   (injector moves from (24,25) to (1,25))
    mirror_j  : every well j -> 26-j   (injector moves to (24,1))
    mirror_ij : both                    (injector moves to (1,1))
    random    : injector and 25 producers at random distinct cells (producers >= 3 cells from the injector); fixed by `seed`
The operating schedules follow the same recipe as make_spe9_scenarios.py (random injection rate, 3-phase producer rates,
BHP, phase lengths, shut-ins) but with their own seed, so the test layout also gets control histories not used in training.
Layer ranges of the completions are unchanged (injector k 11-15, producers k 2-4).
Writes <outdir>/SCEN_xx/SPE9_SCEN_xx.DATA, <outdir>/scenarios.json and <outdir>/layout.json (well positions).
"""
import sys, os, re, json, random

NX, NY = 24, 25


def block_lines(lines, key):
    """index range (start, end) of the lines belonging to keyword `key` (up to the closing '/')."""
    s = next(i for i, l in enumerate(lines) if l.strip() == key)
    e = next(i for i in range(s + 1, len(lines)) if lines[i].strip() == "/")
    return s, e


def parse_positions(lines):
    s, e = block_lines(lines, "WELSPECS")
    pos = {}
    for l in lines[s + 1:e]:
        t = l.split("--")[0].split()
        if len(t) >= 4 and t[0].startswith("'"):
            pos[t[0].strip("'")] = (int(t[2]), int(t[3]))
    return pos


def new_positions(old, layout, seed):
    if layout == "original":
        return dict(old)
    if layout == "mirror_i":
        return {n: (NX + 1 - i, j) for n, (i, j) in old.items()}
    if layout == "mirror_j":
        return {n: (i, NY + 1 - j) for n, (i, j) in old.items()}
    if layout == "mirror_ij":
        return {n: (NX + 1 - i, NY + 1 - j) for n, (i, j) in old.items()}
    if layout == "random":
        rng = random.Random(seed)
        inj = next(n for n in old if n.startswith("INJE"))
        ii, jj = rng.randint(1, NX), rng.randint(1, NY)
        out, used = {inj: (ii, jj)}, {(ii, jj)}
        for n in old:
            if n == inj:
                continue
            while True:
                c = (rng.randint(1, NX), rng.randint(1, NY))
                if c not in used and max(abs(c[0] - ii), abs(c[1] - jj)) >= 3:
                    used.add(c)
                    out[n] = c
                    break
        return out
    raise SystemExit(f"unknown layout {layout}")


def rewrite(head, pos):
    lines = head.split("\n")
    # WELSPECS: columns name, group, i, j, ...
    s, e = block_lines(lines, "WELSPECS")
    for n in range(s + 1, e):
        t = lines[n].split("--")[0].split()
        if len(t) >= 4 and t[0].startswith("'"):
            name = t[0].strip("'")
            i, j = pos[name]
            lines[n] = "    " + " ".join([t[0], t[1], str(i), str(j)] + t[4:])
    s, e = block_lines(lines, "COMPDAT")
    for n in range(s + 1, e):
        t = lines[n].split("--")[0].split()
        if len(t) >= 5 and t[0].startswith("'"):
            name = t[0].strip("'")
            i, j = pos[name]
            lines[n] = "     " + " ".join([t[0], str(i), str(j)] + t[3:])
    return "\n".join(lines)


def main():
    src, out, layout = sys.argv[1], sys.argv[2], sys.argv[3]
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 100
    rng = random.Random(seed)
    txt = open(src).read()
    head = txt[:txt.index("WCONINJE")]
    assert "'BASIC=4'" in head, "RPTRST 'BASIC=4' not found in deck"
    head = head.replace("'BASIC=4'", "'BASIC=2'")
    assert re.search(r"^GRID\s*$", head, re.M), "GRID section not found"
    head = re.sub(r"^GRID\s*$", "GRID\nINIT", head, count=1, flags=re.M)
    old = parse_positions(head.split("\n"))
    pos = new_positions(old, layout, seed)
    assert len(set(pos.values())) == len(pos), "two wells in the same column"
    head = rewrite(head, pos)
    os.makedirs(out, exist_ok=True)
    json.dump({"layout": layout, "seed": seed, "positions_ij": pos, "original_ij": old},
              open(os.path.join(out, "layout.json"), "w"), indent=1)
    meta = []
    for s in range(N):
        inj = rng.choice([2500, 3500, 5000, 6500, 8000])
        q1, q2, q3 = rng.choice([800, 1200, 1500, 2000]), rng.choice([100, 300, 600]), rng.choice([800, 1200, 1500, 2000])
        bhp = rng.choice([800, 1000, 1500])
        t1, t2 = rng.choice([20, 30, 40]), rng.choice([4, 6, 10])
        shut = sorted(rng.sample(range(2, 27), rng.randint(0, 5)))
        sched = ["WCONINJE", f"  'INJE1' 'WATER' 'OPEN' 'RATE' {inj} 1* 4000 /", "/", "",
                 "WCONPROD", f"  'PRODU*' 'OPEN' 'ORAT' {q1} 4* {bhp} /", "/"]
        if shut:
            sched += ["", "WELOPEN"] + [f"  'PRODU{k}' 'SHUT' /" for k in shut] + ["/"]
        t3 = 90 - t1 - t2
        sched += ["", f"TSTEP\n{t1}*10 /", "", "WCONPROD", f"  'PRODU*' 'OPEN' 'ORAT' {q2} 4* {bhp} /", "/"]
        if shut:
            sched += ["WELOPEN"] + [f"  'PRODU{k}' 'SHUT' /" for k in shut] + ["/"]
        sched += ["", f"TSTEP\n{t2}*10 /", "", "WCONPROD", f"  'PRODU*' 'OPEN' 'ORAT' {q3} 4* {bhp} /", "/"]
        if shut:
            sched += ["WELOPEN"] + [f"  'PRODU{k}' 'SHUT' /" for k in shut] + ["/"]
        sched += ["", f"TSTEP\n{t3}*10 /", "", "END", ""]
        d = os.path.join(out, f"SCEN_{s:02d}")
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, f"SPE9_SCEN_{s:02d}.DATA"), "w").write(head + "\n".join(sched))
        meta.append(dict(scenario=s, inj_rate=inj, prod_rates=[q1, q2, q3], phase_steps=[t1, t2, t3],
                         bhp_min=bhp, shut_in=shut))
    json.dump(meta, open(os.path.join(out, "scenarios.json"), "w"), indent=1)
    inj = next(n for n in pos if n.startswith("INJE"))
    print(f"layout {layout}: injector {old[inj]} -> {pos[inj]}; {N} decks in {out}")


if __name__ == "__main__":
    main()
