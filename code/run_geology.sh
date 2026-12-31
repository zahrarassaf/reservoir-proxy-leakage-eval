#!/usr/bin/env bash
# Leave-one-GEOLOGY-out data: N scenarios, each with different well controls AND its own permeability field.
# Usage (Ubuntu/WSL, project folder, with ~/v activated):  bash run_geology.sh [N=12] [sigma=0.5]
set -e
N=${1:-12}; SIG=${2:-0.5}
for f in SPE9.DATA PERMVALUES.DATA TOPSVALUES.DATA SPE9.GRDECL make_spe9_scenarios.py make_spe9_geology.py build_dataset.py; do
  [ -f "$f" ] || { echo "missing $f in $(pwd)"; exit 1; }
done
rm -rf scen_geo
python make_spe9_scenarios.py SPE9.DATA scen_geo "$N" 1
python make_spe9_geology.py PERMVALUES.DATA scen_geo "$SIG" 1
for d in scen_geo/SCEN_*; do
  s=$(basename "$d"); k=${s#SCEN_}
  cp TOPSVALUES.DATA SPE9.GRDECL "$d"/            # PERMVALUES.DATA is already the perturbed one
  echo "== $s"; flow "$d/SPE9_$s.DATA" --output-dir="$d" > "$d/flow.log" 2>&1 || { echo "Flow FAILED for $s, see $d/flow.log"; exit 1; }
  python build_dataset.py "$d/SPE9_$s.DATA" "$d" "g$k.npz" scen_geo/scenarios.json $((10#$k)) 2>&1 | grep -v -i deprecat | grep -v warnings.warn
done
echo "Done: g00.npz ... g$(printf %02d $((N-1))).npz  (check that permx differs between them)"