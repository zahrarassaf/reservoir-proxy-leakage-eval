#!/usr/bin/env bash
# Usage (Ubuntu, project data folder, venv ~/v active):  bash run_layouts.sh <layout> [N=6] [seed=100]
#   layout = mirror_ij | mirror_i | mirror_j | random
# Needs in the current folder: SPE9.DATA PERMVALUES.DATA TOPSVALUES.DATA SPE9.GRDECL build_dataset.py make_spe9_layouts.py
# Output: lay_<layout>/SCEN_xx/...  and  lay_<layout>_NN.npz  (one npz per scenario, WITH `ctrl`)
set -e
L=${1:?layout}; N=${2:-6}; SEED=${3:-100}
for f in SPE9.DATA PERMVALUES.DATA TOPSVALUES.DATA SPE9.GRDECL make_spe9_layouts.py build_dataset.py; do
  [ -f "$f" ] || { echo "missing $f in $(pwd)"; exit 1; }
done
D=lay_$L
rm -rf "$D"
python make_spe9_layouts.py SPE9.DATA "$D" "$L" "$N" "$SEED"
for d in "$D"/SCEN_*; do
  s=$(basename "$d"); k=${s#SCEN_}
  cp PERMVALUES.DATA TOPSVALUES.DATA SPE9.GRDECL "$d"/
  echo "== $L $s"
  # Flow output goes to the Linux disk (/tmp): writing ~90 restart files to /mnt/c from WSL is ~10x slower
  O=/tmp/flow_$D/$s; rm -rf "$O"; mkdir -p "$O"
  start=$(date +%s.%N)
  flow "$d/SPE9_$s.DATA" --output-dir="$O" > "$d/flow.log" 2>&1 || { echo "Flow FAILED for $s, see $d/flow.log"; continue; }
  end=$(date +%s.%N); awk -v a="$start" -v b="$end" 'BEGIN{printf "   flow wall time: %.1f s\n", b-a}'
  grep -m1 -E "Simulation time" "$d/flow.log" || true
  # 5 arguments: controls (ctrl channel) are written into the npz
  python build_dataset.py "$d/SPE9_$s.DATA" "$O" "${D}_$k.npz" "$D/scenarios.json" "$((10#$k))" 2>&1 | grep -v -i deprecat | grep -v warnings.warn
done
ls -la ${D}_*.npz
