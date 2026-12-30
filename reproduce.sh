#!/usr/bin/env bash
# Complete analysis: published spectra -> merged set -> statistics -> figures -> comparison with results/.
# Usage: RAW=/path/to/raw bash reproduce.sh out
# RAW is laid out as described in README.md. About six minutes on 16 cores.
set -euo pipefail
cd "$(dirname "$0")"
raw=$(realpath "$RAW"); out=$1
mkdir -p "$out"/{lib,work,results}; out=$(realpath "$out")
export PYTHONPATH=$PWD OMP_NUM_THREADS=1
lib=$out/lib work=$out/work res=$out/results fam=inputs/entries.parquet
cp results/dwidth.csv results/partition_check.json "$res"/
ln -sfn "$raw" "$lib/raw"

python -m ephdb.build --raw "$raw" --out "$lib" --ids $fam
for s in bee bete bercx; do (cd "$work" && python -m epmech.extract "$s" "$raw"); done
python -m epmech.run --lib "$lib" --work "$work" --out "$work/res"
python -m epmech.analyze --lib "$lib" --raw "$raw" --work "$work" --split $fam --out "$res"
python -m epmech.atomic --lib "$lib" --work "$work" --split $fam --dwidth "$res/dwidth.csv" --out "$res"
python -m epmech.robust --lib "$lib" --work "$work" --split $fam --dwidth "$res/dwidth.csv" --out "$res"
python -m epmech.sensitivity --lib "$lib" --work "$work" --out "$res"
python -m epmech.controls --lib "$lib" --work "$work" --dwidth "$res/dwidth.csv" --out "$res"
python -m epmech.candidates --lib "$lib" --raw "$raw" --results "$res"
python -m epmech.checks --lib "$lib" --work "$work" --results "$res"
python -m epmech.figs --data "$work/fig_data.pkl" --claims "$res/claims.json" --out "$out/figures"
python check_tables.py "$res"
python compare_results.py "$res"
