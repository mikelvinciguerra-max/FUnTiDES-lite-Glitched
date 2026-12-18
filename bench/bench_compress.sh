#!/bin/bash
#SBATCH --job-name=semproxy_compress
#SBATCH --output=logs/semproxy_compress_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -C sirocco
#SBATCH --exclusive
#
# Combinaisons de compression sur une taille de maillage, puis tableau, erreur
# et taux du RLE au cours du temps. Le binaire doit être compilé (voir README).
# Les snapshots float32 (--snapshots) sont gardés comme référence pour l'erreur
# et pour le débit d'écriture.
#
#   EX=70 sbatch bench/bench_compress.sh
#   EX=40 BIN=build/bin/semproxy bash bench/bench_compress.sh
#
# RANGE : bornes globales fixes [-R, R] pour la différence temporelle, à prendre
# sur max|p| d'un run pilote (colonne max_abs de --insitu-stats, ou snapshots).
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
EX=${EX:-70}
TIMEMAX=${TIMEMAX:-1.5}
SNAP=${SNAP:-20}
RANGE=${RANGE:-2.5}
BIN=${BIN:-${ROOT}/build/bin/semproxy}
OUT=${OUT:-${ROOT}/bench_results/compress_${SLURM_JOB_ID:-local}}
mkdir -p "${OUT}" "${ROOT}/logs"
[ -x "${BIN}" ] || { echo "${BIN} introuvable : compiler d'abord"; exit 1; }
cd "${OUT}"

COMMON="--ex ${EX} --ey ${EX} --ez ${EX} --timemax ${TIMEMAX} --snap-interval ${SNAP} --print-interval 0"
run() {  # run <cas> <options de compression>
  name=$1; shift
  echo "== ${name} : $*"
  ${BIN} ${COMMON} --snapshots --snap-folder "snap_${name}" --compress-folder "c_${name}" \
      --metrics-file "${name}.json" --run-label "${name}" "$@" > "${name}.log" 2>&1
  grep "Compression" "${name}.log"
  if [ -d snapshots_ref ]; then rm -rf "snap_${name}"; else mv "snap_${name}" snapshots_ref; fi
}

run f16        --compress f16
run q16        --compress q16
run q8         --compress q8
run q8_rle     --compress q8 --compress-rle
run q8_delta   --compress q8 --compress-rle --compress-bounds global --compress-range "${RANGE}" --compress-delta time

python3 "${ROOT}/analysis/compress_error.py" --snap-dir snapshots_ref \
    --compressed c_f16 c_q16 c_q8 c_q8_rle c_q8_delta --out error
python3 "${ROOT}/analysis/compress_table.py" ./*.json --error error/compress_error.json --out table
python3 "${ROOT}/analysis/compress_ratio.py" c_q8_rle c_q8_delta --out ratio
echo "Résultats dans ${OUT}"
