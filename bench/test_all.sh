#!/bin/bash
#SBATCH -C sirocco
#SBATCH --job-name=semproxy_test_all
#SBATCH --output=logs/test_all_%j.log
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --exclusive
#
# Tests and measures every feature asked in TP1, TP2 and TP3 on S, M and L.
#
#   sbatch bench/test_all.sh
#   QUICK=1 sbatch bench/test_all.sh              small meshes, 1 rep: checks that everything runs
#   ONLY='ppm|q8' REPS=5 sbatch bench/test_all.sh  regex on "case:size"
#   BIN=build/bin/semproxy bash bench/test_all.sh  binary already built, no module, no build
#
# Variables: SIZES="S=40 M=70 L=100"  REPS=3  TIMEMAX=1.5  SNAP=50
#            ANALYSE="S"  (sizes whose outputs go through the Python analyses)
#            PYTHON=python3 (else .venv/ or ~/venv/ if they have numpy)  KEEP=0 (1 = keep every raw output in $TMPDIR)

QUICK=${QUICK:-0}
if [ "${QUICK}" = 1 ]; then
    SIZES=${SIZES:-"S=12 M=16 L=20"}; REPS=${REPS:-1}; TIMEMAX=${TIMEMAX:-0.3}; SNAP=${SNAP:-10}
fi
SIZES=${SIZES:-"S=40 M=70 L=100"}
REPS=${REPS:-3}
TIMEMAX=${TIMEMAX:-1.5}
SNAP=${SNAP:-50}
ANALYSE=${ANALYSE:-S}
ONLY=${ONLY:-}
PYTHON=${PYTHON:-python3}
KEEP=${KEEP:-0}

SRC_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
JOB=${SLURM_JOB_ID:-local_$(date +%H%M%S)}
RES=${SRC_DIR}/results/test_all_${JOB}
OUT=${TMPDIR:-/tmp}/test_all_${JOB}
mkdir -p "${RES}/metrics" "${RES}/logs" "${RES}/analysis" "${OUT}" "${SRC_DIR}/logs"

# ---------------------------------------------------------------- build
if [ -z "${BIN:-}" ]; then
    set -e
    module purge
    module load cmake/4.1.3
    module load gcc-toolchain/12.5.0
    module load git
    module load cuda-toolkit/12.9.1

    WORK_DIR=${TMPDIR:-/tmp}/semproxy_test_${JOB}
    cd "${SRC_DIR}"
    git submodule update --init --recursive
    rm -rf "${WORK_DIR}" && mkdir -p "${WORK_DIR}"
    tar -C "${SRC_DIR}" \
        --exclude=./build --exclude=./snapshots --exclude=./sismos \
        --exclude=./metrics --exclude=./logs --exclude=./bench_results \
        --exclude=./results --exclude='./bench_out_*' \
        -cf - . | tar -C "${WORK_DIR}" -xf -
    mkdir -p "${WORK_DIR}/build" && cd "${WORK_DIR}/build"

    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)
    GPU_CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' ' || true)
    if [ -z "${KOKKOS_ARCH:-}" ]; then
        case "${GPU_CC}" in
            6.0) KOKKOS_ARCH=PASCAL60 ;; 6.1) KOKKOS_ARCH=PASCAL61 ;;
            7.0) KOKKOS_ARCH=VOLTA70 ;;  7.5) KOKKOS_ARCH=TURING75 ;;
            8.0) KOKKOS_ARCH=AMPERE80 ;; 8.6) KOKKOS_ARCH=AMPERE86 ;;
            8.9) KOKKOS_ARCH=ADA89 ;;    9.0) KOKKOS_ARCH=HOPPER90 ;;
            *)   KOKKOS_ARCH=VOLTA70
                 echo "ATTENTION : GPU non détecté (compute_cap='${GPU_CC}'), VOLTA70 par défaut" ;;
        esac
    fi
    echo "Noeud : $(hostname)   GPU : ${GPU_NAME:-aucun}   -> -DKokkos_ARCH_${KOKKOS_ARCH}=ON"
    cmake .. -DCMAKE_BUILD_TYPE=Release -DUSE_KOKKOS=ON -DENABLE_CUDA=ON -DUSE_VECTOR=OFF -DKokkos_ARCH_${KOKKOS_ARCH}=ON
    make -j "${SLURM_CPUS_PER_TASK:-4}"

    mkdir -p "${WORK_DIR}/cudalib"
    ln -sf /usr/lib64/libcuda.so.1 "${WORK_DIR}/cudalib/libcuda.so.1"
    export LD_LIBRARY_PATH=${WORK_DIR}/cudalib:${LD_LIBRARY_PATH:-}
    BIN=${WORK_DIR}/build/bin/semproxy
    set +e
fi
BIN=$(realpath "${BIN}")
[ -x "${BIN}" ] || { echo "${BIN} introuvable"; exit 1; }

{
    echo "date      : $(date -Iseconds)"
    echo "hostname  : $(hostname)"
    echo "gpu       : $(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null | head -n 1)"
    echo "commit    : $(git -C "${SRC_DIR}" rev-parse --short HEAD 2>/dev/null)"
    echo "sizes     : ${SIZES}   reps : ${REPS}   timemax : ${TIMEMAX}   snap : ${SNAP}"
    echo "binary    : ${BIN}"
    echo "outputs   : ${OUT} (local)   results : ${RES}"
} | tee "${RES}/env.txt"

# ---------------------------------------------------------------- inputs
RCV=${RES}/receivers.txt
printf '1210 1010 1010\n1410 1010 1010\n1610 1010 1010\n1810 1010 1010\n1010 1410 1010\n600 600 600\n' > "${RCV}"
RCV_NEAR=${RES}/receivers_near.txt
printf '1210 1010 1010\n1010 1210 1010\n' > "${RCV_NEAR}"

declare -A NE
for kv in ${SIZES}; do NE[${kv%%=*}]=${kv#*=}; done
SIZE_NAMES=$(for kv in ${SIZES}; do echo -n "${kv%%=*} "; done)
declare -A RANGE

# name | files that must exist after the run | options
CASES=(
"tp1_base||"
"tp1_snapshots|snapshots/nodes.bin snapshots/snapshot_00000.bin snapshots/snapshots_meta.json|--snapshots"
"tp1_snapshots_fsync|snapshots/snapshot_00000.bin|--snapshots --snap-fsync"
"tp1_sismos|sismos/sismos.bin sismos/sismos_meta.json|--receivers-file ${RCV}"
"tp1_adhoc|snapshots/snapshot_00000.bin sismos/sismos.bin|--snapshots --receivers-file ${RCV}"

"tp2_stats|stats/pnMaxs_field.bin stats/pnMins_field.bin stats/pnMeans_field.bin stats/pnMedians_field.bin|--stats"
"tp2_insitu_gpu|insitu/insitu_snapshot_stats.csv insitu/insitu_sismo_stats.csv|--insitu-stats --insitu-where gpu --receivers-file ${RCV}"
"tp2_insitu_host|insitu/insitu_snapshot_stats.csv|--insitu-stats --insitu-where host --receivers-file ${RCV}"
"tp2_insitu_every_step|insitu/insitu_snapshot_stats.csv|--insitu-stats --insitu-interval 1 --receivers-file ${RCV}"
"tp2_pod|insitu/insitu_pod.json|--insitu-pod-rank 16"
"tp2_maps|insitu/insitu_map_maxabs.bin insitu/insitu_map_tfirst.bin insitu/insitu_map_tpeak.bin|--insitu-maps"
"tp2_kmeans|insitu/insitu_kmeans.json insitu/insitu_kmeans_labels.bin|--insitu-kmeans 3"
"tp2_sismo_svd|insitu/insitu_sismo_svd.json|--insitu-sismo-svd --receivers-file ${RCV}"
"tp2_var_compare|insitu/insitu_variance_compare.csv|--insitu-var-compare --insitu-var-offsets 0,1e3,1e5"
"tp2_slice_z|slices/slice_00000.bin slices/slice_meta.json|--slice --slice-axis z"
"tp2_slice_x|slices/slice_00000.bin|--slice --slice-axis x"
"tp2_slice_y|slices/slice_00000.bin|--slice --slice-axis y --slice-coord 600"
"tp2_compare|snapshots/snapshot_00000.bin insitu/insitu_snapshot_stats.csv stats/pnMaxs_field.bin slices/slice_00000.bin|--snapshots --receivers-file ${RCV} --stats --insitu-stats --insitu-maps --insitu-kmeans 3 --insitu-sismo-svd --slice"

"tp3_ppm_p3|ppm/ppm_00000.ppm|--ppm --ppm_interval ${SNAP} --ppm-format P3"
"tp3_ppm_p6|ppm/ppm_00000.ppm|--ppm --ppm_interval ${SNAP} --ppm-format P6"
"tp3_f16|compressed/snapshot_00000.f16 compressed/compress_meta.json|--compress f16"
"tp3_q8|compressed/snapshot_00000.q8|--compress q8"
"tp3_q16|compressed/snapshot_00000.q16|--compress q16"
"tp3_q8_global|compressed/snapshot_00000.q8|--compress q8 --compress-bounds global"
"tp3_q16_global|compressed/snapshot_00000.q16|--compress q16 --compress-bounds global"
"tp3_q8_rle|compressed/snapshot_00000.q8.rle|--compress q8 --compress-rle"
"tp3_q16_rle|compressed/snapshot_00000.q16.rle|--compress q16 --compress-rle"
"tp3_q8_delta_rle||--compress q8 --compress-bounds global --compress-range @RANGE@ --compress-rle --compress-delta time"
"tp3_q16_delta_rle||--compress q16 --compress-bounds global --compress-range @RANGE@ --compress-rle --compress-delta time"
"tp3_pilot_roi|pilot/pilot_steps.csv pilot/pilot_meta.json pilot/roi_00000.bin|--pilot-roi --receivers-file ${RCV}"
"tp3_pilot_events|pilot/pilot_events.csv|--pilot-events --receivers-file ${RCV}"
"tp3_pilot_stop_receivers|pilot/pilot_meta.json|--pilot-stop receivers --pilot-stop-delay 50 --receivers-file ${RCV_NEAR}"
"tp3_pilot_stop_energy|pilot/pilot_meta.json|--pilot-stop energy --pilot-stop-rel 0.05 --receivers-file ${RCV}"
"tp3_pilot_all|pilot/roi_00000.bin pilot/pilot_events.csv|--pilot-roi --pilot-events --receivers-file ${RCV}"
)

# options the program must refuse (checked once, on the smallest size)
INVALID=(
"--snapshots --snap-interval 0"
"--print-interval -1"
"--slice --slice-axis w"
"--insitu-where tpu --insitu-stats"
"--insitu-kmeans 9"
"--compress q12"
"--compress q8 --compress-bounds median"
"--compress q8 --compress-rle --compress-delta space"
"--pilot-stop forever"
"--pilot-roi --pilot-jump 1"
)

SUMMARY=${RES}/summary.tsv
echo -e "case\tsize\trep\tstatus\twall_s\tdetail" > "${SUMMARY}"
NPASS=0; NFAIL=0

elapsed() {  # seconds since $1 (date +%s.%N); bc is not installed on the nodes
    awk -v a="$1" -v b="$(date +%s.%N)" 'BEGIN { printf "%.3f", b - a }'
}

record() {  # record <case> <size> <rep> <PASS|FAIL> <wall> <detail>
    echo -e "$1\t$2\t$3\t$4\t$5\t$6" >> "${SUMMARY}"
    if [ "$4" = PASS ]; then NPASS=$((NPASS + 1)); else NFAIL=$((NFAIL + 1)); fi
    printf '%-28s %-2s r%-2s %-4s %8ss  %s\n' "$1" "$2" "$3" "$4" "$5" "$6"
}

metric() {  # metric <json> <key>
    "${PYTHON}" -c "import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], ''))" "$1" "$2" 2>/dev/null
}

run_case() {  # run_case <case> <size> <rep> <expected files> <options>
    local name=$1 size=$2 rep=$3 expect=$4 opts=$5
    local n=${NE[${size}]} dir=${OUT}/${name}/${size}/r${rep}
    local tag=${name}__${size}__r${rep}
    local json=${RES}/metrics/${tag}.json log=${RES}/logs/${tag}.log
    opts=${opts//@RANGE@/${RANGE[${size}]:-2.5}}
    rm -rf "${dir}" && mkdir -p "${dir}" && cd "${dir}"
    local t0=$(date +%s.%N)
    # shellcheck disable=SC2086
    "${BIN}" --ex "${n}" --ey "${n}" --ez "${n}" --timemax "${TIMEMAX}" \
        --snap-interval "${SNAP}" --print-interval 0 \
        --metrics-file "${json}" --metrics-csv "${RES}/all.csv" \
        --run-label "${name}:${size}" ${opts} > "${log}" 2>&1
    local rc=$?
    local wall=$(elapsed "${t0}")
    local missing=""
    for f in ${expect}; do [ -s "${f}" ] || missing="${missing} ${f}"; done
    if [ ${rc} -ne 0 ]; then
        record "${name}" "${size}" "${rep}" FAIL "${wall}" "exit ${rc}, see logs/${tag}.log"
    elif [ ! -s "${json}" ]; then
        record "${name}" "${size}" "${rep}" FAIL "${wall}" "no metrics"
    elif [ -n "${missing}" ]; then
        record "${name}" "${size}" "${rep}" FAIL "${wall}" "missing:${missing}"
    else
        local detail=""
        case "${name}" in
            tp3_pilot_stop_receivers)
                local done=$(metric "${json}" iterations_done) all=$(metric "${json}" iterations)
                if [ -n "${done}" ] && [ "${done}" -lt "${all}" ]; then detail="stopped at ${done}/${all}"
                else record "${name}" "${size}" "${rep}" FAIL "${wall}" "no early stop (${done}/${all})"; return; fi ;;
            tp3_pilot_stop_energy)
                detail="iterations_done=$(metric "${json}" iterations_done)/$(metric "${json}" iterations)" ;;
            tp3_*q8*|tp3_*q16*|tp3_f16)
                detail="ratio=$(metric "${json}" compress_ratio)" ;;
            tp3_pilot_roi|tp3_pilot_all)
                detail="roi_ratio=$(metric "${json}" pilot_roi_ratio)" ;;
            tp3_ppm_*)
                detail="$(metric "${json}" ppm_files) images, $(metric "${json}" ppm_bytes) bytes" ;;
        esac
        record "${name}" "${size}" "${rep}" PASS "${wall}" "${detail}"
    fi
    if [ "${KEEP}" != 1 ] && { [ "${rep}" != 1 ] || [[ " ${ANALYSE} " != *" ${size} "* ]]; }; then
        cd "${OUT}" && rm -rf "${dir}"
    fi
}

set_range() {  # fixed bounds for the time differences: max|p| over the run, +5 %
    local csv=${OUT}/tp2_insitu_gpu/$1/r1/insitu/insitu_snapshot_stats.csv
    [ -s "${csv}" ] || return
    RANGE[$1]=$("${PYTHON}" -c "
import csv,sys
r=list(csv.DictReader(open(sys.argv[1])))
print(1.05*max(float(x['max_abs']) for x in r))" "${csv}" 2>/dev/null)
    echo "compress-range ${1} = ${RANGE[$1]}"
}

# ---------------------------------------------------------------- warm-up
mkdir -p "${OUT}/warmup" && cd "${OUT}/warmup"
"${BIN}" --ex 12 --ey 12 --ez 12 --timemax 0.05 --print-interval 0 > /dev/null 2>&1

# ---------------------------------------------------------------- invalid options
if [ -z "${ONLY}" ] || [[ "invalid" =~ ${ONLY} ]]; then
    i=0
    for opts in "${INVALID[@]}"; do
        i=$((i + 1))
        cd "${OUT}" && mkdir -p invalid && cd invalid
        # shellcheck disable=SC2086
        ( "${BIN}" --ex 12 --ey 12 --ez 12 --timemax 0.01 --print-interval 0 ${opts}; rc=$?; exit ${rc} ) \
            > "${RES}/logs/invalid_${i}.log" 2>&1
        if [ $? -ne 0 ]; then record "invalid_${i}" "-" "-" PASS 0 "refused: ${opts}"
        else record "invalid_${i}" "-" "-" FAIL 0 "accepted: ${opts}"; fi
    done
fi

# ---------------------------------------------------------------- campaign
# repetitions interleaved: every case and size once, then a second time, ...
for rep in $(seq 1 "${REPS}"); do
    for size in ${SIZE_NAMES}; do
        for c in "${CASES[@]}"; do
            name=${c%%|*}; rest=${c#*|}; expect=${rest%%|*}; opts=${rest#*|}
            [ -n "${ONLY}" ] && ! [[ "${name}:${size}" =~ ${ONLY} ]] && continue
            run_case "${name}" "${size}" "${rep}" "${expect}" "${opts}"
            [ "${name}" = tp2_insitu_gpu ] && [ "${rep}" = 1 ] && set_range "${size}"
        done
    done
done

# ---------------------------------------------------------------- post-processing
for p in "${PYTHON}" "${SRC_DIR}/.venv/bin/python" "${SRC_DIR}/venv/bin/python" "${HOME}/venv/bin/python" "${HOME}/.venv/bin/python"; do
    if [ -x "$(command -v "${p}")" ] && "${p}" -c "import numpy, matplotlib" 2>/dev/null; then PYTHON=${p}; break; fi
done
if "${PYTHON}" -c "import numpy, matplotlib" 2>/dev/null; then
    echo "Python : ${PYTHON}"
else
    echo "ATTENTION : aucun python avec numpy/matplotlib (PYTHON=${PYTHON}), analyses Python sautées."
    echo "            Créer un venv : python3 -m venv ~/venv && ~/venv/bin/pip install -r requirements.txt"
    ANALYSE=""
fi

py() {  # py <label> <size> <script> <args...>: runs and times one analysis script
    local label=$1 size=$2; shift 2
    local log=${RES}/logs/py_${label}__${size}.log
    local t0=$(date +%s.%N)
    "${PYTHON}" "$@" > "${log}" 2>&1
    local rc=$?
    local wall=$(elapsed "${t0}")
    if [ ${rc} -eq 0 ]; then record "py_${label}" "${size}" 1 PASS "${wall}" ""
    else record "py_${label}" "${size}" 1 FAIL "${wall}" "see logs/py_${label}__${size}.log"; fi
}

A=${SRC_DIR}/analysis
for size in ${ANALYSE}; do
    [ -n "${NE[${size}]:-}" ] || continue
    R=${OUT}; D=${RES}/analysis/${size}; mkdir -p "${D}"
    SNAPS=${R}/tp1_adhoc/${size}/r1/snapshots
    SISMOS=${R}/tp1_adhoc/${size}/r1/sismos
    CMP=${R}/tp2_compare/${size}/r1

    if [ -d "${SNAPS}" ]; then
        # TP1/TP2 ad-hoc analyses: read + analysis time of the post-processing
        py adhoc_histograms "${size}" "${A}/adhoc_histograms.py" --snap-dir "${SNAPS}" --sismo-dir "${SISMOS}" --out "${D}/adhoc"
        py adhoc_sismos     "${size}" "${A}/adhoc_sismos.py" --sismo-dir "${SISMOS}" --out "${D}/adhoc"
        py adhoc_variance   "${size}" "${A}/adhoc_variance.py" --snap-dir "${SNAPS}" --sismo-dir "${SISMOS}" --out "${D}/adhoc"
        py adhoc_ml         "${size}" "${A}/adhoc_ml.py" --snap-dir "${SNAPS}" --sismo-dir "${SISMOS}" --out "${D}/adhoc"
        py adhoc_slices     "${size}" "${A}/adhoc_slices.py" --snap-dir "${SNAPS}" --slice-dir "${R}/tp2_slice_z/${size}/r1/slices" --out "${D}/adhoc"
    fi
    if [ -d "${CMP}/snapshots" ]; then
        # TP2 ad-hoc vs in-situ on the same run
        py adhoc_histograms_cmp "${size}" "${A}/adhoc_histograms.py" --snap-dir "${CMP}/snapshots" --sismo-dir "${CMP}/sismos" --out "${D}/compare_adhoc"
        py compare_insitu "${size}" "${A}/compare_insitu.py" --insitu-dir "${CMP}/insitu" --adhoc-dir "${D}/compare_adhoc" --snap-dir "${CMP}/snapshots" --out "${D}/compare_insitu"
        py compare_stats  "${size}" "${A}/compare_stats.py" --snap-dir "${CMP}/snapshots" --stats-dir "${CMP}/stats" --out "${D}/compare_stats"
    fi
    VC=${R}/tp2_var_compare/${size}/r1/insitu
    [ -d "${VC}" ] && [ -d "${D}/adhoc" ] && \
        py plot_variance "${size}" "${A}/plot_variance_compare.py" --adhoc "${D}/adhoc/variance_compare_snapshots.csv" \
            --insitu "${VC}/insitu_variance_compare.csv" --out "${D}/variance"

    # TP3 compression: every compressed run has the same interval as tp1_adhoc
    if [ -d "${SNAPS}" ]; then
        dirs=""
        for c in f16 q8 q16 q8_global q16_global q8_rle q16_rle q8_delta_rle q16_delta_rle; do
            d=${R}/tp3_${c}/${size}/r1/compressed
            [ -d "${d}" ] || continue
            ln -sfn "${d}" "${D}/c_${c}"
            dirs="${dirs} ${D}/c_${c}"
        done
        if [ -n "${dirs}" ]; then
            py compress_io_q8 "${size}" "${A}/compress_io.py" "${D}/c_q8" --out "${D}/rec_q8" --nodes "${SNAPS}"
            py compress_io_q8_rle "${size}" "${A}/compress_io.py" "${D}/c_q8_rle" --out "${D}/rec_q8_rle" --nodes "${SNAPS}"
            if cmp -s "${D}/rec_q8/snapshot_00000.bin" "${D}/rec_q8_rle/snapshot_00000.bin" 2>/dev/null; then
                record rle_lossless "${size}" 1 PASS 0 "q8 and q8+RLE decode to the same bytes"
            else
                record rle_lossless "${size}" 1 FAIL 0 "q8 and q8+RLE decode differently"
            fi
            # shellcheck disable=SC2086
            py compress_error "${size}" "${A}/compress_error.py" --snap-dir "${SNAPS}" --compressed ${dirs} --out "${D}/compress_error"
            py compress_tp2   "${size}" "${A}/compress_tp2.py" --snap-dir "${SNAPS}" --bits 4 8 12 16 --out "${D}/compress_tp2"
            py compress_ratio "${size}" "${A}/compress_ratio.py" "${D}/c_q8_rle" "${D}/c_q16_rle" "${D}/c_q8_delta_rle" --out "${D}/compress_ratio"
            py compress_table "${size}" "${A}/compress_table.py" "${RES}"/metrics/tp3_*__"${size}"__r1.json \
                --error "${D}/compress_error/compress_error.json" --out "${D}/compress_table"
        fi
    fi

    # TP3 steered outputs, compared with the full snapshots of tp1_adhoc
    P=${R}/tp3_pilot_all/${size}/r1/pilot
    [ -d "${P}" ] && py pilot_analysis "${size}" "${A}/pilot_analysis.py" "${P}" --snapshots "${SNAPS}" --out "${D}/pilot"

    # a few images kept for the report
    for f in p3 p6; do
        img=$(ls "${R}/tp3_ppm_${f}/${size}/r1/ppm/"*.ppm 2>/dev/null | sed -n '3p')
        [ -n "${img}" ] && cp "${img}" "${D}/ppm_${f}_$(basename "${img}")"
    done
done

# ---------------------------------------------------------------- report
"${PYTHON}" - "${RES}" <<'EOF'
import glob, json, os, statistics, sys
res = sys.argv[1]
runs = {}
for p in glob.glob(os.path.join(res, "metrics", "*.json")):
    case, size, _ = os.path.basename(p)[:-5].split("__")
    try:
        runs.setdefault((case, size), []).append(json.load(open(p)))
    except Exception:
        pass
keys = ["t_run_s", "t_compute_s", "t_receivers_s", "t_io_s", "t_copies_s", "t_analysis_s", "t_other_s", "total_bytes"]
def mean(v): return statistics.mean(v) if v else float("nan")
def std(v): return statistics.stdev(v) if len(v) > 1 else 0.0
sizes = sorted({s for _, s in runs}, key=lambda s: runs[("tp1_base", s)][0]["nodes"] if ("tp1_base", s) in runs else 0)
lines = ["# Test campaign: mean of the repetitions\n",
         "Overhead = (t_run_s - t_run_s of tp1_base) / t_run_s of tp1_base, same size.\n"]
for s in sizes:
    base = mean([m["t_run_s"] for m in runs.get(("tp1_base", s), [])])
    lines += [f"\n## {s} ({runs[next(k for k in runs if k[1] == s)][0]['nodes']} nodes)\n",
              "| case | reps | t_run_s | std | overhead % | t_compute_s | t_io_s | t_copies_s | t_analysis_s | t_other_s | written MB |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (c, ss), ms in sorted(runs.items()):
        if ss != s: continue
        tr = [m["t_run_s"] for m in ms]
        written = mean([m.get("total_bytes", 0) + m.get("compress_stored_bytes", 0) + m.get("ppm_bytes", 0)
                        + m.get("pilot_roi_bytes", 0) + m.get("pilot_event_bytes", 0) + m.get("stats_bytes", 0)
                        for m in ms]) / 1e6
        ov = 100 * (mean(tr) - base) / base if base == base and base > 0 else float("nan")
        row = [c, len(ms), f"{mean(tr):.3f}", f"{std(tr):.3f}", f"{ov:+.1f}"]
        row += [f"{mean([m.get(k, 0) for m in ms]):.3f}" for k in keys[1:2] + keys[3:7]]
        row += [f"{written:.1f}"]
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
open(os.path.join(res, "summary.md"), "w").write("\n".join(lines) + "\n")
print("-> " + os.path.join(res, "summary.md"))
EOF

echo
echo "PASS : ${NPASS}   FAIL : ${NFAIL}"
grep -P '\tFAIL\t' "${SUMMARY}" | cut -f1-3,6
echo "Résultats : ${RES} (summary.tsv, summary.md, all.csv, metrics/, logs/, analysis/)"
[ "${KEEP}" = 1 ] || rm -rf "${OUT}"
[ "${NFAIL}" -eq 0 ]
