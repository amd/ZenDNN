#!/bin/bash
set -euo pipefail

# ===========================================================================
# Matmul / BMM / Group Matmul Benchmark Runner
#
# Usage:
#   ./run_matmul_benchmark_sweep.sh [options]
#
# Options:
#   --op <matmul|bmm|grp_matmul>  Operator (default: matmul)
#   -a, --algo <N>[,N,...]        Algo number(s) to benchmark (required for matmul/bmm)
#                                 Comma-separated or repeated: -a 1,3 or -a 1 -a 3
#                                   1  = AOCL DLP Blocked
#                                   2  = OneDNN Blocked
#                                   3  = Native BRGEMM Blocked
#                                   4  = AOCL DLP
#                                   5  = OneDNN
#                                   6  = Native BRGEMM
#   -v, --ver <N>[,N,...]         Group matmul selector(s) (for grp_matmul)
#                                   0  = Auto (selects V1, V2, or V3 based on shape)
#                                   1  = Sequential (experts serial, all threads per GEMM)
#                                   2  = Flat CCD adaptive tile (hybrid M/N, framework-safe)
#                                   3  = Flat CCD N-tile (no nested OMP, framework-safe)
#                                   4  = W8A8 fused-MoE fast path (AUTO fallback)
#                                   5  = Per-expert (1 thread per expert, parallel-for)
#                                   6  = Multilevel CCD-aware (nested OMP)
#   -i, --input <file|shortcut>   Input file or shortcut (default: bf16)
#   -t, --threads <N[,N,...]>     OMP thread/core count(s). Comma-separated
#                                 values sweep cores, e.g. -t 32,64,128
#                                 (default: all cores)
#   -o, --outdir <dir>            Output directory (default: build/)
#   -C, --cache-mode <m[,m,...]>  Cache mode(s): hot, cold, warm. Comma-separated
#                                 values sweep modes, e.g. -C hot,cold
#                                 (default: benchdnn default = hot)
#   -m, --m-sweep <M[:M:...]>     In-binary M sweep (colon-separated), e.g. -m 1:128:512.
#                                 Forwarded as --sweep=true --m_sweep=... (matmul/bmm only)
#   -d, --dtype-sweep <list|all>  In-binary dtype sweep (comma-separated names or 'all'),
#                                 e.g. -d all. Forwarded as --sweep=true --dtype_sweep=...
#                                 (matmul/bmm only)
#   --keep-duplicates             Forwarded as --sweep_dedup=false. Keep every expanded
#                                 row (do not collapse identical DistilBERT/BERT shapes,
#                                 or catalog dtypes that reduce to the same config).
#   --weights-prepack <true|false> Forwarded as --weights_prepack=... (matmul): prepack
#                                 constant weights into BenchDNN-owned buffers (benchdnn
#                                 default true), or pass raw weights
#   -p, --perf [profile]          External perf stat (matmul/bmm only);
#                                 profile: cache (default), tlb, stalls, core
#   -P, --perf-internal [profile] Internal perf counters (matmul/bmm only);
#                                 profile: cache (default), tlb, stalls, mem, core
#   -h, --help                    Show this help
#
# CPUs: the first N CPUs this process may run on (its affinity mask, so a
# container's or pod's cpuset is honored), bound with numactl or taskset.
# numactl also allocates memory on the NUMA node of the CPU that touches it
# (--localalloc), so a run does not read its operands across sockets, where
# the memory policy is allowed (not in a container that denies it).
# libgomp threads are pinned with OMP_PROC_BIND=close OMP_PLACES=cores unless
# libiomp5 is preloaded (KMP_AFFINITY) or the caller set them. The run
# environment is written to <outdir>/run_env_<time>_<N>c.txt per core count.
#
# Environment: BENCHDNN_BIN (binary, default build/benchdnn/benchdnn),
# JEMALLOC_LIB / IOMP_LIB (preloaded when present; set empty to skip).
#
# Input files whose rows start with a model name (Model,M,K,N) run with
# --input_model_file; other files with --input_file.
#
# Input shortcuts (matmul):
#   llm              -> benchmark_sweep/llm_matmul_shapes.txt (with -m / -d)
#   non_llm          -> benchmark_sweep/non_llm_matmul_shapes.txt
#   vision           -> benchmark_sweep/prefill_vision_kn_shapes.txt
#   hf               -> pytorch_hugging_face_matmul.txt (model file)
#   timm             -> pytorch_timm_matmul.txt (model file)
#   torchbench       -> pytorch_torchbench_matmul.txt (model file)
#   bf16             -> benchmark_sweep/bf16_generative_models_eval.txt
#   fp32             -> benchmark_sweep/fp32_generative_models_eval.txt
#   bf16_pytorch     -> benchmark_sweep/bf16_pytorch_models_eval.txt
#   fp32_pytorch     -> benchmark_sweep/fp32_pytorch_models_eval.txt
#   s8s8_per_token   -> benchmark_sweep/s8s8_per_token_generative_models_eval.txt
#   s8s8_per_group   -> benchmark_sweep/s8s8_per_group_generative_models_eval.txt
#   s8s4_per_token   -> benchmark_sweep/s8s4_per_token_generative_models_eval.txt
#   s8s4_per_group   -> benchmark_sweep/s8s4_per_group_generative_models_eval.txt
#
# Input shortcuts (bmm):
#   sdpa             -> input/bmm/sdpa_bmm_inputs.txt
#   pytorch          -> input/bmm/pytorch_bmm_inputs.txt
#
# Input shortcuts (grp_matmul):
#   prompt           -> input/grp_matmul/grp_matmul_prompt.txt
#   decode           -> input/grp_matmul/grp_matmul_decode.txt
#   mixtral_fused    -> input/grp_matmul/moe_fused/mixtral_moe_fused.txt
#   qwen3_fused      -> input/grp_matmul/moe_fused/qwen3_30b_moe_fused.txt
#   gptoss_fused     -> input/grp_matmul/moe_fused/gpt_oss_moe_fused.txt
#   mixtral_full     -> input/grp_matmul/moe_fused_gate_up_down/mixtral_moe_full_block.txt
#   qwen3_full       -> input/grp_matmul/moe_fused_gate_up_down/qwen3_30b_moe_full_block.txt
#   gptoss_full      -> input/grp_matmul/moe_fused_gate_up_down/gpt_oss_moe_full_block.txt
#
# Examples:
#   ./run_matmul_benchmark_sweep.sh -a 1,3 -i bf16 -t 128
#   ./run_matmul_benchmark_sweep.sh -a 1,3 -i bf16 -t 32,64,128   # core sweep
#   ./run_matmul_benchmark_sweep.sh -a 1,3 -i bf16 -C hot,cold     # cache sweep
#   ./run_matmul_benchmark_sweep.sh -a 1,3 -i bf16 -m 1:128:512    # M sweep (in-binary)
#   ./run_matmul_benchmark_sweep.sh -a 1,3 -i bf16 -d all          # dtype sweep (in-binary)
#   ./run_matmul_benchmark_sweep.sh --op grp_matmul -v 1,2,3 -i mixtral_full -t 128
#   ./run_matmul_benchmark_sweep.sh --op grp_matmul -v 1,2,3 -i prompt -t 128
#   ./run_matmul_benchmark_sweep.sh --op bmm -a 4,5 -i sdpa -t 128
# ===========================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SWEEP_DIR="$REPO_ROOT/benchdnn/input/matmul/benchmark_sweep"
BMM_DIR="$REPO_ROOT/benchdnn/input/bmm"
GRP_DIR="$REPO_ROOT/benchdnn/input/grp_matmul"

OP="matmul"
INPUT_ARG="bf16"
THREADS_ARG=""
CACHE_MODES_ARG=""
M_SWEEP_ARG=""
DTYPE_SWEEP_ARG=""
KEEP_DUPLICATES=0
WEIGHTS_PREPACK_ARG=""
OUTDIR="$REPO_ROOT/build"
PERF_MODE=0
PERF_PROFILE="cache"
ALGOS=()
VERS=()

show_help() {
    awk 'NR > 1 && /^#/ { p = 1 } p && !/^#/ { exit } p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
}

# --- Parse options ---
while [[ $# -gt 0 ]]; do
    case "$1" in
        --op)         OP="$2"; shift 2 ;;
        -a|--algo)
            IFS=',' read -ra _vals <<< "$2"
            ALGOS+=("${_vals[@]}")
            shift 2 ;;
        -v|--ver)
            IFS=',' read -ra _vals <<< "$2"
            VERS+=("${_vals[@]}")
            shift 2 ;;
        -i|--input)   INPUT_ARG="$2"; shift 2 ;;
        -t|--threads) THREADS_ARG="$2"; shift 2 ;;
        -C|--cache-mode) CACHE_MODES_ARG="$2"; shift 2 ;;
        -m|--m-sweep)     M_SWEEP_ARG="$2"; shift 2 ;;
        -d|--dtype-sweep) DTYPE_SWEEP_ARG="$2"; shift 2 ;;
        --keep-duplicates) KEEP_DUPLICATES=1; shift ;;
        --weights-prepack)
            if [[ "${2:-}" != "true" && "${2:-}" != "false" ]]; then
                echo "ERROR: --weights-prepack takes true or false" >&2; exit 1
            fi
            WEIGHTS_PREPACK_ARG="$2"; shift 2 ;;
        -o|--outdir)  OUTDIR="$2"; shift 2 ;;
        -p|--perf)
            PERF_MODE=1
            if [[ "${2:-}" == "mem" ]]; then
                echo "ERROR: the mem profile is counted in process only: use -P mem" >&2; exit 1
            elif [[ -n "${2:-}" && "$2" =~ ^(cache|tlb|stalls|core)$ ]]; then
                PERF_PROFILE="$2"; shift 2
            else
                PERF_PROFILE="cache"; shift
            fi ;;
        -P|--perf-internal)
            PERF_MODE=2
            if [[ -n "${2:-}" && "$2" =~ ^(cache|tlb|stalls|mem|core)$ ]]; then
                PERF_PROFILE="$2"; shift 2
            else
                PERF_PROFILE="cache"; shift
            fi ;;
        -h|--help)    show_help ;;
        -*)           echo "Unknown option: $1"; show_help ;;
        *)            ALGOS+=("$1"); shift ;;
    esac
done

# --- Resolve input file ---
if [[ "$OP" == "grp_matmul" ]]; then
    case "$INPUT_ARG" in
        prompt)         INPUT_FILE="$GRP_DIR/grp_matmul_prompt.txt"; TAG="prompt" ;;
        decode)         INPUT_FILE="$GRP_DIR/grp_matmul_decode.txt"; TAG="decode" ;;
        bf16)           INPUT_FILE="$GRP_DIR/grp_matmul_decode.txt"; TAG="decode" ;;
        mixtral_fused)  INPUT_FILE="$GRP_DIR/moe_fused/mixtral_moe_fused.txt"; TAG="mixtral_fused" ;;
        qwen3_fused)    INPUT_FILE="$GRP_DIR/moe_fused/qwen3_30b_moe_fused.txt"; TAG="qwen3_fused" ;;
        gptoss_fused)   INPUT_FILE="$GRP_DIR/moe_fused/gpt_oss_moe_fused.txt"; TAG="gptoss_fused" ;;
        mixtral_full)   INPUT_FILE="$GRP_DIR/moe_fused_gate_up_down/mixtral_moe_full_block.txt"; TAG="mixtral_full" ;;
        qwen3_full)     INPUT_FILE="$GRP_DIR/moe_fused_gate_up_down/qwen3_30b_moe_full_block.txt"; TAG="qwen3_full" ;;
        gptoss_full)    INPUT_FILE="$GRP_DIR/moe_fused_gate_up_down/gpt_oss_moe_full_block.txt"; TAG="gptoss_full" ;;
        *)              INPUT_FILE="$INPUT_ARG"; TAG="$(basename "${INPUT_FILE%.*}")" ;;
    esac
elif [[ "$OP" == "bmm" ]]; then
    case "$INPUT_ARG" in
        sdpa|SDPA)       INPUT_FILE="$BMM_DIR/sdpa_bmm_inputs.txt";    TAG="sdpa" ;;
        pytorch|PYTORCH) INPUT_FILE="$BMM_DIR/pytorch_bmm_inputs.txt";  TAG="pytorch" ;;
        bf16)            INPUT_FILE="$BMM_DIR/sdpa_bmm_inputs.txt";     TAG="sdpa" ;;
        *)               INPUT_FILE="$INPUT_ARG"; TAG="$(basename "${INPUT_FILE%.*}")" ;;
    esac
else
    case "$INPUT_ARG" in
        llm|LLM)                       INPUT_FILE="$SWEEP_DIR/llm_matmul_shapes.txt"; TAG="llm" ;;
        non_llm|NON_LLM)               INPUT_FILE="$SWEEP_DIR/non_llm_matmul_shapes.txt"; TAG="non_llm" ;;
        vision|VISION)                 INPUT_FILE="$SWEEP_DIR/prefill_vision_kn_shapes.txt"; TAG="vision" ;;
        hf|HF)                         INPUT_FILE="$REPO_ROOT/benchdnn/input/matmul/pytorch_hugging_face_matmul.txt"; TAG="hf" ;;
        timm|TIMM)                     INPUT_FILE="$REPO_ROOT/benchdnn/input/matmul/pytorch_timm_matmul.txt"; TAG="timm" ;;
        torchbench|TORCHBENCH)         INPUT_FILE="$REPO_ROOT/benchdnn/input/matmul/pytorch_torchbench_matmul.txt"; TAG="torchbench" ;;
        bf16|BF16)                     INPUT_FILE="$SWEEP_DIR/bf16_generative_models_eval.txt"; TAG="bf16" ;;
        fp32|FP32)                     INPUT_FILE="$SWEEP_DIR/fp32_generative_models_eval.txt"; TAG="fp32" ;;
        bf16_pytorch|BF16_PYTORCH)     INPUT_FILE="$SWEEP_DIR/bf16_pytorch_models_eval.txt";    TAG="bf16_pytorch" ;;
        fp32_pytorch|FP32_PYTORCH)     INPUT_FILE="$SWEEP_DIR/fp32_pytorch_models_eval.txt";    TAG="fp32_pytorch" ;;
        s8s8_per_token|S8S8_PER_TOKEN) INPUT_FILE="$SWEEP_DIR/s8s8_per_token_generative_models_eval.txt"; TAG="s8s8_per_token" ;;
        s8s8_per_group|S8S8_PER_GROUP) INPUT_FILE="$SWEEP_DIR/s8s8_per_group_generative_models_eval.txt"; TAG="s8s8_per_group" ;;
        s8s4_per_token|S8S4_PER_TOKEN) INPUT_FILE="$SWEEP_DIR/s8s4_per_token_generative_models_eval.txt"; TAG="s8s4_per_token" ;;
        s8s4_per_group|S8S4_PER_GROUP) INPUT_FILE="$SWEEP_DIR/s8s4_per_group_generative_models_eval.txt"; TAG="s8s4_per_group" ;;
        *)                             INPUT_FILE="$INPUT_ARG"; TAG="$(basename "${INPUT_FILE%.*}")" ;;
    esac
fi

if [ ! -f "$INPUT_FILE" ]; then
    echo "ERROR: input file not found: $INPUT_FILE"; exit 1
fi
INPUT_FILE="$(cd "$(dirname "$INPUT_FILE")" && pwd)/$(basename "$INPUT_FILE")"

# A model file's rows start with the model name; an input file's with M.
# grep stops at the first row itself: a head closing the pipe early would kill
# it with SIGPIPE, which pipefail turns into a failed run.
FIRST_FIELD="$({ grep -m1 -v -E '^[[:space:]]*(#|$)' "$INPUT_FILE" || true; } | cut -d, -f1 | tr -d '[:space:]')"
if [[ "$OP" != "grp_matmul" && -n "$FIRST_FIELD" && ! "$FIRST_FIELD" =~ ^[0-9]+$ ]]; then
    INPUT_FLAG="--input_model_file=$INPUT_FILE"
else
    INPUT_FLAG="--input_file=$INPUT_FILE"
fi

# --- Resolve core-count sweep (comma-separated -t sweeps cores) ---
if [[ -n "$THREADS_ARG" ]]; then
    IFS=',' read -ra CORE_COUNTS <<< "$THREADS_ARG"
    for i in "${!CORE_COUNTS[@]}"; do
        CORE_COUNTS[$i]="${CORE_COUNTS[$i]//[[:space:]]/}"
        if [[ ! "${CORE_COUNTS[$i]}" =~ ^[1-9][0-9]*$ ]]; then
            echo "ERROR: invalid core count '${CORE_COUNTS[$i]}' (use positive integers)"; exit 1
        fi
    done
else
    CORE_COUNTS=("$(nproc)")
fi

# --- Resolve cache-mode sweep (comma-separated -C sweeps modes) ---
# An empty entry means "do not pass --cache_mode" (benchdnn default = hot).
if [[ -n "$CACHE_MODES_ARG" ]]; then
    IFS=',' read -ra CACHE_MODES <<< "$CACHE_MODES_ARG"
    for i in "${!CACHE_MODES[@]}"; do
        CACHE_MODES[$i]="${CACHE_MODES[$i]//[[:space:]]/}"
        CACHE_MODES[$i]="${CACHE_MODES[$i],,}"
        [[ -z "${CACHE_MODES[$i]}" ]] && continue
        if [[ ! "${CACHE_MODES[$i]}" =~ ^(hot|cold|warm)$ ]]; then
            echo "ERROR: invalid cache mode '${CACHE_MODES[$i]}' (use hot, cold, or warm)"; exit 1
        fi
    done
else
    CACHE_MODES=("")
fi

# --- Resolve in-binary M / dtype sweep (-m / -d) ---
# Unlike cores and cache mode (process-level bash loops), M and dtype are swept
# inside a single benchdnn process via --sweep. We just forward the flags; the
# binary cross-products M x dtype per input row.
SWEEP_ARGS=""
if [[ -n "$M_SWEEP_ARG" || -n "$DTYPE_SWEEP_ARG" ]]; then
    if [[ "$OP" == "grp_matmul" ]]; then
        echo "ERROR: -m/--m-sweep and -d/--dtype-sweep are not supported for --op grp_matmul"; exit 1
    fi
    SWEEP_ARGS="--sweep=true"
    [[ -n "$M_SWEEP_ARG" ]]     && SWEEP_ARGS="$SWEEP_ARGS --m_sweep=$M_SWEEP_ARG"
    [[ -n "$DTYPE_SWEEP_ARG" ]] && SWEEP_ARGS="$SWEEP_ARGS --dtype_sweep=$DTYPE_SWEEP_ARG"
    [[ "$KEEP_DUPLICATES" -eq 1 ]] && SWEEP_ARGS="$SWEEP_ARGS --sweep_dedup=false"
    if [[ $PERF_MODE -eq 1 ]]; then
        echo "WARNING: -p/--perf runs one perf stat per input line; with -m/-d each line"
        echo "         expands to many configs, so counters aggregate across them."
    fi
fi
# Every matmul run takes SWEEP_ARGS: the prepack choice rides along with it.
# Only LOWOHA matmul (not BMM or grp_matmul) prepacks; unset means the
# binary's own default, whatever it is.
SWEEP_BANNER="$SWEEP_ARGS"
if [[ "$OP" == "grp_matmul" || "$OP" == "bmm" ]]; then
    WEIGHTS_PREPACK_NOTE="n/a"
elif [[ -n "$WEIGHTS_PREPACK_ARG" ]]; then
    SWEEP_ARGS="${SWEEP_ARGS:+$SWEEP_ARGS }--weights_prepack=$WEIGHTS_PREPACK_ARG"
    WEIGHTS_PREPACK_NOTE="$WEIGHTS_PREPACK_ARG"
else
    WEIGHTS_PREPACK_NOTE="binary default"
fi

# --- Validate args ---
if [[ "$OP" == "grp_matmul" ]]; then
    if [ ${#VERS[@]} -eq 0 ]; then VERS=(1); fi
    if [ ${#ALGOS[@]} -eq 0 ]; then ALGOS=(1); fi
elif [[ "$OP" == "bmm" ]]; then
    if [ ${#ALGOS[@]} -eq 0 ]; then
        echo "ERROR: -a/--algo is required for bmm (e.g. -a 4 or -a 4,5)"; show_help
    fi
    for algo in "${ALGOS[@]}"; do
        if [[ "$algo" == "3" || "$algo" == "6" || "$algo" == "10" ]]; then
            echo "ERROR: native matmul algo $algo is not valid for bmm; use AOCL-DLP (4) or oneDNN (5)"
            exit 1
        fi
    done
else
    if [ ${#ALGOS[@]} -eq 0 ]; then
        echo "ERROR: -a/--algo is required (e.g. -a 1 or -a 1,3)"; show_help
    fi
fi

# --- Locate benchdnn ---
if [[ -z "${BENCHDNN_BIN:-}" ]]; then
    BENCHDNN_BIN="$REPO_ROOT/build/benchdnn/benchdnn"
    if [ ! -f "$BENCHDNN_BIN" ]; then
        BENCHDNN_BIN="$REPO_ROOT/build/install/benchdnn/bin/benchdnn"
    fi
fi
if [ ! -f "$BENCHDNN_BIN" ]; then
    echo "ERROR: benchdnn not found (BENCHDNN_BIN, build/ or build/install/)"; exit 1
fi
BENCHDNN_BIN="$(cd "$(dirname "$BENCHDNN_BIN")" && pwd)/$(basename "$BENCHDNN_BIN")"

# The current HEAD of the source tree BENCHDNN_BIN was built from (found
# through the CMake cache of the build directory it sits in; not this script's
# checkout, which differs when comparing binaries). The binary carries no
# commit of its own, so this is the commit it was built from only if the tree
# has not moved since: say when HEAD moved after the binary was written, or
# the tree has uncommitted changes.
benchdnn_source_head() {
    local dir src=""
    dir="$(dirname "$BENCHDNN_BIN")"
    while [[ "$dir" != "/" && -z "$src" ]]; do
        if [[ -f "$dir/CMakeCache.txt" ]]; then
            src="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$dir/CMakeCache.txt")"
        fi
        dir="$(dirname "$dir")"
    done
    local head moved built
    if [[ -n "$src" ]] && head="$(git -C "$src" rev-parse --short HEAD 2>/dev/null)"; then
        # The reflog entry's time (HEAD@{<unix time>}), not the commit's.
        moved="$(git -C "$src" log -g -1 --date=unix --format=%gd HEAD 2>/dev/null || true)"
        moved="${moved//[^0-9]/}"
        built="$(stat -c %Y "$BENCHDNN_BIN" 2>/dev/null || echo 0)"
        if [[ -n "$moved" ]] && (( moved > built )); then
            head+=" (HEAD moved after the binary was built: binary commit unknown)"
        fi
        git -C "$src" diff --quiet HEAD 2>/dev/null || head+=" (source tree has uncommitted changes)"
        echo "$head"; return
    fi
    echo unknown
}

# --- Standard env ---
# An explicitly empty JEMALLOC_LIB / IOMP_LIB skips that preload.
JEMALLOC_LIB="${JEMALLOC_LIB-/usr/local/lib/libjemalloc.so}"
IOMP_LIB="${IOMP_LIB-/opt/intel/oneapi/compiler/2025.0/lib/libiomp5.so}"
# The runs start in the output directory: make found preload paths absolute.
[[ -f "$JEMALLOC_LIB" ]] && JEMALLOC_LIB="$(cd "$(dirname "$JEMALLOC_LIB")" && pwd)/$(basename "$JEMALLOC_LIB")"
[[ -f "$IOMP_LIB" ]] && IOMP_LIB="$(cd "$(dirname "$IOMP_LIB")" && pwd)/$(basename "$IOMP_LIB")"
PRELOAD_VALUE="${LD_PRELOAD-}"
USING_IOMP=0
if [[ -n "$IOMP_LIB" && -f "$IOMP_LIB" ]]; then
    PRELOAD_VALUE="${IOMP_LIB}${PRELOAD_VALUE:+:${PRELOAD_VALUE}}"; USING_IOMP=1
elif [[ -n "$IOMP_LIB" ]]; then
    echo "NOTE: $IOMP_LIB not found; using the binary's own OpenMP runtime."
fi
if [[ -n "$JEMALLOC_LIB" && -f "$JEMALLOC_LIB" ]]; then
    PRELOAD_VALUE="${JEMALLOC_LIB}${PRELOAD_VALUE:+:${PRELOAD_VALUE}}"
elif [[ -n "$JEMALLOC_LIB" ]]; then
    echo "NOTE: $JEMALLOC_LIB not found; the library's allocations use glibc malloc."
fi
[ -n "$PRELOAD_VALUE" ] && export LD_PRELOAD="$PRELOAD_VALUE"

export MALLOC_CONF="oversize_threshold:1,background_thread:true,metadata_thp:auto,dirty_decay_ms:-1,muzzy_decay_ms:-1"
export KMP_AFFINITY=granularity=fine,compact,1,0
export KMP_BLOCKTIME=1
# Unpinned libgomp threads migrate across the cpuset and can run thousands
# of times slower; KMP_AFFINITY only pins libiomp5.
if [[ $USING_IOMP -eq 0 ]]; then
    export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
    export OMP_PLACES="${OMP_PLACES:-cores}"
fi

# --- CPUs: the first N of the process's affinity mask ---
expand_cpu_list() {  # "0-3,8,10-11" -> one CPU per line
    local part
    IFS=',' read -ra _parts <<< "$1"
    for part in "${_parts[@]}"; do
        if [[ "$part" == *-* ]]; then seq "${part%-*}" "${part#*-}"; else echo "$part"; fi
    done
}
ALLOWED_CPUS_LIST="$(awk '/^Cpus_allowed_list/ {print $2}' /proc/self/status)"
mapfile -t ALLOWED_CPUS < <(expand_cpu_list "$ALLOWED_CPUS_LIST")
if command -v numactl >/dev/null 2>&1; then BIND_TOOL=numactl; else BIND_TOOL=taskset; fi
# A container without CAP_SYS_NICE may deny memory policy calls (Docker's
# default seccomp profile), and numactl then fails instead of running.
NUMA_MEM=""
if [[ "$BIND_TOOL" == numactl ]] && numactl --localalloc true >/dev/null 2>&1; then
    NUMA_MEM=" --localalloc"
fi
bind_cmd() {  # bind_cmd <cpu list> -> the binding command prefix
    if [[ "$BIND_TOOL" == numactl ]]; then echo "numactl --physcpubind=$1$NUMA_MEM"; else echo "taskset -c $1"; fi
}
busy_cpus() {  # CPUs of the list busier than 20% over one second
    local list=",$1,"
    local a b
    a="$(awk '/^cpu[0-9]+ /' /proc/stat)"; sleep 1; b="$(awk '/^cpu[0-9]+ /' /proc/stat)"
    paste <(echo "$a") <(echo "$b") | awk -v list="$list" '{
        n = NF / 2; cpu = substr($1, 4)
        if (index(list, "," cpu ",") == 0) next
        busy = ($(n+2)+$(n+3)+$(n+4)+$(n+7)+$(n+8)) - ($2+$3+$4+$7+$8)
        idle = ($(n+5)+$(n+6)) - ($5+$6)
        if (busy + idle > 0 && busy / (busy + idle) > 0.2) printf "%s ", cpu }'
}
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"

# --- Perf events ---
case "$PERF_PROFILE" in
    cache)  PERF_EVENTS="L1-dcache-loads,rFF70,rFF71,rFF72,rF064,r0864" ;;
    tlb)    PERF_EVENTS="L1-dcache-loads,L1-dcache-load-misses,r0F45,rF045,r00C0,r0076" ;;
    stalls) PERF_EVENTS="r00C0,r0076,r20AE,r40AE,r02AE,r20AF" ;;
    core)   PERF_EVENTS="r0076,r00C0" ;;
esac

# One input row per perf stat run; private so concurrent sweeps do not race.
SINGLE_INPUT="$(mktemp --suffix=.txt "${TMPDIR:-/tmp}/benchdnn_single.XXXXXX")"
trap 'rm -f "$SINGLE_INPUT"' EXIT

mkdir -p "$OUTDIR"
OUTDIR="$(cd "$OUTDIR" && pwd)"
# BenchDNN writes its timings CSV to the working directory.
cd "$OUTDIR"

echo "================================================================"
echo "  Benchmark: $OP"
echo "  Input   : $INPUT_FILE"
if [[ "$OP" == "grp_matmul" ]]; then
echo "  GRP_ALGO : ${VERS[*]}"
echo "  MATMUL_ALGO: ${ALGOS[*]}"
else
echo "  Algos   : ${ALGOS[*]}"
fi
if [[ "$OP" == "bmm" ]]; then
echo "  ndims   : 3 (batched)"
fi
echo "  Cores   : ${CORE_COUNTS[*]}  (of CPUs $ALLOWED_CPUS_LIST, bound with $BIND_TOOL)"
if [[ -n "$CACHE_MODES_ARG" ]]; then
echo "  Cache   : ${CACHE_MODES[*]}"
else
echo "  Cache   : hot (default)"
fi
echo "  Preload : ${LD_PRELOAD:-none}"
echo "  Weights : prepack $WEIGHTS_PREPACK_NOTE"
if [[ -n "$SWEEP_BANNER" ]]; then
echo "  M sweep : ${M_SWEEP_ARG:-(binary default)}"
echo "  Dtype   : ${DTYPE_SWEEP_ARG:-(file dtype)}"
echo "  Dedup   : $([[ "$KEEP_DUPLICATES" -eq 1 ]] && echo off || echo on)"
fi
if [[ $PERF_MODE -eq 1 ]]; then echo "  HW Perf : External perf stat ($PERF_PROFILE)"
elif [[ $PERF_MODE -eq 2 ]]; then echo "  HW Perf : Internal perf_event_open ($PERF_PROFILE)"
else echo "  HW Perf : OFF"; fi
echo "  Output  : $OUTDIR/"
echo "================================================================"
echo ""

# ── Core-count sweep: run the full operator dispatch once per core count ─
for NUM_THREADS in "${CORE_COUNTS[@]}"; do
export OMP_NUM_THREADS="$NUM_THREADS"
if (( OMP_NUM_THREADS > ${#ALLOWED_CPUS[@]} )); then
    echo "ERROR: requested $OMP_NUM_THREADS cores but this process may use only ${#ALLOWED_CPUS[@]} ($ALLOWED_CPUS_LIST)"; exit 1
fi
CPU_BIND="$(printf '%s\n' "${ALLOWED_CPUS[@]:0:$OMP_NUM_THREADS}" | paste -sd, -)"
BIND="$(bind_cmd "$CPU_BIND")"
echo "################################################################"
echo "  CORES = $OMP_NUM_THREADS   (CPU bind $CPU_BIND)"
echo "################################################################"
BUSY="$(busy_cpus "$CPU_BIND")"
if [[ -n "$BUSY" ]]; then
    echo "WARNING: CPUs $BUSY are more than 20% busy with other work; timings on them"
    echo "         will be noisy (an OpenMP team waits for its slowest thread)."
fi
{
    echo "date: $(date -Is)"; echo "host: $(hostname)"
    echo "zendnn_source_head: $(benchdnn_source_head)"
    echo "benchdnn: $BENCHDNN_BIN ($(md5sum "$BENCHDNN_BIN" | cut -c1-12))"
    echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"
    echo "allowed_cpus: $ALLOWED_CPUS_LIST"; echo "bound_cpus: $CPU_BIND"; echo "bind: $BIND"
    echo "busy_cpus: ${BUSY:-none}"
    echo "OMP_NUM_THREADS=$OMP_NUM_THREADS OMP_PROC_BIND=${OMP_PROC_BIND:-} OMP_PLACES=${OMP_PLACES:-}"
    echo "LD_PRELOAD=${LD_PRELOAD:-}"; echo "MALLOC_CONF=$MALLOC_CONF"
    echo "thp: $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null)"
    echo "governor: $(cat /sys/devices/system/cpu/cpu${ALLOWED_CPUS[0]}/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
    env | grep -E '^ZENDNNL_' | sort || true
    echo "input: $INPUT_FILE"; echo "cache_modes: ${CACHE_MODES[*]:-hot}"; echo "sweep: $SWEEP_ARGS"; echo "weights_prepack: $WEIGHTS_PREPACK_NOTE"
} > "$OUTDIR/run_env_${RUN_STAMP}_${OMP_NUM_THREADS}c.txt"

# ── Cache-mode sweep: run the operator dispatch once per cache mode ──────
for CACHE_MODE in "${CACHE_MODES[@]}"; do
if [[ -n "$CACHE_MODE" ]]; then
    CACHE_ARG="--cache_mode=$CACHE_MODE"
    CTAG="_${CACHE_MODE}"
    echo ">>>>>>>>>>>>>>  CACHE MODE = $CACHE_MODE  <<<<<<<<<<<<<<"
else
    CACHE_ARG=""
    CTAG=""
fi

# ── grp_matmul mode: loop over versions × algos ─────────────────────────
if [[ "$OP" == "grp_matmul" ]]; then
    for algo in "${ALGOS[@]}"; do
        for ver in "${VERS[@]}"; do
            OUTFILE="$OUTDIR/grp_matmul_${TAG}_v${ver}_algo${algo}_${OMP_NUM_THREADS}t${CTAG}.csv"
            echo "--- grp_matmul GRP_ALGO=${ver} MATMUL_ALGO=${algo} ---"

            ZENDNNL_GRP_MATMUL_ALGO=$ver \
            ZENDNNL_MATMUL_ALGO=$algo \
            $BIND \
                "$BENCHDNN_BIN" --op=grp_matmul --input_file="$INPUT_FILE" \
                $CACHE_ARG \
                2>&1 | tee "$OUTFILE"

            echo "--- GRP_ALGO=${ver} MATMUL_ALGO=${algo} done → $OUTFILE ---"
            echo ""
        done
    done

# ── bmm mode: loop over algos with --ndims=3 ─────────────────────────────
elif [[ "$OP" == "bmm" ]]; then
    for algo in "${ALGOS[@]}"; do
        OUTFILE="$OUTDIR/bmm_${TAG}_algo${algo}_${OMP_NUM_THREADS}c${CTAG}.txt"

        if [[ $PERF_MODE -eq 1 ]]; then
            PERF_RAW="$OUTDIR/bmm_${TAG}_algo${algo}_${OMP_NUM_THREADS}c${CTAG}_perf_raw.txt"
            echo "--- BMM ALGO=$algo (per-shape perf stat) ---"
            > "$PERF_RAW"
            total=$(grep -c '[^[:space:]]' "$INPUT_FILE" || echo 0)
            idx=0
            while IFS= read -r line || [[ -n "$line" ]]; do
                [[ -z "${line// /}" ]] && continue
                idx=$((idx + 1))
                echo "$line" > "$SINGLE_INPUT"
                echo "=== SHAPE $idx/$total ===" >> "$PERF_RAW"
                echo "INPUT: $line" >> "$PERF_RAW"
                perf stat -e "$PERF_EVENTS" -- \
                    env OMP_NUM_THREADS="$OMP_NUM_THREADS" ZENDNNL_BMM_ALGO="$algo" \
                    $BIND \
                    "$BENCHDNN_BIN" --op=matmul --ndims=3 \
                    $CACHE_ARG $SWEEP_ARGS \
                    "${INPUT_FLAG%%=*}=$SINGLE_INPUT" \
                    >> "$PERF_RAW" 2>&1
                echo "" >> "$PERF_RAW"
                if (( idx % 10 == 0 )) || (( idx == 1 )); then
                    echo "  [$idx/$total] done"
                fi
            done < "$INPUT_FILE"
            echo "--- BMM ALGO=$algo perf → $PERF_RAW ---"
        elif [[ $PERF_MODE -eq 2 ]]; then
            echo "--- BMM ALGO=$algo (internal perf) ---"
            ZENDNNL_BMM_ALGO=$algo \
            $BIND \
                "$BENCHDNN_BIN" --op=matmul --ndims=3 \
                "--perf-counters=$PERF_PROFILE" \
                $CACHE_ARG $SWEEP_ARGS \
                "$INPUT_FLAG" \
                2>&1 | tee "$OUTFILE"
            echo "--- BMM ALGO=$algo done → $OUTFILE ---"
        else
            echo "--- BMM ALGO=$algo ---"
            ZENDNNL_BMM_ALGO=$algo \
            $BIND \
                "$BENCHDNN_BIN" --op=matmul --ndims=3 $CACHE_ARG $SWEEP_ARGS "$INPUT_FLAG" \
                2>&1 | tee "$OUTFILE"
            echo "--- BMM ALGO=$algo done → $OUTFILE ---"
        fi
        echo ""
    done

# ── matmul mode: loop over algos (existing behavior) ────────────────────
else
    for algo in "${ALGOS[@]}"; do
        OUTFILE="$OUTDIR/benchmark_${TAG}_algo${algo}_${OMP_NUM_THREADS}c${CTAG}.txt"

        if [[ $PERF_MODE -eq 1 ]]; then
            PERF_RAW="$OUTDIR/benchmark_${TAG}_algo${algo}_${OMP_NUM_THREADS}c${CTAG}_perf_raw.txt"
            echo "--- ALGO=$algo (per-shape perf stat) ---"
            > "$PERF_RAW"
            total=$(grep -c '[^[:space:]]' "$INPUT_FILE" || echo 0)
            idx=0
            while IFS= read -r line || [[ -n "$line" ]]; do
                [[ -z "${line// /}" ]] && continue
                idx=$((idx + 1))
                echo "$line" > "$SINGLE_INPUT"
                echo "=== SHAPE $idx/$total ===" >> "$PERF_RAW"
                echo "INPUT: $line" >> "$PERF_RAW"
                perf stat -e "$PERF_EVENTS" -- \
                    env OMP_NUM_THREADS="$OMP_NUM_THREADS" ZENDNNL_MATMUL_ALGO="$algo" \
                    $BIND \
                    "$BENCHDNN_BIN" --op=matmul --lowoha=true \
                    $CACHE_ARG $SWEEP_ARGS \
                    "${INPUT_FLAG%%=*}=$SINGLE_INPUT" \
                    >> "$PERF_RAW" 2>&1
                echo "" >> "$PERF_RAW"
                if (( idx % 10 == 0 )) || (( idx == 1 )); then
                    echo "  [$idx/$total] done"
                fi
            done < "$INPUT_FILE"
            echo "--- ALGO=$algo perf → $PERF_RAW ---"
        elif [[ $PERF_MODE -eq 2 ]]; then
            echo "--- ALGO=$algo (internal perf) ---"
            ZENDNNL_MATMUL_ALGO=$algo \
            $BIND \
                "$BENCHDNN_BIN" --op=matmul --lowoha=true \
                "--perf-counters=$PERF_PROFILE" \
                $CACHE_ARG $SWEEP_ARGS \
                "$INPUT_FLAG" \
                2>&1 | tee "$OUTFILE"
            echo "--- ALGO=$algo done → $OUTFILE ---"
        else
            echo "--- ALGO=$algo ---"
            ZENDNNL_MATMUL_ALGO=$algo \
            $BIND \
                "$BENCHDNN_BIN" --op=matmul --lowoha=true $CACHE_ARG $SWEEP_ARGS "$INPUT_FLAG" \
                2>&1 | tee "$OUTFILE"
            echo "--- ALGO=$algo done → $OUTFILE ---"
        fi
        echo ""
    done
fi

done  # end cache-mode sweep

done  # end core-count sweep

echo "================================================================"
echo "Results in $OUTDIR/"
echo "================================================================"
