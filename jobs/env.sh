# Source this file (from the verification folder) in every shell and job of the merge verification.
# Edit the defaults in the block below once per cluster, or export the variables before sourcing.

# ---- edit ------------------------------------------------------------------------------------------------------------
# This folder, copied to the HPC
export VERIFY_ROOT=${VERIFY_ROOT:-$HOME/repos/asparagus_verify/asparagus_merge_verification}
# Exported code, run outputs and comparison results. Needs about 150 GB.
export VERIFY_WORK=${VERIFY_WORK:-$HOME/repos/asparagus_verify}
# Clones of the two repos. Code is exported from commits, so their working trees can be on any branch.
export PUBLIC_REPO=${PUBLIC_REPO:-$HOME/repos/asparagus}
export INTERNAL_REPO=${INTERNAL_REPO:-$HOME/repos/internal_asparagus}
# The real data, as for any training run
export ASPARAGUS_DATA=${ASPARAGUS_DATA:-$HOME/asparagus_data/data}
export ASPARAGUS_RAW_LABELS=${ASPARAGUS_RAW_LABELS:-$HOME/asparagus_data/raw_labels}
# The two MAE checkpoints pretrained on FOMO3M (781k steps each), kept in this folder.
# ResEnc-B: F2-F4, R2-R4 and B3 finetune from it. Every step's code loads it.
export PRETRAINED_CKPT=${PRETRAINED_CKPT:-$VERIFY_ROOT/fomo3M_ResEnc_B.ckpt}
# Primus-B (160^3): B2, B4, B5 and R5 finetune from it. Only #117's code can load it.
export PRIMUS_CKPT=${PRIMUS_CKPT:-$VERIFY_ROOT/fomo3M_Primus_B.ckpt}
# Optional: an UltraDinoV2 checkpoint for D2
export ULTRADINO_CKPT=${ULTRADINO_CKPT:-}
# Activates the Python environment inside each job. Use the same environment at every step. On a cluster with
# environment modules, load them here too, for example "module load cuda/12.4 && source ...".
export VERIFY_ACTIVATE=${VERIFY_ACTIVATE:-"source ~/.bashrc; conda activate asparagus"}
# ----------------------------------------------------------------------------------------------------------------------

export ASPARAGUS_MODELS=$VERIFY_WORK/models
export ASPARAGUS_RESULTS=$VERIFY_WORK/asparagus_results
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export WANDB_MODE=disabled
export HYDRA_FULL_ERROR=1
mkdir -p "$ASPARAGUS_MODELS" "$ASPARAGUS_RESULTS" "$VERIFY_WORK/code" "$VERIFY_WORK/results" "$VERIFY_ROOT/logs"

export_code() {
    # export_code <code name> <repo> <commit>: copy the files of a commit to $VERIFY_WORK/code/<code name>
    local dest=$VERIFY_WORK/code/$1
    if [ -e "$dest" ]; then
        echo "$dest already exists. Remove it to export again." >&2
        return 1
    fi
    mkdir -p "$dest"
    git -C "$2" archive "$3" | tar -x -C "$dest"
    git -C "$2" rev-parse "$3" > "$dest/COMMIT"
    echo "Exported $(cat "$dest/COMMIT") of $2 to $dest"
}

use_code() {
    # use_code <code name>: run asparagus and its configs from $VERIFY_WORK/code/<code name>
    local dest=$VERIFY_WORK/code/$1
    if [ ! -f "$dest/COMMIT" ]; then
        echo "No code exported as $1. Run export_code first." >&2
        return 1
    fi
    export PYTHONPATH=$dest
    export ASPARAGUS_CONFIGS=$dest/configs
    local imported
    imported=$(python -c "import asparagus; print(asparagus.__file__)")
    if [[ "$imported" != "$dest/"* ]]; then
        echo "asparagus is imported from $imported, not from $dest" >&2
        return 1
    fi
}

asp() {
    # asp <script> <hydra arguments>: run an asparagus entry point with this folder's configs on the search path
    local script=$1
    shift
    python -m "asparagus.pipeline.run.$script" -cd "$VERIFY_ROOT/configs" "$@"
}

latest_run() {
    # latest_run <script>: the newest run directory of <script> for $VERIFY_STEP
    find "$ASPARAGUS_MODELS" -type d -name 'run_id=*' -path "*/script=$1/root=verify__stem=$VERIFY_STEP/*" -print0 \
        | xargs -0 ls -dt 2>/dev/null | head -1
}

collect() {
    # collect <check> <run dir>: copy what compare_runs.py reads to $VERIFY_WORK/results/$VERIFY_STEP/<check>
    local dest=$VERIFY_WORK/results/$VERIFY_STEP/$1
    if [ -z "$2" ] || [ ! -d "$2" ]; then
        echo "No run directory for $1" >&2
        return 1
    fi
    rm -rf "$dest"
    mkdir -p "$dest"
    echo "$2" > "$dest/run_dir.txt"
    cp "$2"/*.log "$dest/" 2>/dev/null
    cp -r "$2/hydra" "$dest/" 2>/dev/null
    if [ -d "$2/predictions" ]; then
        cp -r "$2/predictions" "$dest/"
    fi
    if [ -f "$2/checkpoints/last.ckpt" ]; then
        mkdir -p "$dest/checkpoints"
        ln -s "$2/checkpoints/last.ckpt" "$dest/checkpoints/last.ckpt"
    fi
    echo "Collected $1 from $2"
}

use_job_gpu() {
    # Torque lists the job's GPUs in $PBS_GPUFILE (one "<node>-gpu<index>" per line). Some sites don't also set
    # CUDA_VISIBLE_DEVICES, and then PyTorch would take GPU 0, which may be another job's.
    if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && [ -n "${PBS_GPUFILE:-}" ] && [ -f "$PBS_GPUFILE" ]; then
        CUDA_VISIBLE_DEVICES=$(sed -n 's/.*-gpu\([0-9][0-9]*\)$/\1/p' "$PBS_GPUFILE" | paste -sd, -)
        export CUDA_VISIBLE_DEVICES
    fi
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<not set>}"
}

require_h100() {
    # The GPU PyTorch will use, so it respects CUDA_VISIBLE_DEVICES (nvidia-smi does not)
    local gpu
    gpu=$(python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')")
    echo "GPU: $gpu"
    if [[ "$gpu" != *H100* ]] && [ -z "${ALLOW_ANY_GPU:-}" ]; then
        echo "This is not an H100. Set ALLOW_ANY_GPU=1 to run anyway." >&2
        return 1
    fi
}

resolve_step() {
    # resolve_step <code name>: every verification config resolved against that code's configs, into
    # $VERIFY_WORK/resolved/<code name>. Configs that need a newer step (the DF preterm one before s4, bigfomo/ before
    # s6) report FAIL there.
    local names
    names=$(cd "$VERIFY_ROOT/configs" && find verify -name '*.yaml' | sed 's/\.yaml$//' | sort)
    python "$VERIFY_ROOT/resolve_configs.py" --repo-configs "$VERIFY_WORK/code/$1/configs" \
        --out "$VERIFY_WORK/resolved/$1" $names
}

compare_steps() {
    # compare_steps <reference step> <candidate step> [compare_runs.py pair options]: every check both steps ran
    local reference=$1 candidate=$2
    shift 2
    local out=$VERIFY_WORK/results/$candidate/compare_vs_$reference
    local check_dir check
    mkdir -p "$out"
    if diff -q "$VERIFY_WORK/results/$reference/pip_freeze.txt" "$VERIFY_WORK/results/$candidate/pip_freeze.txt" >/dev/null; then
        echo "packages: same"
    else
        echo "packages: DIFFERENT, so the runs are not comparable. diff the two pip_freeze.txt files."
    fi
    for check_dir in "$VERIFY_WORK/results/$reference"/*/; do
        check=$(basename "$check_dir")
        case $check in
            compare_vs_* | T) continue ;;
        esac
        [ -d "$VERIFY_WORK/results/$candidate/$check" ] || continue
        python "$VERIFY_ROOT/compare_runs.py" pair "$check_dir" "$VERIFY_WORK/results/$candidate/$check" "$@" \
            > "$out/$check.txt" 2>&1
        echo "$check: $(tail -1 "$out/$check.txt")    ($out/$check.txt)"
    done
}

band_check() {
    # band_check <check> <candidate step> <reference step>...: final values of a training check against reference seeds
    local check=$1 candidate=$2
    shift 2
    local references=()
    local reference
    for reference in "$@"; do
        references+=("$VERIFY_WORK/results/$reference/$check")
    done
    python "$VERIFY_ROOT/compare_runs.py" band --references "${references[@]}" \
        --candidate "$VERIFY_WORK/results/$candidate/$check"
}

record_environment() {
    # Writes the commit, GPU and packages of this job next to its results
    local dest=$VERIFY_WORK/results/$VERIFY_STEP
    mkdir -p "$dest"
    {
        echo "step: $VERIFY_STEP"
        echo "code: $PYTHONPATH"
        echo "commit: $(cat "$PYTHONPATH/COMMIT")"
        echo "host: $(hostname)"
        echo "job: ${PBS_JOBID:-none}"
        echo "date: $(date)"
        echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<not set>}"
        echo "driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
        python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version())"
        python -c "import torch; p = torch.cuda.get_device_properties(0); print('gpu', p.name, p.total_memory // 2**20, 'MiB')" 2>/dev/null
        # The options the job received from the qsub shell, to check that -V passed them
        echo "CHECKS: ${CHECKS:-<not set>}"
        env | grep -E '^[A-Z0-9]+_OVERRIDES=|^SEG_INFERENCE_BATCH_SIZE=|^REFERENCE=|^SEED=' | sort || true
    } > "$dest/environment.txt"
    cat "$dest/environment.txt"
    pip freeze 2>/dev/null | grep -v -i '^-e\|asparagus' > "$dest/pip_freeze.txt"
}
