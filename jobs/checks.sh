# The checks the job scripts run. Each one trains or tests with the code chosen by use_code and collects its outputs
# to $VERIFY_WORK/results/$VERIFY_STEP/<check>. Extra Hydra overrides for every check go in $VERIFY_OVERRIDES, and for
# one check in <check>_OVERRIDES (for example F3_OVERRIDES="training.limit_train_batches=20").

check_F1() {
    asp pretrain --config-name=verify/fingerprint/pretrain_resenc_b ${VERIFY_OVERRIDES:-} ${F1_OVERRIDES:-} \
        && collect F1 "$(latest_run pretrain)"
}

check_F2() {
    asp finetune_seg --config-name=verify/fingerprint/finetune_seg_resenc_b ${VERIFY_OVERRIDES:-} ${F2_OVERRIDES:-} \
        && collect F2 "$(latest_run finetune_seg)"
}

check_F3() {
    asp finetune_cls --config-name=verify/fingerprint/finetune_cls_resenc_b ${VERIFY_OVERRIDES:-} ${F3_OVERRIDES:-} \
        && collect F3 "$(latest_run finetune_cls)"
}

check_F4() {
    asp finetune_reg --config-name=verify/fingerprint/finetune_reg_resenc_b ${VERIFY_OVERRIDES:-} ${F4_OVERRIDES:-} \
        && collect F4 "$(latest_run finetune_reg)"
}

check_F5() {
    # Tests the checkpoints that F2, F3 and F4 trained at $REFERENCE with this step's code. test_cls also tests
    # regression checkpoints, because it builds the module the checkpoint's config names.
    local failed=0
    check_F5_seg || failed=1
    check_F5_cls || failed=1
    check_F5_reg || failed=1
    return $failed
}

check_F5_seg() {
    # SEG_INFERENCE_BATCH_SIZE sets how many sliding-window patches the test runs at once. Only code from #29 on has
    # the option (default 4). With 1 it runs them one at a time, as before #29.
    test_reference F5_seg test_seg F2 ${SEG_INFERENCE_BATCH_SIZE:+inference_batch_size=$SEG_INFERENCE_BATCH_SIZE}
}

check_F5_cls() {
    test_reference F5_cls test_cls F3
}

check_F5_reg() {
    test_reference F5_reg test_cls F4
}

set_module_options() {
    # set_module_options <config.yaml> <key=value>...: sets options of the Lightning module that a test script builds
    # from a run's saved config
    python - "$@" <<'EOF'
import sys

from omegaconf import OmegaConf

path = sys.argv[1]
options = ["lightning._lightning_module." + option for option in sys.argv[2:]]
config = OmegaConf.merge(OmegaConf.load(path), OmegaConf.from_dotlist(options))
OmegaConf.save(config, path)
print("Set in", path + ":", " ".join(sys.argv[2:]))
EOF
}

test_reference() {
    # test_reference <check> <test script> <reference check> [<Lightning module option>=<value>...]
    local reference_run
    reference_run=$(cat "$VERIFY_WORK/results/$REFERENCE/$3/run_dir.txt") || return 1
    local test_task test_split
    test_task=$(python -c "import yaml; print(yaml.safe_load(open('$reference_run/hydra/config.yaml'))['task'])")
    test_split=$(python -c "import yaml; print(yaml.safe_load(open('$reference_run/hydra/config.yaml'))['data']['test_split'])")
    # The test scripts write into the folder of the checkpoint, so each step tests its own copy of the reference run
    local copy_id=$((1000000 + RANDOM * 32 + RANDOM % 32))
    while [ -n "$(find "$ASPARAGUS_MODELS" -type d -name "run_id=$copy_id" -print -quit)" ]; do
        copy_id=$((copy_id + 1))
    done
    local copy=$ASPARAGUS_MODELS/reference_copies/$VERIFY_STEP/$1/run_id=$copy_id
    mkdir -p "$copy/checkpoints"
    cp -r "$reference_run/hydra" "$copy/"
    if [ $# -gt 3 ]; then
        set_module_options "$copy/hydra/config.yaml" "${@:4}" || return 1
    fi
    ln -s "$reference_run/checkpoints/last.ckpt" "$copy/checkpoints/last.ckpt"
    # Run inside the copy, because Lightning writes lightning_logs to the current directory during the test
    (cd "$copy" && asp "$2" checkpoint_run_id="$copy_id" load_checkpoint_name=last.ckpt test_task="$test_task" \
        test_split="$test_split" hardware.num_workers=16 ${VERIFY_OVERRIDES:-}) \
        && collect "$1" "$copy"
}

check_D1() {
    asp pretrain --config-name=verify/fingerprint/pretrain_ultradino_2d ${VERIFY_OVERRIDES:-} ${D1_OVERRIDES:-} \
        && collect D1 "$(latest_run pretrain)"
}

check_D2() {
    asp finetune_cls --config-name=verify/fingerprint/finetune_cls_ultradino_preterm ${VERIFY_OVERRIDES:-} ${D2_OVERRIDES:-} \
        && collect D2 "$(latest_run finetune_cls)"
}

check_B1() {
    asp pretrain --config-name=verify/bigfomo/pretrain_primus_b ${VERIFY_OVERRIDES:-} ${B1_OVERRIDES:-} \
        && collect B1 "$(latest_run pretrain)"
}

check_B2() {
    # TIMM_FUSED_ATTN=0: timm's Eva computes attention with plain matmuls, not Flash, whose backward is not
    # deterministic in warn mode. B2 cannot run strict (see its config). Grad checkpointing keeps the memory in bounds.
    # The test runs one sliding-window patch at a time at every step, so s6 and s7 compare exactly with b0. b0's code
    # has no inference_batch_size and always runs one patch.
    local one_patch=""
    if grep -q inference_batch_size "$PYTHONPATH/asparagus/modules/lightning_modules/segmentation_module.py"; then
        one_patch="++lightning._lightning_module.inference_batch_size=1"
    fi
    TIMM_FUSED_ATTN=0 asp finetune_seg --config-name=verify/bigfomo/finetune_seg_primus_b $one_patch \
        ${VERIFY_OVERRIDES:-} ${B2_OVERRIDES:-} \
        && collect B2 "$(latest_run finetune_seg)"
}

check_B3() {
    asp attentive_probe --config-name=verify/bigfomo/attentive_probe_resenc_b ${VERIFY_OVERRIDES:-} ${B3_OVERRIDES:-} \
        && collect B3 "$(latest_run attentive_probe)"
}

check_B4() {
    asp attentive_probe --config-name=verify/bigfomo/attentive_probe_primus_b ${VERIFY_OVERRIDES:-} ${B4_OVERRIDES:-} \
        && collect B4 "$(latest_run attentive_probe)"
}

check_B5() {
    asp finetune_reg --config-name=verify/bigfomo/finetune_reg_primus_b ${VERIFY_OVERRIDES:-} ${B5_OVERRIDES:-} \
        && collect B5 "$(latest_run finetune_reg)"
}

check_R1() {
    asp pretrain --config-name=verify/pretrain_resenc_b ${VERIFY_OVERRIDES:-} ${R1_OVERRIDES:-} \
        && collect R1 "$(latest_run pretrain)"
}

check_R2() {
    asp finetune_seg --config-name=verify/finetune_seg_resenc_b ${VERIFY_OVERRIDES:-} ${R2_OVERRIDES:-} \
        && collect R2 "$(latest_run finetune_seg)"
}

check_R3() {
    asp finetune_cls --config-name=verify/finetune_cls_resenc_b ${VERIFY_OVERRIDES:-} ${R3_OVERRIDES:-} \
        && collect R3 "$(latest_run finetune_cls)"
}

check_R4() {
    asp finetune_reg --config-name=verify/finetune_reg_resenc_b ${VERIFY_OVERRIDES:-} ${R4_OVERRIDES:-} \
        && collect R4 "$(latest_run finetune_reg)"
}

check_R5() {
    asp finetune_seg --config-name=verify/finetune_seg_primus_b ${VERIFY_OVERRIDES:-} ${R5_OVERRIDES:-} \
        && collect R5 "$(latest_run finetune_seg)"
}

check_T() {
    # ruff and the repo's tests, one test file at a time, on the exported code
    local dest=$VERIFY_WORK/results/$VERIFY_STEP/T
    local failed=0
    local test_file name
    rm -rf "$dest"
    mkdir -p "$dest"
    if ! (cd "$PYTHONPATH" && ruff check .) > "$dest/ruff.txt" 2>&1; then
        echo "ruff check failed, see $dest/ruff.txt"
        failed=1
    fi
    # The tests get empty data and model folders, so they never touch the real ones
    local scratch=$VERIFY_WORK/test_scratch/$VERIFY_STEP
    rm -rf "$scratch"
    mkdir -p "$scratch/data" "$scratch/raw_labels" "$scratch/models" "$scratch/results"
    for test_file in "$PYTHONPATH"/tests/test_*.py "$PYTHONPATH"/tests/import_test.py; do
        [ -f "$test_file" ] || continue
        name=$(basename "$test_file" .py)
        if (cd "$PYTHONPATH" \
            && ASPARAGUS_DATA=$scratch/data ASPARAGUS_RAW_LABELS=$scratch/raw_labels ASPARAGUS_MODELS=$scratch/models \
                ASPARAGUS_RESULTS=$scratch/results python -m pytest -q -p no:cacheprovider "$test_file") \
            > "$dest/$name.txt" 2>&1; then
            echo "passed $name"
        else
            echo "FAILED $name, see $dest/$name.txt"
            failed=1
        fi
    done
    return $failed
}

run_checks() {
    # run_checks <check>...: runs every check, even after one fails, and fails if any did
    local failed=""
    local check
    for check in "$@"; do
        echo "==== $check at $VERIFY_STEP, $(date)"
        if ! "check_$check"; then
            failed="$failed $check"
        fi
    done
    if [ -n "$failed" ]; then
        echo "==== Failed:$failed"
        return 1
    fi
    echo "==== All passed: $*"
}
