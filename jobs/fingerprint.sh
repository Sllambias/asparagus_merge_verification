#!/bin/bash
# Deterministic fingerprint checks and the repo tests of one merge step on one H100 (about 2 hours, 3.5 with the B
# checks). Submit from this folder with Torque's qsub (Moab's msub reads the same #PBS lines):
#   STEP=s1_simplify qsub jobs/fingerprint.sh
# STEP   names the runs and results (s0_main_a, s0_main_b, b0_bigfomo_a, s1_simplify, ...).
# CODE   names the exported code to run (default: STEP without a trailing _a or _b).
# CHECKS picks the checks (default: F1 F2 F3 F4 F5 T). Add D1 D2 where the DF data is, and B1-B5 at b0, s6 and s7.
#        F5_seg, F5_cls and F5_reg run one part of F5.
# SEG_INFERENCE_BATCH_SIZE=1 makes F5_seg run one sliding-window patch at a time (code from #29 on; default 4).
# REFERENCE is the step whose F2, F3 and F4 checkpoints F5 tests (default: s0_main_a).
# -V passes these variables (and the *_OVERRIDES ones) from the qsub shell to the job.
# The job writes its output to logs/fingerprint_<job id>.out. Torque's own asp_fingerprint.o<job id> in this folder only
# gets scheduler messages, such as a walltime kill.
# -A is the cluster account the job is charged to. Pass any other site options (queue, node feature) to qsub.
#PBS -N asp_fingerprint
#PBS -V
#PBS -j oe
#PBS -l nodes=1:ppn=16:gpus=1
#PBS -l mem=128gb
#PBS -l walltime=08:00:00
#PBS -A seblla

cd "${PBS_O_WORKDIR:-.}" || exit 1
mkdir -p logs
exec > "logs/fingerprint_${PBS_JOBID%%.*}.out" 2>&1

source ./jobs/env.sh
source ./jobs/checks.sh
eval "$VERIFY_ACTIVATE"

if [ -z "${STEP:-}" ]; then
    echo "Set STEP, for example STEP=s1_simplify" >&2
    exit 1
fi
export VERIFY_STEP=$STEP
export REFERENCE=${REFERENCE:-s0_main_a}
code=${CODE:-${STEP%_[ab]}}

use_code "$code" || exit 1
use_job_gpu
require_h100 || exit 1
record_environment
run_checks ${CHECKS:-F1 F2 F3 F4 F5 T}
