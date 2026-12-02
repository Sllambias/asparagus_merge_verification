#!/bin/bash
# Real-training checks of one merge step on one H100, with production settings (torch.compile, cudnn.benchmark from
# the step's defaults): R1 pretraining (~3 h), R2 segmentation (~2.5 h), R3 classification (~1.5 h), R4 regression
# (~1.5 h), and at b0 and s6 R5, the Primus-B segmentation finetune from $PRIMUS_CKPT (~2 h). Submit from this folder
# with Torque's qsub (Moab's msub reads the same #PBS lines), one job per seed:
#   STEP=s0_main SEED=1 qsub jobs/training.sh
# The runs and results are named <STEP>_seed<SEED>. CHECKS picks a subset (default: R1 R2 R3 R4); submit one job per
# check to run them side by side. -V passes these variables (and the *_OVERRIDES ones) from the qsub shell to the job.
# The job writes its output to logs/training_<job id>.out. Torque's own asp_training.o<job id> in this folder only gets
# scheduler messages, such as a walltime kill.
# Site-specific lines: uncomment and fill in the ##PBS ones your cluster needs (queue, account, H100 node feature), or
# pass them to qsub.
#PBS -N asp_training
#PBS -V
#PBS -j oe
#PBS -l nodes=1:ppn=16:gpus=1
#PBS -l mem=128gb
#PBS -l walltime=16:00:00
##PBS -q <gpu queue>
##PBS -A <account>
##PBS -W group_list=<group>
##PBS -l feature=<H100 node feature>

cd "${PBS_O_WORKDIR:-.}" || exit 1
mkdir -p logs
exec > "logs/training_${PBS_JOBID%%.*}.out" 2>&1

source ./jobs/env.sh
source ./jobs/checks.sh
eval "$VERIFY_ACTIVATE"

if [ -z "${STEP:-}" ]; then
    echo "Set STEP, for example STEP=s2_speedups" >&2
    exit 1
fi
export VERIFY_SEED=${SEED:-1}
export VERIFY_STEP=${STEP}_seed${VERIFY_SEED}

use_code "${CODE:-$STEP}" || exit 1
use_job_gpu
require_h100 || exit 1
record_environment
run_checks ${CHECKS:-R1 R2 R3 R4}
