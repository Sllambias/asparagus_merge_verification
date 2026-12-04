# Merging the public 1.0.0 stack, then BIG-FOMO, with checks after every merge

The merges, in this order:

1. Public asparagus: #26 → #29 → #31 → #33 into `main`, one at a time, each as a merge commit (no squash).
2. The deploy workflow copies public `main` to internal `main`.
3. Internal `main` is merged into `big_fomo`, then internal_asparagus #117 (BIG-FOMO) into internal `main`. The deploy workflow copies it back to public `main`.

After each merge, the same configs train and test on real data on one H100. Their losses, weights and test predictions are
compared with the previous step and with today's `main`. Pretraining runs on PT050_PPMI. The downstream checks
segment ISLES22 stroke lesions (SEG003, ADC + DWI), classify FOMO26 infarct (CLS002) and regress FOMO26 brain age
(REGR002). Segmentation used FOMO26 meningioma (SEG009) at first, but with these recipes its test dice stayed 0 at s0,
so it could not show a change.

Finetuning starts from two MAE checkpoints pretrained on FOMO3M (781k steps each), kept in this folder but not in git
(see the setup):
- `fomo3M_ResEnc_B.ckpt` for the ResEnc checks. Every step's code loads it.
- `fomo3M_Primus_B.ckpt` for BIG-FOMO's own checks. Only #117's code can load it, so those checks first run on #117's
  head before any merge (step b0). The merged result is then compared with that.

Keep this folder outside both repos. Each step runs an exported copy of its commit with these unchanged configs, so any
difference between steps comes from the code.

## Contents

| Path | What it is |
|---|---|
| `configs/hardware/h100.yaml` | 1 H100, 16 workers, bf16 |
| `configs/verify/*.yaml` | R1–R5: real training recipes cut to a few hours. Every value whose default the stack changes is pinned. |
| `configs/verify/fingerprint/*.yaml` | F1–F4, D1–D2: the same recipes for about 200 steps, eager, `deterministic: warn`, `benchmark: false` |
| `configs/verify/bigfomo/*.yaml` | B1–B5: BIG-FOMO's Primus MAE, and the Primus and probe finetunes, as fingerprints (b0, s6, s7). B1 and B5 run with `deterministic: true`, and B2 with timm's plain attention (see b0). |
| `jobs/env.sh` | Paths to edit once, plus the helpers `export_code`, `use_code`, `resolve_step`, `compare_steps`, `band_check` |
| `jobs/checks.sh` | What each check runs |
| `jobs/fingerprint.sh`, `jobs/training.sh` | Moab/Torque job scripts (`#PBS`) for one H100 |
| `compare_runs.py` | `pair` compares two runs value by value. `band` checks a run's final values against reference seeds. |
| `resolve_configs.py` | Resolves the configs against one step's repo configs, so steps can be diffed |

## The checks

| Check | Runs | Data | H100 time (estimate) | Steps |
|---|---|---|---|---|
| F1 | ResEnc-B MAE pretraining, 200 steps | PT050_PPMI | 15 min | all |
| F2 | ResEnc-B segmentation from `$PRETRAINED_CKPT`, 240 steps, then the full sliding-window test | SEG003_ISLES22_ADCDWI (ADC + DWI) | 40 min | all |
| F3 | ResEnc-B classification from `$PRETRAINED_CKPT`, 240 steps, then the test | CLS002_FOMO26_Infarct (FLAIR + ADC + DWI) | 15 min | all |
| F4 | ResEnc-B regression from `$PRETRAINED_CKPT`, 240 steps, then the test | REGR002_FOMO26_BrainAge (T1) | 15 min | all |
| F5 | `test_seg` and `test_cls` on the F2, F3 and F4 checkpoints trained at s0, with this step's code | as F2–F4 | 25 min | all |
| T | `ruff check` and every test file of the repo, one at a time, with empty data folders | synthetic | 15 min | all |
| R1 | ResEnc-B MAE pretraining, 10k steps, compiled | PT050_PPMI | 3 h | s0 (4 seeds), s2, s6 |
| R2 | Stroke lesion segmentation, 50 epochs of 250 steps, then the test | SEG003_ISLES22_ADCDWI | 2.5 h | s0 (4 seeds), s2, s6 |
| R3 | Infarct classification, 50 epochs of 250 steps, then the test | CLS002_FOMO26_Infarct | 1.5 h | s0 (4 seeds), s2, s6 |
| R4 | Brain-age regression, 50 epochs of 250 steps, then the test | REGR002_FOMO26_BrainAge | 1.5 h | s0 (4 seeds), s2, s6 |
| R5 | Primus-B stroke lesion segmentation from `$PRIMUS_CKPT` (BIG-FOMO recipe), 40 epochs of 250 steps, compiled, then the test | SEG003_ISLES22_ADCDWI | 2 h | b0 (4 seeds), s6 |
| D1 | UltraDinoV2_2D DINOv2 pretraining, 120 steps | PT400_DeepFetalV1 | 15 min | optional, where the data is |
| D2 | UltraDino preterm finetune from `$ULTRADINO_CKPT`, 240 steps, then the test | CLS400_Preterm_P1_img_v7 | 20 min | optional, s4 and s6 |
| B1 | Primus-B MAE pretraining (BIG-FOMO recipe), 100 steps | PT050_PPMI | 10 min | b0 (twice), s6, s7 |
| B2 | Primus-B stroke lesion segmentation from `$PRIMUS_CKPT`, 90 steps, then the full test | SEG003_ISLES22_ADCDWI | 30 min | b0 (twice), s6, s7 |
| B3 | Attentive probe over the frozen ResEnc-B encoder of `$PRETRAINED_CKPT` | CLS002_FOMO26_Infarct | 10 min | b0 (twice), s6, s7 |
| B4 | Attentive probe over the frozen Primus-B encoder of `$PRIMUS_CKPT` | CLS002_FOMO26_Infarct | 10 min | b0 (twice), s6, s7 |
| B5 | Primus-B brain-age regression from `$PRIMUS_CKPT`, 90 steps, then the test | REGR002_FOMO26_BrainAge | 15 min | b0 (twice), s6, s7 |

The first s0 jobs give the real times (`Epoch Time` in each run's `<script>.log`). In total, about 80 H100 hours.

What "consistent" means here:

- **Fingerprints (F, D):** fixed seed, fixed data order, eager mode and deterministic kernels. The two s0 runs
  (`s0_main_a`, `s0_main_b`) show how exactly a run repeats on your GPU. A step that should not change any numbers must
  match s0 to that precision: every tensor in `last.ckpt` and every per-case test value, and every logged metric within
  a relative 1e-5. The segmentation loss sums over voxels with CUDA atomics (`nll_loss2d`), so the logged loss of two
  identical runs can differ in its last bits. Its gradient doesn't, so the weights still match exactly.
- **Inference (F5):** the checkpoints trained at s0, tested with each step's code. This catches changes in loading,
  transforms and sliding-window inference, including old checkpoints going through #117's code.
- **Training (R):** production settings (`torch.compile`, and `cudnn.benchmark` from #29 on). Four seeds at s0 give a
  noise band. The final losses and test metrics at s2 and s6 must fall inside it. With only two seeds, a run from the
  same distribution lands outside about one time in three, because two seeds that happen to agree make a narrow band.
  With four, it is about one time in twenty.
- **BIG-FOMO (B, R5):** the same idea, with #117's head (b0) as the reference: two fingerprint runs and four R5 seeds
  there, then s6 against them.

## One-time setup on the HPC

1. Clone this repository on the HPC. `cd` into it and run `mkdir -p logs`. Submit every job from this folder. The two
   checkpoints (2.6 GB) are not in git: copy them into the folder separately, then check them:

   ```bash
   sha256sum fomo3M_ResEnc_B.ckpt fomo3M_Primus_B.ckpt
   # 56d1797ea312271631f3106fc0da46e525bb1b08bb50ddb3079e8e40a2936924  fomo3M_ResEnc_B.ckpt
   # d357817f3ed74e060154d4c889863d98fedbb23c73ce2d74129ffbf3e3da853c  fomo3M_Primus_B.ckpt
   ```
2. Edit the block at the top of `jobs/env.sh`, or export those variables before sourcing it. You need:
   - this folder (`VERIFY_ROOT`) and where the outputs go;
   - the two repo clones;
   - `ASPARAGUS_DATA` and `ASPARAGUS_RAW_LABELS`.

   `PRETRAINED_CKPT` and `PRIMUS_CKPT` default to the two checkpoints in `VERIFY_ROOT`.
3. Make one Python environment and use it at every step. Each job writes `pip_freeze.txt`, and `compare_steps` says
   when two steps ran with different packages. Install the dependencies of the newest step, then remove asparagus
   itself, because every job imports asparagus from the exported code. The jobs use the conda environment `asparagus`.
   If that is also the environment you develop in, these commands replace its packages and remove its asparagus. To
   avoid that, make a separate environment and set `VERIFY_ACTIVATE` in `jobs/env.sh` to activate it:

   ```bash
   source jobs/env.sh
   conda activate asparagus   # the environment every job activates (VERIFY_ACTIVATE in jobs/env.sh)
   pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124   # your cluster's CUDA
   git -C $PUBLIC_REPO fetch origin
   export_code env_source $PUBLIC_REPO origin/preterm-finetune
   pip install "$VERIFY_WORK/code/env_source[extras,test]" "timm<=1.0.14" "gardening_tools==0.3.7" ruff pytest
   pip uninstall -y asparagus
   ```

   Install on a GPU node (`qsub -I -l nodes=1:ppn=16:gpus=1 -l walltime=02:00:00`, plus your queue and account
   options), so the CUDA build of torch is checked against a real GPU: `python -c "import torch; print(torch.cuda.get_device_name(0))"`. If the cluster provides
   CUDA through environment modules, load them first and put the same `module load` in `VERIFY_ACTIVATE`.

4. Check that the data and the checkpoints are there:

   ```bash
   source jobs/env.sh
   ls $ASPARAGUS_DATA/PT050_PPMI/split_99_01_00.json \
      $ASPARAGUS_DATA/SEG003_ISLES22_ADCDWI/{split,TEST}_40_10_50.json \
      $ASPARAGUS_DATA/{CLS002_FOMO26_Infarct,REGR002_FOMO26_BrainAge}/{split,TEST}_80_10_10.json \
      $ASPARAGUS_RAW_LABELS/SEG003_ISLES22_ADCDWI $PRETRAINED_CKPT $PRIMUS_CKPT
   ```

   The FOMO26 names and splits are the ones asparagus_preprocessing writes (`CLS002_FOMO26_Infarct` with a capital I,
   `split_80_10_10`). ISLES22 uses BIG-FOMO's `split_40_10_50`, as its recipes do. If a task or split has another name
   on your cluster, override it for every check that uses it.
   Keep the override the same at every step:
   - PT050_PPMI: F1, R1, B1;
   - ISLES22: F2, R2, R5, B2;
   - infarct: F3, R3, B3, B4;
   - brain age: F4, R4, B5.

   For example `export F1_OVERRIDES="data.train_split=split_95_05_00" R1_OVERRIDES=... B1_OVERRIDES=...`.

## The steps

Start every shell with `cd <this folder> && source jobs/env.sh && eval "$VERIFY_ACTIVATE"`. Jobs are submitted with
Torque's `qsub` from this folder.

- **Account and site options:** `jobs/fingerprint.sh` and `jobs/training.sh` charge the account `seblla` (`#PBS -A`).
  Pass any other option your cluster needs, such as a GPU queue or an H100 node feature, to `qsub` (`qsub -q ...`).
- **Variables:** the scripts use `#PBS -V`, so variables set on the `qsub` line (`STEP=... CHECKS="..." qsub ...`) or
  exported in the shell reach the job.
- **Logs:** each job writes its output to `logs/fingerprint_<job id>.out` or `logs/training_<job id>.out`.
- **GPU:** each job pins the GPU Torque gave it (from `$PBS_GPUFILE`, if the site does not set `CUDA_VISIBLE_DEVICES`)
  and stops unless it is an H100.
- **Moab:** `msub` reads the same `#PBS` lines.

Each step has the same parts. Prepare the branch, export its code, diff its resolved configs against the previous step,
submit the jobs and compare the results. Then merge the PR and confirm that `main` now has exactly the commit that was
checked.

Run the GPU checks on the PR's head before merging, so a regression never lands. When the head already contains the
base, as it does after each repair below, the merge commit has the same files as the head. The `git diff` after each
merge confirms that.

### s0: baseline, public `main` today (6650cbc)

```bash
git -C $PUBLIC_REPO fetch origin
export_code s0_main $PUBLIC_REPO origin/main
resolve_step s0_main
s0a=$(STEP=s0_main_a qsub jobs/fingerprint.sh)
STEP=s0_main_b qsub -W depend=afterany:$s0a jobs/fingerprint.sh
for seed in 1 2 3 4; do STEP=s0_main SEED=$seed qsub jobs/training.sh; done
```

Add `CHECKS="F1 F2 F3 F4 F5 T D1"` to both fingerprint jobs if PT400 is on this cluster. `s0_main_b` waits for
`s0_main_a`, because F5 tests the checkpoints that `s0_main_a` trains. It waits with `afterany`, not `afterok`, so a
check that already fails on `main` (in T, say) does not hold it forever.

When they finish:

```bash
compare_steps s0_main_a s0_main_b
python compare_runs.py pair $VERIFY_WORK/results/s0_main_a/F2 $VERIFY_WORK/results/s0_main_a/F5_seg
python compare_runs.py pair $VERIFY_WORK/results/s0_main_a/F3 $VERIFY_WORK/results/s0_main_a/F5_cls
python compare_runs.py pair $VERIFY_WORK/results/s0_main_a/F4 $VERIFY_WORK/results/s0_main_a/F5_reg
```

The first command shows how exactly a run repeats. If every check passes, compare exactly from here on. If some fail,
first look for the kernel that causes it (see "Two runs of one step differ" under
[When a check fails](#when-a-check-fails)), because one non-deterministic kernel makes every weight differ after a few
steps. Only if it can't be avoided, set `export FP_RTOL=<twice the largest relative difference>` and pass
`--rtol $FP_RTOL` to the `compare_steps` calls that expect identical results. The other three commands check that testing a checkpoint right after training gives the same
predictions as testing it reloaded by `test_seg` or `test_cls`. Only the predictions are compared there.

The T check of s0 shows which tests already fail on `main`. Later steps only need to not add failures.

### b0: BIG-FOMO baseline, #117's head before any merge

The B checks and R5 need #117's code. Public asparagus has no PrimusMAE, and `fomo3M_Primus_B.ckpt` only loads into
#117's Primus networks. These runs are the reference for s6. They don't depend on the public merges, so run them
alongside s0.

```bash
git -C $INTERNAL_REPO fetch origin
export_code b0_bigfomo $INTERNAL_REPO origin/big_fomo
resolve_step b0_bigfomo
STEP=b0_bigfomo_a CHECKS="T B1 B2 B3 B4 B5" qsub jobs/fingerprint.sh
STEP=b0_bigfomo_b CHECKS="B1 B2 B3 B4 B5" qsub jobs/fingerprint.sh
for seed in 1 2 3 4; do STEP=b0_bigfomo SEED=$seed CHECKS=R5 qsub jobs/training.sh; done
# when they finish:
compare_steps b0_bigfomo_a b0_bigfomo_b
grep -E "^INFO: (Succesfully transferred|Not in old dict)" logs/fingerprint_<job number of b0_bigfomo_a>.out
```

- **Repeatability:** every B check should match exactly between a and b. B1, B2 and B5 backpropagate through Primus
  attention. With `deterministic: warn`, PyTorch keeps the Flash attention backward on its non-deterministic atomic
  adds, and two runs differ in every weight. That is why:
  - B1 and B5 run with `deterministic: true`, where PyTorch uses its deterministic Flash backward.
  - B2 can't do the same, because strict mode stops on its cross-entropy (`nll_loss2d` has no deterministic CUDA
    kernel). `check_B2` sets `TIMM_FUSED_ATTN=0` instead, so Eva computes attention with plain matmuls. B2's grad
    checkpointing keeps the larger attention matrices in memory.

  If a B check still differs, see "Two runs of one step differ" under [When a check fails](#when-a-check-fails). Only
  if nothing can be made exact, set `export B_RTOL=<twice the largest relative difference>` for the s6 comparison.
- **The checkpoint loaded:** for B2 the `grep` shows `Succesfully transferred weights for 281/409 layers`, and for B4 and
  B5 `281/283`. For all three, `Not in old dict` lists only `model.mask_token`. This matches the CPU load test: all 281
  encoder tensors of the checkpoint load unchanged, and only the MAE decoder is left out. The other lines are B3's
  ResEnc encoder.
- **T:** shows which tests already fail on #117's head.

`big_fomo` is asbjrnmunk's branch. If it gets new commits before s6, export and run b0 again on the new head. s6 checks
that it merges exactly this commit.

### s1: #26 (simplify-main)

GitHub reports #26 as clean.

```bash
git -C $PUBLIC_REPO fetch origin
export_code s1_simplify $PUBLIC_REPO origin/simplify-main
resolve_step s1_simplify && diff -r $VERIFY_WORK/resolved/s0_main $VERIFY_WORK/resolved/s1_simplify
STEP=s1_simplify qsub jobs/fingerprint.sh
# when it finishes:
compare_steps s0_main_a s1_simplify ${FP_RTOL:+--rtol $FP_RTOL}
```

- **Config diff:** only keys nothing reads are removed: `logger.profile`, `logger.wandb_log_model`,
  `training.mask_patch_size`, `profiler.profile_every_n_steps`/`warmup_steps`, `model.momentum`/`nesterov`, and the
  ultradino `min_test_patch_size`.
- **Pass:** every check identical.

```bash
gh pr merge 26 -R Sllambias/asparagus --merge
git -C $PUBLIC_REPO fetch origin
git -C $PUBLIC_REPO diff --stat $(cat $VERIFY_WORK/code/s1_simplify/COMMIT) origin/main     # prints nothing
```

### s2: #29 (speedups), after repairing the branch

`speedups` still has the copies of #26's commits from before `simplify-main` was rebased, so GitHub reports #29 as
conflicting. Repair it by merging `main` (which now has #26) into it:

```bash
cd $PUBLIC_REPO && git fetch origin
git switch speedups && git pull --ff-only
git merge origin/main
# Conflicts: segmentation_module.py, pyproject.toml and 10 tests/snapshots/*.json. Take speedups' side for all of them:
git checkout --ours -- $(git diff --name-only --diff-filter=U)
perl -pi -e 's/gardening_tools>=0.3.6/gardening_tools>=0.3.7/' pyproject.toml
git add -A && git commit --no-edit
# speedups' own changes must be the same as before the repair. This prints nothing:
diff <(git diff 4d61a7f d4b78e4 -- . ':!pyproject.toml' | grep -E '^[-+]' | grep -vE '^(\+\+\+|---)') \
     <(git diff origin/main HEAD -- . ':!pyproject.toml' | grep -E '^[-+]' | grep -vE '^(\+\+\+|---)')
git push
gh pr edit 29 -R Sllambias/asparagus --base main      # if GitHub did not retarget it when #26 merged
cd -
```

```bash
export_code s2_speedups $PUBLIC_REPO origin/speedups
resolve_step s2_speedups && diff -r $VERIFY_WORK/resolved/s1_simplify $VERIFY_WORK/resolved/s2_speedups
STEP=s2_speedups qsub jobs/fingerprint.sh
STEP=s2_speedups SEED=1 qsub jobs/training.sh
# when they finish:
compare_steps s1_simplify s2_speedups ${FP_RTOL:+--rtol $FP_RTOL}
for check in R1 R2 R3 R4; do band_check $check s2_speedups_seed1 s0_main_seed{1,2,3,4}; done
python compare_runs.py pair $VERIFY_WORK/results/s0_main_seed1/R1 $VERIFY_WORK/results/s2_speedups_seed1/R1 | grep 'Epoch time'
```

- **Config diff:** `lightning._trainer.benchmark: true` in the R configs only. The fingerprints pin it to false.
- **Pass:**
  - F1, F3 and F4 are identical.
  - In F2, the losses and all weights are identical. `train/F1_1` and `val/F1_1` differ, because #29 computes F1 once
    per epoch over all voxels instead of averaging batches. The dice rows are a per-patch average either way, so they
    match.
  - F2's and F5_seg's per-case test values differ, because sliding-window inference now runs 4 patches per batch. On
    the GPU that changes the logits in their last bits and flips a few voxels at lesion edges. One voxel more in a small
    lesion is a large relative change, so no tolerance separates this from a real regression. Instead, test the s0
    checkpoints again with one patch per batch, as before #29. This must be identical to s0:
    ```bash
    STEP=s2_batch1 CODE=s2_speedups CHECKS=F5_seg SEG_INFERENCE_BATCH_SIZE=1 qsub jobs/fingerprint.sh
    # when it finishes:
    python compare_runs.py pair $VERIFY_WORK/results/s0_main_a/F5_seg $VERIFY_WORK/results/s2_batch1/F5_seg
    ```
  - F5_cls and F5_reg are identical.
  - D1, if run, is close but not identical (#29's fused AdamW and merged parameter groups for DINOv2).
  - R1–R4 are inside the s0 band, and the epoch time is lower. R2's `train/F1_1` and `val/F1_1` don't count (see F2).
    If another value is just outside, run seed 2 (`STEP=s2_speedups SEED=2`) before you conclude anything.

```bash
gh pr merge 29 -R Sllambias/asparagus --merge
git -C $PUBLIC_REPO fetch origin
git -C $PUBLIC_REPO diff --stat $(cat $VERIFY_WORK/code/s2_speedups/COMMIT) origin/main     # prints nothing
```

### s3: #31 (release-1.0.0)

```bash
cd $PUBLIC_REPO && git fetch origin
git switch release-1.0.0 && git pull --ff-only && git merge origin/main && git push      # clean in a dry run
gh pr edit 31 -R Sllambias/asparagus --base main      # if needed
cd -
export_code s3_release $PUBLIC_REPO origin/release-1.0.0
resolve_step s3_release && diff -r $VERIFY_WORK/resolved/s2_speedups $VERIFY_WORK/resolved/s3_release
STEP=s3_release qsub jobs/fingerprint.sh
# when it finishes:
compare_steps s2_speedups s3_release ${FP_RTOL:+--rtol $FP_RTOL}
```

- **Config diff:** none.
- **Pass:** every check identical. #31 bumps the version, skips missing data files, adds `override_dirname` exclusions
  and makes pretraining save `last.ckpt` at the end of each training epoch. None of these changes a number.

```bash
gh pr merge 31 -R Sllambias/asparagus --merge
git -C $PUBLIC_REPO fetch origin
git -C $PUBLIC_REPO diff --stat $(cat $VERIFY_WORK/code/s3_release/COMMIT) origin/main     # prints nothing
```

### s4: #33 (preterm-finetune)

The local asparagus clone on the Mac has an uncommitted `class_balance: 1` in
`configs/projects/DF/finetune/UltraDinoV2_preterm_P1_img_v7.yaml`. It is not part of #33. Commit it before this step if
it should be.

```bash
cd $PUBLIC_REPO && git fetch origin
git switch preterm-finetune && git pull --ff-only && git merge origin/main && git push      # clean in a dry run
gh pr edit 33 -R Sllambias/asparagus --base main      # if needed
cd -
export_code s4_preterm $PUBLIC_REPO origin/preterm-finetune
resolve_step s4_preterm && diff -r $VERIFY_WORK/resolved/s3_release $VERIFY_WORK/resolved/s4_preterm
STEP=s4_preterm qsub jobs/fingerprint.sh       # add D1 D2 to CHECKS where the DF data is
# when it finishes:
compare_steps s3_release s4_preterm ${FP_RTOL:+--rtol $FP_RTOL}
compare_steps s0_main_a s4_preterm ${FP_RTOL:+--rtol $FP_RTOL}
STEP=s4_batch1 CODE=s4_preterm CHECKS=F5_seg SEG_INFERENCE_BATCH_SIZE=1 qsub jobs/fingerprint.sh
# when it finishes:
python compare_runs.py pair $VERIFY_WORK/results/s0_main_a/F5_seg $VERIFY_WORK/results/s4_batch1/F5_seg
```

- **Config diff:** none. `verify/fingerprint/finetune_cls_ultradino_preterm` now resolves.
- **Pass:**
  - Every F check is identical to s3.
  - Against s0, F1, F3, F4, F5_cls and F5_reg are identical. F2 and F5_seg differ for the reasons given at s2: F2 has
    exactly 2 more differences than F5_seg (`train/F1_1` and `val/F1_1`), and its weights are identical.
  - `s4_batch1`'s F5_seg, which runs one sliding-window patch per batch, is identical to s0's. This shows that the
    batched inference is the whole difference along the public stack.
  - D1 is identical to s3 (`masked_vit()` initialises as before).
  - D2 has no earlier step to compare with. It becomes the reference for s6.

```bash
gh pr merge 33 -R Sllambias/asparagus --merge
git -C $PUBLIC_REPO fetch origin
git -C $PUBLIC_REPO diff --stat $(cat $VERIFY_WORK/code/s4_preterm/COMMIT) origin/main     # prints nothing
```

### s5: public `main` copied to internal `main`

Each public merge starts the `deploy from open` workflow, which copies public `main` onto internal `main`. The copy
overwrites shared files and adds new ones, but it never deletes files.

```bash
gh run list -R Sllambias/asparagus --workflow deploy_from_open.yaml -L 4        # all success
git -C $INTERNAL_REPO fetch origin
git -C $INTERNAL_REPO fetch "$PUBLIC_REPO" refs/remotes/origin/main:refs/remotes/public/main
git -C $INTERNAL_REPO diff --stat public/main origin/main
```

**Expected:** `README.md`, plus about 25 files that public deleted and internal still has. These are:
- `modules/dataclasses/`, `callbacks/prediction_writer.py` and `pipeline/evaluation/eval_box.py`;
- `scripts/test*`, `scripts/submit_lsf.sh` and `pipeline/shell/*.sh`;
- the top-level `docs/*.md`, `functional/metrics/visualization.py`, and the dev `DinoV2_2D/3D.yaml` configs.

Nothing else should differ. There are no GPU runs here, because the code is s4's.

### s6: internal `main` into `big_fomo`

This is the one manual merge. A trial merge gave 39 conflicting hunks in 18 files, plus 2 files deleted on one side and
edited on the other.

```bash
cd $INTERNAL_REPO && git fetch origin
git switch big_fomo && git pull --ff-only
test "$(git rev-parse HEAD)" = "$(cat $VERIFY_WORK/code/b0_bigfomo/COMMIT)" || echo "big_fomo moved since b0: rerun b0 first"
git merge origin/main
```

| File | Resolution |
|---|---|
| `functional/decorators.py` | #26's `depends_on(package)`. `depends_on_timm` goes, because timm is a core dependency now. |
| `functional/lr_scheduling.py` | #117's imports and phase-1 lambdas (matched by `startswith`). Keep #29's `merge_param_groups`. Delete `separate_encoder_decoder_weights`, which moved to `param_groups.py`, and #33's `vit_layer_decay_param_groups` (see below). |
| `lightning_modules/base_module.py` | Imports from both sides. #117's `build_optimizer_param_groups()`. #117's `load_state_dict`, which also fixes the rejected-key lists that were always empty. |
| `clsreg_module.py`, `segmentation_module.py`, `self_supervised.py` | Both sides add `layer_decay=None`. Keep #117's version with `adamw_eps`, and drop #33's duplicate (two copies are a SyntaxError). |
| `self_supervised.py` steps | #117's `reconstruct()` with #29's finiteness check on logging steps only. `reconstruct()` must call `self.forward_with_features`, the version #29 compiles, not `self.model.forward_with_features`. |
| `lightning_modules/dinov2.py` | Keep both `fused=True` and `eps=self.adamw_eps`. |
| `data_modules/training.py` | #26's base classes and #33's imports, plus #117's `train_labels()`. Use `pin_memory=torch.cuda.is_available()` (#29) and `persistent_workers=num_workers > 0` (#117). |
| `linear_probe_module.py`, `run/linear_probe.py` | #117's ProbeModule and `probe_setup` structure, with #26's `log_and_reset_metrics`. |
| `run/eval_box.py` | #26's `box_tasks` loop, with #117's `script_for`, walltime and no `+model`/`+hardware`. |
| `run/finetune_seg.py`, `run/train_seg.py` | #26's `build_trainer`, without `limit_train_batches` (#117 sets it in YAML). |
| `configs/model/core/*.yaml` | #117's `adamw_eps`, `nesterov`, `momentum` and `layer_decay`, because #117 reads them again. Drop `min_test_patch_size`. |
| `networks/resenc_unet.py` | #117's working `resenc_unet_l_clsreg`, which `resenc_unet_l.yaml` uses. |
| `networks/primus.py` (deleted by #117) | Delete it. Public only changed its decorators. |
| `pipeline/shell/lsf.sh` (deleted by public) | Delete it. Nothing references it. |
| `run/pretrain.py` | #117's checkpoint settings (`save_last`, `save_on_train_epoch_end`). |

Also in this merge:

- Delete the stale files from s5, because the copy will not. List them, delete the lines of any internal-only file you
  want to keep (#117 edits the two dev `DinoV2_*.yaml` configs), then remove the rest:

  ```bash
  comm -13 <(git ls-tree -r --name-only public/main | sort) <(git ls-tree -r --name-only origin/main | sort) > ~/stale.txt
  while read -r path; do git rm -q "$path"; done < ~/stale.txt
  ```
- `configs/model/ultradino_vitb16.yaml`: add `weight_decay: 3e-5` and `adamw_eps: 1e-8`. #117's `base.yaml` reads both
  from the model config, and without them the preterm finetune fails to resolve `model.adamw_eps`. `resolve_step`
  shows this. The values are what #33 used: the BaseModule default and AdamW's default. The preterm config still
  overrides `weight_decay` to 0.01.
- Make `DINOv2CLSREG` (`networks/dinov2.py`) work with #117's layer-wise LR decay builder. It needs `num_layers` = blocks
  + 1, and `get_layer_id`, which returns 0 for embeddings and tokens, i + 1 for block i, and `num_layers` for the final
  norm and the head. It also needs `get_group_role` and `no_weight_decay`. Then drop #33's `vit_layer_decay_param_groups`
  and move its test (issue #124). The learning rates stay the same, but biases and norm weights lose their weight decay.
  D2 measures the effect.
- `probe_setup.py`: use `run_setup.py`'s `register_resolvers`, `build_loggers`, `build_monitoring_callbacks` and
  `build_trainer` instead of its copies.
- Snapshots: add `attentive_probe` to `tests/test_entry_points.py`, then `UPDATE_SNAPSHOTS=1 pytest tests/test_entry_points.py`.
  Check that every snapshot change comes from #117.

Commit the merge and the follow-ups, then check that commit before pushing:

```bash
cd -
export_code s6_bigfomo $INTERNAL_REPO big_fomo
resolve_step s6_bigfomo && diff -r $VERIFY_WORK/resolved/s4_preterm $VERIFY_WORK/resolved/s6_bigfomo
diff -r $VERIFY_WORK/resolved/b0_bigfomo $VERIFY_WORK/resolved/s6_bigfomo
STEP=s6_bigfomo CHECKS="F1 F2 F3 F4 F5 T B1 B2 B3 B4 B5" qsub jobs/fingerprint.sh     # add D1 D2 where the DF data is
STEP=s6_bigfomo SEED=1 CHECKS="R1 R2 R3 R4 R5" qsub jobs/training.sh
# The ResEnc classifier with public asparagus' early fusion, for comparison with s4 (see F3 below):
export F3_OVERRIDES="model._cls_net.fusion_mode=none" R3_OVERRIDES="model._cls_net.fusion_mode=none"
STEP=s6_early CODE=s6_bigfomo CHECKS=F3 qsub jobs/fingerprint.sh
STEP=s6_early CODE=s6_bigfomo SEED=1 CHECKS=R3 qsub jobs/training.sh
unset F3_OVERRIDES R3_OVERRIDES
# F2 and F3 without weight decay at s4 and s6, so #117's no-decay groups change nothing (see F2 below):
NOWD="++lightning._lightning_module.weight_decay=0"
F2_OVERRIDES="$NOWD" F3_OVERRIDES="$NOWD" STEP=s4_nowd CODE=s4_preterm CHECKS="F2 F3" qsub jobs/fingerprint.sh
F2_OVERRIDES="$NOWD" STEP=s6_nowd CODE=s6_bigfomo CHECKS=F2 qsub jobs/fingerprint.sh
F3_OVERRIDES="$NOWD model._cls_net.fusion_mode=none" STEP=s6_early_nowd CODE=s6_bigfomo CHECKS=F3 qsub jobs/fingerprint.sh
# when they finish:
compare_steps s4_preterm s6_bigfomo ${FP_RTOL:+--rtol $FP_RTOL}
compare_steps s4_preterm s6_early ${FP_RTOL:+--rtol $FP_RTOL}
compare_steps s4_nowd s6_nowd           # F2 must PASS
compare_steps s4_nowd s6_early_nowd     # F3 must PASS
compare_steps b0_bigfomo_a s6_bigfomo ${B_RTOL:+--rtol $B_RTOL}
for check in R1 R2 R3 R4; do band_check $check s6_bigfomo_seed1 s0_main_seed{1,2,3,4}; done
band_check R3 s6_early_seed1 s0_main_seed{1,2,3,4}
band_check R5 s6_bigfomo_seed1 b0_bigfomo_seed{1,2,3,4}
```

**Config diff against s4** (this is what the trial merge gave): only new keys, with the values s4 used, plus one
change in the classifier.
- `adamw_eps: 1e-8`, `layer_decay: null` and `weight_decay: 3e-5` are now passed to the module (3e-5 was already its
  default).
- `drop_path_rate: 0`, `freeze_encoder: false` and `regions: null`.
- `fusion_mode: none` for the segmentation net, which is public's early fusion.
- `fusion_mode: concat` for the classification and regression net, which #117 hard-codes in
  `configs/model/core/resenc_unet.yaml`. Each modality then goes through a shared 1-channel encoder, and the head sees
  the stacked features. For brain age's single modality this is the same network as before. For infarct's three
  modalities it is a different network: the stem has 1 channel instead of 3, and the head has 3 × 320 inputs instead of
  320.
- `momentum` and `nesterov` are back, and the trainer's `limit_train_batches` has the same value.

**Config diff against b0:** only the keys #26 removes as unused (`logger.profile`, `logger.wandb_log_model`, the
profiler warmup keys, `training.mask_patch_size`), and `benchmark: true` from #29 in R5.

**Pass:**

- **F5_seg, F5_cls, F5_reg:** every shared per-case value is identical. These are s0's checkpoints going through #117's
  code. `test_cls` builds each network from the checkpoint's own config, which has no `fusion_mode`, so the classifier
  keeps its early fusion here. #117's new label-metric outputs are listed as `new` and not counted. If this fails, the
  network or inference code changed. For example, #117 builds the ResEnc encoder from its own copy instead of
  gardening_tools'.
- **F1 and F4:** identical, even though #117 gives biases and norm weights no weight decay. AdamW's decay step
  changes each weight by learning rate × 3e-5 of its value, and in float32 that rounds away completely below a
  learning rate of about 1e-3. F1 trains at 1e-4 and F4 at 3e-5, so the decay never changed their weights.
- **F2, and F3 in `s6_early`:** these differ against s4, because they train at 1e-3, where the decay does change the
  weights. Training is chaotic, so these differences grow. The `_nowd` runs turn weight decay off at s4 and at s6, and
  then F2 and F3 must be identical: weights, metrics and every per-case test value. If they are not, look at
  `first over`. A difference in epoch 0 means initialisation or checkpoint loading changed.
- **F3 in `s6_bigfomo`:** not comparable with s4, because the network changed (concat fusion). It only has to finish.
  It also starts from a different stem. Public's `ResidualEncoderUNetCLSREG` has no `stem_weight_name`, so with early
  fusion the 1-channel pretrained stem is rejected for its shape, and the 3-channel stem starts random. This happens
  at s0–s4 and in `s6_early`. s0's load log hides it, because its rejected-key lists are always empty. #117's log
  lists the stem under `Wrong shape`. With concat fusion, the stem loads.
- **R1, R2, R4, and R3 in `s6_early`:** inside the s0 band, apart from R2's two F1 rows (see F2 at s2). This is the
  training gate for #117. Even with unchanged code, each value lands outside a 4-seed band about 6% of the time, so
  one or two of the dozen or more values R3 reports landing outside is normal. When a value is outside, run seed 2 (`STEP=s6_bigfomo SEED=2`, or
  `STEP=s6_early` with the `R3_OVERRIDES` above). The gate fails only if the same value is outside in the same
  direction on both seeds. The exact test of #117's classifier code is F3 in `s6_early_nowd`.
- **R3 in `s6_bigfomo`:** shows what #117's concat fusion, together with the now-loaded stem, does to infarct
  classification. Like D2, decide whether that
  is wanted before #117 merges.
- **B1, B3, B4, B5 against b0:** identical. The merge brings in only the public stack, and the B fingerprints run with
  compilation and `cudnn.benchmark` off. If B1 differs, check the `self_supervised.py` resolution (`reconstruct()`). If
  B3 or B4 differ, check `linear_probe_module.py` and `probe_setup.py`.
- **B2 against b0:** the losses, all weights and every per-case test value are identical. Only `train/F1_1` and
  `val/F1_1` may differ (#29's per-epoch F1, see F2 at s2). `check_B2` tests one sliding-window patch at a time
  wherever the code has `inference_batch_size`, as b0's code always does. Without that the test values would differ as
  F2's do at s2. `environment.txt` in the step's results lists the `*_OVERRIDES` the job received.
- **R5:** inside the b0 band, apart from its two F1 rows: b0 averages F1 over batches, and s6 has #29's per-epoch F1.
  This is the training gate for finetuning `fomo3M_Primus_B.ckpt` after the merge.
- **D2 against s4:** shows what the layer-wise LR decay change does to the preterm model. Decide whether that is wanted
  before #117 merges.

Then push and merge:

```bash
cd $INTERNAL_REPO
git push origin big_fomo
gh pr checks 117 -R Sllambias/internal_asparagus --watch
gh pr merge 117 -R Sllambias/internal_asparagus --merge
cd -
```

`big_fomo` is asbjrnmunk's branch, so agree on the push first. Merging #117 publishes BIG-FOMO in public asparagus, including
~380 configs and the MeluXina hardware configs.

### s7: internal `main` copied back to public `main`

```bash
gh run list -R Sllambias/internal_asparagus --workflow deploy_to_open.yaml -L 1     # must be success; the July run failed
git -C $INTERNAL_REPO fetch origin && git -C $PUBLIC_REPO fetch origin
git -C $INTERNAL_REPO diff --stat $(cat $VERIFY_WORK/code/s6_bigfomo/COMMIT) origin/main      # prints nothing
git -C $INTERNAL_REPO fetch "$PUBLIC_REPO" refs/remotes/origin/main:refs/remotes/public/main
git -C $INTERNAL_REPO diff --stat origin/main public/main
```

**Expected:** `README.md`, plus the files #117 deleted, which the copy leaves in public:
`asparagus/modules/networks/primus.py` and `tests/import_test.py`. Remove them in a public PR:

```bash
cd $PUBLIC_REPO
git switch -c remove-files-deleted-by-big-fomo origin/main
git rm asparagus/modules/networks/primus.py tests/import_test.py     # and anything else the diff lists, except README.md
git commit -m "Remove the files BIG-FOMO deleted" && git push -u origin HEAD && gh pr create --fill
cd -
```

If `deploy to open` failed, copy internal `main` to public by hand with a PR. This also removes the files internal
deleted, so the cleanup PR above is then not needed:

```bash
cd $PUBLIC_REPO
git fetch "$INTERNAL_REPO" refs/remotes/origin/main:refs/remotes/internal/main
git switch -c copy-big-fomo origin/main
git checkout internal/main -- .
git checkout origin/main -- README.md
comm -23 <(git ls-tree -r --name-only origin/main | sort) <(git ls-tree -r --name-only internal/main | sort) \
    | grep -v '^README.md$' | while read -r path; do git rm -q "$path"; done
git commit -m "Copy BIG-FOMO from internal_asparagus" && git push -u origin HEAD && gh pr create --fill
cd -
```

Optional final check, about 3.5 H100 hours, after the cleanup PR:

```bash
export_code s7_public $PUBLIC_REPO origin/main
STEP=s7_public CHECKS="F1 F2 F3 F4 F5 T B1 B2 B3 B4 B5" qsub jobs/fingerprint.sh
# when it finishes:
compare_steps s6_bigfomo s7_public ${FP_RTOL:+--rtol $FP_RTOL}
```

Every check should be identical, including `fomo3M_Primus_B.ckpt` finetuned with public asparagus (B2, B4, B5).

## When a check fails

- **A step that should change nothing:** the report shows the first index over tolerance for each metric. Export the
  PR's commits one by one (`export_code s2_c1 $PUBLIC_REPO <sha>`), rerun only the failing check
  (`STEP=s2_c1 CHECKS=F2 qsub jobs/fingerprint.sh`) and compare, to find the commit.
- **Two runs of one step differ:** with `deterministic: warn`, PyTorch warns once per process for every
  non-deterministic kernel a check runs. List them per check from the job's log:
  ```bash
  grep -nE "^==== |non-deterministic|deterministic implementation" logs/fingerprint_<job number>.out
  ```
  If every kernel listed has a deterministic variant, as Flash and memory-efficient attention do, set
  `deterministic: true` in the check's config. If one has none (such as `nll_loss2d`), strict mode stops the run, so
  avoid the other kernel another way, as `check_B2` does with `TIMM_FUSED_ATTN=0`.
- **Missing metrics:** a metric that exists at one step only is listed but not counted. A rename, such as #29's `lr-*`
  group names for DINOv2, shows up this way.
- **Different packages:** `compare_steps` says so. Results from different environments are not comparable. Rerun the
  step in the original environment.
- **Rerunning a step:** delete `$VERIFY_WORK/results/<step>` first. Old runs stay in `$VERIFY_WORK/models`, and
  `collect` always takes the newest.

## What was checked before handing this over

- Every config was resolved against seven trees:
  - public `main`;
  - each public PR in merge order, with the repairs above;
  - #117's head (b0);
  - the trial merge of internal `main` (with s4) into `big_fomo`, with the `ultradino_vitb16.yaml` fix.

  All 16 resolve at s6. Before that, the expected ones fail:
  - The B and R5 configs before s6, because public asparagus has no BIG-FOMO configs or `model/primus_b`.
  - The UltraDino preterm finetune before s4 and at b0.

  The resolved diffs between steps are the ones listed under each step.
- `fomo3M_ResEnc_B.ckpt` was loaded on CPU into the networks F2–F4 build at s0, and at #117's head into those and
  B3's probe. The segmentation net (2 modalities) gets all 446 other encoder tensors unchanged, and its stem is the
  pretrained one repeated over the modalities and divided by 2. The regression net and #117's concat classifier and
  probe get all 448 unchanged. The 3-modality early-fusion classifier gets 446, but not the stem (see F3 at s6).
- `fomo3M_Primus_B.ckpt` (781,250 steps, 413 epochs) was loaded on CPU with #117's code into the networks B2/R5, B4 and
  B5 build. All 281 encoder tensors load unchanged. Only `mask_token` and the MAE decoder are left out. Forward passes
  at 160³ work with 2 modalities (segmentation), 3 (infarct, 24,000 tokens for the probe) and 1 (brain age).
- The public merge order was simulated in a scratch clone. Only #29's repair conflicts. The final `main` has the same
  files as the s4 tree that the smoke test ran.
- CPU smoke tests on synthetic data at 64³, through `jobs/env.sh` and `jobs/checks.sh`, at s0 twice and at s4, with
  `compare_steps` and `band_check` on the results:
  - F1, F3 and the classification test of the reference checkpoint (now F5_cls). These ran with the earlier task names,
    with the same code path.
  - F4 and F5_reg on a synthetic brain-age task stored the way asparagus_preprocessing stores it (1-element label
    tensors).
  - In both, the two s0 runs are bit-identical, and s4 is bit-identical to s0, in losses, all weights and test
    predictions. F5_reg's test of the s0 checkpoint matches F4's own test exactly.
- `jobs/fingerprint.sh` ran outside a scheduler with the variables Torque sets, started from another directory. It moved
  to `$PBS_O_WORKDIR`, wrote `logs/fingerprint_<job number>.out`, and took GPU 2 from a `$PBS_GPUFILE` line
  `node17-gpu2`. Its F4 was bit-identical to the earlier s0 runs. The `#PBS` resource lines themselves were not
  submitted anywhere.
- The segmentation test on a local copy of SEG003_ISLES22_ADCDWI with its raw labels, with the s0 code:
  - Each test case's own preprocessed label, sent through the test path (padding to 160 slices, reverse
    preprocessing, the confusion matrix against the raw label), scores dice 1.000 on 6 cases. So predictions and raw
    labels line up.
  - F2 (64 × 64 × 160 patches, 6 steps, CPU) and F5_seg ran through `jobs/checks.sh` on a 2-case test split. F5_seg's
    test of the F2 checkpoint matches F2's own test exactly.
- Not covered locally: GPU or bf16 numerics, the real datasets at full size, and running the B, R5 and D checks end
  to end. The H100 runs cover those.
