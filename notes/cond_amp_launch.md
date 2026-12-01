# CondAMP launches

## 12-01: CondAMP-H (launched)

- **Task:** `Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-H-Velocity-Rough-G1`
  - CondAMP as built on 12-01: gap group empty (no fleaven KIT clip passes), no new BONES clips.
  - Plus horizontal-only linear-velocity tracking: HTrack's term, root yaw frame, x/y error, no v_z, at mjlab's std
    0.5 (HTrack used 0.3 / sqrt(ln 3)).
  - Config diff vs CondAMP: only `rewards.track_linear_velocity.func` (env and play); params, weight and the runner
    config are identical. Tests are in `tests/test_condamp_h.py`.
- **Commit / PID / start / ETA:** filled in below after launch.
- **Run:** 10,000 iterations, 1024 envs, seed 42, `tools_local/autopilot/launch_train.sh` (same command pattern as
  AR025 and HTrack), W&B name "12-01 CONDAMP-H gap-empty", tags condamp,condamp_h,htrack,ar025,amp.
- **Companions:**
  - eval watcher (`eval_` and `fixedeval_`, 6 episodes per fixed scene, every 1000 iterations);
  - stairs speed sweep (vx 0.3 / 0.5 / 0.8 / 1.2) at 1000 / 3000 / 5000 / 9999 (`sweep_driver.py`);
  - comparison with AR025 and HTrack at 1000 / 3000 (`tools_local/condamp/compare_driver.py`, W&B
    `compare-<id>`);
  - artifact `condamp_h_ckpt` after model_9999 (`upload_ckpt_artifact.py`, waits for the training PID).
- **Training logs:** per-group style (`Loss/condamp_style/<group>`, D(expert) / D(policy) per group) and terrain levels
  (`Curriculum/terrain_levels/*`) go to the training W&B run.

## 11-30: CondAMP (prepared, not run)

The section below was prepared for the CondAMP task itself and was never launched.

- **Task:** `Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-Velocity-Rough-G1`
- **Design and checks:** `notes/cond_amp_design.md`.
- **Same as AR025:** seed 42, 1024 envs, 10,000 iterations (last checkpoint `model_9999`). The env and reward configs
  are identical (same config hashes); only the algorithm differs.
- **Dataset:** `~/ref/amp_groups`, outside the repo.
  - Clips you drop go in `~/ref/amp_groups/user_dropped.json`, a list of clip names (a mirror is dropped with its
    original).
  - The loader re-reads that file at start-up, so check the minutes per group again before launching.

## 0. Pre-flight (read-only)

```bash
cd ~/ame_mjlab_sgs
git status --short src tests                     # only the CondAMP files below should be new / modified
ps -ww -eo pid,args | grep -E "bin/train Ame" | grep -v grep   # must print nothing (one GPU job at a time)
nvidia-smi --query-gpu=memory.used --format=csv  # < 1 GiB
.venv/bin/python -m pytest tests -q              # 215 passed, 1 skipped (onnxruntime) when prepared
.venv/bin/python notes/amp_check/config_hashes.py /tmp/hashes_now.txt   # 41 tasks; the 40 existing unchanged
```

## 1. Commit (branch `amp`), push to `mine` only

```bash
cd ~/ame_mjlab_sgs
git add src/ame/cond_amp.py src/ame/cond_amp_rules.py src/ame/rl_cfg.py src/ame/__init__.py \
        tests/test_cond_amp.py notes/cond_amp_design.md notes/cond_amp_design/ notes/cond_amp_launch.md \
        notes/kit_diagnosis.md
git -c user.name="Eojin Kang" -c user.email="ejyl0818@gmail.com" commit -F - <<'EOF'
Add D30-AMPv2-Product-AR025-CondAMP task: conditioned AMP (command + terrain groups)

AR025 (env, rewards, PPO, AMPv2 discriminator schedule, product reward) with one
discriminator conditioned on a multi-hot mask over 10 motion groups: 7 command
groups (standing incl. turning in place, sideways, backward, slow_forward, walk,
jog, arc) routed from each env's twist command by hard thresholds, plus at most
one terrain group (stairs_up / stairs_down / gap) from the env's tile type.
Expert windows are labelled by their actual motion and drawn from the routed
groups with the same mask as the policy sample.  Grouped dataset in
~/ref/amp_groups (tools_local/amp_groups/build_groups.py, not committed); the
gap group is empty: no fleaven KIT step_over_gap clip passes the keep rule
(notes/kit_diagnosis.md), so stepping-stone envs use their command group only.
Per-group style reward and D(expert) / D(policy) are logged.  Existing task
configs unchanged (hashes).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
git push mine amp            # never origin
```

## 2. Training (10k), W&B, eval watcher (fixed scenes, 6 episodes)

```bash
cd ~/ame_mjlab_sgs
TASK=Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-Velocity-Rough-G1
WATCH_EXTRA="--fixed-episodes 6" tools_local/autopilot/launch_train.sh \
  "$TASK" d30_ampv2_product_ar025_condamp_1024 condamp,ar025,amp 10000
```

`launch_train.sh` refuses to start if another training job is running or the GPU holds more than 1 GiB. It runs:

```
WANDB_TAGS=condamp,ar025,amp uv run train $TASK --env.scene.num-envs 1024 --agent.max-iterations 10000 \
  --agent.seed 42 --agent.run-name d30_ampv2_product_ar025_condamp_1024 --agent.logger wandb \
  --agent.wandb-project ame-g1 --agent.upload-model False --video True --video-length 200 --video-interval 2400
```

It then starts `tools_local/eval_watcher/watcher.py <run dir> --task $TASK --fixed-episodes 6`, which covers the
curriculum and fixed tracks every 1000 iterations.

## 3. W&B display name

Run this after the watcher has saved the training run's id; the script waits for it.

```bash
RUN=$(ls -td logs/rsl_rl/ame_g1/*_d30_ampv2_product_ar025_condamp_1024 | head -1)
ID=$(tools_local/wsenv/bin/python tools_local/condamp/rename_run.py --folder "$(basename "$RUN")" \
       --name "11-30 CONDAMP (cmd+terrain AMP)")
echo "$ID" | tee -a tools_local/autopilot/launches.log
```

## 4. Speed sweep and stepping-stones termination breakdown at 1000 / 3000 / 5000 / 10000

Both run on CPU and wait for each checkpoint.

```bash
nohup .venv/bin/python tools_local/sweep_driver.py --run-dir "$RUN" --task "$TASK" --train-id "$ID" \
  --iters 1000 3000 5000 9999 --tags condamp,ar025,amp > /dev/null 2>&1 &
nohup .venv/bin/python tools_local/condamp/stones_driver.py --run-dir "$RUN" --task "$TASK" --train-id "$ID" \
  --iters 1000 3000 5000 9999 --tags condamp,ar025,amp > /dev/null 2>&1 &
```

- **Speed sweep:**
  - Courses: stairs_up (15 cm, with a run-in) and all-flat.
  - vx 0.3 / 0.5 / 0.8 / 1.2, 16 envs × 20 s each.
  - Output: `notes/sweeps/<run>/sweep_<it>.json` and `table.md`, plus W&B run `sweep-v2-<id>`.
- **Stones breakdown:**
  - Fixed stones course, vx 0.3 / 0.5 / 0.8, 16 envs × 20 s.
  - Per termination: the term, the contact pair(s), and where it happened. Per episode: the number of stones
    crossed.
  - Output: `notes/sweeps/<run>/stones_<it>/` (`condamp.json`, `summary.txt`, `rows.json`), plus W&B run
    `stones-<id>`.
  - For comparison, AR025 / HTrack at model_9999 are in the 11-30 stones diagnosis.

## 5. Artifact upload of model_9999 as `condamp_ckpt`

This waits for training to exit, then uploads.

```bash
TRAIN_PID=$(ps -ww -eo pid,args | grep -E "bin/train $TASK" | grep -v grep | awk '{print $1}' | head -1)
nohup tools_local/wsenv/bin/python tools_local/upload_ckpt_artifact.py --run-dir "$RUN" --it 9999 \
  --artifact condamp_ckpt --label condamp --wait-pid "$TRAIN_PID" \
  > tools_local/autopilot/upload_condamp_ckpt.log 2>&1 &
```

## Rules while it runs

- Stop processes by PID only (record the PIDs above); no `pkill -f`.
- Don't stop the run for poor metrics. If it crashes, resume once from the last checkpoint and note it:

  ```bash
  WATCH_EXTRA="--fixed-episodes 6" tools_local/autopilot/launch_train.sh "$TASK" \
    d30_ampv2_product_ar025_condamp_1024 condamp,ar025,amp 10000 "$(basename "$RUN")" model_<last>.pt
  ```

- Never push to origin. Never print keys or tokens. No sudo.
