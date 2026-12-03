# CondAMP-H + 32 KIT gap clips: plan (2026-12-02)

Not launched. The task is registered; the motion data does not exist yet and must be made on the training machine.

- Task: `Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-H-KIT32-Velocity-Rough-G1`
- Same as CondAMP-H except the data folder (`~/ref/amp_groups_kit32` instead of `~/ref/amp_groups`) and the run name.

## To do on the training machine

Check `git remote -v` first: push only to kjin33862/ame_mjlab, never to psrobotics/ame_mjlab.
Remote names differ between machines. Check for uncommitted work before switching to branch `condamp-h`.

1. Copy `~/ref/amp_groups` to `~/ref/amp_groups_kit32`. Leave the original unchanged.
2. Convert the 32 clips below from `~/ref/fleaven_kit/footlocked/`. Make a mirror of each with the same mirror
   function as the other groups (`tools_local/amp_groups/build_groups.py`). Total: 64 files.
   Mirror names end in `_M`. Label every transition `gap`, and nothing else. No data goes into git.
3. Check `user_dropped.json` in the new folder: it must not drop any of the 64.
4. Loader check: all 64 new clips load, only the gap count changes, and the other 9 group counts equal CondAMP-H's.
   Each mirror must have as many gap transitions as its original.
   Expected gap count if nothing is trimmed and the report's 7306 frames are at the loader's 50 fps:
   2 x (7306 - 32) = 14548. The 50 fps is assumed, not checked.
5. If `nvidia-smi` shows no other job: 2 iterations with few envs, and note the iteration time.
6. Build the task and compare its params with the CondAMP-H run's env.yaml and agent.yaml.
7. Compare the command below with `tools_local/autopilot/launch_train.sh`, which was not available when this was written.
8. Put `tools_local` in its own local git repo (eval tools only; no data, outputs or checkpoints).

## Launch command (only after "go")

```bash
cd ~/ame_mjlab_sgs
TASK=Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-H-KIT32-Velocity-Rough-G1
WANDB_TAGS=condamp,condamp_h,kit32,htrack,ar025,amp nohup .venv/bin/train "$TASK" \
  --env.scene.num-envs 1024 --agent.max-iterations 10000 --agent.seed 42 --agent.run-name condamp_h_kit32 \
  --agent.logger wandb --agent.wandb-project ame-g1 --agent.upload-model False \
  --video True --video-length 200 --video-interval 2400 > logs/train_condamp_h_kit32.log 2>&1 &
echo $!
```

This does not start the eval watcher. `launch_train.sh` does.

## The 32 clips

Rule: passes the keep rule, max IK error <= 5 mm, no joint-limit frame.

- FKIT_167_step_over_gap01_poses_100_jpos
- FKIT_167_step_over_gap06_poses_100_jpos
- FKIT_167_step_over_gap11_poses_100_jpos
- FKIT_183_step_over_gap01_poses_100_jpos
- FKIT_183_step_over_gap02_poses_100_jpos
- FKIT_183_step_over_gap04_poses_100_jpos
- FKIT_183_step_over_gap05_poses_100_jpos
- FKIT_183_step_over_gap06_poses_100_jpos
- FKIT_183_step_over_gap09_poses_100_jpos
- FKIT_205_step_over_gap06_poses_100_jpos
- FKIT_314_step_over_gap06_poses_100_jpos
- FKIT_314_step_over_gap08_poses_100_jpos
- FKIT_317_step_over_gap01_poses_100_jpos
- FKIT_317_step_over_gap02_poses_100_jpos
- FKIT_317_step_over_gap04_poses_100_jpos
- FKIT_317_step_over_gap05_poses_100_jpos
- FKIT_317_step_over_gap06_poses_100_jpos
- FKIT_317_step_over_gap08_poses_100_jpos
- FKIT_348_step_over_gap02_poses_100_jpos
- FKIT_348_step_over_gap08_poses_100_jpos
- FKIT_359_step_over_gap01_poses_100_jpos
- FKIT_359_step_over_gap04_poses_100_jpos
- FKIT_359_step_over_gap05_poses_100_jpos
- FKIT_3_step_over_gap01_poses_100_jpos
- FKIT_3_step_over_gap02_poses_100_jpos
- FKIT_3_step_over_gap09_poses_100_jpos
- FKIT_3_step_over_gap10_poses_100_jpos
- FKIT_424_step_over_gap06_poses_100_jpos
- FKIT_424_step_over_gap07_poses_100_jpos
- FKIT_425_step_over_gap04_poses_100_jpos
- FKIT_9_step_over_gap08_poses_100_jpos
- FKIT_9_step_over_gap10_poses_100_jpos
