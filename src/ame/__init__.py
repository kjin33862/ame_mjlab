"""AME perceptive locomotion for the Unitree G1, ported to mjlab.

The recipe — terrain families, the elevation scan, the AME-2 reward stack and
guards, the terrain-attention encoder and the two-stage schedule — is a set of
``apply_*`` mutators over mjlab's G1 rough velocity task, so pieces can be
reused on other tasks.  Importing the package (mjlab does it through the
``mjlab.tasks`` entry point) registers the from-scratch tasks:

* ``Ame-Velocity-Rough-G1`` — dense AME encoder, rebalanced AME-2 rewards;
* ``Delta-Velocity-Rough-G1`` — the same task with the DELTA encoder;
* ``Ame-Stage1-Velocity-Rough-G1`` / ``Ame-Stage2-Velocity-Rough-G1`` —
  SII-FUSC's two-stage schedule (clean perception, then noise and DR);
* ``Ame-Mjlab-Gap-Velocity-Rough-G1`` — the dense AME encoder on the gap
  board under mjlab's G1 rewards, with the deployment actor observations;
* ``Ame-Mjlab-Gap-Progress-Velocity-Rough-G1`` — the same task promoted on
  progress along the command instead of speed (``rule="progress"``);
* ``Ame-Mjlab-Gap-ProgressHeading-Velocity-Rough-G1`` — the progress task
  with mjlab's heading commands back on (30 % of commands steer to a world
  heading);
* ``Ame-Mjlab-Gap-ProgressHeading-SGS-Velocity-Rough-G1`` — the heading task
  with Success-Guided Sampling of terrain levels in place of the promotion
  ladder (``ame.mdp.sgs``);
* ``Ame-Mjlab-Gap-ProgressHeading-AlphaNIST-Velocity-Rough-G1`` — the SGS task
  with AlphaNIST's sampling parameters (``ALPHANIST_SGS_PARAMS``: weight
  ``sqrt(p (1 - p))``, normalized);
* ``Ame-Mjlab-Gap-Edge-SGS-Velocity-Rough-G1`` — the SGS task with a centre
  spawn (within 0.5 m of the tile centre, uniform heading) and first passage
  to the tile edge as SGS's success (``apply_centre_spawn``,
  ``apply_edge_success``, ``EDGE_DISTANCE``);
* ``Ame-Mjlab-Gap-Edge-SGS-AngStd-Velocity-Rough-G1`` — the edge SGS task
  with the ``track_angular_velocity`` reward's std at ``sqrt(0.25)``
  (``ang_vel_std``);
* ``Ame-Mjlab-Gap-Edge-SGS-AngW4-Velocity-Rough-G1`` — the edge SGS task
  with the ``track_angular_velocity`` reward's weight at 4.0 instead of 2.0
  (``ang_vel_weight``; std stays mjlab's ``sqrt(0.5)``);
* ``Ame-Mjlab-Gap-Edge-SGS-AngW4Z-Velocity-Rough-G1`` — the AngW4 task with
  the yaw term made yaw-rate only: ``track_ang_vel_z_world_exp`` on the
  pelvis (world frame, no roll / pitch in the error), std ``sqrt(0.5)``,
  weight 4.0 (``ang_vel_z_only``);
* ``Ame-Mjlab-Gap-Edge-SGS-AngW4Z-AlphaNIST-Velocity-Rough-G1`` — the AngW4Z
  task with AlphaNIST's sampling parameters (``ALPHANIST_SGS_PARAMS``);
* ``Ame-Mjlab-Gap-Edge-SGS-AngW4Z-Contact-Velocity-Rough-G1`` — the AngW4Z
  task plus the AME task's contact package (``ame_contact``: illegal-contact
  termination, ``undesired_contacts`` and ``termination_penalty``);
* ``Ame-Mjlab-Gap-Edge-SGS-AngW4Z-Contact-Foothold-Velocity-Rough-G1`` — the
  Contact task plus the BeamDojo-style foothold reward (``foothold``: share of
  sole points more than 10 cm above the terrain while in contact) in its own
  reward group under a double critic (``double_critic_ppo_runner_cfg``,
  A = 1.0 A1 + 0.25 A2), one-sided ``foot_clearance`` / ``foot_swing_height``
  (``one_sided_clearance``: only a foot below the 10 cm target is penalised)
  and the per-swing clearance-cost log over gaps (``swing_diagnostics``).
  ``illegal_contact`` keeps counting self-contact.  The delta, the one-sided
  switch and the self-contact choice were picked from the contact run's
  evaluation (notes/report_foothold_impl.md, section 11);
* ``Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-Velocity-Rough-G1``
  — the Foothold task with AlphaNIST's sampling parameters mixed with 20 %
  uniform over each family's levels (``ALPHANIST_MIX20_SGS_PARAMS``) and
  ``foothold_delta`` 0.30 m instead of 0.10;
* ``Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-StrideFree-Velocity-Rough-G1``
  — the FootholdD30 task with ``track_linear_velocity`` on a 1.0 s moving
  average of the pelvis's yaw-frame xy velocity (``lin_vel_ema_tau``) and the
  ``pose`` walking std of hip pitch, hip roll and knee doubled
  (``walking_posture_std_scale``); weights and the tracking std unchanged;
* ``Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AR025-Stag-Velocity-Rough-G1``
  — the FootholdD30 task with ``action_rate_l2`` at -0.025 instead of -0.1 and a
  ``stagnation`` termination (command above 0.3 m/s for 5 s, pelvis moved
  < 0.5 m), charged by the existing ``termination_penalty``;
* ``Ame-Mjlab-Gap-Edge-AlphaNIST-Contact-FootholdD30-GoalReach-Rough-G1`` —
  AME-2-style goal reaching on the FootholdD30 board (``ame_goal_env_cfg``):
  one goal per 16 s episode, the four AME-2 task rewards in place of velocity
  tracking, AME-2's stagnation termination and -10/dt termination penalty,
  ``action_rate_l2`` -0.025, SGS success = goal reached
  (notes/goal_reach/report.md).
* ``Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdV2-Progress-Velocity-Rough-G1``
  — the FootholdD30 task (same flags) with the ``foothold`` term replaced by
  ``foothold_v2`` (per touchdown, x^2 of the sole off fraction over the first
  0.1 s of stance, delta 0.05 m, weight -1, double-critic group 2) and a
  ``progress_shortfall`` term (max(0, 0.8 - progress ratio over 1 s), weight -2,
  group 1) (:mod:`ame.mdp.foothold_v2`, notes/feasibility_v2/report.md).
* ``Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdV2-Progress-AMP-Velocity-Rough-G1``
  — the FootholdV2-Progress task exactly, trained with AMP (:mod:`ame.amp`:
  AMP_mjlab's 17 walk / jog / idle-turn clips, style reward in group 1).
* ``Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Velocity-Rough-G1``
  — the FootholdD30 task exactly, trained with AMPv2
  (:class:`ame.amp.AmpV2DoubleCriticPPO`: the discriminator on AMP_mjlab's
  schedule — own Adam, fixed lr 1e-3, 20 steps of N*T/4 per iteration — and
  group 1 = 0.5 style + 0.5 task).
* ``Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-Velocity-Rough-G1``
  — the D30-AMPv2 task with SMP-style gating
  (:class:`ame.amp.AmpV2ProductDoubleCriticPPO`): group 1 =
  ``24 * k_lin * k_yaw * r_style`` + upright + termination / safety / swing
  terms; pose, body_ang_vel, angular_momentum, soft_landing, air_time dropped
  (notes/product_reward.md).
* ``Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-Velocity-Rough-G1``
  — the AMPv2-Product task with ``action_rate_l2`` -0.1 -> -0.025 (nothing
  else changed).
* ``Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-HTrack-Velocity-Rough-G1``
  — the AR025 task with only the product's linear-velocity kernel changed:
  horizontal error in the root yaw frame (no vertical velocity) and std
  0.3 / sqrt(ln 3) (k = 1/3 at 0.3 m/s) instead of mjlab's 0.5 with v_z.
* ``Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-FH10Stance-Velocity-Rough-G1``
  — the AR025 task with the per-step ``foothold`` term (delta 0.30 m) replaced by
  ``foothold_stance`` (:mod:`ame.mdp.foothold_stance`: delta 0.10 m, the max
  unsupported share of each stance charged once at lift-off, weight -1.0, same
  double critic 1.0 : 0.25); nothing else changed.
* ``Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-Velocity-Rough-G1``
  — the AR025 task (env and reward unchanged) trained with the conditioned AMP
  (:mod:`ame.cond_amp`): one discriminator conditioned on the motion group(s)
  routed from the env's command and its tile type, grouped expert data in
  ``~/ref/amp_groups`` (notes/cond_amp_design.md).
* ``Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-H-Velocity-Rough-G1``
  — the CondAMP task with only the product's linear-velocity kernel changed to
  HTrack's horizontal-only term (root yaw frame, no vertical velocity) at
  mjlab's std 0.5 (HTrack: 0.3 / sqrt(ln 3)).
* ``Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-AME2Contact-FootholdD30-AMP-Velocity-Rough-G1``
  — the FootholdD30 task with AME-2's contact rule (no termination on a
  non-foot contact, which ``undesired_contacts`` penalises; termination on a
  torso / pelvis force > 400 N after 1 s), trained with AMP
  (notes/amp_check/report.md).

Train / play with mjlab's own CLIs::

    uv run train Ame-Velocity-Rough-G1
    uv run play  Ame-Velocity-Rough-G1 --checkpoint <ckpt>
"""

from __future__ import annotations

import math

from mjlab.tasks.registry import register_mjlab_task

from ame.env_cfg import (
  EDGE_DISTANCE,
  STRIDE_FREE_WALKING_STD_SCALE,
  ame_gap_ame2_contact_env_cfg,
  ame_gap_ar_stag_env_cfg,
  ame_gap_env_cfg,
  ame_gap_foothold_v2_env_cfg,
  ame_goal_env_cfg,
  ame_rough_env_cfg,
  ame_stage_env_cfg,
  apply_action_rate_weight,
  apply_amp_product_rewards,
  apply_foothold_stance,
  apply_goal_play,
  apply_goal_reach_condamp,
  apply_horizontal_lin_track,
)
from ame.mdp.sgs import ALPHANIST_SGS_PARAMS, UNIFORM_MIX_KEY
from ame.rl_cfg import (
  amp_double_critic_ppo_runner_cfg,
  amp_foothold_v2_double_critic_ppo_runner_cfg,
  ampv2_double_critic_ppo_runner_cfg,
  ampv2_product_double_critic_ppo_runner_cfg,
  ampv2_product_fh10stance_double_critic_ppo_runner_cfg,
  ame_symmetric_ppo_runner_cfg,
  condamp_h_kit32_runner_cfg,
  condamp_h_kit32_turn_runner_cfg,
  condamp_v2_product_double_critic_ppo_runner_cfg,
  delta_ppo_runner_cfg,
  double_critic_ppo_runner_cfg,
  goal_condamp_runner_cfg,
  foothold_v2_double_critic_ppo_runner_cfg,
  goal_double_critic_ppo_runner_cfg,
)

register_mjlab_task(
  task_id="Ame-Velocity-Rough-G1",
  env_cfg=ame_rough_env_cfg(),
  play_env_cfg=ame_rough_env_cfg(play=True),
  rl_cfg=ame_symmetric_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Delta-Velocity-Rough-G1",
  env_cfg=ame_rough_env_cfg(),
  play_env_cfg=ame_rough_env_cfg(play=True),
  rl_cfg=delta_ppo_runner_cfg(),
)

for _stage in (1, 2):
  register_mjlab_task(
    task_id=f"Ame-Stage{_stage}-Velocity-Rough-G1",
    env_cfg=ame_stage_env_cfg(_stage),
    play_env_cfg=ame_stage_env_cfg(_stage, play=True),
    rl_cfg=ame_symmetric_ppo_runner_cfg(),
  )

register_mjlab_task(
  task_id="Ame-Mjlab-Gap-Velocity-Rough-G1",
  env_cfg=ame_gap_env_cfg(),
  play_env_cfg=ame_gap_env_cfg(play=True),
  rl_cfg=ame_symmetric_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Ame-Mjlab-Gap-Progress-Velocity-Rough-G1",
  env_cfg=ame_gap_env_cfg(rule="progress"),
  play_env_cfg=ame_gap_env_cfg(play=True, rule="progress"),
  rl_cfg=ame_symmetric_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Ame-Mjlab-Gap-ProgressHeading-Velocity-Rough-G1",
  env_cfg=ame_gap_env_cfg(rule="progress", heading_command=True),
  play_env_cfg=ame_gap_env_cfg(play=True, rule="progress", heading_command=True),
  rl_cfg=ame_symmetric_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Ame-Mjlab-Gap-ProgressHeading-SGS-Velocity-Rough-G1",
  env_cfg=ame_gap_env_cfg(rule="progress", heading_command=True, sgs=True),
  play_env_cfg=ame_gap_env_cfg(
    play=True, rule="progress", heading_command=True, sgs=True
  ),
  rl_cfg=ame_symmetric_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Ame-Mjlab-Gap-ProgressHeading-AlphaNIST-Velocity-Rough-G1",
  env_cfg=ame_gap_env_cfg(
    rule="progress",
    heading_command=True,
    sgs=True,
    sgs_params=ALPHANIST_SGS_PARAMS,
  ),
  play_env_cfg=ame_gap_env_cfg(
    play=True, rule="progress", heading_command=True, sgs=True
  ),
  rl_cfg=ame_symmetric_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Ame-Mjlab-Gap-Edge-SGS-Velocity-Rough-G1",
  env_cfg=ame_gap_env_cfg(
    rule="progress",
    heading_command=True,
    sgs=True,
    centre_spawn=True,
    edge_distance=EDGE_DISTANCE,
  ),
  play_env_cfg=ame_gap_env_cfg(
    play=True, rule="progress", heading_command=True, sgs=True
  ),
  rl_cfg=ame_symmetric_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Ame-Mjlab-Gap-Edge-SGS-AngStd-Velocity-Rough-G1",
  env_cfg=ame_gap_env_cfg(
    rule="progress",
    heading_command=True,
    sgs=True,
    centre_spawn=True,
    edge_distance=EDGE_DISTANCE,
    ang_vel_std=math.sqrt(0.25),
  ),
  play_env_cfg=ame_gap_env_cfg(
    play=True,
    rule="progress",
    heading_command=True,
    sgs=True,
    ang_vel_std=math.sqrt(0.25),
  ),
  rl_cfg=ame_symmetric_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Ame-Mjlab-Gap-Edge-SGS-AngW4-Velocity-Rough-G1",
  env_cfg=ame_gap_env_cfg(
    rule="progress",
    heading_command=True,
    sgs=True,
    centre_spawn=True,
    edge_distance=EDGE_DISTANCE,
    ang_vel_weight=4.0,
  ),
  play_env_cfg=ame_gap_env_cfg(
    play=True,
    rule="progress",
    heading_command=True,
    sgs=True,
    ang_vel_weight=4.0,
  ),
  rl_cfg=ame_symmetric_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Ame-Mjlab-Gap-Edge-SGS-AngW4Z-Velocity-Rough-G1",
  env_cfg=ame_gap_env_cfg(
    rule="progress",
    heading_command=True,
    sgs=True,
    centre_spawn=True,
    edge_distance=EDGE_DISTANCE,
    ang_vel_weight=4.0,
    ang_vel_z_only=True,
  ),
  play_env_cfg=ame_gap_env_cfg(
    play=True,
    rule="progress",
    heading_command=True,
    sgs=True,
    ang_vel_weight=4.0,
    ang_vel_z_only=True,
  ),
  rl_cfg=ame_symmetric_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Ame-Mjlab-Gap-Edge-SGS-AngW4Z-AlphaNIST-Velocity-Rough-G1",
  env_cfg=ame_gap_env_cfg(
    rule="progress",
    heading_command=True,
    sgs=True,
    sgs_params=ALPHANIST_SGS_PARAMS,
    centre_spawn=True,
    edge_distance=EDGE_DISTANCE,
    ang_vel_weight=4.0,
    ang_vel_z_only=True,
  ),
  play_env_cfg=ame_gap_env_cfg(
    play=True,
    rule="progress",
    heading_command=True,
    sgs=True,
    ang_vel_weight=4.0,
    ang_vel_z_only=True,
  ),
  rl_cfg=ame_symmetric_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Ame-Mjlab-Gap-Edge-SGS-AngW4Z-Contact-Velocity-Rough-G1",
  env_cfg=ame_gap_env_cfg(
    rule="progress",
    heading_command=True,
    sgs=True,
    centre_spawn=True,
    edge_distance=EDGE_DISTANCE,
    ang_vel_weight=4.0,
    ang_vel_z_only=True,
    ame_contact=True,
  ),
  play_env_cfg=ame_gap_env_cfg(
    play=True,
    rule="progress",
    heading_command=True,
    sgs=True,
    ang_vel_weight=4.0,
    ang_vel_z_only=True,
    ame_contact=True,
  ),
  rl_cfg=ame_symmetric_ppo_runner_cfg(),
)

FOOTHOLD_TASK_FLAGS = {
  "foothold": True,
  "foothold_delta": 0.10,
  "one_sided_clearance": True,
  "swing_diagnostics": True,
}
"""The Foothold task's switches on top of the Contact task (the double critic is
its runner cfg).  ``foothold_delta`` 0.10: the smallest of 0.02 / 0.05 / 0.10
whose touchdown false-positive share stays below 2 % on flat, wave and
random_rough (0.1 % / 0.7 % / 1.2 %; 0.05 gives 3.6 % / 9.3 % / 17.5 %).
``one_sided_clearance`` on: over gaps the two-sided clearance + swing-height
cost per swing is 7.8x that of other swings (stones levels 1-9).  Both measured
on the contact run's model_9999 (notes/eval_foothold.py)."""

register_mjlab_task(
  task_id="Ame-Mjlab-Gap-Edge-SGS-AngW4Z-Contact-Foothold-Velocity-Rough-G1",
  env_cfg=ame_gap_env_cfg(
    rule="progress",
    heading_command=True,
    sgs=True,
    centre_spawn=True,
    edge_distance=EDGE_DISTANCE,
    ang_vel_weight=4.0,
    ang_vel_z_only=True,
    ame_contact=True,
    **FOOTHOLD_TASK_FLAGS,
  ),
  play_env_cfg=ame_gap_env_cfg(
    play=True,
    rule="progress",
    heading_command=True,
    sgs=True,
    ang_vel_weight=4.0,
    ang_vel_z_only=True,
    ame_contact=True,
    **FOOTHOLD_TASK_FLAGS,
  ),
  rl_cfg=double_critic_ppo_runner_cfg(),
)

FOOTHOLD_D30_TASK_FLAGS = {**FOOTHOLD_TASK_FLAGS, "foothold_delta": 0.30}
"""The Foothold task's switches with ``foothold_delta`` 0.30 m: above the
board's tallest stair riser (0.20 m at level 9), so a sole point hanging over a
stair edge is no longer counted as unsupported, while a point over a stone gap
(floor 2.0 m down) still is."""

ALPHANIST_MIX20_SGS_PARAMS = {**ALPHANIST_SGS_PARAMS, UNIFORM_MIX_KEY: 0.2}
"""AlphaNIST sampling mixed with 20 % uniform over each family's levels:
``0.8 * AlphaNIST + 0.2 / L``, so every level keeps at least 2 % (L = 10) and
p = 0 levels (stones 3-9 in the Foothold run) keep being sampled and their
buffers refreshed."""

register_mjlab_task(
  task_id="Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-Velocity-Rough-G1",
  env_cfg=ame_gap_env_cfg(
    rule="progress",
    heading_command=True,
    sgs=True,
    sgs_params=ALPHANIST_MIX20_SGS_PARAMS,
    centre_spawn=True,
    edge_distance=EDGE_DISTANCE,
    ang_vel_weight=4.0,
    ang_vel_z_only=True,
    ame_contact=True,
    **FOOTHOLD_D30_TASK_FLAGS,
  ),
  play_env_cfg=ame_gap_env_cfg(
    play=True,
    rule="progress",
    heading_command=True,
    sgs=True,
    ang_vel_weight=4.0,
    ang_vel_z_only=True,
    ame_contact=True,
    **FOOTHOLD_D30_TASK_FLAGS,
  ),
  rl_cfg=double_critic_ppo_runner_cfg(),
)

STRIDE_FREE_FLAGS = {
  "lin_vel_ema_tau": 1.0,
  "walking_posture_std_scale": STRIDE_FREE_WALKING_STD_SCALE,
}
"""The StrideFree task's reward switches: linear velocity tracked on a 1.0 s
moving average of the pelvis's yaw-frame xy velocity, and the walking posture
std of hip pitch, hip roll and knee doubled."""

register_mjlab_task(
  task_id=(
    "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-StrideFree"
    "-Velocity-Rough-G1"
  ),
  env_cfg=ame_gap_env_cfg(
    rule="progress",
    heading_command=True,
    sgs=True,
    sgs_params=ALPHANIST_MIX20_SGS_PARAMS,
    centre_spawn=True,
    edge_distance=EDGE_DISTANCE,
    ang_vel_weight=4.0,
    ang_vel_z_only=True,
    ame_contact=True,
    **FOOTHOLD_D30_TASK_FLAGS,
    **STRIDE_FREE_FLAGS,
  ),
  play_env_cfg=ame_gap_env_cfg(
    play=True,
    rule="progress",
    heading_command=True,
    sgs=True,
    ang_vel_weight=4.0,
    ang_vel_z_only=True,
    ame_contact=True,
    **FOOTHOLD_D30_TASK_FLAGS,
    **STRIDE_FREE_FLAGS,
  ),
  rl_cfg=double_critic_ppo_runner_cfg(),
)

AR025_STAG_TASK = (
  "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AR025-Stag-Velocity-Rough-G1"
)
FOOTHOLD_D30_GAP_FLAGS = {
  "rule": "progress",
  "heading_command": True,
  "sgs": True,
  "ang_vel_weight": 4.0,
  "ang_vel_z_only": True,
  "ame_contact": True,
  **FOOTHOLD_D30_TASK_FLAGS,
}
"""The FootholdD30 task's ``ame_gap_env_cfg`` flags shared by train and play
(training adds the SGS params, the centre spawn and the edge distance)."""
FOOTHOLD_D30_TRAIN_FLAGS = {
  **FOOTHOLD_D30_GAP_FLAGS,
  "sgs_params": ALPHANIST_MIX20_SGS_PARAMS,
  "centre_spawn": True,
  "edge_distance": EDGE_DISTANCE,
}

register_mjlab_task(
  task_id=AR025_STAG_TASK,
  env_cfg=ame_gap_ar_stag_env_cfg(**FOOTHOLD_D30_TRAIN_FLAGS),
  play_env_cfg=ame_gap_ar_stag_env_cfg(play=True, **FOOTHOLD_D30_GAP_FLAGS),
  rl_cfg=double_critic_ppo_runner_cfg(),
)

GOAL_REACH_TASK = "Ame-Mjlab-Gap-Edge-AlphaNIST-Contact-FootholdD30-GoalReach-Rough-G1"

register_mjlab_task(
  task_id=GOAL_REACH_TASK,
  env_cfg=ame_goal_env_cfg(**FOOTHOLD_D30_TRAIN_FLAGS),
  play_env_cfg=ame_goal_env_cfg(play=True, **FOOTHOLD_D30_TRAIN_FLAGS),
  rl_cfg=goal_double_critic_ppo_runner_cfg(),
)

FOOTHOLD_V2_PROGRESS_TASK = (
  "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdV2-Progress-Velocity-Rough-G1"
)

register_mjlab_task(
  task_id=FOOTHOLD_V2_PROGRESS_TASK,
  env_cfg=ame_gap_foothold_v2_env_cfg(**FOOTHOLD_D30_TRAIN_FLAGS),
  play_env_cfg=ame_gap_foothold_v2_env_cfg(play=True, **FOOTHOLD_D30_GAP_FLAGS),
  rl_cfg=foothold_v2_double_critic_ppo_runner_cfg(),
)

FOOTHOLD_V2_PROGRESS_AMP_TASK = (
  "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdV2-Progress-AMP-Velocity-Rough-G1"
)

register_mjlab_task(
  task_id=FOOTHOLD_V2_PROGRESS_AMP_TASK,
  env_cfg=ame_gap_foothold_v2_env_cfg(**FOOTHOLD_D30_TRAIN_FLAGS),
  play_env_cfg=ame_gap_foothold_v2_env_cfg(play=True, **FOOTHOLD_D30_GAP_FLAGS),
  rl_cfg=amp_foothold_v2_double_critic_ppo_runner_cfg(),
)

AME2_CONTACT_D30_AMP_TASK = (
  "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-AME2Contact-FootholdD30-AMP-Velocity-Rough-G1"
)

register_mjlab_task(
  task_id=AME2_CONTACT_D30_AMP_TASK,
  env_cfg=ame_gap_ame2_contact_env_cfg(**FOOTHOLD_D30_TRAIN_FLAGS),
  play_env_cfg=ame_gap_ame2_contact_env_cfg(play=True, **FOOTHOLD_D30_GAP_FLAGS),
  rl_cfg=amp_double_critic_ppo_runner_cfg(),
)

FOOTHOLD_D30_AMPV2_TASK = (
  "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Velocity-Rough-G1"
)

register_mjlab_task(
  task_id=FOOTHOLD_D30_AMPV2_TASK,
  env_cfg=ame_gap_env_cfg(
    rule="progress",
    heading_command=True,
    sgs=True,
    sgs_params=ALPHANIST_MIX20_SGS_PARAMS,
    centre_spawn=True,
    edge_distance=EDGE_DISTANCE,
    ang_vel_weight=4.0,
    ang_vel_z_only=True,
    ame_contact=True,
    **FOOTHOLD_D30_TASK_FLAGS,
  ),
  play_env_cfg=ame_gap_env_cfg(
    play=True,
    rule="progress",
    heading_command=True,
    sgs=True,
    ang_vel_weight=4.0,
    ang_vel_z_only=True,
    ame_contact=True,
    **FOOTHOLD_D30_TASK_FLAGS,
  ),
  rl_cfg=ampv2_double_critic_ppo_runner_cfg(),
)

FOOTHOLD_D30_AMPV2_PRODUCT_TASK = (
  "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-Velocity-Rough-G1"
)


def _ampv2_product_env_cfg(play: bool = False):
  """The FOOTHOLD_D30_AMPV2_TASK env (same arguments) with the product reward stack."""
  if play:
    cfg = ame_gap_env_cfg(
      play=True,
      rule="progress",
      heading_command=True,
      sgs=True,
      ang_vel_weight=4.0,
      ang_vel_z_only=True,
      ame_contact=True,
      **FOOTHOLD_D30_TASK_FLAGS,
    )
  else:
    cfg = ame_gap_env_cfg(
      rule="progress",
      heading_command=True,
      sgs=True,
      sgs_params=ALPHANIST_MIX20_SGS_PARAMS,
      centre_spawn=True,
      edge_distance=EDGE_DISTANCE,
      ang_vel_weight=4.0,
      ang_vel_z_only=True,
      ame_contact=True,
      **FOOTHOLD_D30_TASK_FLAGS,
    )
  apply_amp_product_rewards(cfg)
  return cfg


register_mjlab_task(
  task_id=FOOTHOLD_D30_AMPV2_PRODUCT_TASK,
  env_cfg=_ampv2_product_env_cfg(),
  play_env_cfg=_ampv2_product_env_cfg(play=True),
  rl_cfg=ampv2_product_double_critic_ppo_runner_cfg(),
)


FOOTHOLD_D30_AMPV2_PRODUCT_AR025_TASK = (
  "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-Velocity-Rough-G1"
)
AMPV2_PRODUCT_AR025_ACTION_RATE = -0.025


def _ampv2_product_ar025_env_cfg(play: bool = False):
  """The AMPv2-Product env with ``action_rate_l2`` at -0.025 (was -0.1)."""
  cfg = _ampv2_product_env_cfg(play=play)
  apply_action_rate_weight(cfg, AMPV2_PRODUCT_AR025_ACTION_RATE)
  return cfg


register_mjlab_task(
  task_id=FOOTHOLD_D30_AMPV2_PRODUCT_AR025_TASK,
  env_cfg=_ampv2_product_ar025_env_cfg(),
  play_env_cfg=_ampv2_product_ar025_env_cfg(play=True),
  rl_cfg=ampv2_product_double_critic_ppo_runner_cfg(),
)


FOOTHOLD_D30_AMPV2_PRODUCT_AR025_HTRACK_TASK = (
  "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-HTrack-Velocity-Rough-G1"
)


def _ampv2_product_ar025_htrack_env_cfg(play: bool = False):
  """The AR025 env with only ``track_linear_velocity`` (the k_lin of the AMP
  product) made horizontal-only in the root yaw frame (no vertical velocity)
  and tighter (k = 1/3 at 0.3 m/s); nothing else changes."""
  cfg = _ampv2_product_ar025_env_cfg(play=play)
  apply_horizontal_lin_track(cfg)
  return cfg


register_mjlab_task(
  task_id=FOOTHOLD_D30_AMPV2_PRODUCT_AR025_HTRACK_TASK,
  env_cfg=_ampv2_product_ar025_htrack_env_cfg(),
  play_env_cfg=_ampv2_product_ar025_htrack_env_cfg(play=True),
  rl_cfg=ampv2_product_double_critic_ppo_runner_cfg(),
)


FOOTHOLD_D30_AMPV2_PRODUCT_AR025_FH10STANCE_TASK = (
  "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-FH10Stance-Velocity-Rough-G1"
)


def _ampv2_product_ar025_fh10stance_env_cfg(play: bool = False):
  """The AR025 env with the per-step ``foothold`` term (delta 0.30) replaced by
  ``foothold_stance`` (delta 0.10, max share per stance, paid at lift-off,
  same weight -1.0); nothing else changes."""
  cfg = _ampv2_product_ar025_env_cfg(play=play)
  apply_foothold_stance(cfg)
  return cfg


register_mjlab_task(
  task_id=FOOTHOLD_D30_AMPV2_PRODUCT_AR025_FH10STANCE_TASK,
  env_cfg=_ampv2_product_ar025_fh10stance_env_cfg(),
  play_env_cfg=_ampv2_product_ar025_fh10stance_env_cfg(play=True),
  rl_cfg=ampv2_product_fh10stance_double_critic_ppo_runner_cfg(),
)


FOOTHOLD_D30_AMPV2_PRODUCT_AR025_CONDAMP_TASK = (
  "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-Velocity-Rough-G1"
)

register_mjlab_task(
  task_id=FOOTHOLD_D30_AMPV2_PRODUCT_AR025_CONDAMP_TASK,
  env_cfg=_ampv2_product_ar025_env_cfg(),
  play_env_cfg=_ampv2_product_ar025_env_cfg(play=True),
  rl_cfg=condamp_v2_product_double_critic_ppo_runner_cfg(),
)


FOOTHOLD_D30_AMPV2_PRODUCT_AR025_CONDAMP_H_TASK = (
  "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-H-Velocity-Rough-G1"
)
CONDAMP_H_LIN_STD = 0.5
"""mjlab's ``track_linear_velocity`` std, kept: only the error changes (horizontal, yaw frame)."""


def _ampv2_product_ar025_condamp_h_env_cfg(play: bool = False):
  """The CondAMP env (= AR025) with ``track_linear_velocity`` (the k_lin of the
  AMP product) made horizontal-only in the root yaw frame (HTrack's term, no
  vertical velocity) at mjlab's std 0.5; nothing else changes."""
  cfg = _ampv2_product_ar025_env_cfg(play=play)
  apply_horizontal_lin_track(cfg, std=CONDAMP_H_LIN_STD)
  return cfg


register_mjlab_task(
  task_id=FOOTHOLD_D30_AMPV2_PRODUCT_AR025_CONDAMP_H_TASK,
  env_cfg=_ampv2_product_ar025_condamp_h_env_cfg(),
  play_env_cfg=_ampv2_product_ar025_condamp_h_env_cfg(play=True),
  rl_cfg=condamp_v2_product_double_critic_ppo_runner_cfg(),
)


FOOTHOLD_D30_AMPV2_PRODUCT_AR025_CONDAMP_H_KIT32_TASK = (
  "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-H-KIT32-Velocity-Rough-G1"
)

register_mjlab_task(
  task_id=FOOTHOLD_D30_AMPV2_PRODUCT_AR025_CONDAMP_H_KIT32_TASK,
  env_cfg=_ampv2_product_ar025_condamp_h_env_cfg(),
  play_env_cfg=_ampv2_product_ar025_condamp_h_env_cfg(play=True),
  rl_cfg=condamp_h_kit32_runner_cfg(),
)


FOOTHOLD_D30_AMPV2_PRODUCT_AR025_CONDAMP_H_KIT32_TURN_TASK = (
  "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-H-KIT32-Turn-Velocity-Rough-G1"
)

CONDAMP_TURN_REL_TURN_ENVS = 0.05


def _ampv2_product_ar025_condamp_h_turn_env_cfg(play: bool = False):
  """The CondAMP-H env with the ``twist`` command given a 5 % share of turn-in-place
  envs (vx = vy = 0, |wz| ~ U(0.3, 1.0)); see :mod:`ame.mdp.turn_command`."""
  from ame.mdp.turn_command import with_turn_in_place

  cfg = _ampv2_product_ar025_condamp_h_env_cfg(play=play)
  cfg.commands["twist"] = with_turn_in_place(cfg.commands["twist"], CONDAMP_TURN_REL_TURN_ENVS)
  return cfg


register_mjlab_task(
  task_id=FOOTHOLD_D30_AMPV2_PRODUCT_AR025_CONDAMP_H_KIT32_TURN_TASK,
  env_cfg=_ampv2_product_ar025_condamp_h_turn_env_cfg(),
  play_env_cfg=_ampv2_product_ar025_condamp_h_turn_env_cfg(play=True),
  rl_cfg=condamp_h_kit32_turn_runner_cfg(),
)


GOAL_CONDAMP_TASK = "Ame-Mjlab-Gap-Contact-FootholdD30-AR025-CondAMP-KIT32-Turn-GoalReach-Rough-G1"
GOAL_CONDAMP_SINENC_TASK = GOAL_CONDAMP_TASK.replace("GoalReach", "GoalReach-SinEnc")


def _goal_condamp_env_cfg(play: bool = False, sinusoidal: bool = False):
  """The CondAMP-H env turned into goal reaching (:func:`apply_goal_reach_condamp`,
  notes/goal_reach_design.md).  Play keeps the training board (goals are per tile)."""
  cfg = _ampv2_product_ar025_condamp_h_env_cfg(play=False)
  apply_goal_reach_condamp(cfg, sinusoidal=sinusoidal)
  if play:
    apply_goal_play(cfg)
  return cfg


for _task, _sin in ((GOAL_CONDAMP_TASK, False), (GOAL_CONDAMP_SINENC_TASK, True)):
  register_mjlab_task(
    task_id=_task,
    env_cfg=_goal_condamp_env_cfg(sinusoidal=_sin),
    play_env_cfg=_goal_condamp_env_cfg(play=True, sinusoidal=_sin),
    rl_cfg=goal_condamp_runner_cfg(),
  )
