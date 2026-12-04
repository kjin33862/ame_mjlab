"""The AME rough-terrain task as mutators over mjlab's G1 rough velocity task.

mjlab's task already carries a simulator-tuned reward stack, actuator model
and domain randomisation, so the recipe layers only its own pieces:

* ``apply_terrain`` — the reference mix widened with mjlab primitives
  (:mod:`ame.terrains`), spawning on standable rows;
* ``apply_scan`` — the 33 x 21 yaw-aligned elevation scan as its own
  observation group (:mod:`ame.scan`);
* ``apply_twist_commands`` — heading control off, the command is the twist
  ``(vx, vy, wz)`` with ``vy`` open, so a higher-level planner can steer the
  policy anywhere in the twist box;
* ``apply_heading_commands`` — mjlab's heading control back on for 30 % of
  commands, for tasks that want it;
* ``apply_rewards`` — mjlab's stack, the AME-2 stack, or the rebalanced AME-2
  stack the registered tasks train on (:mod:`ame.reward_cfg`);
* ``apply_patch_spawn`` / ``apply_terrain_floor`` / ``add_tracking_metrics`` —
  on-stone spawns, a progress-gated terrain curriculum and honest per-step
  tracking metrics, for the gap-board task;
* ``apply_sgs`` — Success-Guided Sampling of terrain levels in place of the
  promotion ladder (:mod:`ame.mdp.sgs`);
* ``apply_centre_spawn`` / ``apply_edge_success`` — spawn near the tile
  centre with a uniform heading, and let SGS record first passage to the
  tile edge as success.

Each mutator is independent, so they compose onto other tasks; the factories
below are the from-scratch tasks.
"""

from __future__ import annotations

import math
from typing import Any

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_rough_env_cfg
from mjlab.tasks.velocity.mdp.rewards import feet_clearance as mjlab_feet_clearance
from mjlab.tasks.velocity.mdp.rewards import (
  feet_swing_height as mjlab_feet_swing_height,
)
from mjlab.tasks.velocity.mdp.rewards import (
  track_linear_velocity as mjlab_track_linear_velocity,
)
from mjlab.tasks.velocity.mdp.rewards import variable_posture
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from ame.mdp import rewards as ame_rew
from ame.mdp.curriculums import terrain_levels_floor
from ame.mdp.events import (
  CENTRE_SPAWN,
  LATTICE_YAWS,
  SPAWN_POSE,
  reset_root_state_at_centre,
  reset_root_state_on_patches,
)
from ame.mdp.foothold import (
  FEET_CONTACT_SENSOR,
  FOOTHOLD_DELTA,
  FOOTHOLD_WEIGHT,
  SOLE_SCAN_SENSOR,
  foot_sole_scan_cfg,
  foothold_reward_cfg,
)
from ame.mdp.foothold_stance import foothold_stance_reward_cfg
from ame.mdp.foothold_v2 import (
  foothold_v2_reward_cfg,
  progress_shortfall_reward_cfg,
)
from ame.mdp.goal import (
  GAIT_COMMAND,
  GOAL_COMMAND,
  GOAL_OBS_CLIP,
  GOAL_YAW_SCHEDULE,
  GoalCommandCfg,
  GoalGaitCommandCfg,
  goal_distance,
  goal_heading_tracking,
  goal_move_to_goal,
  goal_obs,
  goal_position_tracking,
  goal_stagnation,
  goal_stand_at_goal,
  terrain_levels_sgs_goal,
  time_left,
  velocity_stagnation,
)
from ame.mdp.goal_reach import (
  GoalDistanceCommandCfg,
  goal_obs_encoded,
  terrain_levels_goal,
)
from ame.mdp.metrics import (
  command_speed,
  edge_distance,
  pelvis_progress,
  pelvis_speed,
  pelvis_vel_error,
  pelvis_yaw_error,
)
from ame.mdp.sgs import SGS_PARAMS, terrain_levels_sgs, terrain_levels_sgs_edge
from ame.mdp.swing import (
  feet_clearance_one_sided,
  feet_swing_height_one_sided,
  swing_diagnostics_cfg,
)
from ame.reward_cfg import (
  apply_terrain_only_illegal_contact,
  apply_ame2_contact,
  apply_ame2_rewards,
  apply_ame2_torso_termination,
  rebalance,
)
from ame.scan import apply_scan
from ame.terrains import (
  ame_terrains_cfg,
  gap_board_cfg,
  play_board,
  stage_terrains_cfg,
)

REWARD_STACKS = ("mjlab", "ame2", "ame2_rebalanced")

NUM_ENVS = 1024
"""Default training env count (fits a 16 GB GPU; ~9.6 GB measured)."""

TWIST_RANGES = {
  "lin_vel_x": (-0.3, 1.5),
  "lin_vel_y": (-0.5, 0.5),
  "ang_vel_z": (-1.0, 1.0),
}
"""A small reverse band for gate manoeuvring; ``vy`` opened for the twist box."""

GAP_CURRICULUM = {"floor": 0, "rule": "tracking", "spawn_max": 2, "track_ratio": 0.6}
"""Rows 0-2 to start; a timed-out episode promotes only if it covered 60 % of
its commanded speed, a stall or an early fall demotes."""

EDGE_DISTANCE = 3.75
"""First-passage threshold, m of Chebyshev distance from the tile centre:
1/4 m inside the 4 m tile edge.  On the lattice it lies on the solid edge
ring at every row (the ring is at least 0.30 m wide), out of reach of a
robot walking in the pit; on the stairs it is on the outer flat; on the
height fields it is the flat border.  Picked offline against the success
audit's ground truth (logs/eval_results/success_audit)."""

STAGE_REWARDS = {
  # (stage 1, stage 2) weights, from the reference's FINETUNE conditionals.
  "feet_stumble": (-2.0, -5.0),
  "flat_orientation_l2": (-2.0, -5.0),
  "feet_air_time_variance": (-0.1, -0.7),
}


def apply_terrain(cfg: Any, gen: TerrainGeneratorCfg, play: bool = False) -> None:
  """Install ``gen``; spawn on rows 0-1 (row 5 of the mix is unlearnable
  from scratch and the curriculum promotes fast anyway)."""
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = play_board(gen) if play else gen
  cfg.scene.terrain.max_init_terrain_level = 1


def apply_twist_commands(cfg: Any) -> None:
  twist: Any = cfg.commands["twist"]
  twist.heading_command = False
  twist.rel_heading_envs = 0.0
  twist.rel_standing_envs = 0.05
  for axis, rng in TWIST_RANGES.items():
    setattr(twist.ranges, axis, rng)
  twist.ranges.heading = None  # mjlab refuses a heading range with heading off
  cfg.curriculum.pop("command_vel", None)  # would overwrite the ranges mid-run


def apply_heading_commands(cfg: Any) -> None:
  """Turn heading control back on with mjlab's velocity-task defaults: 30 %
  of commands steer ``wz`` to a world heading instead of a random yaw rate.
  Apply after ``apply_twist_commands``."""
  twist: Any = cfg.commands["twist"]
  twist.heading_command = True
  twist.rel_heading_envs = 0.3
  twist.heading_control_stiffness = 0.5
  twist.ranges.heading = (-math.pi, math.pi)


def apply_deploy_observations(cfg: Any) -> None:
  """Drop ``base_lin_vel`` from the actor group: the reference actor never
  sees it and no onboard estimate matches the simulator's.  The critic keeps
  its privileged view."""
  if cfg.observations["actor"].terms.pop("base_lin_vel", None) is None:
    raise ValueError("the actor group has no base_lin_vel term to drop")


def apply_rewards(cfg: Any, stack: str = "ame2_rebalanced") -> None:
  """``mjlab`` keeps the base task's rewards; ``ame2`` installs the reference
  stack, its contact sensor and guard terminations; ``ame2_rebalanced`` adds
  the walk/turn rebalance and the extra AME-2 regularisers (the default)."""
  if stack not in REWARD_STACKS:
    raise ValueError(f"stack must be one of {REWARD_STACKS}, got {stack!r}")
  if stack == "mjlab":
    return
  apply_ame2_rewards(cfg)
  if stack == "ame2_rebalanced":
    rebalance(cfg.rewards)


def apply_patch_spawn(
  cfg: Any,
  pose_range: dict[str, tuple[float, float]] | None = None,
  yaw_choices: tuple[float, ...] = LATTICE_YAWS,
) -> None:
  """Replace ``reset_base`` with the flat-patch spawn (same slot, same order).

  In play mjlab appends ``randomize_terrain`` after the base reset, which
  moves the origin after the robot is placed; the draw is put first so the
  robot lands on the tile it was assigned."""
  if "reset_base" not in cfg.events:
    raise ValueError("no reset_base event to replace")
  cfg.events["reset_base"] = EventTermCfg(
    func=reset_root_state_on_patches,
    mode="reset",
    params={
      "patch_name": "spawn",
      "pose_range": dict(pose_range or SPAWN_POSE),
      "velocity_range": {},
      "yaw_choices": tuple(yaw_choices),
    },
  )
  if "randomize_terrain" in cfg.events:
    events = {"randomize_terrain": cfg.events.pop("randomize_terrain")}
    events.update(cfg.events)
    cfg.events = events


def apply_terrain_floor(
  cfg: Any,
  floor: int,
  command_name: str = "twist",
  rule: str = "endpoint",
  spawn_max: int | None = None,
  track_ratio: float = 0.6,
  hold_iters: int = 0,
  steps_per_iter: int = 24,
) -> None:
  """Spawn on rows ``floor`` .. ``spawn_max`` and never demote below ``floor``;
  ``rule`` / ``track_ratio`` as in :class:`ame.mdp.terrain_levels_floor`;
  ``hold_iters`` freezes the levels for the first iterations."""
  cfg.scene.terrain.max_init_terrain_level = floor if spawn_max is None else spawn_max
  cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
    func=terrain_levels_floor,
    params={
      "command_name": command_name,
      "floor": floor,
      "rule": rule,
      "track_ratio": track_ratio,
      "hold_steps": hold_iters * steps_per_iter,
    },
  )


def apply_sgs(cfg: Any, sgs: dict[str, float] | None = None) -> None:
  """Swap the ``terrain_levels`` term for :class:`ame.mdp.terrain_levels_sgs`
  with the same params (same success signal, spawn rows and floor) plus the
  SGS hyperparameters (``SGS_PARAMS`` overridden by ``sgs``).  Apply after
  ``apply_terrain_floor``."""
  term = cfg.curriculum.get("terrain_levels")
  if term is None or term.func is not terrain_levels_floor:
    raise ValueError("apply_sgs needs apply_terrain_floor's terrain_levels term")
  term.func = terrain_levels_sgs
  term.params["sgs"] = {**SGS_PARAMS, **(sgs or {})}


def apply_centre_spawn(cfg: Any, params: dict[str, Any] | None = None) -> None:
  """Replace ``reset_base`` with the centre spawn
  (:class:`ame.mdp.reset_root_state_at_centre`, ``CENTRE_SPAWN`` overridden
  by ``params``): a point within 0.5 m of the tile centre (the nearest stone
  on a lattice), a uniform heading, the env origin left at the tile centre.
  Needs a curriculum board."""
  if "reset_base" not in cfg.events:
    raise ValueError("no reset_base event to replace")
  cfg.events["reset_base"] = EventTermCfg(
    func=reset_root_state_at_centre,
    mode="reset",
    params={**CENTRE_SPAWN, **(params or {})},
  )


def apply_edge_success(cfg: Any, distance: float = EDGE_DISTANCE) -> None:
  """Make first passage to the tile edge SGS's success signal: swap the
  ``terrain_levels`` term for :class:`ame.mdp.terrain_levels_sgs_edge`
  (success iff the pelvis's Chebyshev distance from the tile centre reached
  ``distance`` at some step; the old rule's ``rule`` / ``track_ratio`` are
  dropped) and add the ``edge_distance`` metric it reads.  Floor, spawn
  rows, ``hold_steps`` and the SGS parameters are kept.  Apply after
  ``apply_sgs``."""
  term = cfg.curriculum.get("terrain_levels")
  if term is None or term.func is not terrain_levels_sgs:
    raise ValueError("apply_edge_success needs apply_sgs's terrain_levels term")
  term.func = terrain_levels_sgs_edge
  term.params = {
    **{k: v for k, v in term.params.items() if k not in ("rule", "track_ratio")},
    "edge_distance": float(distance),
    "metric": "edge_distance",
  }
  cfg.metrics["edge_distance"] = MetricsTermCfg(func=edge_distance, reduce="last")


def add_tracking_metrics(cfg: Any, command_name: str = "twist") -> None:
  """Log pelvis tracking error, speed, progress along the command and
  commanded speed as episode means."""
  cfg.metrics["pelvis_vel_error"] = MetricsTermCfg(
    func=pelvis_vel_error, params={"command_name": command_name}
  )
  cfg.metrics["pelvis_yaw_error"] = MetricsTermCfg(
    func=pelvis_yaw_error, params={"command_name": command_name}
  )
  cfg.metrics["pelvis_speed"] = MetricsTermCfg(func=pelvis_speed)
  cfg.metrics["pelvis_progress"] = MetricsTermCfg(
    func=pelvis_progress, params={"command_name": command_name}
  )
  cfg.metrics["command_speed"] = MetricsTermCfg(
    func=command_speed, params={"command_name": command_name}
  )


def apply_foot_sole_scan(cfg: Any) -> None:
  """Add the ``foot_sole_scan`` ray-cast sensor (2 feet x 15 sole points), once."""
  sensors = tuple(cfg.scene.sensors or ())
  if not any(getattr(s, "name", None) == SOLE_SCAN_SENSOR for s in sensors):
    cfg.scene.sensors = (*sensors, foot_sole_scan_cfg())


def apply_foothold(
  cfg: Any, delta: float = FOOTHOLD_DELTA, weight: float = FOOTHOLD_WEIGHT
) -> None:
  """BeamDojo-style foothold reward (:mod:`ame.mdp.foothold`): the sole scan
  sensor plus the ``foothold`` term, the per-foot share of sole points more than
  ``delta`` above the terrain while in contact, summed over feet, at ``weight``.
  Under a single critic it is one more term of the reward; the double-critic
  runner cfg (:func:`ame.rl_cfg.double_critic_ppo_runner_cfg`) moves it to its
  own reward group."""
  apply_foot_sole_scan(cfg)
  cfg.rewards["foothold"] = foothold_reward_cfg(delta=delta, weight=weight)


def apply_one_sided_clearance(cfg: Any) -> None:
  """``foot_clearance`` and ``foot_swing_height`` penalise only a foot *below*
  the target height (:mod:`ame.mdp.swing`); names, weights and params kept."""
  clearance = cfg.rewards["foot_clearance"]
  if clearance.func is not mjlab_feet_clearance:
    raise ValueError("foot_clearance is not mjlab's feet_clearance")
  clearance.func = feet_clearance_one_sided
  swing = cfg.rewards["foot_swing_height"]
  if swing.func is not mjlab_feet_swing_height:
    raise ValueError("foot_swing_height is not mjlab's feet_swing_height")
  swing.func = feet_swing_height_one_sided


STRIDE_FREE_WALKING_STD_SCALE = {
  r".*hip_pitch.*": 2.0,
  r".*hip_roll.*": 2.0,
  r".*knee.*": 2.0,
}
"""``pose`` walking-std factors of the StrideFree task: the sagittal stride
joints (hip pitch, knee) and the lateral step joint (hip roll) at 2x mjlab's G1
walking std; every other joint and the standing / running stds unchanged."""


def apply_lin_vel_ema(cfg: Any, tau: float) -> None:
  """``track_linear_velocity`` compares the command with a ``tau``-second
  moving average of the root's yaw-frame xy velocity
  (:class:`ame.mdp.rewards.track_lin_vel_xy_ema_exp`); name, weight, ``std``
  and command kept."""
  term = cfg.rewards["track_linear_velocity"]
  if term.func is not mjlab_track_linear_velocity:
    raise ValueError("track_linear_velocity is not mjlab's track_linear_velocity")
  term.func = ame_rew.track_lin_vel_xy_ema_exp
  term.params = {
    "command_name": term.params["command_name"],
    "std": term.params["std"],
    "tau": float(tau),
    "asset_cfg": SceneEntityCfg("robot"),  # no body names: the root link
  }


def apply_walking_posture_std_scale(cfg: Any, scale: dict[str, float]) -> None:
  """Multiply the ``pose`` term's ``std_walking`` entries named in ``scale``
  (keys are the existing ``std_walking`` patterns) by their factor."""
  term = cfg.rewards["pose"]
  if term.func is not variable_posture:
    raise ValueError("pose is not mjlab's variable_posture")
  walking = dict(term.params["std_walking"])
  missing = set(scale) - set(walking)
  if missing:
    raise ValueError(f"no std_walking entry for {sorted(missing)}")
  for key, factor in scale.items():
    walking[key] = walking[key] * factor
  term.params["std_walking"] = walking


def apply_swing_diagnostics(cfg: Any) -> None:
  """Log ``foot_clearance`` / ``foot_swing_height`` costs per swing, split by
  whether the swing crossed a gap (``Swing/*``; logging only, no reward)."""
  apply_foot_sole_scan(cfg)
  cfg.metrics["swing_cost_by_gap"] = swing_diagnostics_cfg()


STAGNATION = {
  "command_threshold": 0.3,
  "distance_threshold": 0.5,
  "time_window": 5.0,
}
"""Velocity-task stall guard (:class:`ame.mdp.velocity_stagnation`): the
command asked for more than 0.3 m/s for the last 5 s and the pelvis moved less
than 0.5 m horizontally."""


def apply_action_rate_weight(cfg: Any, weight: float) -> None:
  """Set the ``action_rate_l2`` reward's weight."""
  if "action_rate_l2" not in cfg.rewards:
    raise ValueError("no action_rate_l2 reward")
  cfg.rewards["action_rate_l2"].weight = float(weight)


AMP_PRODUCT_DROPPED_REWARDS = (
  "pose",
  "body_ang_vel",
  "angular_momentum",
  "soft_landing",
  "air_time",
)
"""Style-like regularisers the AMPv2-Product task drops (AMP covers style).
``upright`` is kept (weight unchanged) as the always-on positive term: without it
the product is the only positive reward, smaller than the per-step penalties
early on, and the policy learns to terminate at once (notes/product_reward.md)."""


def apply_amp_product_rewards(
  cfg: Any,
  product_terms: tuple[str, ...] = ("track_linear_velocity", "track_angular_velocity"),
  dropped: tuple[str, ...] = AMP_PRODUCT_DROPPED_REWARDS,
) -> None:
  """Reward stack for :class:`ame.amp.AmpV2ProductDoubleCriticPPO`: the product
  terms get weight 1.0 (the algorithm reads their bare kernels and replaces their
  additive share with ``W * prod(kernels) * r_style``); the style-like terms are
  removed.  Every other term (termination, safety, swing, foothold) is kept."""
  for name in product_terms:
    if name not in cfg.rewards:
      raise ValueError(f"no {name} reward")
    cfg.rewards[name].weight = 1.0
  for name in dropped:
    if name not in cfg.rewards:
      raise ValueError(f"no {name} reward to drop")
    del cfg.rewards[name]


def apply_velocity_stagnation(cfg: Any, command_name: str = "twist") -> None:
  """Add the ``stagnation`` termination (``STAGNATION``); not a time-out, so
  the task's ``termination_penalty`` (mjlab ``is_terminated``) charges it."""
  cfg.terminations["stagnation"] = TerminationTermCfg(
    func=velocity_stagnation,
    params={"command_name": command_name, **STAGNATION},
  )


GOAL_EPISODE_S = 16.0
"""Official episode length (``episode_length_s = 16.0``)."""

GOAL_REWARDS = {
  "goal_position": 100.0,
  "goal_heading": 50.0,
  "move_to_goal": 5.0,
  "stand_at_goal": 5.0,
}
"""AME-2's four task rewards and their official weights."""

GOAL_TERMINATION_PENALTY = -10.0 / 0.02
"""AME-2's early-termination penalty, -10 / dt at dt = 0.02 s (official
weight -500 on ``ame2_is_terminated_term``): -10 per early termination after
the reward manager's dt scaling."""

GOAL_ACTION_RATE = -0.025

VELOCITY_ONLY_REWARDS = ("track_linear_velocity", "track_angular_velocity")
VELOCITY_ONLY_METRICS = (
  "pelvis_vel_error",
  "pelvis_yaw_error",
  "pelvis_progress",
  "command_speed",
)


def _retarget_command(terms: dict[str, Any], old: str, new: str) -> None:
  for term in terms.values():
    params = getattr(term, "params", None)
    if params and params.get("command_name") == old:
      params["command_name"] = new


def apply_goal_task(cfg: Any) -> None:
  """Turn the gap velocity task into AME-2-style goal reaching, in place.

  * commands: ``twist`` -> ``goal`` (:class:`ame.mdp.GoalCommandCfg`) plus
    the derived ``gait`` twist (:class:`ame.mdp.GoalGaitCommandCfg`) that the
    command-gated regularisers and the posture regime now read;
  * observations: the actor's ``command`` is the goal clipped to 2 m with
    the heading error as sin / cos; the critic's is the unclipped goal,
    followed by ``time_left``;
  * rewards: velocity tracking removed, the four AME-2 task rewards added,
    ``termination_penalty`` -10 / dt, ``action_rate_l2`` -0.025;
  * terminations: ``stagnation`` (:class:`ame.mdp.goal_stagnation`);
  * metrics: velocity-command metrics removed, ``goal_distance`` (last)
    added; episode length 16 s; spawn-yaw curriculum on the centre spawn.

  Needs the centre spawn; the curriculum term is installed by
  :func:`ame_goal_env_cfg` (training only)."""
  if "twist" not in cfg.commands:
    raise ValueError("apply_goal_task needs the twist command to replace")
  del cfg.commands["twist"]
  cfg.commands[GOAL_COMMAND] = GoalCommandCfg()
  cfg.commands[GAIT_COMMAND] = GoalGaitCommandCfg()

  actor = cfg.observations["actor"].terms
  critic = cfg.observations["critic"].terms
  for name, group in (("actor", actor), ("critic", critic)):
    if "command" not in group:
      raise ValueError(f"the {name} group has no command term")
  actor["command"] = ObservationTermCfg(
    func=goal_obs, params={"command_name": GOAL_COMMAND, "dist_clip": GOAL_OBS_CLIP}
  )
  rebuilt: dict[str, Any] = {}
  for key, term in critic.items():
    if key == "command":
      rebuilt[key] = ObservationTermCfg(
        func=goal_obs, params={"command_name": GOAL_COMMAND, "dist_clip": None}
      )
      rebuilt["time_left"] = ObservationTermCfg(func=time_left)
    else:
      rebuilt[key] = term
  cfg.observations["critic"].terms = rebuilt

  for name in VELOCITY_ONLY_REWARDS:
    cfg.rewards.pop(name)
  for name in VELOCITY_ONLY_METRICS:
    cfg.metrics.pop(name, None)
  _retarget_command(cfg.rewards, "twist", GAIT_COMMAND)
  _retarget_command(cfg.metrics, "twist", GAIT_COMMAND)
  cfg.rewards["goal_position"] = RewardTermCfg(
    func=goal_position_tracking,
    weight=GOAL_REWARDS["goal_position"],
    params={"command_name": GOAL_COMMAND, "T": 4.0, "std": 2.0},
  )
  cfg.rewards["goal_heading"] = RewardTermCfg(
    func=goal_heading_tracking,
    weight=GOAL_REWARDS["goal_heading"],
    params={"command_name": GOAL_COMMAND, "T": 2.0, "dist_thr": 0.5},
  )
  cfg.rewards["move_to_goal"] = RewardTermCfg(
    func=goal_move_to_goal,
    weight=GOAL_REWARDS["move_to_goal"],
    params={
      "command_name": GOAL_COMMAND,
      "v_min": 0.3,
      "v_max": 2.0,
      "cos_thr": 0.5,
      "dist_thr": 0.5,
      "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
    },
  )
  cfg.rewards["stand_at_goal"] = RewardTermCfg(
    func=goal_stand_at_goal,
    weight=GOAL_REWARDS["stand_at_goal"],
    params={
      "command_name": GOAL_COMMAND,
      "sensor_name": FEET_CONTACT_SENSOR,
      "dist_thr": 0.5,
      "yaw_thr": 0.5,
    },
  )
  if "termination_penalty" not in cfg.rewards:
    raise ValueError("no termination_penalty reward (needs ame_contact)")
  cfg.rewards["termination_penalty"].weight = GOAL_TERMINATION_PENALTY
  apply_action_rate_weight(cfg, GOAL_ACTION_RATE)

  cfg.terminations["stagnation"] = TerminationTermCfg(
    func=goal_stagnation,
    params={
      "command_name": GOAL_COMMAND,
      "distance_threshold": 0.5,
      "goal_distance_threshold": 1.0,
      "time_window": 5.0,
    },
  )
  cfg.metrics["goal_distance"] = MetricsTermCfg(
    func=goal_distance, params={"command_name": GOAL_COMMAND}, reduce="last"
  )
  cfg.episode_length_s = GOAL_EPISODE_S

  reset = cfg.events.get("reset_base")
  if reset is None or reset.func is not reset_root_state_at_centre:
    raise ValueError("apply_goal_task needs the centre spawn")
  reset.params["yaw_schedule"] = dict(GOAL_YAW_SCHEDULE)


def apply_goal_success(cfg: Any) -> None:
  """SGS with AME-2's goal-reached success
  (:class:`ame.mdp.terrain_levels_sgs_goal`): replaces the edge-success term;
  floor, spawn rows, ``hold_steps`` and the SGS parameters are kept."""
  term = cfg.curriculum.get("terrain_levels")
  if term is None or term.func not in (terrain_levels_sgs, terrain_levels_sgs_edge):
    raise ValueError("apply_goal_success needs an SGS terrain_levels term")
  term.func = terrain_levels_sgs_goal
  term.params = {
    "command_name": GOAL_COMMAND,
    "floor": term.params["floor"],
    "hold_steps": term.params.get("hold_steps", 0),
    "sgs": dict(term.params["sgs"]),
    "reach_distance": 0.5,
    "reach_time_left": 4.0,
  }


GOAL_DOWN_DISTANCE = 2.4
"""Demotion distance, m: AME-2's 4.0 m scaled by 3.5 / 5.8, our farthest goal over
theirs.  At 4.0 m a robot that never moves would (almost) never be demoted here."""


def apply_goal_reach_condamp(cfg: Any, sinusoidal: bool = False, num_freqs: int = 4) -> None:
  """The velocity CondAMP env -> goal reaching (notes/goal_reach_design.md):
  :func:`apply_goal_task`, goals growing from near to far, and AME-2's terrain
  ladder in place of SGS.  ``illegal_contact`` counts terrain contacts only
  (:func:`ame.reward_cfg.apply_terrain_only_illegal_contact`); self-contacts are
  penalised by ``self_collisions`` and logged as the ``self_contact`` metric.  ``sinusoidal`` encodes the goal observation (actor and
  critic) with ``num_freqs`` frequencies."""
  apply_goal_task(cfg)
  apply_terrain_only_illegal_contact(cfg)
  cfg.metrics["self_contact"] = MetricsTermCfg(
    func=ame_rew.self_contact_any, params={"sensor_name": "self_collision", "force_threshold": 1.0}
  )
  cfg.commands[GOAL_COMMAND] = GoalDistanceCommandCfg()
  if sinusoidal:
    for group in ("actor", "critic"):
      term = cfg.observations[group].terms["command"]
      term.func = goal_obs_encoded
      term.params = {**term.params, "num_freqs": int(num_freqs)}
  old = cfg.curriculum["terrain_levels"]
  cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
    func=terrain_levels_goal,
    params={
      "command_name": GOAL_COMMAND,
      "floor": old.params["floor"],
      "hold_steps": old.params.get("hold_steps", 0),
      "reach_distance": 0.5,
      "reach_time_left": 4.0,
      "ema_threshold": 0.5,
      "down_distance": GOAL_DOWN_DISTANCE,
    },
  )


def apply_goal_play(cfg: Any) -> None:
  """Play settings of a goal task built on the training board."""
  cfg.scene.num_envs = 32
  cfg.curriculum.pop("terrain_levels", None)
  cfg.events.pop("push_robot", None)
  for group in cfg.observations.values():
    group.enable_corruption = False


def ame_gap_ar_stag_env_cfg(play: bool = False, **flags: Any) -> ManagerBasedRlEnvCfg:
  """:func:`ame_gap_env_cfg` with ``action_rate_l2`` at ``GOAL_ACTION_RATE``
  and the velocity ``stagnation`` termination; nothing else changes."""
  cfg = ame_gap_env_cfg(play=play, **flags)
  apply_action_rate_weight(cfg, GOAL_ACTION_RATE)
  apply_velocity_stagnation(cfg)
  return cfg


def apply_foothold_v2_progress(cfg: Any) -> None:
  """Swap the ``foothold`` term for ``foothold_v2`` (:mod:`ame.mdp.foothold_v2`:
  per-touchdown x^2 of the off fraction, delta 0.05 m, weight -1) and add
  ``progress_shortfall`` (weight -2).  The ``foot_sole_scan`` sensor is kept
  (``foothold_v2`` reads it); every other term is untouched."""
  if "foothold" not in cfg.rewards:
    raise ValueError("apply_foothold_v2_progress needs the foothold term")
  apply_foot_sole_scan(cfg)
  del cfg.rewards["foothold"]
  cfg.rewards["foothold_v2"] = foothold_v2_reward_cfg()
  cfg.rewards["progress_shortfall"] = progress_shortfall_reward_cfg()


def apply_foothold_stance(cfg: Any) -> None:
  """Swap the per-step ``foothold`` term for ``foothold_stance``
  (:mod:`ame.mdp.foothold_stance`: max unsupported share per stance at delta
  0.10 m, paid once at lift-off, weight -1).  The ``foot_sole_scan`` sensor is
  kept; every other term is untouched."""
  if "foothold" not in cfg.rewards:
    raise ValueError("apply_foothold_stance needs the foothold term")
  apply_foot_sole_scan(cfg)
  weight = cfg.rewards["foothold"].weight
  del cfg.rewards["foothold"]
  cfg.rewards["foothold_stance"] = foothold_stance_reward_cfg(weight=weight)


HTRACK_LIN_STD = 0.3 / math.sqrt(math.log(3.0))
"""Std of the horizontal linear-velocity kernel exp(-e^2 / std^2): 1/3 at e = 0.3 m/s (~0.286)."""


def apply_horizontal_lin_track(cfg: Any, std: float = HTRACK_LIN_STD) -> None:
  """``track_linear_velocity`` -> horizontal-only, tighter kernel: mjlab's term
  (root-link body frame, exp(-(|e_xy|^2 + v_z^2) / 0.5^2)) becomes
  :func:`ame.mdp.rewards.track_lin_vel_xy_yaw_frame_exp` on the root link
  (velocity in the root's yaw frame, x / y only: no vertical component) with
  ``std`` (default: k = 1/3 at 0.3 m/s error).  Name and weight are kept, so
  the AMP product (``amp_product_task_terms``) uses it unchanged; every other
  term is untouched."""
  term = cfg.rewards["track_linear_velocity"]
  if term.func is not mjlab_track_linear_velocity:
    raise ValueError("track_linear_velocity is not mjlab's track_linear_velocity")
  term.func = ame_rew.track_lin_vel_xy_yaw_frame_exp
  term.params = {"command_name": term.params["command_name"], "std": std}


def ame_gap_foothold_v2_env_cfg(
  play: bool = False, **flags: Any
) -> ManagerBasedRlEnvCfg:
  """:func:`ame_gap_env_cfg` with ``flags`` (the FootholdD30 task's) under
  :func:`apply_foothold_v2_progress`; nothing else changes."""
  cfg = ame_gap_env_cfg(play=play, **flags)
  apply_foothold_v2_progress(cfg)
  return cfg


def ame_gap_ame2_contact_env_cfg(
  play: bool = False, **flags: Any
) -> ManagerBasedRlEnvCfg:
  """:func:`ame_gap_env_cfg` with ``flags`` (the FootholdD30 task's, which
  include ``ame_contact``) under AME-2's contact rule
  (:func:`ame.reward_cfg.apply_ame2_torso_termination`: no termination on a
  non-foot contact, which ``undesired_contacts`` penalises; terminate on a
  torso / pelvis force > 400 N); nothing else changes."""
  cfg = ame_gap_env_cfg(play=play, **flags)
  apply_ame2_torso_termination(cfg)
  return cfg


def ame_goal_env_cfg(play: bool = False, **flags: Any) -> ManagerBasedRlEnvCfg:
  """The goal-reaching task: :func:`ame_gap_env_cfg` (training board, centre
  spawn, SGS with ``flags``) under :func:`apply_goal_task` and
  :func:`apply_goal_success`.  ``play`` keeps the training board (goals are
  placed per tile) and drops the curriculum term, observation noise and
  pushes, with a small scene."""
  cfg = ame_gap_env_cfg(play=False, **flags)
  apply_goal_task(cfg)
  apply_goal_success(cfg)
  if play:
    cfg.scene.num_envs = 32
    cfg.curriculum.pop("terrain_levels", None)
    cfg.events.pop("push_robot", None)
    for group in cfg.observations.values():
      group.enable_corruption = False
  return cfg


def ame_rough_env_cfg(
  play: bool = False,
  rewards: str = "ame2_rebalanced",
  scan_noise: bool | None = None,
  terrain_proportions: dict[str, float] | None = None,
) -> ManagerBasedRlEnvCfg:
  """The from-scratch AME task.  ``scan_noise`` defaults to on unless
  ``play``; ``False`` is the clean half of the two-stage recipe."""
  cfg = unitree_g1_rough_env_cfg(play=play)
  if not play:
    # mjlab cfgs ship num_envs = 1; a bare `train` would collapse in ~100
    # iterations on 24 samples.  1024 is sized for a 16 GB card: the
    # simulator alone takes ~1 GB + ~5.7 MB per env on this terrain board
    # (2048 envs runs out of memory on 16 GB).  See rl_cfg.NUM_MINI_BATCHES.
    cfg.scene.num_envs = NUM_ENVS
  apply_terrain(cfg, ame_terrains_cfg(terrain_proportions), play)
  apply_scan(cfg, noise=(not play) if scan_noise is None else scan_noise)
  apply_twist_commands(cfg)
  apply_rewards(cfg, rewards)
  return cfg


def ame_stage_env_cfg(stage: int, play: bool = False) -> ManagerBasedRlEnvCfg:
  """SII-FUSC's two-stage recipe: stage 1 is perfect perception and no
  disturbance on a 40 %-gaps board; stage 2 the specialist board under noise
  with a fixed spawn pose and stronger placement penalties."""
  clean = stage == 1
  cfg = ame_rough_env_cfg(play=play, scan_noise=not clean and not play)
  apply_terrain(cfg, stage_terrains_cfg(stage), play)
  if clean:
    for term in cfg.observations["actor"].terms.values():
      term.noise = None
    cfg.events.pop("push_robot", None)
    cfg.events.pop("base_com", None)
  else:
    reset = cfg.events["reset_base"]
    pose = dict(reset.params["pose_range"])
    pose.update({"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)})
    reset.params["pose_range"] = pose
  for name, (w1, w2) in STAGE_REWARDS.items():
    if name in cfg.rewards:
      cfg.rewards[name].weight = w1 if clean else w2
  return cfg


def ame_gap_env_cfg(
  play: bool = False,
  rule: str = GAP_CURRICULUM["rule"],
  heading_command: bool = False,
  sgs: bool = False,
  sgs_params: dict[str, float] | None = None,
  centre_spawn: bool = False,
  edge_distance: float | None = None,
  ang_vel_std: float | None = None,
  ang_vel_weight: float | None = None,
  ang_vel_z_only: bool = False,
  ame_contact: bool = False,
  foothold: bool = False,
  foothold_delta: float = FOOTHOLD_DELTA,
  one_sided_clearance: bool = False,
  swing_diagnostics: bool = False,
  lin_vel_ema_tau: float | None = None,
  walking_posture_std_scale: dict[str, float] | None = None,
) -> ManagerBasedRlEnvCfg:
  """The plain AME policy on the gap board under mjlab's G1 rewards.

  Uniform 0.40 m stones whose gap is the difficulty (row 0 is a floor),
  on-stone spawns with a lattice-aligned heading, the tracking-gated
  curriculum, mjlab's reward set and domain randomisation, and the deployment
  observation set in the actor (no ``base_lin_vel``).  ``rule`` overrides
  the curriculum's promotion rule (``"progress"`` for the direction-aware
  one); ``heading_command`` turns heading control on
  (``apply_heading_commands``); ``sgs`` replaces the promotion ladder with
  Success-Guided Sampling of levels (``apply_sgs``), with ``sgs_params``
  overriding ``SGS_PARAMS``.  ``centre_spawn`` spawns near the tile centre
  instead of on a patch (``apply_centre_spawn``; training only, the play
  board is not a curriculum board and keeps the patch spawn);
  ``edge_distance`` (with ``sgs``) makes first passage to that Chebyshev
  distance SGS's success signal (``apply_edge_success``).  ``ang_vel_std``,
  if set, replaces the ``track_angular_velocity`` reward's ``std`` (``None``
  keeps mjlab's); ``ang_vel_weight``, if set, replaces that term's weight
  (``None`` keeps mjlab's 2.0).  ``ang_vel_z_only`` replaces the term's
  function with :func:`ame.mdp.rewards.track_ang_vel_z_world_exp` on the
  root link (pelvis): exp(-(wz_cmd - wz_world)^2 / std^2), yaw rate only,
  world frame (mjlab's adds the body-frame roll and pitch rates to the
  error); the term keeps its name, ``std`` and weight (both overridable
  above).  ``ame_contact`` adds the AME task's contact package
  (:func:`ame.reward_cfg.apply_ame2_contact`: ``undesired_contact`` sensor,
  ``illegal_contact`` termination, ``undesired_contacts`` and
  ``termination_penalty`` rewards) to mjlab's rewards.  ``foothold`` adds the
  BeamDojo-style foothold reward (``apply_foothold``, threshold
  ``foothold_delta``); ``one_sided_clearance`` makes ``foot_clearance`` and
  ``foot_swing_height`` penalise only a foot below the target
  (``apply_one_sided_clearance``); ``swing_diagnostics`` logs those two costs
  per swing over gaps vs not (``apply_swing_diagnostics``).  All three default
  off.  ``lin_vel_ema_tau``, if set, makes ``track_linear_velocity`` track a
  moving average of the yaw-frame xy velocity with that time constant
  (``apply_lin_vel_ema``); ``walking_posture_std_scale``, if set, scales the
  named ``pose`` walking stds (``apply_walking_posture_std_scale``).  ``None``
  keeps mjlab's terms."""
  cfg = ame_rough_env_cfg(play=play, rewards="mjlab")
  if heading_command:
    apply_heading_commands(cfg)
  apply_terrain(cfg, gap_board_cfg(), play)
  apply_deploy_observations(cfg)
  if centre_spawn and not play:
    apply_centre_spawn(cfg)
  else:
    apply_patch_spawn(cfg)
  add_tracking_metrics(cfg)
  if ang_vel_z_only:
    term = cfg.rewards["track_angular_velocity"]
    term.func = ame_rew.track_ang_vel_z_world_exp
    term.params = {
      "command_name": term.params["command_name"],
      "std": term.params["std"],
      "asset_cfg": SceneEntityCfg("robot"),  # no body names: the root link
    }
  if ang_vel_std is not None:
    cfg.rewards["track_angular_velocity"].params["std"] = ang_vel_std
  if ang_vel_weight is not None:
    cfg.rewards["track_angular_velocity"].weight = ang_vel_weight
  if ame_contact:
    apply_ame2_contact(cfg)
  if foothold:
    apply_foothold(cfg, delta=foothold_delta)
  if one_sided_clearance:
    apply_one_sided_clearance(cfg)
  if swing_diagnostics:
    apply_swing_diagnostics(cfg)
  if lin_vel_ema_tau is not None:
    apply_lin_vel_ema(cfg, lin_vel_ema_tau)
  if walking_posture_std_scale is not None:
    apply_walking_posture_std_scale(cfg, walking_posture_std_scale)
  if not play:
    apply_terrain_floor(cfg, command_name="twist", **{**GAP_CURRICULUM, "rule": rule})
    if sgs:
      apply_sgs(cfg, sgs_params)
      if edge_distance is not None:
        apply_edge_success(cfg, edge_distance)
    elif edge_distance is not None:
      raise ValueError("edge_distance is an SGS success signal: set sgs=True")
  return cfg


__all__ = [
  "AMP_PRODUCT_DROPPED_REWARDS",
  "apply_amp_product_rewards",
  "EDGE_DISTANCE",
  "GAP_CURRICULUM",
  "GOAL_ACTION_RATE",
  "GOAL_DOWN_DISTANCE",
  "GOAL_EPISODE_S",
  "apply_goal_play",
  "apply_goal_reach_condamp",
  "GOAL_REWARDS",
  "GOAL_TERMINATION_PENALTY",
  "NUM_ENVS",
  "REWARD_STACKS",
  "STAGE_REWARDS",
  "STAGNATION",
  "STRIDE_FREE_WALKING_STD_SCALE",
  "TWIST_RANGES",
  "add_tracking_metrics",
  "ame_gap_ame2_contact_env_cfg",
  "ame_gap_ar_stag_env_cfg",
  "ame_gap_env_cfg",
  "ame_gap_foothold_v2_env_cfg",
  "ame_goal_env_cfg",
  "ame_rough_env_cfg",
  "ame_stage_env_cfg",
  "apply_action_rate_weight",
  "apply_centre_spawn",
  "apply_deploy_observations",
  "apply_edge_success",
  "apply_foot_sole_scan",
  "apply_foothold",
  "apply_foothold_stance",
  "apply_horizontal_lin_track",
  "HTRACK_LIN_STD",
  "apply_foothold_v2_progress",
  "apply_goal_success",
  "apply_goal_task",
  "apply_heading_commands",
  "apply_lin_vel_ema",
  "apply_one_sided_clearance",
  "apply_patch_spawn",
  "apply_rewards",
  "apply_scan",
  "apply_sgs",
  "apply_swing_diagnostics",
  "apply_terrain",
  "apply_terrain_floor",
  "apply_twist_commands",
  "apply_velocity_stagnation",
  "apply_walking_posture_std_scale",
]
