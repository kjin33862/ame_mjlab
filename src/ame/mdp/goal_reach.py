"""Extra terms of the CondAMP goal-reaching task (notes/goal_reach_design.md).

The shared pieces (goal command, observation, task rewards, stall termination) are
:mod:`ame.mdp.goal`.  Here:

* :class:`GoalDistanceCommandCfg` — the goal command with the farthest goal growing
  from near to far over training;
* :class:`FixedGoalCommandCfg` — one fixed goal per env (evaluation courses);
* :func:`encode_goal` / :func:`goal_obs_encoded` — optional sinusoidal encoding;
* :class:`terrain_levels_goal` — AME-2's promote / demote rule on goal reaching.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from ame.mdp.curriculums import terrain_levels_floor
from ame.mdp.goal import (
  GOAL_COMMAND,
  GOAL_OBS_CLIP,
  GOAL_SCHEDULE_STEPS,
  GoalCommand,
  GoalCommandCfg,
  goal_obs,
  linear_schedule,
  time_left_s,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


# ------------------------------------------------------------------ commands
@dataclass(kw_only=True)
class GoalDistanceCommandCfg(GoalCommandCfg):
  """Goals drawn from ``[lo, lo + f (hi - lo)]`` with ``f`` growing linearly from
  ``distance_start`` to 1 over ``distance_steps`` env steps (``lo`` / ``hi``: the
  family's ``distance_range``)."""

  distance_start: float = 0.2
  distance_steps: int = GOAL_SCHEDULE_STEPS

  def build(self, env: ManagerBasedRlEnv) -> GoalDistanceCommand:
    return GoalDistanceCommand(self, env)


class GoalDistanceCommand(GoalCommand):
  cfg: GoalDistanceCommandCfg

  def __init__(self, cfg: GoalDistanceCommandCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    self.full_range = self.distance_range.clone()

  def distance_fraction(self) -> float:
    c = self.cfg
    return linear_schedule(
      self._env.common_step_counter, c.distance_steps, c.distance_start, 1.0
    )

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    lo, hi = self.full_range[:, 0], self.full_range[:, 1]
    self.distance_range[:, 1] = lo + self.distance_fraction() * (hi - lo)
    super()._resample_command(env_ids)


@dataclass(kw_only=True)
class FixedGoalCommandCfg(CommandTermCfg):
  """The same goal every episode: ``offset`` (x, y) from the env origin, world
  heading ``heading``.  Needs no curriculum board."""

  entity_name: str = "robot"
  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
  offset: tuple[float, float] = (0.0, 0.0)
  heading: float = 0.0

  def build(self, env: ManagerBasedRlEnv) -> FixedGoalCommand:
    return FixedGoalCommand(self, env)


class FixedGoalCommand(GoalCommand):
  cfg: FixedGoalCommandCfg  # pyright: ignore[reportIncompatibleVariableOverride]

  def __init__(self, cfg: FixedGoalCommandCfg, env: ManagerBasedRlEnv) -> None:
    CommandTerm.__init__(self, cfg, env)  # no tile tables
    self.robot = env.scene[cfg.entity_name]
    self.pos_w = torch.zeros(self.num_envs, 3, device=self.device)
    self.heading_w = torch.zeros(self.num_envs, device=self.device)
    self.goal_b = torch.zeros(self.num_envs, 4, device=self.device)
    self.root_height = float(self.robot.data.default_root_state[0, 2].item())

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    pos = self._env.scene.env_origins[env_ids].clone()
    pos[:, 0] += self.cfg.offset[0]
    pos[:, 1] += self.cfg.offset[1]
    pos[:, 2] += self.root_height
    self.pos_w[env_ids] = pos
    self.heading_w[env_ids] = self.cfg.heading
    self._update_command()


# ------------------------------------------------------------------ observation
def encode_goal(goal: torch.Tensor, num_freqs: int, scale: float) -> torch.Tensor:
  """``goal [B, 4]`` (x, y, sin e, cos e) -> ``[B, 4 + 6 K]``: the goal itself, then
  per frequency k = 0 .. K-1 ``sin(wx), sin(wy), cos(wx), cos(wy), sin(he), cos(he)``
  with ``w = 2^k pi / (2 scale)`` and ``h = 2^(k+1)`` (whole turns: no jump at pi)."""
  xy, err = goal[:, :2], torch.atan2(goal[:, 2], goal[:, 3])
  out = [goal]
  for k in range(num_freqs):
    a = xy * (2.0**k * math.pi / (2.0 * scale))
    h = err * 2.0 ** (k + 1)
    out += [torch.sin(a), torch.cos(a), torch.sin(h)[:, None], torch.cos(h)[:, None]]
  return torch.cat(out, dim=1)


def goal_obs_encoded(
  env: ManagerBasedRlEnv,
  command_name: str = GOAL_COMMAND,
  dist_clip: float | None = None,
  num_freqs: int = 4,
  scale: float = GOAL_OBS_CLIP,
) -> torch.Tensor:
  """:func:`ame.mdp.goal.goal_obs` (cap and random yaw included), encoded."""
  return encode_goal(goal_obs(env, command_name, dist_clip), num_freqs, scale)


# ------------------------------------------------------------------ curriculum
class terrain_levels_goal(terrain_levels_floor):
  """AME-2's terrain ladder: at the episode end, with ``d`` the xy distance to the
  goal, success = ``d < reach_distance`` with less than ``reach_time_left`` s left;
  a per-env average follows ``0.8 avg + 0.2 success``; one row up if
  ``d < reach_distance`` and the average is above ``ema_threshold``; one row down
  if ``d > down_distance`` (never below ``floor``).  A row past the last one becomes
  a random row (mjlab's rule, also Isaac Lab's)."""

  OUTCOMES = ("stagnation", "illegal_contact", "fell_over")

  def __init__(self, cfg: Any, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    p = cfg.params
    self.reach_distance = float(p.get("reach_distance", 0.5))
    self.reach_time_left = float(p.get("reach_time_left", 4.0))
    self.ema_threshold = float(p.get("ema_threshold", 0.5))
    self.down_distance = float(p.get("down_distance", 4.0))
    self.ema = torch.zeros(env.num_envs, device=env.device)
    self._env = env
    self._log: dict[str, float] = {}

  def __call__(  # pyright: ignore[reportIncompatibleMethodOverride]
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    floor: int,
    hold_steps: int = 0,
    reach_distance: float = 0.5,
    reach_time_left: float = 4.0,
    ema_threshold: float = 0.5,
    down_distance: float = 4.0,
  ) -> dict[str, Any]:
    del reach_distance, reach_time_left, ema_threshold, down_distance
    result = super().__call__(
      env, env_ids, command_name, floor, hold_steps=hold_steps
    )
    goal: Any = env.command_manager.get_term(command_name)
    result["goal/success_ema"] = self.ema.mean()
    terrain: Any = env.scene.terrain
    names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
    for i, name in enumerate(names):
      mask = terrain.terrain_types == i
      if bool(mask.any()):
        result[f"{name}/success_ema"] = self.ema[mask].mean()
    if hasattr(goal, "cone_deg"):
      result["goal/cone_deg"] = goal.cone_deg()
    if hasattr(goal, "distance_fraction"):
      result["goal/distance_fraction"] = goal.distance_fraction()
    return {**result, **self._log}

  def _judge(
    self, env: ManagerBasedRlEnv, env_ids: torch.Tensor, command_name: str
  ) -> tuple[torch.Tensor, torch.Tensor]:
    goal: Any = env.command_manager.get_term(command_name)
    pos = env.scene["robot"].data.root_link_pos_w[env_ids, :2]
    dist = torch.norm(goal.pos_w[env_ids, :2] - pos, dim=1)
    near = dist < self.reach_distance
    success = near & (time_left_s(env)[env_ids] < self.reach_time_left)
    self.ema[env_ids] = 0.8 * self.ema[env_ids] + 0.2 * success.float()
    move_up = near & (self.ema[env_ids] > self.ema_threshold)
    above_floor = env.scene.terrain.terrain_levels[env_ids] > self.floor
    move_down = (dist > self.down_distance) & above_floor
    tm: Any = env.termination_manager
    self._log = {
      "goal/reached": float(success.float().mean()),
      "goal/final_distance": float(dist.mean()),
    }
    for term in self.OUTCOMES:
      if term in tm.active_terms:
        self._log[f"goal/{term}"] = float(tm.get_term(term)[env_ids].float().mean())
    return move_up, move_down


__all__ = [
  "FixedGoalCommand",
  "FixedGoalCommandCfg",
  "GoalDistanceCommand",
  "GoalDistanceCommandCfg",
  "encode_goal",
  "goal_obs_encoded",
  "terrain_levels_goal",
]
