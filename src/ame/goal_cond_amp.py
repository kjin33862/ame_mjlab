"""CondAMP for goal reaching: groups routed by the measured velocity, style added.

:class:`GoalCondAmpDoubleCriticPPO` is :class:`ame.cond_amp.CondAmpV2ProductDoubleCriticPPO`
(same discriminator, schedule, replay buffer, terrain groups) with three changes:

* Routing: the motion group comes from the robot's own velocity, not a command:
  pelvis (vx, vy) in the heading frame and yaw rate, averaged over the last
  ``vel_window_s`` (1.0 s, TRAILING: the policy only has the past; fewer frames right
  after a reset), through the ``"goal"`` rule set.  Expert windows are labelled at
  load time with the same measurement and rules but a CENTRED 1.0 s window around
  each transition (:class:`MeasuredGroupedMotionData`, ``centred=True``): the label
  describes the motion the window is part of, not the 1 s before it.  Whole terrain
  clips keep their group.
* Reward: no product.  Group 1 = the sum of its env reward terms
  + ``dt * amp_style_weight * r_style`` (r_style in [0, 1]); group 2 is untouched.
* ``amp_enabled = False`` switches AMP off: no motion data is read, no style reward,
  no discriminator update.  For smoke runs and inference without data.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from ame.cond_amp import (
  CondAmpV2ProductDoubleCriticPPO,
  GroupedMotionData,
  resolve_data_dir,
  route_masks,
)
from ame.cond_amp_rules import RULES, TERRAIN_GROUPS, GroupRules
from ame.double_critic import DoubleCriticPPO

ROOT_BODY_NAME = "pelvis"


# ------------------------------------------------------------------ measurement
def heading_velocity(
  quat_w: torch.Tensor, lin_vel_w: torch.Tensor, ang_vel_w: torch.Tensor
) -> torch.Tensor:
  """``[B, 3]``: (vx, vy) in the heading (yaw-only) frame and the world yaw rate."""
  w, x, y, z = quat_w.unbind(-1)
  yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
  c, s = torch.cos(yaw), torch.sin(yaw)
  vx = c * lin_vel_w[..., 0] + s * lin_vel_w[..., 1]
  vy = -s * lin_vel_w[..., 0] + c * lin_vel_w[..., 1]
  return torch.stack([vx, vy, ang_vel_w[..., 2]], dim=-1)


class VelocityAverage:
  """Per-env mean of the last ``window`` samples since the env's last reset."""

  def __init__(self, num_envs: int, window: int, device: str) -> None:
    self.window = int(window)
    self.ring = torch.zeros(self.window, num_envs, 3, device=device)
    self.count = torch.zeros(num_envs, dtype=torch.long, device=device)
    self.ptr = 0

  def push(self, v: torch.Tensor) -> torch.Tensor:
    self.ring[self.ptr] = v
    self.ptr = (self.ptr + 1) % self.window
    self.count = (self.count + 1).clamp(max=self.window)
    return self.ring.sum(dim=0) / self.count[:, None]

  def reset(self, done: torch.Tensor) -> None:
    self.ring[:, done] = 0.0
    self.count[done] = 0


def centred_mean(v: torch.Tensor, window: int) -> torch.Tensor:
  """``[T, 3]`` -> ``[T - 1]`` per transition t -> t+1: the mean of the ``window`` samples
  centred on the transition, frames ``t + 1 - window // 2 .. t + window // 2`` (fewer at
  the clip ends, symmetric where possible)."""
  T = len(v)
  c = torch.cat([torch.zeros(1, v.shape[1], dtype=v.dtype), torch.cumsum(v, dim=0)])
  t = torch.arange(T - 1)
  lo = (t + 1 - window // 2).clamp(min=0)
  hi = (t + window // 2 + 1).clamp(max=T)
  return (c[hi] - c[lo]) / (hi - lo)[:, None]


def trailing_mean(v: torch.Tensor, window: int) -> torch.Tensor:
  """``[T, 3]`` -> the mean of samples ``t - window + 1 .. t`` (fewer at the start):
  what :class:`VelocityAverage` returns for an episode."""
  c = torch.cat([torch.zeros(1, v.shape[1], dtype=v.dtype), torch.cumsum(v, dim=0)])
  t = torch.arange(1, len(v) + 1)
  lo = (t - window).clamp(min=0)
  return (c[t] - c[lo]) / (t - lo)[:, None]


class MeasuredGroupedMotionData(GroupedMotionData):
  """The grouped dataset with its command windows relabelled by ``rules`` from the
  mean velocity over ``window`` frames, centred on each transition (``centred=True``)
  or ending at its first frame (``centred=False``, what the policy's trailing average
  sees); windows stored with a terrain group keep it.  Any stored rule set is accepted."""

  def __init__(
    self,
    data_dir,
    all_body_names: Sequence[str],
    *args,
    rules: GroupRules = RULES["goal"],
    window: int = 50,
    centred: bool = True,
    **kwargs,
  ) -> None:
    self.rules = rules
    self.window = int(window)
    self.centred = bool(centred)
    super().__init__(data_dir, all_body_names, *args, groups=rules.groups, **kwargs)

  def clip_labels(self, clip: str, d, body_names: list[str]) -> np.ndarray:
    stored = [str(g) for g in d["group_names"]]
    known = [list(r.groups) for r in RULES.values()]
    if stored not in known:
      raise ValueError(f"{clip}: unknown group names {stored}")
    b = body_names.index(ROOT_BODY_NAME)
    v = heading_velocity(
      *(
        torch.tensor(d[k][:, b], dtype=torch.float64)
        for k in ("body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
      )
    )
    if getattr(self, "centred", True):
      mean = centred_mean(v, self.window)
    else:  # the window ending at a transition's first frame, as at the policy's act()
      mean = trailing_mean(v, self.window)[:-1]
    labels = self.rules.command_group(*mean.T)[0].numpy().astype(np.int64)
    old = d["labels"].astype(np.int64)
    gi = self.rules.group_index
    for g in TERRAIN_GROUPS:
      labels[old == stored.index(g)] = gi[g]
    return labels


# ------------------------------------------------------------------ algorithm
class GoalCondAmpDoubleCriticPPO(CondAmpV2ProductDoubleCriticPPO):
  """See the module docstring."""

  def __init__(
    self,
    actor,
    critic,
    storage,
    amp_enabled: bool = True,
    amp_style_weight: float = 5.0,
    vel_window_s: float = 1.0,
    condamp_rules: str = "goal",
    **kwargs,
  ) -> None:
    self.amp_enabled = bool(amp_enabled)
    self.amp_style_weight = float(amp_style_weight)
    self.vel_window_s = float(vel_window_s)
    kwargs["amp_product_task_terms"] = ()
    super().__init__(actor, critic, storage, condamp_rules=condamp_rules, **kwargs)
    self.vel_avg: VelocityAverage | None = None

  # -- binding -----------------------------------------------------------------
  def bind_reward_groups(self, env) -> None:
    if not self.amp_enabled:
      DoubleCriticPPO.bind_reward_groups(self, env)
      return
    unwrapped = getattr(env, "unwrapped", env)
    self.vel_window = round(self.vel_window_s / unwrapped.step_dt)
    if abs(unwrapped.step_dt - 0.02) > 1e-9:
      raise ValueError("the 50 fps expert windows need a 0.02 s env step")
    super().bind_reward_groups(env)
    self.vel_avg = VelocityAverage(unwrapped.num_envs, self.vel_window, self.device)

  def load_grouped_motion(self) -> GroupedMotionData:
    return MeasuredGroupedMotionData(
      resolve_data_dir(self.condamp_data_dir),
      list(self._robot.body_names),
      self.amp_body_names,
      self.amp_anchor_name,
      self.device,
      rules=self.rules,
      window=self.vel_window,
      centred=True,
    )

  def current_masks(self):
    """Called once per env step (from ``act``): pushes the current velocity."""
    d = self._robot.data
    v = heading_velocity(
      d.root_link_quat_w, d.root_link_lin_vel_w, d.root_link_ang_vel_w
    ).to(self.device)
    tt = self._env.scene.terrain.terrain_types.to(self.device)
    return route_masks(
      self.vel_avg.push(v), tt, self.tile_group, self.gmotion.available, self.rules
    )

  # -- rollout -----------------------------------------------------------------
  def act(self, obs):
    if not self.amp_enabled:
      return DoubleCriticPPO.act(self, obs)
    return super().act(obs)

  def process_env_step(self, obs, rewards, dones, extras) -> None:
    if not self.amp_enabled:
      DoubleCriticPPO.process_env_step(self, obs, rewards, dones, extras)
      return
    super().process_env_step(obs, rewards, dones, extras)
    self.vel_avg.reset(dones.to(self.device).bool())

  def group_rewards(self, rewards: torch.Tensor) -> torch.Tensor:
    g = DoubleCriticPPO.group_rewards(self, rewards)
    if not self.amp_enabled:
      return g
    style = self.reward_groups.scale * self.amp_style_weight * self._style.to(g.device)
    return torch.stack([g[:, 0] + style, g[:, 1]], dim=-1)

  # -- update ------------------------------------------------------------------
  def update(self) -> dict[str, float]:
    if not self.amp_enabled:
      return DoubleCriticPPO.update(self)
    return super().update()


__all__ = [
  "GoalCondAmpDoubleCriticPPO",
  "MeasuredGroupedMotionData",
  "VelocityAverage",
  "centred_mean",
  "heading_velocity",
  "trailing_mean",
]
