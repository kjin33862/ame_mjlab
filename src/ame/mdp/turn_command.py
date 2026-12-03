"""Velocity command with a share of turn-in-place envs (CondAMP-H-KIT32-Turn only).

:class:`TurnInPlaceVelocityCommand` is mjlab's ``UniformVelocityCommand`` with one
addition: at every resample, a ``rel_turn_envs`` fraction of the envs that are not
standing envs get ``vx = vy = 0`` and ``wz = +-U(turn_wz_range)`` (random sign), and
are taken out of the heading / forward / world modes so the yaw rate stays as
sampled until the next resample.  Everything else is the parent's logic; with
``rel_turn_envs = 0`` it is the parent exactly (no extra random draws).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg


class TurnInPlaceVelocityCommand(UniformVelocityCommand):
  cfg: "TurnInPlaceVelocityCommandCfg"

  def __init__(self, cfg: "TurnInPlaceVelocityCommandCfg", env) -> None:
    super().__init__(cfg, env)
    self.is_turn_env = torch.zeros_like(self.is_heading_env)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    if self.cfg.rel_turn_envs <= 0.0:
      self.is_turn_env[env_ids] = False
      return
    n = len(env_ids)
    turn = torch.rand(n, device=self.device) < self.cfg.rel_turn_envs
    turn &= ~self.is_standing_env[env_ids]
    self.is_turn_env[env_ids] = turn
    ids = env_ids[turn]
    if len(ids) == 0:
      return
    lo, hi = self.cfg.turn_wz_range
    mag = lo + (hi - lo) * torch.rand(len(ids), device=self.device)
    sign = torch.where(torch.rand(len(ids), device=self.device) < 0.5, -1.0, 1.0)
    self.vel_command_b[ids, 0] = 0.0
    self.vel_command_b[ids, 1] = 0.0
    self.vel_command_b[ids, 2] = sign * mag
    self.vel_command_w[ids] = self.vel_command_b[ids]
    self.is_heading_env[ids] = False
    self.is_forward_env[ids] = False
    self.is_world_env[ids] = False


@dataclass(kw_only=True)
class TurnInPlaceVelocityCommandCfg(UniformVelocityCommandCfg):
  rel_turn_envs: float = 0.0
  """Fraction of (non-standing) envs commanded to turn in place at each resample."""
  turn_wz_range: tuple[float, float] = (0.3, 1.0)
  """|wz| range (rad/s) of the turn-in-place envs; the sign is random."""

  def build(self, env) -> TurnInPlaceVelocityCommand:
    return TurnInPlaceVelocityCommand(self, env)


def with_turn_in_place(cmd: UniformVelocityCommandCfg, rel_turn_envs: float,
                       turn_wz_range: tuple[float, float] = (0.3, 1.0)) -> TurnInPlaceVelocityCommandCfg:
  """The same command cfg (every field copied) as a :class:`TurnInPlaceVelocityCommandCfg`."""
  from dataclasses import fields
  kw = {f.name: getattr(cmd, f.name) for f in fields(cmd)}
  return TurnInPlaceVelocityCommandCfg(**kw, rel_turn_envs=rel_turn_envs, turn_wz_range=turn_wz_range)


__all__ = ["TurnInPlaceVelocityCommand", "TurnInPlaceVelocityCommandCfg", "with_turn_in_place"]
