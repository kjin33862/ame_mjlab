"""Per-stance foothold cost (the FH10Stance task, group 2 of the double critic).

Unsupported, as in :mod:`ame.mdp.foothold`: a point of the 3 x 5 sole grid is
unsupported when the sole at that point sits more than ``delta`` (0.10 m) above
the terrain right under it (relative height, ``foot_sole_scan`` rays; a miss is
unsupported, a back-face hit is supported).  ``share`` = unsupported points / 15.

Stance: the steps a foot is in contact (``feet_ground_contact``, ``found > 0``),
from the first contact step to the last.  No minimum air time and no minimum
stance time: every new contact (contact after a step without contact) starts a
new stance, so a short hop that re-contacts is a second stance.

Charge: once per stance, ``x`` = the maximum share over the stance's contact
steps, paid on the step the stance ends:

* lift-off (contact lost this step): paid this step; this step's share is not
  sampled (the foot is off the ground);
* the step that ends the episode with the foot in contact (termination or
  time-out): that step is sampled, then paid, so a stance cut by a reset is not
  lost.

The term returns ``sum_feet(paid) / dt``; the reward manager multiplies by dt,
so at weight -1 each stance adds exactly ``-x`` to the episode reward, whatever
its duration: touching an edge and lifting at once costs the same as standing
on the edge.  (The per-step ``foothold`` term it replaces charges
``share * dt`` per contact step, i.e. share x stance duration.)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.reward_manager import RewardTermCfg

from ame.mdp.foothold import (
  FEET_CONTACT_SENSOR,
  SOLE_SCAN_SENSOR,
  check_foot_order,
  feet_in_contact,
  sensor_sole_drop,
  unsupported_fraction,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

FOOTHOLD_STANCE_DELTA = 0.10
"""Unsupported threshold, m (relative sole height above the terrain under it)."""
FOOTHOLD_STANCE_WEIGHT = -1.0


class StanceMax:
  """Per-env, per-foot stance state: in stance, running max share.

  ``step`` is called once per policy step and returns the share paid this step
  ``[B, F]`` (0 where no stance ended)."""

  def __init__(self, num_envs: int, num_feet: int, device):
    self.active = torch.zeros(num_envs, num_feet, dtype=torch.bool, device=device)
    self.x = torch.zeros(num_envs, num_feet, device=device)
    self.steps = torch.zeros(num_envs, num_feet, dtype=torch.long, device=device)
    self.last_steps = torch.zeros(num_envs, num_feet, dtype=torch.long, device=device)

  def step(
    self,
    in_contact: torch.Tensor,  # [B, F] bool, this step
    share: torch.Tensor,  # [B, F] unsupported share of this step's sole points
    ending: torch.Tensor,  # [B] bool, this step ends the episode
  ) -> torch.Tensor:
    lift = self.active & ~in_contact
    # Contact this step: a new stance starts at this step's share, a running one
    # takes the max.
    self.x = torch.where(
      in_contact,
      torch.where(self.active, torch.maximum(self.x, share), share),
      self.x,
    )
    self.steps = torch.where(
      in_contact,
      torch.where(self.active, self.steps + 1, torch.ones_like(self.steps)),
      self.steps,
    )
    cut = in_contact & ending[:, None]
    close = lift | cut
    paid = torch.where(close, self.x, torch.zeros_like(self.x))
    self.last_steps = torch.where(close, self.steps, self.last_steps)
    self.active = in_contact & ~ending[:, None]
    self.x = torch.where(close, torch.zeros_like(self.x), self.x)
    self.steps = torch.where(close, torch.zeros_like(self.steps), self.steps)
    return paid

  def reset(self, env_ids: torch.Tensor | slice) -> None:
    self.active[env_ids] = False
    self.x[env_ids] = 0.0
    self.steps[env_ids] = 0


class foothold_stance:
  """Reward term: max unsupported share per stance, paid at the stance's end
  (``/ dt``, so each stance adds ``weight * x`` to the episode reward)."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    p = cfg.params
    self.sensor = env.scene[p.get("sensor_name", SOLE_SCAN_SENSOR)]
    self.contact = env.scene[p.get("contact_sensor_name", FEET_CONTACT_SENSOR)]
    check_foot_order(self.contact, self.sensor.cfg)
    n_feet = len(self.contact.primary_names)
    self.stances = StanceMax(env.num_envs, n_feet, env.device)
    # Diagnostics (not used by training): this step's payment per foot.
    self.paid = torch.zeros(env.num_envs, n_feet, device=env.device)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str = SOLE_SCAN_SENSOR,
    contact_sensor_name: str = FEET_CONTACT_SENSOR,
    delta: float = FOOTHOLD_STANCE_DELTA,
  ) -> torch.Tensor:
    del sensor_name, contact_sensor_name
    share = unsupported_fraction(sensor_sole_drop(self.sensor), delta)
    in_contact = feet_in_contact(self.contact)
    ending = env.reset_buf.bool()
    self.paid = self.stances.step(in_contact, share, ending)
    return self.paid.sum(dim=-1) / env.step_dt

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.stances.reset(env_ids)


def foothold_stance_reward_cfg(
  delta: float = FOOTHOLD_STANCE_DELTA, weight: float = FOOTHOLD_STANCE_WEIGHT
) -> RewardTermCfg:
  return RewardTermCfg(
    func=foothold_stance,
    weight=weight,
    params={
      "sensor_name": SOLE_SCAN_SENSOR,
      "contact_sensor_name": FEET_CONTACT_SENSOR,
      "delta": delta,
    },
  )


__all__ = [
  "FOOTHOLD_STANCE_DELTA",
  "FOOTHOLD_STANCE_WEIGHT",
  "StanceMax",
  "foothold_stance",
  "foothold_stance_reward_cfg",
]
