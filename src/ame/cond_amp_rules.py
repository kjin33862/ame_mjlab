"""Group rules of the conditioned AMP (``ame.cond_amp``): which motion group(s) a
(command, terrain tile) pair routes to, and which group a motion window belongs to.

One set of hard thresholds is used both to label expert windows by their actual
motion (mean vx, vy, wz in the heading frame) and to route the policy by its
command, so a command and the expert windows it is compared with fall in the
same cell:

* ``|vx|, |vy| < 0.1``                     -> standing (any wz; turning in place included)
  (rule set ``"turn"``: standing only for ``|wz| < 0.3``, turn_in_place for ``|wz| >= 0.3``)
* ``|vx| < 0.15`` and ``|vy| >= 0.15``     -> sideways
* ``vx <= -0.1``                           -> backward
* ``vx > 0.1`` and ``|wz| >= 0.3``         -> arc (any forward speed)
* else ``0.1 < vx < 0.5`` -> slow_forward, ``0.5 <= vx < 0.9`` -> walk, ``vx >= 0.9`` -> jog
* anything left (e.g. ``|vx| < 0.1`` with ``0.1 <= |vy| < 0.15``) -> the group
  whose region is nearest in (vx, vy, wz) (Euclidean distance to the region's box).

Terrain: the tile type assigned to the env for the episode (not the local
geometry): ``pyramid_stairs_inv`` (spawn in the pit, climb out) -> stairs_up,
``pyramid_stairs`` (spawn on the summit) -> stairs_down, ``stepping_stones`` ->
gap; wave / random_rough / flat tiles add no group.

Rule sets (:data:`RULES`): ``"v1"`` is the module-level API above (``GROUPS``,
``command_group``, ...; every CondAMP task before CondAMP-H-KIT32-Turn).  ``"turn"``
is identical except that ``standing`` is split by the yaw rate into ``standing``
(``|wz| < 0.3``) and ``turn_in_place`` (``|wz| >= 0.3``), placed right after
``standing`` in its group order.  ``"goal"`` (goal reaching, routed by the MEASURED
velocity) is ``"turn"`` with the still region a disc, ``|v_xy| < GOAL_STILL_SPEED``
(0.15 m/s), instead of the 0.1 m/s square; it is checked first, as in the others.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

COMMAND_GROUPS = (
  "standing",
  "sideways",
  "backward",
  "slow_forward",
  "walk",
  "jog",
  "arc",
)
TERRAIN_GROUPS = ("stairs_up", "stairs_down", "gap")
GROUPS = COMMAND_GROUPS + TERRAIN_GROUPS
NUM_GROUPS = len(GROUPS)
GROUP_INDEX = {g: i for i, g in enumerate(GROUPS)}

TILE_TERRAIN_GROUP = {
  "pyramid_stairs_inv": "stairs_up",
  "pyramid_stairs": "stairs_down",
  "stepping_stones": "gap",
}
"""Sub-terrain name (gap board) -> terrain group; other tiles add none."""

_INF = math.inf
# Regions as boxes (vx_lo, vx_hi, vy_lo, vy_hi, wz_lo, wz_hi); used only for the
# nearest-group fallback (the rules above decide everything else).
_REGIONS: dict[str, list[tuple[float, ...]]] = {
  "standing": [(-0.1, 0.1, -0.1, 0.1, -_INF, _INF)],
  "sideways": [(-0.15, 0.15, 0.15, _INF, -_INF, _INF), (-0.15, 0.15, -_INF, -0.15, -_INF, _INF)],
  "backward": [(-_INF, -0.1, -_INF, _INF, -_INF, _INF)],
  "slow_forward": [(0.1, 0.5, -_INF, _INF, -0.3, 0.3)],
  "walk": [(0.5, 0.9, -_INF, _INF, -0.3, 0.3)],
  "jog": [(0.9, _INF, -_INF, _INF, -0.3, 0.3)],
  "arc": [(0.1, _INF, -_INF, _INF, 0.3, _INF), (0.1, _INF, -_INF, _INF, -_INF, -0.3)],
}


def _nearest(
  vx: torch.Tensor, vy: torch.Tensor, wz: torch.Tensor,
  command_groups: tuple[str, ...] = COMMAND_GROUPS, regions: dict | None = None,
  still_radius: float | None = None,
) -> torch.Tensor:
  """Index into ``command_groups`` (= into the rule set's groups: command groups come first)."""
  regions = _REGIONS if regions is None else regions
  p = torch.stack([vx, vy, wz], dim=-1)
  dists = []
  for g in command_groups:
    best = None
    for box in regions[g]:
      lo = torch.tensor(box[0::2], dtype=p.dtype, device=p.device)
      hi = torch.tensor(box[1::2], dtype=p.dtype, device=p.device)
      d = (torch.clamp(lo - p, min=0) + torch.clamp(p - hi, min=0)).norm(dim=-1)
      if still_radius is not None and g in ("standing", "turn_in_place"):
        # the still region is a disc in (vx, vy), not a box
        out_xy = torch.clamp(p[..., :2].norm(dim=-1) - still_radius, min=0)
        out_w = (torch.clamp(lo - p, min=0) + torch.clamp(p - hi, min=0))[..., 2]
        d = torch.hypot(out_xy, out_w)
      best = d if best is None else torch.minimum(best, d)
    dists.append(best)
  return torch.stack(dists, dim=-1).argmin(dim=-1)


def _command_group(
  vx: torch.Tensor, vy: torch.Tensor, wz: torch.Tensor, rules: "GroupRules"
) -> tuple[torch.Tensor, torch.Tensor]:
  ax, ay, aw = vx.abs(), vy.abs(), wz.abs()
  gi = rules.group_index
  idx = torch.full(vx.shape, -1, dtype=torch.long, device=vx.device)

  def assign(mask: torch.Tensor, name: str) -> None:
    idx[(idx < 0) & mask] = gi[name]

  if rules.still_radius is None:
    still = (ax < 0.1) & (ay < 0.1)
  else:
    still = torch.hypot(vx, vy) < rules.still_radius
  if rules.split_turn:
    assign(still & (aw < TURN_WZ), "standing")
    assign(still & (aw >= TURN_WZ), "turn_in_place")
  else:
    assign(still, "standing")
  assign((ax < 0.15) & (ay >= 0.15), "sideways")
  assign(vx <= -0.1, "backward")
  fwd = vx > 0.1
  assign(fwd & (aw >= 0.3), "arc")
  assign(fwd & (vx < 0.5), "slow_forward")
  assign(fwd & (vx >= 0.5) & (vx < 0.9), "walk")
  assign(fwd & (vx >= 0.9), "jog")
  left = idx < 0
  if left.any():
    idx[left] = _nearest(vx[left], vy[left], wz[left], rules.command_groups, rules.regions, rules.still_radius)
  return idx, left


GOAL_STILL_SPEED = 0.15
"""Horizontal speed (m/s) below which the ``"goal"`` rule set counts as still."""

TURN_WZ = 0.3
"""Yaw-rate threshold (rad/s) of the ``"turn"`` rule set's standing / turn_in_place split."""

COMMAND_GROUPS_TURN = ("standing", "turn_in_place") + COMMAND_GROUPS[1:]
_REGIONS_TURN: dict[str, list[tuple[float, ...]]] = {
  **_REGIONS,
  "standing": [(-0.1, 0.1, -0.1, 0.1, -TURN_WZ, TURN_WZ)],
  "turn_in_place": [(-0.1, 0.1, -0.1, 0.1, TURN_WZ, _INF), (-0.1, 0.1, -0.1, 0.1, -_INF, -TURN_WZ)],
}


@dataclass(frozen=True)
class GroupRules:
  """One rule set: group order (command groups, then terrain groups) + the command rule."""

  name: str
  command_groups: tuple[str, ...]
  regions: dict = field(repr=False, hash=False, compare=False)
  split_turn: bool = False
  still_radius: float | None = None

  @property
  def groups(self) -> tuple[str, ...]:
    return self.command_groups + TERRAIN_GROUPS

  @property
  def num_groups(self) -> int:
    return len(self.groups)

  @property
  def group_index(self) -> dict[str, int]:
    return {g: i for i, g in enumerate(self.groups)}

  def command_group(self, vx: torch.Tensor, vy: torch.Tensor, wz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[B]`` heading-frame velocities -> ``(group index [B] (into self.groups), used_nearest [B] bool)``."""
    return _command_group(vx, vy, wz, self)

  def terrain_group_of_tiles(self, tile_names: list[str]) -> list[int]:
    gi = self.group_index
    return [gi[TILE_TERRAIN_GROUP[n]] if n in TILE_TERRAIN_GROUP else -1 for n in tile_names]


RULES: dict[str, GroupRules] = {
  "v1": GroupRules("v1", COMMAND_GROUPS, _REGIONS, split_turn=False),
  "turn": GroupRules("turn", COMMAND_GROUPS_TURN, _REGIONS_TURN, split_turn=True),
  "goal": GroupRules(
    "goal", COMMAND_GROUPS_TURN, _REGIONS_TURN, split_turn=True, still_radius=GOAL_STILL_SPEED
  ),
}


def command_group(
  vx: torch.Tensor, vy: torch.Tensor, wz: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """``[B]`` heading-frame velocities -> ``(group index [B] (into GROUPS), used_nearest [B] bool)``."""
  return _command_group(vx, vy, wz, RULES["v1"])


def terrain_group_of_tiles(tile_names: list[str]) -> list[int]:
  """Per sub-terrain name -> group index into GROUPS, or -1 (none)."""
  return [GROUP_INDEX[TILE_TERRAIN_GROUP[n]] if n in TILE_TERRAIN_GROUP else -1 for n in tile_names]


__all__ = [
  "COMMAND_GROUPS",
  "COMMAND_GROUPS_TURN",
  "GOAL_STILL_SPEED",
  "GroupRules",
  "RULES",
  "TURN_WZ",
  "GROUPS",
  "GROUP_INDEX",
  "NUM_GROUPS",
  "TERRAIN_GROUPS",
  "TILE_TERRAIN_GROUP",
  "command_group",
  "terrain_group_of_tiles",
]
