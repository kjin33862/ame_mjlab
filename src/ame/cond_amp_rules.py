"""Group rules of the conditioned AMP (``ame.cond_amp``): which motion group(s) a
(command, terrain tile) pair routes to, and which group a motion window belongs to.

One set of hard thresholds is used both to label expert windows by their actual
motion (mean vx, vy, wz in the heading frame) and to route the policy by its
command, so a command and the expert windows it is compared with fall in the
same cell:

* ``|vx|, |vy| < 0.1``                     -> standing (any wz; turning in place included)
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
"""

from __future__ import annotations

import math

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


def _nearest(vx: torch.Tensor, vy: torch.Tensor, wz: torch.Tensor) -> torch.Tensor:
  p = torch.stack([vx, vy, wz], dim=-1)
  dists = []
  for g in COMMAND_GROUPS:
    best = None
    for box in _REGIONS[g]:
      lo = torch.tensor(box[0::2], dtype=p.dtype, device=p.device)
      hi = torch.tensor(box[1::2], dtype=p.dtype, device=p.device)
      d = (torch.clamp(lo - p, min=0) + torch.clamp(p - hi, min=0)).norm(dim=-1)
      best = d if best is None else torch.minimum(best, d)
    dists.append(best)
  return torch.stack(dists, dim=-1).argmin(dim=-1)


def command_group(
  vx: torch.Tensor, vy: torch.Tensor, wz: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """``[B]`` heading-frame velocities -> ``(group index [B] (into GROUPS), used_nearest [B] bool)``."""
  ax, ay, aw = vx.abs(), vy.abs(), wz.abs()
  idx = torch.full(vx.shape, -1, dtype=torch.long, device=vx.device)

  def assign(mask: torch.Tensor, name: str) -> None:
    idx[(idx < 0) & mask] = GROUP_INDEX[name]

  still = (ax < 0.1) & (ay < 0.1)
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
    idx[left] = _nearest(vx[left], vy[left], wz[left])
  return idx, left


def terrain_group_of_tiles(tile_names: list[str]) -> list[int]:
  """Per sub-terrain name -> group index into GROUPS, or -1 (none)."""
  return [GROUP_INDEX[TILE_TERRAIN_GROUP[n]] if n in TILE_TERRAIN_GROUP else -1 for n in tile_names]


__all__ = [
  "COMMAND_GROUPS",
  "GROUPS",
  "GROUP_INDEX",
  "NUM_GROUPS",
  "TERRAIN_GROUPS",
  "TILE_TERRAIN_GROUP",
  "command_group",
  "terrain_group_of_tiles",
]
