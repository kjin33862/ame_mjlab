"""Conditioned AMP (CondAMP): one discriminator, conditioned on motion groups.

:class:`CondAmpV2ProductDoubleCriticPPO` is :class:`ame.amp.AmpV2ProductDoubleCriticPPO`
(AR025's algorithm: AMPv2 discriminator schedule, SMP-style product reward, double
critic) with only the expert data and the discriminator's input changed:

* Expert data: the grouped dataset in ``~/ref/amp_groups`` (built by
  ``tools_local/amp_groups/build_groups.py``): 50 fps clips FK'd on our G1, mirrors
  included, every transition labelled with ONE group of
  :data:`ame.cond_amp_rules.GROUPS` (command groups by the window's actual motion,
  terrain groups for whole terrain clips).
* Routing: each env, every step, gets exactly one command group from its current
  ``twist`` command (:func:`ame.cond_amp_rules.command_group`) plus at most one
  terrain group from the sub-terrain type of the tile assigned to it
  (``terrain.terrain_types``; :data:`ame.cond_amp_rules.TILE_TERRAIN_GROUP`).  A
  terrain group with no expert windows adds nothing (the env is routed to its
  command group only).  The routed groups form a multi-hot mask ``c`` (1 or 2 ones).
* Discriminator: the AMPv2 MLP with ``c`` appended to its input,
  ``D(norm(s), norm(s'), c)``.  Policy transitions carry the mask of the env that
  produced them (stored in the replay buffer).  Expert transitions are drawn per
  policy sample of the same minibatch: one of the sample's 1 or 2 groups uniformly,
  then a window of that group uniformly, and they carry the SAME mask ``c`` as the
  policy sample.  So the masks of the expert and policy halves are identically
  distributed and the condition cannot tell them apart by itself; an expert window
  is always from a group inside its mask.
* Rule set (``condamp_rules``, :data:`ame.cond_amp_rules.RULES`): ``"v1"`` (default,
  every task before CondAMP-H-KIT32-Turn) or ``"turn"`` (standing split by ``|wz|`` into
  standing / turn_in_place); it sets the group order, the routing and the
  discriminator's condition width, and must match the dataset's ``group_names``.
* Style reward per env: ``max(0, 1 - 0.25 (D(s, s', c_env) - 1)^2)`` (unchanged formula).
* Gradient penalty: as the base class (10 * |dD/d(s, s')|^2 on the unnormalised
  expert pairs), the mask held fixed.

Per-group logs (``Loss/condamp_*``): the style reward of the envs routed to each
group, the env share per group, ``D(expert)`` by the expert window's group and
``D(policy)`` by the policy sample's routed groups, and the share of commands
routed by the nearest-group fallback.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch

from ame.amp import (
  AMP_ANCHOR_NAME,
  AMP_BODY_NAMES,
  AmpV2ProductDoubleCriticPPO,
  Discriminator,
  ReplayBuffer,
  amp_observation,
)
from ame.double_critic import DoubleCriticPPO
from ame.cond_amp_rules import (
  GROUPS,
  NUM_GROUPS,
  RULES,
  TERRAIN_GROUPS,
  GroupRules,
)

CONDAMP_DATA_DIR = "~/ref/amp_groups"
CONDAMP_DATA_DIR_ENV = "AME_CONDAMP_DATA_DIR"
CONDAMP_COMMAND_NAME = "twist"
CONDAMP_RULES = "v1"


def resolve_data_dir(d: str) -> Path:
  return Path(os.path.expanduser(os.environ.get(CONDAMP_DATA_DIR_ENV, d)))


# ------------------------------------------------------------------ data
class GroupedMotionData:
  """All clips of the grouped dataset as one ``[N, D]`` AMP-frame tensor plus,
  per group, the indices of the frames that start a window of that group (the
  next frame is index + 1 in the same clip)."""

  def __init__(
    self,
    data_dir: str | Path,
    all_body_names: Sequence[str],
    body_names: Sequence[str] = AMP_BODY_NAMES,
    anchor_name: str = AMP_ANCHOR_NAME,
    device: str = "cpu",
    groups: Sequence[str] = GROUPS,
  ) -> None:
    data_dir = Path(data_dir)
    groups = tuple(groups)
    self.groups = groups
    index = json.load(open(data_dir / "index.json"))
    dropped_file = data_dir / "user_dropped.json"
    dropped = set(json.load(open(dropped_file))) if dropped_file.exists() else set()
    names = list(all_body_names)
    body_ids = [names.index(n) for n in body_names]
    anchor = names.index(anchor_name)
    frames, starts = [], [[] for _ in groups]
    self.clips: list[str] = []
    off = 0
    for r in index:
      base = r["clip"].removesuffix("_M")
      if base in dropped:
        continue
      d = np.load(data_dir / r["file"])
      if int(d["fps"][0]) != 50:
        raise ValueError(f"{r['clip']}: fps {d['fps']} != 50")
      pos, quat, lin, ang = (
        torch.tensor(d[k], dtype=torch.float32)
        for k in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
      )
      if pos.shape[1] != len(names):
        raise ValueError(f"{r['clip']}: {pos.shape[1]} bodies, robot has {len(names)}")
      obs = amp_observation(
        pos[:, body_ids], quat[:, body_ids], lin[:, body_ids], ang[:, body_ids],
        pos[:, anchor], quat[:, anchor],
      )
      labels = self.clip_labels(r["clip"], d, names)
      if len(labels) != len(obs) - 1:
        raise ValueError(f"{r['clip']}: {len(labels)} labels for {len(obs)} frames")
      for g in range(len(groups)):
        starts[g].append(np.nonzero(labels == g)[0] + off)
      frames.append(obs)
      self.clips.append(r["clip"])
      off += len(obs)
    self.frames = torch.cat(frames).to(device)
    self.group_starts = [torch.tensor(np.concatenate(s), dtype=torch.long, device=device) for s in starts]
    self.group_counts = torch.tensor([len(s) for s in self.group_starts], device=device)
    self.group_offsets = torch.cumsum(self.group_counts, 0) - self.group_counts
    self.all_starts = torch.cat(self.group_starts)
    self.available = self.group_counts > 0
    self.dim = self.frames.shape[1]
    self.device = device

  def clip_labels(self, clip: str, d, body_names: list[str]) -> np.ndarray:
    """Group index per transition of one clip (here: as stored in the dataset)."""
    del body_names
    if list(d["group_names"]) != list(self.groups):
      raise ValueError(f"{clip}: group names {list(d['group_names'])} != {list(self.groups)}")
    return d["labels"].astype(np.int64)

  def seconds(self) -> dict[str, float]:
    return {g: float(self.group_counts[i]) / 50.0 for i, g in enumerate(self.groups)}

  def sample(self, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``masks [B, G]`` (1 or 2 ones, available groups only) -> expert ``(s, s', group [B])``:
    one of the mask's groups uniformly, then a window of it uniformly."""
    group = torch.multinomial(masks.float(), 1).squeeze(-1)
    n = self.group_counts[group]
    if bool((n == 0).any()):
      raise RuntimeError("a mask selects a group without expert windows")
    u = (torch.rand(group.shape, device=self.device) * n).long().clamp(max=n - 1)
    idx = self.all_starts[self.group_offsets[group] + u]
    return self.frames[idx], self.frames[idx + 1], group


class MaskedReplayBuffer(ReplayBuffer):
  """:class:`ame.amp.ReplayBuffer` that also stores each transition's group mask."""

  def __init__(self, dim: int, size: int, device: str, num_groups: int = NUM_GROUPS) -> None:
    super().__init__(dim, size, device)
    self.masks = torch.zeros(size, num_groups, device=device)

  def insert(self, s: torch.Tensor, s_next: torch.Tensor, masks: torch.Tensor | None = None) -> None:
    if masks is None:
      raise ValueError("MaskedReplayBuffer.insert needs the group masks")
    n = s.shape[0]
    idx = (self.step + torch.arange(n, device=s.device)) % self.size
    self.masks[idx] = masks.to(self.masks.dtype)
    super().insert(s, s_next)

  def feed_forward_generator(self, num_mini_batch: int, mini_batch_size: int):
    for _ in range(num_mini_batch):
      idx = torch.randint(0, self.num_samples, (mini_batch_size,), device=self.states.device)
      yield self.states[idx], self.next_states[idx], self.masks[idx]


# ------------------------------------------------------------------ routing
def route_masks(
  command: torch.Tensor,
  terrain_types: torch.Tensor,
  tile_group: torch.Tensor,
  available: torch.Tensor,
  rules: GroupRules = RULES["v1"],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """``command [B, >=3]`` (vx, vy, wz), ``terrain_types [B]`` (column index),
  ``tile_group [num_cols]`` (group index or -1), ``available [G]`` bool ->
  ``(mask [B, G] float, command group [B], used_nearest [B])``."""
  cg, nearest = rules.command_group(command[:, 0], command[:, 1], command[:, 2])
  b = command.shape[0]
  mask = torch.zeros(b, rules.num_groups, device=command.device)
  mask[torch.arange(b, device=command.device), cg] = 1.0
  tg = tile_group[terrain_types]
  has = tg >= 0
  has = has & available[tg.clamp(min=0)]
  rows = torch.nonzero(has).squeeze(-1)
  mask[rows, tg[rows]] = 1.0
  return mask, cg, nearest


# ------------------------------------------------------------------ algorithm
class CondAmpV2ProductDoubleCriticPPO(AmpV2ProductDoubleCriticPPO):
  """See the module docstring."""

  condamp_rules: str = CONDAMP_RULES
  rules: GroupRules = RULES[CONDAMP_RULES]

  def __init__(
    self,
    actor,
    critic,
    storage,
    condamp_data_dir: str = CONDAMP_DATA_DIR,
    condamp_command_name: str = CONDAMP_COMMAND_NAME,
    condamp_rules: str = CONDAMP_RULES,
    **kwargs,
  ) -> None:
    self.condamp_data_dir = condamp_data_dir
    self.condamp_command_name = condamp_command_name
    self.condamp_rules = condamp_rules
    self.rules = RULES[condamp_rules]
    super().__init__(actor, critic, storage, **kwargs)
    dim = 15 * len(self.amp_body_names)
    hidden = [m.out_features for m in self.discriminator.trunk if isinstance(m, torch.nn.Linear)]
    self.discriminator = Discriminator(2 * dim + self.rules.num_groups, hidden).to(self.device)
    self._attach_discriminator_optimizer()  # a fresh Adam over the conditioned discriminator
    self.amp_buffer = MaskedReplayBuffer(dim, self.amp_buffer.size, self.device, self.rules.num_groups)
    self.gmotion: GroupedMotionData | None = None
    self._env = None
    self._mask: torch.Tensor | None = None
    self._reset_group_stats()

  def _reset_group_stats(self) -> None:
    z = lambda: torch.zeros(self.rules.num_groups, dtype=torch.float64)  # noqa: E731
    self._gs = {"style": z(), "n": z(), "steps": 0, "nearest": 0.0, "envs": 0}

  # -- binding -----------------------------------------------------------------
  def bind_reward_groups(self, env) -> None:
    super().bind_reward_groups(env)
    unwrapped = getattr(env, "unwrapped", env)
    self._env = unwrapped
    self.gmotion = self.load_grouped_motion()
    if self.gmotion.dim != self.amp_buffer.states.shape[1]:
      raise ValueError(f"AMP dim {self.gmotion.dim} != {self.amp_buffer.states.shape[1]}")
    gi = self.rules.group_index
    missing = [g for g in self.rules.groups if g not in TERRAIN_GROUPS and not bool(self.gmotion.available[gi[g]])]
    if missing:
      raise ValueError(f"command groups without expert windows: {missing}")
    self.tile_group = self.tile_groups_of(unwrapped, self.rules).to(self.device)
    unwrapped.command_manager.get_command(self.condamp_command_name)  # fail early on a wrong name

  def load_grouped_motion(self) -> GroupedMotionData:
    return GroupedMotionData(
      resolve_data_dir(self.condamp_data_dir), list(self._robot.body_names),
      self.amp_body_names, self.amp_anchor_name, self.device, self.rules.groups,
    )

  @staticmethod
  def tile_groups_of(env, rules: GroupRules = RULES["v1"]) -> torch.Tensor:
    """Column index of the terrain grid -> group index (-1 = none)."""
    gen = env.cfg.scene.terrain.terrain_generator
    if gen is None or not gen.curriculum:
      raise ValueError("CondAMP needs a curriculum terrain grid (one column per sub-terrain)")
    return torch.tensor(rules.terrain_group_of_tiles(list(gen.sub_terrains)), dtype=torch.long)

  def current_masks(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cmd = self._env.command_manager.get_command(self.condamp_command_name).to(self.device)
    tt = self._env.scene.terrain.terrain_types.to(self.device)
    return route_masks(cmd, tt, self.tile_group, self.gmotion.available, self.rules)

  # -- rollout -----------------------------------------------------------------
  def act(self, obs):
    self._mask, _, nearest = self.current_masks()
    g = self._gs
    g["nearest"] += nearest.float().sum().item()
    g["envs"] += nearest.numel()
    return super().act(obs)

  def style_reward(self, s, s_next, mask=None):
    if mask is None:
      raise ValueError("CondAMP's style reward needs the group masks")
    with torch.no_grad():
      n = self.amp_normalizer
      d = self.discriminator(torch.cat([n.normalize(s), n.normalize(s_next), mask], dim=-1))
      r = self.amp_reward_coef * torch.clamp(1.0 - 0.25 * (d - 1.0).square(), min=0.0)
    return r.squeeze(-1), d.squeeze(-1)

  def process_env_step(self, obs, rewards, dones, extras) -> None:
    assert self._amp_obs is not None and self._mask is not None, "act() must run first"
    nxt = self.robot_amp_obs()
    done = dones.to(self.device).bool()
    nxt = torch.where(done[:, None], self._amp_obs, nxt)
    self._style, d = self.style_reward(self._amp_obs, nxt, self._mask)
    self.amp_buffer.insert(self._amp_obs, nxt, self._mask)
    self._rollout["style"] += self._style.mean().item()
    self._rollout["d_policy_rollout"] += d.mean().item()
    self._rollout["n"] += 1
    g = self._gs
    m = self._mask.double().cpu()
    g["style"] += (m * self._style.double().cpu()[:, None]).sum(0)
    g["n"] += m.sum(0)
    g["steps"] += 1
    # the double critic's reward split (AmpDoubleCriticPPO.process_env_step is skipped:
    # it would recompute the style reward without the mask)
    DoubleCriticPPO.process_env_step(self, obs, rewards, dones, extras)

  # -- discriminator -----------------------------------------------------------------
  def _cond_disc_loss(self, ps, pns, pm, es, ens, em):
    n = self.amp_normalizer
    with torch.no_grad():
      ps_n, pns_n, es_n, ens_n = (n.normalize(x) for x in (ps, pns, es, ens))
    d_p = self.discriminator(torch.cat([ps_n, pns_n, pm], dim=-1))
    d_e = self.discriminator(torch.cat([es_n, ens_n, em], dim=-1))
    amp_loss = 0.5 * (
      torch.nn.functional.mse_loss(d_e, torch.ones_like(d_e))
      + torch.nn.functional.mse_loss(d_p, -torch.ones_like(d_p))
    )
    x = torch.cat([es, ens], dim=-1).detach().requires_grad_(True)
    d = self.discriminator(torch.cat([x, em.detach()], dim=-1))
    (gr,) = torch.autograd.grad(d, x, torch.ones_like(d), create_graph=True, retain_graph=True)
    gp = self.amp_grad_pen_lambda * gr.norm(2, dim=1).pow(2).mean()
    return amp_loss, gp, d_p, d_e

  def update_discriminator(self) -> dict[str, float]:
    steps, mbs = self.disc_schedule()
    acc = {"amp_loss": 0.0, "amp_grad_pen": 0.0, "amp_d_policy": 0.0, "amp_d_expert": 0.0}
    ng = self.rules.num_groups
    de_sum, de_n = torch.zeros(ng, dtype=torch.float64), torch.zeros(ng, dtype=torch.float64)
    dp_sum, dp_n = torch.zeros(ng, dtype=torch.float64), torch.zeros(ng, dtype=torch.float64)
    count = 0
    for ps, pns, pm in self.amp_buffer.feed_forward_generator(steps, mbs):
      es, ens, eg = self.gmotion.sample(pm)
      em = pm
      amp_loss, gp, d_p, d_e = self._cond_disc_loss(ps, pns, pm, es, ens, em)
      self.disc_optimizer.zero_grad()
      (amp_loss + gp).backward()
      self.disc_optimizer.step()
      self.amp_normalizer.update(ps)
      self.amp_normalizer.update(es)
      acc["amp_loss"] += amp_loss.item()
      acc["amp_grad_pen"] += gp.item()
      acc["amp_d_policy"] += d_p.mean().item()
      acc["amp_d_expert"] += d_e.mean().item()
      with torch.no_grad():
        oh = torch.nn.functional.one_hot(eg, ng).double()
        de_sum += (oh * d_e.double()).sum(0).cpu()
        de_n += oh.sum(0).cpu()
        pmd = pm.double()
        dp_sum += (pmd * d_p.double()).sum(0).cpu()
        dp_n += pmd.sum(0).cpu()
      count += 1
    if count != steps:
      raise RuntimeError(f"discriminator stepped {count} times, expected {steps}")
    out = {k: v / count for k, v in acc.items()}
    out["amp_disc_updates"] = float(count)
    out["amp_disc_mini_batch_size"] = float(mbs)
    out["amp_disc_lr"] = float(self.disc_optimizer.param_groups[0]["lr"])
    for i, g in enumerate(self.rules.groups):
      if de_n[i] > 0:
        out[f"condamp_d_expert/{g}"] = float(de_sum[i] / de_n[i])
      if dp_n[i] > 0:
        out[f"condamp_d_policy/{g}"] = float(dp_sum[i] / dp_n[i])
    return out

  def _rollout_stats(self, losses: dict[str, float]) -> None:
    super()._rollout_stats(losses)
    g = self._gs
    if g["steps"]:
      for i, name in enumerate(self.rules.groups):
        if g["n"][i] > 0:
          losses[f"condamp_style/{name}"] = float(g["style"][i] / g["n"][i])
        losses[f"condamp_env_share/{name}"] = float(g["n"][i]) / max(g["envs"], 1)
      losses["condamp_nearest_rule_share"] = g["nearest"] / max(g["envs"], 1)
    self._reset_group_stats()


__all__ = [
  "CONDAMP_DATA_DIR",
  "CondAmpV2ProductDoubleCriticPPO",
  "GroupedMotionData",
  "MaskedReplayBuffer",
  "route_masks",
]
