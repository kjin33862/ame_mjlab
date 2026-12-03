"""CondAMP: routing rules (command -> one command group, tile type -> at most one
terrain group), the conditioned discriminator's data flow, and AR025 unchanged."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

import ame  # noqa: F401
from ame.amp import AmpNormalizer, Discriminator
from ame.cond_amp import (
  CondAmpV2ProductDoubleCriticPPO,
  GroupedMotionData,
  MaskedReplayBuffer,
  route_masks,
)
from ame.cond_amp_rules import GROUP_INDEX, GROUPS, NUM_GROUPS, RULES, command_group
from tests.test_foothold_stance import _ser

AR025 = "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-Velocity-Rough-G1"
CONDAMP = "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-Velocity-Rough-G1"


def _group(vx, vy, wz):
  idx, near = command_group(torch.tensor([vx]), torch.tensor([vy]), torch.tensor([wz]))
  return GROUPS[int(idx[0])], bool(near[0])


@pytest.mark.parametrize(
  "cmd,expected",
  [
    ((0.0, 0.0, 0.0), "standing"),
    ((0.05, -0.09, 0.19), "standing"),
    ((0.0, 0.0, 0.2), "standing"),  # turning in place is standing (plan B)
    ((0.09, 0.05, -1.0), "standing"),
    ((0.0, 0.15, 0.0), "sideways"),
    ((-0.14, -0.5, 0.8), "sideways"),
    ((0.14, 0.3, 0.0), "sideways"),
    ((-0.1, 0.0, 0.0), "backward"),
    ((-0.8, 0.1, 1.0), "backward"),
    ((-0.15, 0.5, 0.0), "backward"),  # |vx| >= 0.15: not sideways
    ((0.11, 0.0, 0.3), "arc"),
    ((0.89, 0.0, -0.3), "arc"),
    ((0.9, 0.0, 0.3), "arc"),
    ((1.5, 0.2, -1.0), "arc"),
    ((0.11, 0.0, 0.0), "slow_forward"),
    ((0.49, 0.3, 0.29), "slow_forward"),
    ((0.5, 0.0, 0.0), "walk"),
    ((0.89, -0.2, -0.29), "walk"),
    ((0.9, 0.0, 0.0), "jog"),
    ((2.0, 0.0, 0.1), "jog"),
  ],
)
def test_each_command_rule(cmd, expected):
  g, near = _group(*cmd)
  assert g == expected and not near


@pytest.mark.parametrize(
  "cmd,expected",
  [
    ((0.0, 0.12, 0.0), "standing"),  # |vy| in [0.1, 0.15): nearer standing (0.02) than sideways (0.03)
    ((0.0, 0.14, 0.0), "sideways"),
    ((0.0, -0.13, 0.5), "sideways"),  # standing box is 0.03 away in vy, sideways 0.02
    ((0.1, 0.0, 0.0), "standing"),  # vx exactly 0.1: no rule fires
  ],
)
def test_leftovers_go_to_nearest_group(cmd, expected):
  g, near = _group(*cmd)
  assert near and g == expected


def test_random_commands_always_one_group_and_nearest_only_in_gaps():
  g = torch.Generator().manual_seed(0)
  n = 200_000
  vx = torch.rand(n, generator=g) * 3.0 - 1.5
  vy = torch.rand(n, generator=g) * 2.0 - 1.0
  wz = torch.rand(n, generator=g) * 3.0 - 1.5
  idx, near = command_group(vx, vy, wz)
  assert bool(((idx >= 0) & (idx < GROUP_INDEX["arc"] + 1)).all())
  gap = (vx.abs() < 0.1) & (vy.abs() >= 0.1) & (vy.abs() < 0.15)
  assert torch.equal(near & ~gap, torch.zeros_like(near))
  assert bool(near[gap].all())


def test_route_masks_one_or_two_groups_by_tile_type():
  # columns: stepping_stones, pyramid_stairs, pyramid_stairs_inv, wave, random_rough
  tile = torch.tensor([GROUP_INDEX["gap"], GROUP_INDEX["stairs_down"], GROUP_INDEX["stairs_up"], -1, -1])
  avail = torch.ones(NUM_GROUPS, dtype=torch.bool)
  cmd = torch.tensor([[0.7, 0.0, 0.0]] * 5)
  mask, cg, _ = route_masks(cmd, torch.arange(5), tile, avail)
  assert mask.sum(1).tolist() == [2, 2, 2, 1, 1]
  walk = GROUP_INDEX["walk"]
  assert bool((mask[:, walk] == 1).all()) and bool((cg == walk).all())
  assert mask[0, GROUP_INDEX["gap"]] == 1 and mask[1, GROUP_INDEX["stairs_down"]] == 1
  assert mask[2, GROUP_INDEX["stairs_up"]] == 1
  # a terrain group without expert windows adds nothing
  avail[GROUP_INDEX["gap"]] = False
  mask, _, _ = route_masks(cmd, torch.arange(5), tile, avail)
  assert mask.sum(1).tolist() == [1, 2, 2, 1, 1]
  # many random commands x tiles: always exactly one command group + at most one terrain group
  g = torch.Generator().manual_seed(1)
  cmd = torch.rand(5000, 3, generator=g) * 3 - 1.5
  tt = torch.randint(0, 5, (5000,), generator=g)
  mask, _, _ = route_masks(cmd, tt, tile, torch.ones(NUM_GROUPS, dtype=torch.bool))
  ncmd = mask[:, : GROUP_INDEX["stairs_up"]].sum(1)
  nter = mask[:, GROUP_INDEX["stairs_up"]:].sum(1)
  assert bool((ncmd == 1).all()) and bool((nter <= 1).all())
  assert bool(((mask.sum(1) == 1) | (mask.sum(1) == 2)).all())


def test_tile_columns_of_the_task():
  cfg = load_env_cfg(CONDAMP)
  env = SimpleNamespace(cfg=cfg)
  tg = CondAmpV2ProductDoubleCriticPPO.tile_groups_of(env).tolist()
  names = list(cfg.scene.terrain.terrain_generator.sub_terrains)
  got = {n: (GROUPS[i] if i >= 0 else None) for n, i in zip(names, tg)}
  assert got == {"stepping_stones": "gap", "pyramid_stairs": "stairs_down", "pyramid_stairs_inv": "stairs_up",
                 "wave": None, "random_rough": None}


def test_ar025_unchanged_and_condamp_only_swaps_the_algorithm():
  for play in (False, True):
    assert _ser(load_env_cfg(CONDAMP, play=play)) == _ser(load_env_cfg(AR025, play=play))
  a, c = dataclasses.asdict(load_rl_cfg(AR025)), dataclasses.asdict(load_rl_cfg(CONDAMP))
  alg_a, alg_c = a.pop("algorithm"), c.pop("algorithm")
  assert a == c
  assert alg_c.pop("class_name") == "ame.cond_amp:CondAmpV2ProductDoubleCriticPPO"
  assert alg_a.pop("class_name") == "ame.amp:AmpV2ProductDoubleCriticPPO"
  assert alg_c.pop("condamp_data_dir") == "~/ref/amp_groups" and alg_c.pop("condamp_command_name") == "twist"
  assert alg_a == alg_c


def _tiny_dataset(tmp: Path, nb: int = 30):
  """Two 6-frame clips: one labelled walk, one stairs_up."""
  rng = np.random.default_rng(0)
  index = []
  for name, g in (("clip_walk", "walk"), ("clip_up", "stairs_up")):
    T = 6
    q = rng.normal(size=(T, nb, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    np.savez(tmp / f"{name}.npz", fps=np.array([50.0]), labels=np.full(T - 1, GROUP_INDEX[g], np.int8),
             group_names=np.array(GROUPS), body_pos_w=rng.normal(size=(T, nb, 3)).astype(np.float32),
             body_quat_w=q, body_lin_vel_w=rng.normal(size=(T, nb, 3)).astype(np.float32),
             body_ang_vel_w=rng.normal(size=(T, nb, 3)).astype(np.float32))
    index.append({"clip": name, "file": f"{name}.npz"})
  json.dump(index, open(tmp / "index.json", "w"))
  names = [f"b{i}" for i in range(nb)]
  return names


def test_expert_windows_come_from_the_mask_and_carry_it(tmp_path):
  names = _tiny_dataset(tmp_path)
  m = GroupedMotionData(tmp_path, names, body_names=names[:13], anchor_name=names[13])
  assert m.group_counts[GROUP_INDEX["walk"]] == 5 and m.group_counts[GROUP_INDEX["stairs_up"]] == 5
  assert not bool(m.available[GROUP_INDEX["gap"]])
  mask = torch.zeros(4000, NUM_GROUPS)
  mask[:2000, GROUP_INDEX["walk"]] = 1
  mask[2000:, GROUP_INDEX["walk"]] = 1
  mask[2000:, GROUP_INDEX["stairs_up"]] = 1
  s, sn, g = m.sample(mask)
  assert bool((g[:2000] == GROUP_INDEX["walk"]).all())
  share_up = (g[2000:] == GROUP_INDEX["stairs_up"]).float().mean().item()
  assert 0.45 < share_up < 0.55  # one of the two groups uniformly
  # s' is the next frame of the same clip (window start < clip end)
  first = m.frames[:6]
  for i in range(50):
    row = (first == s[i]).all(1).nonzero()
    if len(row):
      assert torch.equal(sn[i], first[row[0, 0] + 1])
  # dropping a clip by name removes it (and its mirror)
  json.dump(["clip_up"], open(tmp_path / "user_dropped.json", "w"))
  m2 = GroupedMotionData(tmp_path, names, body_names=names[:13], anchor_name=names[13])
  assert not bool(m2.available[GROUP_INDEX["stairs_up"]]) and m2.clips == ["clip_walk"]


def test_conditioned_discriminator_update_and_logs(tmp_path):
  names = _tiny_dataset(tmp_path)
  alg = CondAmpV2ProductDoubleCriticPPO.__new__(CondAmpV2ProductDoubleCriticPPO)
  alg.amp_disc_learning_rate, alg.amp_disc_num_learning_epochs, alg.amp_disc_num_mini_batches = 1e-3, 5, 4
  alg.amp_grad_pen_lambda, alg.amp_reward_coef = 10.0, 1.0
  dim = 15 * 13
  alg.discriminator = Discriminator(2 * dim + NUM_GROUPS, (16,))
  alg.amp_normalizer = AmpNormalizer(dim)
  alg._attach_discriminator_optimizer()
  alg.gmotion = GroupedMotionData(tmp_path, names, body_names=names[:13], anchor_name=names[13])
  alg.storage = SimpleNamespace(num_envs=8, num_transitions_per_env=24)
  alg.amp_buffer = MaskedReplayBuffer(dim, 100, "cpu")
  mask = torch.zeros(100, NUM_GROUPS)
  mask[:, GROUP_INDEX["walk"]] = 1
  mask[50:, GROUP_INDEX["stairs_up"]] = 1
  alg.amp_buffer.insert(torch.randn(100, dim), torch.randn(100, dim), mask)
  with pytest.raises(ValueError):
    alg.amp_buffer.insert(torch.randn(1, dim), torch.randn(1, dim))
  out = alg.update_discriminator()
  assert out["amp_disc_updates"] == 20.0
  assert {"condamp_d_expert/walk", "condamp_d_expert/stairs_up", "condamp_d_policy/walk",
          "condamp_d_policy/stairs_up"} <= set(out)
  assert "condamp_d_policy/gap" not in out
  r, d = alg.style_reward(torch.randn(3, dim), torch.randn(3, dim), mask[:3])
  assert r.shape == (3,) and bool(((r >= 0) & (r <= 1)).all())
  with pytest.raises(ValueError):
    alg.style_reward(torch.randn(3, dim), torch.randn(3, dim))


@pytest.mark.skipif(not Path("~/ref/amp_groups/index.json").expanduser().exists(), reason="dataset not built")
def test_real_dataset_loads_with_every_command_group():
  root = Path("~/ref/amp_groups").expanduser()
  body_names = json.load(open(root / "build_report.json"))["body_names"]
  m = GroupedMotionData(root, body_names)
  assert m.dim == 15 * 13
  for g in GROUPS[: GROUP_INDEX["stairs_up"]]:
    assert bool(m.available[GROUP_INDEX[g]]), g
  mask = torch.zeros(1000, NUM_GROUPS)
  mask[:, GROUP_INDEX["standing"]] = 1
  mask[:, GROUP_INDEX["stairs_down"]] = 1
  _, _, g = m.sample(mask)
  assert set(g.unique().tolist()) == {GROUP_INDEX["standing"], GROUP_INDEX["stairs_down"]}


# ------------------------------------------------------------------ "turn" rule set (CondAMP-H-KIT32-Turn)
TURN_TASK = "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-H-KIT32-Turn-Velocity-Rough-G1"
KIT32_TASK = "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-H-KIT32-Velocity-Rough-G1"


def test_v1_rule_set_is_the_module_api():
  v1 = RULES["v1"]
  assert v1.groups == GROUPS and v1.num_groups == NUM_GROUPS and v1.group_index == GROUP_INDEX
  g = torch.Generator().manual_seed(3)
  cmd = torch.rand(20000, 3, generator=g, dtype=torch.float64) * 3 - 1.5
  a, an = command_group(*cmd.T)
  b, bn = v1.command_group(*cmd.T)
  assert torch.equal(a, b) and torch.equal(an, bn)


@pytest.mark.parametrize(
  "cmd,expected",
  [
    ((0.0, 0.0, 0.0), "standing"),
    ((0.05, -0.05, 0.29), "standing"),
    ((0.0, 0.0, 0.3), "turn_in_place"),
    ((0.05, 0.05, -0.3), "turn_in_place"),
    ((0.0, 0.0, -1.0), "turn_in_place"),
    ((0.0, 0.12, 0.8), "turn_in_place"),  # nearest-group fallback lands in the turn box
    ((0.0, 0.12, 0.0), "standing"),
    ((0.5, 0.0, 0.5), "arc"),
    ((0.7, 0.0, 0.0), "walk"),
    ((0.0, 0.3, 0.8), "sideways"),
  ],
)
def test_turn_rule_set_splits_standing_only(cmd, expected):
  t = RULES["turn"]
  idx, _ = t.command_group(*(torch.tensor([x], dtype=torch.float64) for x in cmd))
  assert t.groups[int(idx)] == expected


def test_turn_rule_set_agrees_with_v1_outside_standing():
  v1, t = RULES["v1"], RULES["turn"]
  assert t.groups == ("standing", "turn_in_place") + GROUPS[1:]
  g = torch.Generator().manual_seed(4)
  cmd = torch.rand(50000, 3, generator=g, dtype=torch.float64) * 3 - 1.5
  a, _ = v1.command_group(*cmd.T)
  b, _ = t.command_group(*cmd.T)
  na, nb = [v1.groups[i] for i in a.tolist()], [t.groups[i] for i in b.tolist()]
  for x, y, w in zip(na, nb, cmd[:, 2].tolist()):
    if x == "standing":
      assert y == ("turn_in_place" if abs(w) >= 0.3 else "standing")
    else:
      assert x == y


def test_route_masks_with_turn_rules():
  t = RULES["turn"]
  gi = t.group_index
  tile = torch.tensor([gi["gap"], -1])
  mask, cg, _ = route_masks(torch.tensor([[0.0, 0.0, 0.6], [0.0, 0.0, 0.1]]), torch.arange(2), tile,
                            torch.ones(t.num_groups, dtype=torch.bool), t)
  assert mask.shape == (2, 11)
  assert cg.tolist() == [gi["turn_in_place"], gi["standing"]]
  assert mask[0, gi["gap"]] == 1 and mask.sum(1).tolist() == [2, 1]


def test_turn_task_differs_from_kit32_only_in_rules_and_data():
  a = dataclasses.asdict(load_rl_cfg(KIT32_TASK))
  b = dataclasses.asdict(load_rl_cfg(TURN_TASK))
  assert a["algorithm"].pop("condamp_data_dir") == "~/ref/amp_groups_kit32"
  assert b["algorithm"].pop("condamp_data_dir") == "~/ref/amp_groups_kit32_turn"
  assert "condamp_rules" not in a["algorithm"] and b["algorithm"].pop("condamp_rules") == "turn"
  assert a == b
  # env: identical except the twist command (turn-in-place share; test_turn_command.py)
  ea, eb = load_env_cfg(KIT32_TASK), load_env_cfg(TURN_TASK)
  ta, tb = ea.commands.pop("twist"), eb.commands.pop("twist")
  assert _ser(ea) == _ser(eb)
  assert type(ta).__name__ == "UniformVelocityCommandCfg" and type(tb).__name__ == "TurnInPlaceVelocityCommandCfg"


def test_turn_dataset_loads_with_every_command_group():
  root = Path("~/ref/amp_groups_kit32_turn").expanduser()
  if not root.exists():
    pytest.skip("turn dataset not built on this machine")
  t = RULES["turn"]
  body_names = json.load(open(root / "build_report.json"))["body_names"]
  m = GroupedMotionData(root, body_names, groups=t.groups)
  for g in t.command_groups:
    assert bool(m.available[t.group_index[g]]), g
  with pytest.raises(ValueError):
    GroupedMotionData(root, body_names)  # v1 group names do not match the relabelled files


if __name__ == "__main__":
  pytest.main([__file__, "-q"])
