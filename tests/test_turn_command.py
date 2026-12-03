"""TurnInPlaceVelocityCommand (CondAMP-H-KIT32-Turn's twist command)."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

import ame  # noqa: F401
from ame.cond_amp_rules import RULES
from ame.mdp.turn_command import TurnInPlaceVelocityCommand, TurnInPlaceVelocityCommandCfg, with_turn_in_place

TURN_TASK = "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-H-KIT32-Turn-Velocity-Rough-G1"
KIT32_TASK = "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-H-KIT32-Velocity-Rough-G1"


def _env(n, heading=0.0):
  robot = SimpleNamespace(data=SimpleNamespace(heading_w=torch.full((n,), heading)))
  return SimpleNamespace(num_envs=n, device="cpu", scene={"robot": robot})


def _term(cfg, n, seed=0, heading=0.0):
  torch.manual_seed(seed)
  t = cfg.build(_env(n, heading))
  t._resample_command(torch.arange(n))
  t._update_command()
  return t


def test_task_cfg_is_kit32_twist_plus_turn_share():
  a = load_env_cfg(KIT32_TASK).commands["twist"]
  b = load_env_cfg(TURN_TASK).commands["twist"]
  assert isinstance(b, TurnInPlaceVelocityCommandCfg) and not isinstance(a, TurnInPlaceVelocityCommandCfg)
  assert b.rel_turn_envs == 0.05 and b.turn_wz_range == (0.3, 1.0)
  for f in dataclasses.fields(a):
    assert getattr(a, f.name) == getattr(b, f.name), f.name
  play = load_env_cfg(TURN_TASK, play=True).commands["twist"]
  assert isinstance(play, TurnInPlaceVelocityCommandCfg)


def test_zero_share_is_the_parent_exactly():
  base = load_env_cfg(KIT32_TASK).commands["twist"]
  a = _term(base, 5000, seed=7, heading=0.4)
  b = _term(with_turn_in_place(base, 0.0), 5000, seed=7, heading=0.4)
  assert type(a) is UniformVelocityCommand and type(b) is TurnInPlaceVelocityCommand
  assert torch.equal(a.vel_command_b, b.vel_command_b)
  for k in ("is_heading_env", "is_standing_env", "is_forward_env", "is_world_env"):
    assert torch.equal(getattr(a, k), getattr(b, k)), k
  assert not b.is_turn_env.any()


def test_turn_envs_turn_in_place_and_keep_their_yaw_rate():
  cfg = load_env_cfg(TURN_TASK).commands["twist"]
  n = 40000
  t = _term(cfg, n, seed=1, heading=1.0)  # heading error != 0: heading envs' wz is overwritten, turn envs' is not
  w0 = t.vel_command_b[t.is_turn_env, 2].clone()
  turn = t.is_turn_env
  frac = turn.float().mean().item()
  assert 0.04 < frac < 0.055  # 0.05 x (1 - 0.05 standing)
  v = t.vel_command_b[turn]
  assert bool((v[:, :2] == 0).all())
  assert bool(((v[:, 2].abs() >= 0.3) & (v[:, 2].abs() <= 1.0)).all())
  assert 0.4 < (v[:, 2] > 0).float().mean().item() < 0.6
  assert not (turn & (t.is_heading_env | t.is_forward_env | t.is_world_env | t.is_standing_env)).any()
  t._update_command()
  assert torch.equal(t.vel_command_b[turn, 2], w0)
  idx, _ = RULES["turn"].command_group(*t.vel_command_b[turn].double().T)
  assert bool((idx == RULES["turn"].group_index["turn_in_place"]).all())


@pytest.mark.parametrize("seed", [0, 1])
def test_turn_in_place_share_is_about_six_percent(seed):
  cfg = load_env_cfg(TURN_TASK).commands["twist"]
  n = 100000
  t = _term(cfg, n, seed=seed)
  idx, _ = RULES["turn"].command_group(*t.vel_command_b.double().T)
  share = (idx == RULES["turn"].group_index["turn_in_place"]).float().mean().item()
  assert 0.055 < share < 0.068, share
