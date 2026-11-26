"""AMPv2-Product: the group-1 product formula and the task's wiring (CPU)."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

import ame  # noqa: F401
from ame.amp import AmpV2ProductDoubleCriticPPO
from ame.double_critic import RewardGroups
from ame.env_cfg import AMP_PRODUCT_DROPPED_REWARDS

AMPV2 = "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Velocity-Rough-G1"
PRODUCT = "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-Velocity-Rough-G1"


class _Manager:
  """Reward-manager stub: terms, weights and a [B, K] _step_reward (w * value)."""

  def __init__(self, names, weights, step):
    self.active_terms = list(names)
    self._w = dict(zip(names, weights))
    self._step_reward = step
    self._scale_by_dt = True

  def get_term_cfg(self, name):
    return SimpleNamespace(weight=self._w[name])


def _alg(manager, dt, style, W=24.0):
  alg = AmpV2ProductDoubleCriticPPO.__new__(AmpV2ProductDoubleCriticPPO)
  alg.amp_product_task_terms = ("track_linear_velocity", "track_angular_velocity")
  alg.amp_product_weight = W
  alg.reward_group_terms = ("foothold",)
  alg.reward_groups = RewardGroups(manager, ("foothold",), dt)
  alg._prod = {"r_task": 0.0, "r_prod": 0.0, "n": 0}
  alg._style = style
  # bind_reward_groups minus the base-class env plumbing
  names = manager.active_terms
  alg._prod_index = torch.tensor([names.index(t) for t in alg.amp_product_task_terms])
  alg._prod_weight = torch.tensor([manager.get_term_cfg(t).weight for t in alg.amp_product_task_terms])
  return alg


def test_group_one_is_product_plus_additive():
  names = ["track_linear_velocity", "track_angular_velocity", "action_rate_l2", "termination_penalty", "foothold"]
  w = [1.0, 1.0, -0.1, -50.0, -1.0]
  k_lin = torch.tensor([0.9, 0.077])
  k_yaw = torch.tensor([0.8, 1.0])
  rate = torch.tensor([2.0, 0.5])
  term = torch.tensor([0.0, 1.0])
  foot = torch.tensor([0.3, 0.0])
  step = torch.stack([k_lin, k_yaw, -0.1 * rate, -50.0 * term, -1.0 * foot], dim=1)
  dt = 0.02
  env_reward = step.sum(dim=1) * dt
  style = torch.tensor([0.5, 0.9])
  alg = _alg(_Manager(names, w, step), dt, style)
  g = alg.group_rewards(env_reward)
  g1 = dt * (24.0 * k_lin * k_yaw * style - 0.1 * rate - 50.0 * term)
  assert torch.allclose(g[:, 0], g1, atol=1e-6)
  assert torch.allclose(g[:, 1], dt * -1.0 * foot, atol=1e-6)
  losses = {}
  alg._rollout = {"style": 0.0, "d_policy_rollout": 0.0, "n": 0}
  alg._rollout_stats(losses)
  assert losses["amp_product_r_task"] == pytest.approx(float((k_lin * k_yaw).mean()))
  assert losses["amp_product_reward"] == pytest.approx(float((24.0 * k_lin * k_yaw * style).mean()))


def test_standing_under_forward_command_is_small():
  # k_lin at vx = 0 under a 0.8 m/s command, std 0.5: exp(-0.64 / 0.25)
  names = ["track_linear_velocity", "track_angular_velocity", "foothold"]
  k_stand = torch.exp(torch.tensor(-0.64 / 0.25))
  step = torch.tensor([[float(k_stand), 1.0, 0.0], [1.0, 1.0, 0.0]])
  alg = _alg(_Manager(names, [1.0, 1.0, -1.0], step), 0.02, torch.tensor([1.0, 1.0]))
  g1 = alg.group_rewards(step.sum(1) * 0.02)[:, 0]
  assert g1[0] / g1[1] == pytest.approx(float(k_stand), rel=1e-5)  # ~0.077 of walking


def _plain(cfg):
  return dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else cfg


def _ser(o):
  """Config -> comparable structure (functions by qualified name, not address)."""
  if dataclasses.is_dataclass(o) and not isinstance(o, type):
    return (type(o).__qualname__, {f.name: _ser(getattr(o, f.name)) for f in dataclasses.fields(o)})
  if isinstance(o, dict):
    return {k: _ser(v) for k, v in o.items()}
  if isinstance(o, (list, tuple)):
    return [_ser(v) for v in o]
  if callable(o):
    return f"{getattr(o, '__module__', '')}.{getattr(o, '__qualname__', type(o).__qualname__)}"
  return o


def test_product_task_is_ampv2_with_product_rewards():
  for play in (False, True):
    a, b = load_env_cfg(AMPV2, play=play), load_env_cfg(PRODUCT, play=play)
    ra, rb = a.rewards, b.rewards
    assert set(ra) - set(rb) == set(AMP_PRODUCT_DROPPED_REWARDS) and not set(rb) - set(ra)
    assert rb["track_linear_velocity"].weight == 1.0 and rb["track_angular_velocity"].weight == 1.0
    for k in rb:
      if not k.startswith("track_"):
        assert _ser(rb[k]) == _ser(ra[k])
      else:
        assert _ser(dataclasses.replace(rb[k], weight=ra[k].weight)) == _ser(ra[k])
    a.rewards, b.rewards = {}, {}
    assert _ser(a) == _ser(b)
  ca, cb = _plain(load_rl_cfg(AMPV2)), _plain(load_rl_cfg(PRODUCT))
  aa, ab = ca.pop("algorithm"), cb.pop("algorithm")
  assert ca == cb
  assert ab["class_name"] == "ame.amp:AmpV2ProductDoubleCriticPPO" and ab["amp_reward_coef"] == 1.0
  assert ab["amp_product_weight"] == 24.0
  assert tuple(ab["amp_product_task_terms"]) == ("track_linear_velocity", "track_angular_velocity")
  changed = {"class_name", "amp_reward_coef", "amp_product_weight", "amp_product_task_terms"}
  assert {k: v for k, v in ab.items() if k not in changed} == {k: v for k, v in aa.items() if k not in changed}


AR025 = "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-Velocity-Rough-G1"


def test_ar025_is_product_with_smaller_action_rate():
  for play in (False, True):
    a, b = load_env_cfg(PRODUCT, play=play), load_env_cfg(AR025, play=play)
    assert a.rewards["action_rate_l2"].weight == -0.1 and b.rewards["action_rate_l2"].weight == -0.025
    b.rewards["action_rate_l2"] = dataclasses.replace(b.rewards["action_rate_l2"], weight=-0.1)
    assert _ser(a) == _ser(b)
  assert _plain(load_rl_cfg(PRODUCT)) == _plain(load_rl_cfg(AR025))


if __name__ == "__main__":
  pytest.main([__file__, "-q"])
