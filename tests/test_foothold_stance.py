"""foothold_stance (FH10Stance task): one charge per stance = the stance's max
unsupported share, paid at lift-off; synthetic contact sequences (CPU)."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

import ame  # noqa: F401
import ame.mdp.foothold_stance as fs
from ame.mdp.foothold import foothold_unsupported
from ame.mdp.foothold_stance import StanceMax

AR025 = "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-Velocity-Rough-G1"
FH10 = "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-FH10Stance-Velocity-Rough-G1"


def _ser(o):
  """Dataclass tree -> plain data; functions / lambdas by qualified name."""
  import types

  if dataclasses.is_dataclass(o) and not isinstance(o, type):
    return (type(o).__qualname__, {f.name: _ser(getattr(o, f.name)) for f in dataclasses.fields(o)})
  if isinstance(o, dict):
    return {str(k): _ser(v) for k, v in o.items()}
  if isinstance(o, (list, tuple)):
    return [_ser(v) for v in o]
  if isinstance(o, (types.FunctionType, types.MethodType, type)):
    return f"{getattr(o, '__module__', '')}.{getattr(o, '__qualname__', repr(o))}"
  if isinstance(o, (int, float, str, bool)) or o is None:
    return o
  if callable(o):
    return f"callable:{type(o).__qualname__}:{_ser(vars(o)) if hasattr(o, '__dict__') else ''}"
  return f"{type(o).__qualname__}:{o!r}"


def run(contact, share, ending=None):
  """One env, one foot: per-step contact flags and shares -> per-step payments."""
  T = len(contact)
  ending = ending or [False] * T
  s = StanceMax(1, 1, "cpu")
  out = []
  for t in range(T):
    paid = s.step(
      torch.tensor([[bool(contact[t])]]),
      torch.tensor([[float(share[t])]]),
      torch.tensor([ending[t]]),
    )
    out.append(float(paid[0, 0]))
  return out


def test_quick_lift_after_edge_costs_same_as_long_edge_stance():
  quick = run([1, 0, 0, 0], [0.4, 0, 0, 0])
  long = run([1] * 10 + [0], [0.4] * 10 + [0])
  assert sum(quick) == pytest.approx(0.4)
  assert sum(long) == pytest.approx(0.4)
  assert quick[1] == pytest.approx(0.4)  # paid at lift-off
  assert long[10] == pytest.approx(0.4)
  assert sum(long[:10]) == 0.0  # nothing while standing


def test_short_hop_that_recontacts_is_charged_again():
  # stance (edge 0.4) -> 1 step in the air -> new stance (edge 0.4) -> lift
  paid = run([1, 1, 0, 1, 1, 0], [0.4, 0.4, 0, 0.4, 0.4, 0])
  assert paid == pytest.approx([0, 0, 0.4, 0, 0, 0.4])
  assert sum(paid) == pytest.approx(0.8)


def test_charge_is_the_max_over_the_stance_once():
  paid = run([1, 1, 1, 1, 0, 0], [0.0, 0.2, 0.6, 0.1, 0.9, 0.9])
  assert paid == pytest.approx([0, 0, 0, 0, 0.6, 0])  # shares while airborne ignored


def test_flat_stance_costs_nothing():
  assert sum(run([1] * 20 + [0], [0.0] * 21)) == 0.0


def test_stance_cut_by_episode_end_is_paid_then_restarts():
  # episode ends at step 2 with the foot down: steps 0-2 sampled (max 0.5), paid at 2;
  # step 3 (new episode, still in contact) starts a new stance.
  paid = run([1, 1, 1, 1, 1, 0], [0.1, 0.5, 0.2, 0.3, 0.0, 0], [False, False, True, False, False, False])
  assert paid == pytest.approx([0, 0, 0.5, 0, 0, 0.3])


def test_feet_and_envs_are_independent_and_reset_clears():
  s = StanceMax(2, 2, "cpu")
  c = torch.tensor([[True, False], [True, True]])
  sh = torch.tensor([[0.3, 0.9], [0.1, 0.2]])
  s.step(c, sh, torch.tensor([False, False]))
  s.reset(torch.tensor([1]))
  paid = s.step(torch.zeros(2, 2, dtype=torch.bool), torch.zeros(2, 2), torch.tensor([False, False]))
  assert torch.allclose(paid, torch.tensor([[0.3, 0.0], [0.0, 0.0]]))


def test_term_pays_share_over_dt(monkeypatch):
  """The term returns sum_feet(paid) / dt, so the manager's x dt gives -x per stance."""
  dt = 0.02
  seq_contact = [[True, True], [False, True], [False, False]]
  seq_share = [[0.4, 0.2], [0.0, 0.6], [0.0, 0.0]]
  t = {"i": 0}
  monkeypatch.setattr(fs, "sensor_sole_drop", lambda sensor: None)
  monkeypatch.setattr(fs, "unsupported_fraction", lambda drop, delta: torch.tensor([seq_share[t["i"]]]))
  monkeypatch.setattr(fs, "feet_in_contact", lambda contact: torch.tensor([seq_contact[t["i"]]]))
  term = fs.foothold_stance.__new__(fs.foothold_stance)
  term.sensor, term.contact = None, None
  term.stances = StanceMax(1, 2, "cpu")
  env = SimpleNamespace(step_dt=dt, reset_buf=torch.tensor([0]))
  out = []
  for i in range(3):
    t["i"] = i
    out.append(float(term(env)))
  assert [o * dt for o in out] == pytest.approx([0.0, 0.4, 0.6])


def test_task_is_ar025_with_the_foothold_term_swapped():
  for play in (False, True):
    a, b = load_env_cfg(AR025, play=play), load_env_cfg(FH10, play=play)
    assert "foothold" not in b.rewards and "foothold_stance" in b.rewards
    term = b.rewards["foothold_stance"]
    assert term.func is fs.foothold_stance
    assert term.weight == -1.0 == a.rewards["foothold"].weight
    assert term.params["delta"] == pytest.approx(0.10)
    ra = {k: v for k, v in a.rewards.items() if k != "foothold"}
    rb = {k: v for k, v in b.rewards.items() if k != "foothold_stance"}
    assert ra == rb
    a.rewards, b.rewards = {}, {}
    assert _ser(a) == _ser(b)  # cfgs hold lambdas (scene spec_fn): compare by qualified name
  ra, rb = load_rl_cfg(AR025), load_rl_cfg(FH10)
  assert rb.algorithm.reward_group_terms == ("foothold_stance",)
  assert tuple(rb.algorithm.advantage_weights) == tuple(ra.algorithm.advantage_weights) == (1.0, 0.25)
  rb_alg = dataclasses.replace(rb.algorithm, reward_group_terms=ra.algorithm.reward_group_terms)
  assert rb_alg == ra.algorithm
  rb.algorithm = ra.algorithm
  assert _ser(rb) == _ser(ra)


def test_existing_ar025_task_unchanged():
  a = load_env_cfg(AR025)
  assert a.rewards["foothold"].func is foothold_unsupported
  assert a.rewards["foothold"].params["delta"] == pytest.approx(0.30)
  assert load_rl_cfg(AR025).algorithm.reward_group_terms == ("foothold",)
