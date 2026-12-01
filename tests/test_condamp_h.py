"""CondAMP-H task: CondAMP with the AMP product's linear-velocity kernel made horizontal-only
(HTrack's term: root yaw frame, no vertical velocity) at mjlab's std 0.5; everything else = CondAMP."""

from __future__ import annotations

import math

import pytest
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.tasks.velocity.mdp.rewards import track_linear_velocity as mjlab_track_linear_velocity

import ame  # noqa: F401
from ame.mdp.rewards import track_lin_vel_xy_yaw_frame_exp
from tests.test_foothold_stance import _ser
from tests.test_htrack import _env, _quat_yaw_pitch

AR025 = "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-Velocity-Rough-G1"
CONDAMP = "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-Velocity-Rough-G1"
CONDAMP_H = "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-H-Velocity-Rough-G1"


def _term(task, play=False):
  return load_env_cfg(task, play=play).rewards["track_linear_velocity"]


def _k_task(task, cmd, vel_w, quat=(1.0, 0.0, 0.0, 0.0)):
  t = _term(task)
  env = _env(cmd, vel_w, list(quat))
  if t.func is mjlab_track_linear_velocity:
    # mjlab's term reads the body-frame velocity; identity root -> body frame = world frame
    env.scene["robot"].data.root_link_lin_vel_b = env.scene["robot"].data.root_link_lin_vel_w
  return float(t.func(env, **t.params)[0])


def test_vz_no_longer_changes_k_lin():
  for vz in (0.3, -0.5, 1.0):
    assert _k_task(CONDAMP_H, [0.8, 0.0, 0.0], [0.6, 0.0, vz]) == pytest.approx(
      _k_task(CONDAMP_H, [0.8, 0.0, 0.0], [0.6, 0.0, 0.0])
    )
    # ... while it does in CondAMP (mjlab's term, v_z in the error)
    assert _k_task(CONDAMP, [0.8, 0.0, 0.0], [0.6, 0.0, vz]) < _k_task(CONDAMP, [0.8, 0.0, 0.0], [0.6, 0.0, 0.0])


def test_same_kernel_and_sigma_as_condamp_on_horizontal_error():
  # no vertical velocity, level root: both terms are exp(-|e_xy|^2 / 0.5^2)
  for cmd, v in (([0.8, 0.0, 0.0], [0.5, 0.0, 0.0]), ([0.0, 0.3, 0.0], [0.1, -0.1, 0.0])):
    e2 = (cmd[0] - v[0]) ** 2 + (cmd[1] - v[1]) ** 2
    assert _k_task(CONDAMP_H, cmd, v) == pytest.approx(math.exp(-e2 / 0.25), rel=1e-5)
    assert _k_task(CONDAMP, cmd, v) == pytest.approx(_k_task(CONDAMP_H, cmd, v), rel=1e-5)


def test_pitched_root_climbing_counts_horizontal_only():
  q = _quat_yaw_pitch(0.0, math.radians(20))
  assert _k_task(CONDAMP_H, [0.6, 0.0, 0.0], [0.6, 0.0, 0.4], q) == pytest.approx(1.0, abs=1e-5)


def test_only_the_lin_term_differs_from_condamp():
  for play in (False, True):
    a, b = load_env_cfg(CONDAMP, play=play), load_env_cfg(CONDAMP_H, play=play)
    ta, tb = a.rewards["track_linear_velocity"], b.rewards["track_linear_velocity"]
    assert ta.func is mjlab_track_linear_velocity and ta.params["std"] == 0.5
    assert tb.func is track_lin_vel_xy_yaw_frame_exp
    assert tb.params == {"command_name": "twist", "std": 0.5}
    assert tb.weight == ta.weight == 1.0
    a.rewards = {k: v for k, v in a.rewards.items() if k != "track_linear_velocity"}
    b.rewards = {k: v for k, v in b.rewards.items() if k != "track_linear_velocity"}
    assert _ser(a) == _ser(b)
  ra, rb = load_rl_cfg(CONDAMP), load_rl_cfg(CONDAMP_H)
  assert _ser(ra) == _ser(rb)
  assert rb.algorithm.amp_product_task_terms == ("track_linear_velocity", "track_angular_velocity")


def test_ar025_and_condamp_unchanged():
  for task in (AR025, CONDAMP):
    t = _term(task)
    assert t.func is mjlab_track_linear_velocity
    assert t.params == {"command_name": "twist", "std": 0.5}
  assert _ser(load_env_cfg(AR025)) == _ser(load_env_cfg(CONDAMP))
