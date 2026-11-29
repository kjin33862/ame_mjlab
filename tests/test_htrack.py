"""HTrack task: the AMP product's linear-velocity kernel made horizontal-only (root yaw
frame, no vertical velocity) and tighter (k = 1/3 at 0.3 m/s); everything else = AR025."""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.tasks.velocity.mdp.rewards import track_linear_velocity as mjlab_track_linear_velocity

import ame  # noqa: F401
from ame.env_cfg import HTRACK_LIN_STD
from ame.mdp.rewards import track_lin_vel_xy_yaw_frame_exp
from tests.test_foothold_stance import _ser

AR025 = "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-Velocity-Rough-G1"
HTRACK = "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-HTrack-Velocity-Rough-G1"


def _quat_yaw_pitch(yaw, pitch):
  """wxyz for R = Rz(yaw) * Ry(pitch)."""
  cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
  cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
  return [cy * cp, -sy * sp, cy * sp, sy * cp]


def _env(cmd, vel_w, quat):
  robot = SimpleNamespace(data=SimpleNamespace(
    root_link_quat_w=torch.tensor([quat], dtype=torch.float32),
    root_link_lin_vel_w=torch.tensor([vel_w], dtype=torch.float32),
    root_link_lin_vel_b=None,
  ))
  return SimpleNamespace(
    scene={"robot": robot},
    command_manager=SimpleNamespace(get_command=lambda name: torch.tensor([cmd], dtype=torch.float32)),
  )


def _k(cmd, vel_w, quat=(1.0, 0.0, 0.0, 0.0)):
  return float(track_lin_vel_xy_yaw_frame_exp(_env(cmd, vel_w, list(quat)), HTRACK_LIN_STD, "twist")[0])


def test_std_gives_one_third_at_0p3():
  assert HTRACK_LIN_STD == pytest.approx(0.3 / math.sqrt(math.log(3.0)))
  assert _k([0.8, 0.0, 0.0], [0.5, 0.0, 0.0]) == pytest.approx(1 / 3, rel=1e-5)
  assert _k([0.0, 0.0, 0.0], [0.0, 0.3, 0.0]) == pytest.approx(1 / 3, rel=1e-5)


def test_vertical_velocity_does_not_change_k():
  for vz in (0.0, 0.3, -0.5, 1.0):
    assert _k([0.8, 0.0, 0.0], [0.6, 0.0, vz]) == pytest.approx(_k([0.8, 0.0, 0.0], [0.6, 0.0, 0.0]))


def test_pitched_root_climbing_is_horizontal_only():
  # root pitched 20 deg, moving 0.6 m/s forward and 0.4 m/s up: only the horizontal 0.6 counts
  q = _quat_yaw_pitch(0.0, math.radians(20))
  assert _k([0.6, 0.0, 0.0], [0.6, 0.0, 0.4], q) == pytest.approx(1.0, abs=1e-5)


def test_yaw_frame_rotates_the_command():
  # heading 90 deg: moving +y in the world is moving forward
  q = _quat_yaw_pitch(math.pi / 2, 0.0)
  assert _k([0.5, 0.0, 0.0], [0.0, 0.5, 0.0], q) == pytest.approx(1.0, abs=1e-5)


def test_task_is_ar025_with_only_the_lin_kernel_changed():
  for play in (False, True):
    a, b = load_env_cfg(AR025, play=play), load_env_cfg(HTRACK, play=play)
    ta, tb = a.rewards["track_linear_velocity"], b.rewards["track_linear_velocity"]
    assert ta.func is mjlab_track_linear_velocity and ta.params["std"] == 0.5
    assert tb.func is track_lin_vel_xy_yaw_frame_exp
    assert tb.params == {"command_name": "twist", "std": HTRACK_LIN_STD}
    assert tb.weight == ta.weight == 1.0
    a.rewards = {k: v for k, v in a.rewards.items() if k != "track_linear_velocity"}
    b.rewards = {k: v for k, v in b.rewards.items() if k != "track_linear_velocity"}
    assert _ser(a) == _ser(b)
  ra, rb = load_rl_cfg(AR025), load_rl_cfg(HTRACK)
  assert _ser(ra) == _ser(rb)
  assert rb.algorithm.amp_product_task_terms == ("track_linear_velocity", "track_angular_velocity")


def test_ar025_unchanged():
  a = load_env_cfg(AR025)
  t = a.rewards["track_linear_velocity"]
  assert t.func is mjlab_track_linear_velocity
  assert t.params == {"command_name": "twist", "std": 0.5}
  assert dataclasses.is_dataclass(load_rl_cfg(AR025))
