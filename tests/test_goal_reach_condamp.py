"""Goal reaching under CondAMP: goal frame, reward windows, stall termination,
curriculum, measured-velocity routing, expert-window labels, AMP off (CPU)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import pathlib
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from tensordict import TensorDict

import ame
from ame.cond_amp_rules import RULES
from ame.goal_cond_amp import (
  GoalCondAmpDoubleCriticPPO,
  MeasuredGroupedMotionData,
  VelocityAverage,
  heading_velocity,
  centred_mean,
  trailing_mean,
)
from ame.mdp.goal import (
  GoalCommand,
  goal_heading_tracking,
  goal_move_to_goal,
  goal_position_tracking,
  goal_stagnation,
)
from ame.mdp.goal_reach import (
  GoalDistanceCommandCfg,
  encode_goal,
  goal_obs_encoded,
  terrain_levels_goal,
)
from ame.symmetry import mirror_obs_actions_goal, mirror_obs_actions_goal_enc

REPO = pathlib.Path(__file__).resolve().parents[1]
TASK, SIN_TASK = ame.GOAL_CONDAMP_TASK, ame.GOAL_CONDAMP_SINENC_TASK
TURN_TASK = ame.FOOTHOLD_D30_AMPV2_PRODUCT_AR025_CONDAMP_H_KIT32_TURN_TASK
R = RULES["goal"]
DT = 0.02


def _yaw_quat(a: float) -> torch.Tensor:
  return torch.tensor([[math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]])


# ------------------------------------------------------------------ config
def test_existing_tasks_unchanged() -> None:
  def h(x):
    text = re.sub(r" at 0x[0-9a-f]+", "", repr(x))
    return hashlib.sha256(text.encode()).hexdigest()[:16]

  path = REPO / "notes/goal_reach_condamp/config_hashes_631eb87.txt"
  rows = [r.split() for r in path.read_text().splitlines() if r.strip()]
  assert TURN_TASK in [r[0] for r in rows]
  for task, env_h, play_h, rl_h in rows:
    got = (
      h(load_env_cfg(task)),
      h(load_env_cfg(task, play=True)),
      h(dataclasses.asdict(load_rl_cfg(task))),
    )
    assert got == (env_h, play_h, rl_h), task


def test_task_config() -> None:
  cfg, old = load_env_cfg(TASK), load_env_cfg(TURN_TASK)
  assert "twist" not in cfg.commands
  assert isinstance(cfg.commands["goal"], GoalDistanceCommandCfg)
  want = {
    "goal_position": 100.0, "goal_heading": 50.0, "move_to_goal": 5.0,
    "stand_at_goal": 5.0, "termination_penalty": -500.0,
  }  # fmt: skip
  assert {k: cfg.rewards[k].weight for k in want} == want
  assert cfg.rewards["action_rate_l2"].weight == -0.025
  assert cfg.rewards["foothold"].params["delta"] == 0.30
  gone = {"track_linear_velocity", "track_angular_velocity"}
  assert set(old.rewards) - set(cfg.rewards) == gone
  for k in set(old.rewards) - gone - {"termination_penalty"}:
    assert cfg.rewards[k].weight == old.rewards[k].weight, k
  assert set(cfg.terminations) - set(old.terminations) == {"stagnation"}
  assert set(old.terminations) <= set(cfg.terminations)
  assert "time_left" in cfg.observations["critic"].terms
  assert "time_left" not in cfg.observations["actor"].terms
  assert cfg.observations["actor"].terms["command"].params["dist_clip"] == 2.0
  assert cfg.observations["critic"].terms["command"].params["dist_clip"] is None
  assert cfg.curriculum["terrain_levels"].func is terrain_levels_goal
  assert "terrain_levels" not in load_env_cfg(TASK, play=True).curriculum
  sin = load_env_cfg(SIN_TASK)
  for g in ("actor", "critic"):
    assert sin.observations[g].terms["command"].func is goal_obs_encoded
    assert cfg.observations[g].terms["command"].func is not goal_obs_encoded
  alg = load_rl_cfg(TASK).algorithm
  assert alg.amp_enabled and alg.condamp_rules == "goal"
  assert alg.amp_product_task_terms == () and alg.vel_window_s == 1.0
  assert alg.condamp_data_dir == "~/ref/amp_groups_goal_v1"


# ------------------------------------------------------------------ goal frame
def test_goal_in_the_robot_frame() -> None:
  # robot at (1, 2) facing +y; a goal 3 m to its world +y is 3 m straight ahead,
  # a goal 2 m to world +x is 2 m to its right (y = -2)
  quat = _yaw_quat(math.pi / 2).repeat(2, 1)
  cmd = GoalCommand.__new__(GoalCommand)
  cmd.robot = SimpleNamespace(
    data=SimpleNamespace(
      root_link_quat_w=quat,
      root_link_pos_w=torch.tensor([[1.0, 2.0, 0.8]] * 2),
      heading_w=torch.full((2,), math.pi / 2),
    )
  )
  cmd.pos_w = torch.tensor([[1.0, 5.0, 0.8], [3.0, 2.0, 0.8]])
  cmd.heading_w = torch.tensor([math.pi / 2, -3 * math.pi / 4])
  cmd.goal_b = torch.zeros(2, 4)
  cmd._update_command()
  want = torch.tensor([[3.0, 0, 0, 0], [0, -2.0, 0, 3 * math.pi / 4]])
  assert torch.allclose(cmd.goal_b, want, atol=1e-5)  # -5pi/4 wraps to 3pi/4


def test_goal_frame_ignores_tilt() -> None:
  a = 0.4  # pitched 0.4 rad, no yaw
  cmd = GoalCommand.__new__(GoalCommand)
  quat = torch.tensor([[math.cos(a / 2), 0.0, math.sin(a / 2), 0.0]])
  cmd.robot = SimpleNamespace(
    data=SimpleNamespace(
      root_link_quat_w=quat, root_link_pos_w=torch.zeros(1, 3), heading_w=torch.zeros(1)
    )
  )
  cmd.pos_w, cmd.heading_w = torch.tensor([[2.0, 1.0, 0.0]]), torch.zeros(1)
  cmd.goal_b = torch.zeros(1, 4)
  cmd._update_command()
  assert torch.allclose(cmd.goal_b[:, :2], torch.tensor([[2.0, 1.0]]), atol=1e-5)


def test_goal_distance_grows_from_near_to_far(monkeypatch) -> None:
  from ame.mdp.goal_reach import GoalDistanceCommand

  seen = []
  monkeypatch.setattr(
    GoalCommand, "_resample_command", lambda s, ids: seen.append(s.distance_range.clone())
  )
  cmd = GoalDistanceCommand.__new__(GoalDistanceCommand)
  cmd.cfg = GoalDistanceCommandCfg()
  cmd._env = SimpleNamespace(common_step_counter=0)
  cmd.full_range = torch.tensor([[1.0, 3.5], [2.0, 3.5]])
  cmd.distance_range = cmd.full_range.clone()
  for step in (0, 24_000, 48_000, 100_000):
    cmd._env.common_step_counter = step
    cmd._resample_command(torch.arange(1))
  hi = torch.stack(seen)[:, :, 1]
  want = torch.tensor([[1.5, 2.3], [2.5, 2.9], [3.5, 3.5], [3.5, 3.5]])
  assert torch.allclose(hi, want)
  assert torch.equal(torch.stack(seen)[:, :, 0], cmd.full_range[:, 0].expand(4, 2))


# ------------------------------------------------------------------ rewards
class _Env:
  def __init__(self, cmd, step, max_len=800) -> None:
    self.cmd = torch.tensor(cmd, dtype=torch.float32)
    n = len(cmd)
    self.num_envs, self.device, self.step_dt = n, "cpu", DT
    self.max_episode_length = max_len
    self.episode_length_buf = torch.full((n,), step, dtype=torch.long)
    self.command_manager = SimpleNamespace(get_command=lambda name: self.cmd)


def test_position_reward_only_in_the_last_4_s() -> None:
  cmd = [[0.0, 0, 0, 0], [2.0, 0, 0, 0]]
  for step, on in ((0, 0), (599, 0), (600, 0), (601, 1), (799, 1)):
    got = goal_position_tracking(_Env(cmd, step))
    want = on * torch.tensor([0.25, 0.125])  # 1/T, and half of it at 2 m
    assert torch.allclose(got, want), step


def test_heading_reward_only_in_the_last_2_s_and_near() -> None:
  cmd = [[0.4, 0, 0, 0], [0.4, 0, 0, 1.0], [0.6, 0, 0, 0]]
  for step, on in ((0, 0), (700, 0), (701, 1), (799, 1)):
    got = goal_heading_tracking(_Env(cmd, step))
    assert torch.allclose(got, on * torch.tensor([0.5, 0.25, 0.0])), step


@pytest.mark.parametrize(
  "vx,vy,want", [(0.29, 0, 0), (0.31, 0, 1), (1.99, 0, 1), (2.01, 0, 0), (-1, 0, 0), (0.3, 0.6, 0)]
)
def test_move_to_goal_speed_window_and_direction(vx, vy, want) -> None:
  env = _Env([[3.0, 0, 0, 0]], 10)
  data = SimpleNamespace(
    root_link_lin_vel_w=torch.tensor([[float(vx), float(vy), 0.0]]),
    root_link_quat_w=_yaw_quat(0.0),
  )
  env.scene = {"robot": SimpleNamespace(data=data)}
  assert float(goal_move_to_goal(env)) == want


# ------------------------------------------------------------------ stall
def _run_stall(speed, goal_dist, seconds=6.0):
  env = _Env([[goal_dist, 0, 0, 0]], 0)
  data = SimpleNamespace(root_link_pos_w=torch.zeros(1, 3))
  env.scene = {"robot": SimpleNamespace(data=data)}
  term = goal_stagnation(None, env)
  for step in range(1, int(seconds / DT) + 1):
    env.episode_length_buf[:] = step
    data.root_link_pos_w = torch.tensor([[speed * step * DT, 0.0, 0.0]])
    if bool(term(env)[0]):
      return step
  return None


def test_stall_termination() -> None:
  assert _run_stall(0.0, 3.0) == 251  # 5 s after the first step's snapshot
  assert _run_stall(0.09, 3.0) == 251  # 0.45 m in 5 s
  assert _run_stall(0.11, 3.0) is None  # 0.55 m in 5 s
  assert _run_stall(0.0, 0.99) is None  # within 1 m of the goal
  assert _run_stall(0.0, 1.01) == 251
  assert _run_stall(0.0, 3.0, seconds=5.0) is None


# ------------------------------------------------------------------ curriculum
def _ladder(dist, steps, level=3, ema=0.0):
  n = len(dist)
  term = terrain_levels_goal.__new__(terrain_levels_goal)
  term.floor, term.reach_distance, term.reach_time_left = 0, 0.5, 4.0
  term.ema_threshold, term.down_distance = 0.5, 2.4
  term.ema = torch.full((n,), float(ema))
  env = SimpleNamespace(
    step_dt=DT,
    max_episode_length=800,
    episode_length_buf=torch.tensor(steps),
    scene=SimpleNamespace(terrain=SimpleNamespace(terrain_levels=torch.full((n,), level))),
    command_manager=SimpleNamespace(
      get_term=lambda k: SimpleNamespace(pos_w=torch.tensor([[d, 0.0, 0] for d in dist]))
    ),
    termination_manager=SimpleNamespace(active_terms=()),
  )
  data = SimpleNamespace(root_link_pos_w=torch.zeros(n, 3))
  scene = {"robot": SimpleNamespace(data=data)}
  env.scene = type("S", (), {"__getitem__": lambda s, k: scene[k], "terrain": env.scene.terrain})()
  up, down = term._judge(env, torch.arange(n), "goal")
  return up.tolist(), down.tolist(), term.ema.tolist()


def test_ladder_promotes_and_demotes_on_goal_reaching() -> None:
  # reached late / reached but early / halfway / far away
  up, down, ema = _ladder([0.4, 0.4, 1.5, 2.5], [800, 100, 800, 800], ema=0.5)
  assert up == [True, False, False, False] and down == [False, False, False, True]
  assert ema == pytest.approx([0.6, 0.4, 0.4, 0.4])
  # one success from scratch is not enough; four in a row are
  e = 0.0
  ups = []
  for _ in range(4):
    up, _, ema = _ladder([0.1], [800], ema=e)
    e = ema[0]
    ups.append(up[0])
  assert ups == [False, False, False, True]
  assert _ladder([3.0], [800], level=0)[1] == [False]  # never below the floor


# ------------------------------------------------------------------ routing
def _g(vx, vy, wz):
  t = [torch.tensor([float(x)], dtype=torch.float64) for x in (vx, vy, wz)]
  return R.groups[int(R.command_group(*t)[0])]


@pytest.mark.parametrize(
  "v,group",
  [
    ((0, 0, 0), "standing"),
    ((0.1499, 0, 0.2999), "standing"),
    ((0.1, 0.1, 0.0), "standing"),  # |v| = 0.141
    ((-0.14, 0, 0), "standing"),
    ((0, 0, 0.3), "turn_in_place"),
    ((0.14, 0, -0.5), "turn_in_place"),
    ((0, -0.149, 1.0), "turn_in_place"),
    ((0.15, 0, 0), "slow_forward"),
    ((0.15, 0, 0.3), "arc"),
    ((0, 0.15, 0), "sideways"),
    ((0, 0.15, 0.5), "sideways"),
    ((-0.15, 0, 0), "backward"),
    ((0.7, 0, 0), "walk"),
    ((0.9, 0, 0), "jog"),
    ((0.09, 0.14, 0), "sideways"),  # |v| = 0.166, no rule: nearest (0.01 vs 0.016)
    ((0.09, 0.121, 0), "standing"),  # |v| = 0.1508: nearest is standing
    ((0.09, 0.121, 0.6), "turn_in_place"),
  ],
)
def test_routing_rules(v, group) -> None:
  assert _g(*v) == group


def test_moving_groups_match_the_turn_rules() -> None:
  g = torch.Generator().manual_seed(0)
  v = (torch.rand(100_000, 3, generator=g, dtype=torch.float64) * 4 - 2)
  a, _ = R.command_group(*v.T)
  b, _ = RULES["turn"].command_group(*v.T)
  assert R.groups == RULES["turn"].groups
  clear = v[:, :2].norm(dim=1) > 0.25  # clear of both still regions
  assert torch.equal(a[clear], b[clear])
  still = v[:, :2].norm(dim=1) < 0.15
  want = torch.where(
    v[:, 2].abs() < 0.3, R.group_index["standing"], R.group_index["turn_in_place"]
  )
  assert torch.equal(a[still], want[still])


def test_heading_velocity_and_average() -> None:
  # facing +y, moving world +y = forward
  v = heading_velocity(
    _yaw_quat(math.pi / 2), torch.tensor([[0.0, 0.8, 0.1]]), torch.tensor([[1.0, 2.0, 0.5]])
  )
  assert torch.allclose(v, torch.tensor([[0.8, 0.0, 0.5]]), atol=1e-6)
  avg = VelocityAverage(2, 25, "cpu")
  x = torch.randn(60, 2, 3)
  out = []
  for t in range(60):
    out.append(avg.push(x[t]))
    if t == 39:
      avg.reset(torch.tensor([False, True]))
  out = torch.stack(out)
  assert torch.allclose(out[:, 0], trailing_mean(x[:, 0], 25), atol=1e-5)
  assert torch.allclose(out[:40, 1], trailing_mean(x[:40, 1], 25), atol=1e-5)
  assert torch.allclose(out[40:, 1], trailing_mean(x[40:, 1], 25), atol=1e-5)
  # a 25-step (0.5 s) window: frame 24 is the plain mean of frames 0..24
  assert torch.allclose(out[24, 0], x[:25, 0].mean(0), atol=1e-5)


def _alg(quat, lin, ang, tiles):
  alg = GoalCondAmpDoubleCriticPPO.__new__(GoalCondAmpDoubleCriticPPO)
  n = len(tiles)
  alg.device, alg.rules = "cpu", R
  alg._robot = SimpleNamespace(
    data=SimpleNamespace(root_link_quat_w=quat, root_link_lin_vel_w=lin, root_link_ang_vel_w=ang)
  )
  alg._env = SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(terrain_types=tiles)))
  gi = R.group_index
  alg.tile_group = torch.tensor([gi["gap"], gi["stairs_down"], gi["stairs_up"], -1])
  alg.gmotion = SimpleNamespace(available=torch.ones(R.num_groups, dtype=torch.bool))
  alg.vel_avg = VelocityAverage(n, 25, "cpu")
  return alg


def test_policy_routing_by_measured_velocity_and_tile() -> None:
  quat = _yaw_quat(math.pi / 2).repeat(4, 1)
  lin = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.7, 0.0], [-0.4, 0.0, 0.0]])
  ang = torch.tensor([[0, 0, 0.0], [0, 0, 0.6], [0, 0, 0], [0, 0, 0]])
  alg = _alg(quat, lin, ang, torch.arange(4))
  mask, _, _ = alg.current_masks()
  got = [[R.groups[i] for i in torch.nonzero(m).flatten().tolist()] for m in mask]
  assert got == [["standing", "gap"], ["turn_in_place", "stairs_down"], ["walk", "stairs_up"], ["sideways"]]


def test_routing_uses_the_average_not_the_instant() -> None:
  lin, ang = torch.tensor([[0.0, 0.0, 0.0]]), torch.zeros(1, 3)
  alg = _alg(_yaw_quat(0.0), lin, ang, torch.tensor([3]))
  for _ in range(25):
    mask, _, _ = alg.current_masks()
  lin[:] = torch.tensor([[0.9, 0.0, 0.0]])
  mask, _, _ = alg.current_masks()  # mean 0.9 / 25
  assert int(mask[0].argmax()) == R.group_index["standing"]
  for _ in range(24):
    mask, _, _ = alg.current_masks()
  assert int(mask[0].argmax()) == R.group_index["jog"]


# ------------------------------------------------------------------ expert windows
BODIES = ["pelvis", "torso_link", "left_ankle_roll_link"]


def _clip(tmp, name, rules, v_head, wz, yaw0=0.7, terrain=None, frames=80):
  """A clip moving at constant heading-frame velocity; stored labels are wrong on
  purpose for command clips (all 'jog')."""
  t = np.arange(frames) * DT
  yaw = yaw0 + wz * t
  c, s = np.cos(yaw), np.sin(yaw)
  lin = np.stack([c * v_head[0] - s * v_head[1], s * v_head[0] + c * v_head[1], 0 * t], 1)
  quat = np.stack([np.cos(yaw / 2), 0 * t, 0 * t, np.sin(yaw / 2)], 1)
  ang = np.stack([0 * t, 0 * t, 0 * t + wz], 1)
  g = RULES[rules].group_index[terrain or "jog"]
  b = len(BODIES)
  np.savez(
    tmp / f"{name}.npz", fps=np.array([50]), labels=np.full(frames - 1, g, dtype=np.int8),
    group_names=np.array(RULES[rules].groups),
    body_pos_w=np.zeros((frames, b, 3)), body_quat_w=np.repeat(quat[:, None], b, 1),
    body_lin_vel_w=np.repeat(lin[:, None], b, 1), body_ang_vel_w=np.repeat(ang[:, None], b, 1),
  )  # fmt: skip
  return {"clip": name, "file": f"{name}.npz"}


@pytest.mark.parametrize("stored", ["v1", "turn"])
def test_expert_windows_are_relabelled(tmp_path, stored) -> None:
  rows = [
    _clip(tmp_path, "stand", stored, (0.0, 0.0), 0.1),
    _clip(tmp_path, "turn", stored, (0.0, 0.0), -0.6),
    _clip(tmp_path, "creep", stored, (0.14, 0.0), 0.0),
    _clip(tmp_path, "walk", stored, (0.7, 0.0), 0.0),
    _clip(tmp_path, "side", stored, (0.0, 0.4), 0.0),
    _clip(tmp_path, "up", stored, (0.0, 0.0), 0.6, terrain="stairs_up"),
    _clip(tmp_path, "gap", stored, (0.7, 0.0), 0.0, terrain="gap"),
  ]
  (tmp_path / "index.json").write_text(json.dumps(rows))
  m = MeasuredGroupedMotionData(tmp_path, BODIES, ["pelvis"], "torso_link", "cpu")
  n = {g: int(c) for g, c in zip(m.groups, m.group_counts, strict=True) if c}
  assert n == {"standing": 158, "turn_in_place": 79, "sideways": 79, "walk": 79,
               "stairs_up": 79, "gap": 79}  # fmt: skip
  assert m.frames.shape[0] == 7 * 80


def test_expert_and_policy_labels_agree(tmp_path) -> None:
  """The same motion replayed as a policy rollout is routed to the group its expert
  windows carry, transition by transition."""
  rng = np.random.default_rng(0)
  T = 400
  wz = np.repeat(rng.uniform(-0.8, 0.8, T // 20), 20)
  v = np.repeat(rng.uniform(-0.4, 1.1, (T // 20, 2)), 20, axis=0) * [1.0, 0.4]
  v[100:200] *= 0.05
  yaw = np.cumsum(wz) * DT
  c, s = np.cos(yaw), np.sin(yaw)
  lin = np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], 0 * wz], 1)
  quat = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], 1)
  ang = np.stack([0 * wz, 0 * wz, wz], 1)
  d = {k: x[:, None] for k, x in (("body_quat_w", quat), ("body_lin_vel_w", lin), ("body_ang_vel_w", ang))}
  d["group_names"], d["labels"] = np.array(R.groups), np.zeros(T - 1, dtype=np.int8)
  data = MeasuredGroupedMotionData.__new__(MeasuredGroupedMotionData)
  data.rules, data.window, data.centred = R, 25, False  # trailing: exactly what the policy sees
  labels = data.clip_labels("c", d, ["pelvis"])
  alg = _alg(torch.tensor(quat[:1]), torch.tensor(lin[:1]), torch.tensor(ang[:1]), torch.tensor([3]))
  alg.vel_avg.ring = alg.vel_avg.ring.double()
  got = []
  for t in range(T - 1):
    data_t = alg._robot.data
    data_t.root_link_quat_w = torch.tensor(quat[t : t + 1])
    data_t.root_link_lin_vel_w = torch.tensor(lin[t : t + 1])
    data_t.root_link_ang_vel_w = torch.tensor(ang[t : t + 1])
    got.append(int(alg.current_masks()[0][0].argmax()))
  assert got == labels.tolist()
  assert R.group_index["turn_in_place"] in got and len(set(got)) >= 4


# ------------------------------------------------------------------ rewards mix, AMP off
class _Groups:
  scale = DT

  def __call__(self, r):
    return torch.stack([r, torch.zeros_like(r)], dim=-1)


def test_style_is_added_and_amp_off_adds_nothing() -> None:
  alg = GoalCondAmpDoubleCriticPPO.__new__(GoalCondAmpDoubleCriticPPO)
  alg.reward_groups, alg.amp_style_weight = _Groups(), 5.0
  alg._style, alg.amp_enabled = torch.tensor([0.0, 0.5, 1.0]), True
  r = torch.tensor([1.0, 1.0, 1.0])
  assert torch.allclose(alg.group_rewards(r)[:, 0], torch.tensor([1.0, 1.05, 1.1]))
  assert bool((alg.group_rewards(r)[:, 1] == 0).all())
  alg.amp_enabled, alg._style = False, None
  assert torch.equal(alg.group_rewards(r)[:, 0], r)


# ------------------------------------------------------------------ sinusoidal encoding
def test_encoding_is_periodic_in_heading() -> None:
  def goal(e):
    return torch.tensor([[0.5, -1.0, math.sin(e), math.cos(e)]])

  a, b = encode_goal(goal(math.pi - 1e-4), 4, 2.0), encode_goal(goal(-math.pi + 1e-4), 4, 2.0)
  assert a.shape == (1, 4 + 6 * 4) and torch.allclose(a, b, atol=1e-2)
  assert torch.equal(encode_goal(goal(0.3), 0, 2.0), goal(0.3))


@pytest.mark.parametrize("k", [0, 4])
def test_mirror_matches_the_encoded_mirrored_goal(k) -> None:
  torch.manual_seed(0)
  n, e = 8, torch.rand(8) * 6 - 3
  xy = torch.rand(n, 2) * 4 - 2
  goal = torch.cat([xy, torch.sin(e)[:, None], torch.cos(e)[:, None]], 1)
  mgoal = goal * torch.tensor([1.0, -1.0, -1.0, 1.0])
  def obs(g):
    enc = encode_goal(g, k, 2.0)
    core = torch.zeros(n, 93)
    critic = torch.cat([torch.zeros(n, 96), enc, torch.full((n, 1), 0.7)], 1)
    return TensorDict(
      {"actor": torch.cat([core, enc], 1), "critic": critic}, batch_size=[n]
    )
  out, _ = mirror_obs_actions_goal_enc(None, obs(goal))
  want = obs(mgoal)
  for key in ("actor", "critic"):
    assert torch.allclose(out[key][n:], want[key], atol=1e-5)
  if k == 0:
    base, _ = mirror_obs_actions_goal(None, obs(goal))
    assert all(torch.equal(out[q], base[q]) for q in ("actor", "critic"))



# ------------------------------------------------------------------ B1: terrain-only illegal contact
def test_illegal_contact_counts_terrain_only_config() -> None:
  from ame.reward_cfg import NON_FOOT_LINK_RE, UNDESIRED_TERRAIN_CONTACT_SENSOR

  for task in (TASK, SIN_TASK):
    cfg = load_env_cfg(task)
    term = cfg.terminations["illegal_contact"]
    assert term.params == {"sensor_name": UNDESIRED_TERRAIN_CONTACT_SENSOR, "threshold": 1.0}
    sens = {x.name: x for x in cfg.scene.sensors}
    new, old = sens[UNDESIRED_TERRAIN_CONTACT_SENSOR], sens["undesired_contact"]
    assert new.primary == old.primary and new.primary.pattern == NON_FOOT_LINK_RE  # same bodies
    assert old.secondary is None and new.secondary.pattern == "terrain" and new.secondary.mode == "body"
    assert cfg.rewards["self_collisions"].params["force_threshold"] == 1.0
    assert cfg.rewards["self_collisions"].weight == -1.0
    assert cfg.rewards["undesired_contacts"].params["sensor_name"] == "undesired_contact"
    assert cfg.metrics["self_contact"].params["force_threshold"] == 1.0
  # the velocity tasks keep the any-partner termination and the 10 N self-collision count
  old_cfg = load_env_cfg(TURN_TASK)
  assert old_cfg.terminations["illegal_contact"].params["sensor_name"] == "undesired_contact"
  assert old_cfg.rewards["self_collisions"].params["force_threshold"] == 10.0


@pytest.fixture(scope="module")
def goal_env():
  """One CPU env of the goal task (no curriculum, no pushes), for real contact checks."""
  import os

  if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    pytest.skip("run with CUDA_VISIBLE_DEVICES= (CPU env)")
  from mjlab.envs import ManagerBasedRlEnv

  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg, device="cpu")
  yield env
  env.close()


def _pose_and_step(env, joint_pos: dict[str, float], z: float):
  """Freeze the robot in a pose (pelvis at height z, upright) and run one physics step."""
  robot = env.scene["robot"]
  names = list(robot.joint_names)
  q = robot.data.default_joint_pos.clone()
  for k, v in joint_pos.items():
    q[:, names.index(k)] = v
  root = robot.data.default_root_state.clone()
  root[:, :3] += env.scene.env_origins
  root[:, 2] = env.scene.env_origins[:, 2] + z
  robot.write_root_state_to_sim(root)
  robot.write_joint_state_to_sim(q, torch.zeros_like(q))
  env.sim.forward()
  env.sim.step()
  env.scene.update(env.physics_dt)
  out = {}
  for name in ("undesired_contact", "undesired_terrain_contact"):
    out[name] = float(torch.norm(env.scene[name].data.force, dim=-1).max())
  out["self_collision"] = float(env.scene["self_collision"].data.found.sum())
  return out


def test_hand_on_thigh_is_self_contact_only(goal_env) -> None:
  """Left hand pushed into the left thigh (shoulder roll inward, elbow bent), robot in the air:
  the any-partner sensor and the self-collision sensor see it, the terrain-only one does not."""
  pose = {"left_shoulder_roll_joint": -0.35, "left_shoulder_pitch_joint": 0.15, "left_elbow_joint": 0.9,
          "left_shoulder_yaw_joint": -0.6}  # fmt: skip
  got = _pose_and_step(goal_env, pose, z=1.6)
  assert got["self_collision"] > 0, got
  assert got["undesired_contact"] > 1.0, got
  assert got["undesired_terrain_contact"] == 0.0, got


def test_knee_on_ground_is_terrain_contact(goal_env) -> None:
  """Robot dropped low enough that the knees touch the ground: the terrain-only sensor fires."""
  pose = {"left_knee_joint": 2.0, "right_knee_joint": 2.0, "left_hip_pitch_joint": -1.6, "right_hip_pitch_joint": -1.6}
  got = _pose_and_step(goal_env, pose, z=0.30)
  assert got["undesired_terrain_contact"] > 1.0, got


# ------------------------------------------------------------------ B2: 1 s windows, centred for experts
def test_centred_mean() -> None:
  v = torch.arange(10, dtype=torch.float64)[:, None].repeat(1, 3)
  m = centred_mean(v, 4)  # transition t -> t+1: frames t-1 .. t+2
  assert m.shape == (9, 3)
  assert torch.allclose(m[3, 0], torch.tensor(3.5, dtype=torch.float64))  # frames 2..5
  assert torch.allclose(m[0, 0], torch.tensor(1.0, dtype=torch.float64))  # frames 0..2 at the start
  assert torch.allclose(m[8, 0], torch.tensor(8.0, dtype=torch.float64))  # frames 7..9 at the end


def test_expert_labels_centred_1s_policy_trailing_1s(tmp_path) -> None:
  """A clip that stands for 2 s and then walks: with the 1 s CENTRED expert window the label
  switches half a window before the step; the policy's 1 s TRAILING average switches half a
  window after it.  Window lengths come from vel_window_s = 1.0 at the 0.02 s step."""
  T, step = 200, 100
  v = np.zeros((T, 3))
  v[step:, 0] = 0.7
  quat = np.tile([1.0, 0, 0, 0], (T, 1))
  d = {"body_quat_w": quat[:, None], "body_lin_vel_w": v[:, None], "body_ang_vel_w": np.zeros((T, 1, 3)),
       "group_names": np.array(R.groups), "labels": np.zeros(T - 1, dtype=np.int8)}  # fmt: skip
  w = round(load_rl_cfg(TASK).algorithm.vel_window_s / DT)
  assert w == 50
  data = MeasuredGroupedMotionData.__new__(MeasuredGroupedMotionData)
  data.rules, data.window, data.centred = R, w, True
  lab = data.clip_labels("c", d, ["pelvis"])
  walk = R.group_index["walk"]
  first = int(np.argmax(lab != R.group_index["standing"]))
  # centred mean > 0.15 m/s once more than ~21 % of the window is past the step
  assert step - w // 2 < first < step, first
  assert lab[step - 1] in (walk, R.group_index["slow_forward"]) and lab[-1] == walk
  # the policy (trailing) sees the same switch later, after the step
  avg = VelocityAverage(1, w, "cpu")
  pol = [int(R.command_group(*avg.push(torch.tensor(v[t : t + 1]).float()).T)[0][0]) for t in range(T - 1)]
  first_pol = int(np.argmax(np.array(pol) != R.group_index["standing"]))
  assert step < first_pol < step + w // 2, first_pol
  assert first_pol - first > 10
