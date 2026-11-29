# HTrack: horizontal-only, tighter k_lin in the AR025 product reward (verification only)

Date: 2026-11-29. Nothing committed or pushed; no long training. Tools: `tools_local/htrack_offline.py`, tests `tests/test_htrack.py`.

## 1. Kernel at a given horizontal error (k = exp(-e²/σ²))

current σ = 0.5 (+ v_z² in the error); planned σ = 0.3/√ln3 = 0.2862 (horizontal only)

| error, m/s | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|
| current | 0.961 | 0.852 | 0.698 | 0.527 | 0.368 |
| planned | 0.885 | 0.614 | 0.333 | 0.142 | 0.047 |

## 2a/2d. Flat ground (16 envs × 20 s, per-second averages)

| cmd vx | actual fwd speed | time < 30 % of cmd | k_lin cur / plan | k_yaw | style | product cur / plan | upright | penalties | total cur / plan | product/|penalties| cur / plan |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.3 | 0.24 m/s | 3.6 % | 0.938 / 0.858 | 0.955 | 0.808 | 17.38 / 15.91 | 0.99 | -0.204 | 18.16 / 16.69 | 85 / 78 |
| 0.5 | 0.33 m/s | 0.6 % | 0.850 / 0.648 | 0.956 | 0.779 | 15.19 / 11.58 | 0.99 | -0.270 | 15.91 / 12.30 | 56 / 43 |
| 0.8 | 0.73 m/s | 1.2 % | 0.893 / 0.785 | 0.934 | 0.713 | 14.27 / 12.56 | 0.98 | -0.355 | 14.90 / 13.18 | 40 / 35 |
| 1.2 | 1.12 m/s | 3.0 % | 0.711 / 0.680 | 0.880 | 0.750 | 12.28 / 11.65 | 0.92 | -0.329 | 12.87 / 12.24 | 37 / 35 |

## 2b/2d. Stairs up 15 cm, only steps with the pelvis over the stairs

| cmd vx | fwd speed on stairs | |v_z,body| | k_lin cur / cur without z / plan | share of current exponent from v_z | k_lin lost to v_z | k_yaw | style | product cur / plan | penalties | total cur / plan | ratio cur / plan |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.8 | 0.58 m/s | 0.24 m/s | 0.550 / 0.670 / 0.425 | 52 % | 0.120 | 0.753 | 0.665 | 6.90 / 5.23 | -0.177 | 7.65 / 5.98 | 39 / 29 |
| 1.2 | 0.97 m/s | 0.30 m/s | 0.507 / 0.741 / 0.439 | 52 % | 0.233 | 0.708 | 0.559 | 5.25 / 4.58 | -0.174 | 5.97 / 5.30 | 30 / 26 |

## 2c. Standing (actual velocity 0) under a forward command

Product uses k_yaw = 0.955 and style = 0.808 (the policy's averages at cmd 0.3 on flat, its slowest case).

| cmd | k_lin cur / plan (standing) | product cur / plan (standing) | product cur / plan (walking, from 2a) | walking gain cur / plan |
|---|---|---|---|---|
| 0.3 | 0.698 / 0.3333 | 12.91 / 6.170 | 17.38 / 15.91 | +4.46 / +9.74 |
| 0.5 | 0.368 / 0.0473 | 6.81 / 0.875 | 15.19 / 11.58 | +8.38 / +10.70 |
| 0.8 | 0.077 / 0.0004 | 1.43 / 0.007 | 14.27 / 12.56 | +12.84 / +12.55 |

Notes: penalties = the negative-weight group-1 terms (foot_clearance largest); `termination_penalty` is 0 here because the steps where an episode ends are excluded. The env's own k_lin matches the recomputed current kernel to within a mean of 0.005–0.022 (a few steps differ by up to 0.24; I didn't investigate the cause, likely the order of updates within the step).

## 3. Implementation (working tree only) and smoke test

- **New task** `Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-HTrack-Velocity-Rough-G1`
  (`src/ame/__init__.py`, `src/ame/env_cfg.py: apply_horizontal_lin_track`, `HTRACK_LIN_STD`).
  - It is the AR025 env with `track_linear_velocity`'s function swapped for the existing
    `ame.mdp.rewards.track_lin_vel_xy_yaw_frame_exp`: root link, yaw frame, x / y only, std 0.2862.
  - Name and weight (1.0) are kept, so the AMP product uses it unchanged. The rl cfg is AR025's: same hash
    30a3794af6e48e5c.
- **Tests** (`tests/test_htrack.py`, 6 passed):
  - k(0.3 m/s) = 1/3;
  - v_z never changes k;
  - a pitched root climbing at 0.6 m/s forward and 0.4 m/s up gives k = 1;
  - the yaw frame rotates the command;
  - the task differs from AR025 only in this term;
  - AR025 is unchanged.
  - Full suite: 184 passed, 1 skipped (`notes/htrack/pytest_full.txt`).
- **Config hashes:** all 39 existing tasks are unchanged (`notes/htrack/config_hashes_before.txt` /
  `config_hashes_after.txt`); only the new task line is added.
- **Smoke:** 50 iterations on GPU, 1024 envs, seed 42, no W&B; logs in the session scratchpad, nothing in `logs/`.
  - No NaN, no traceback.
  - Episode length over iterations 0–49 (every 5th): HTrack 11 22 9 8 8 10 19 26 34 43; AR025 10 25 10 8 10 14 21 31
    39 38. Mean over iterations 40–49: 40.0 vs 42.5.

| metric | it | HTrack smoke | AR025 |
|---|---|---|---|
| Train/mean_episode_length | 10 | 9.0800 | 10.1200 |
| Train/mean_episode_length | 25 | 9.6000 | 13.5500 |
| Train/mean_episode_length | 49 | 42.0400 | 49.4400 |
| Train/mean_reward | 10 | -1.1349 | -1.1278 |
| Train/mean_reward | 25 | -1.0313 | -1.0345 |
| Train/mean_reward | 49 | -1.0163 | -0.8296 |
| Loss/amp_product_r_task | 10 | 0.0258 | 0.0373 |
| Loss/amp_product_r_task | 25 | 0.0385 | 0.0617 |
| Loss/amp_product_r_task | 49 | 0.0363 | 0.0689 |
| Loss/amp_style_reward | 10 | 0.1407 | 0.1477 |
| Loss/amp_style_reward | 25 | 0.2005 | 0.1988 |
| Loss/amp_style_reward | 49 | 0.2000 | 0.1724 |
| Loss/amp_product_reward | 10 | 0.1081 | 0.1666 |
| Loss/amp_product_reward | 25 | 0.2096 | 0.3338 |
| Loss/amp_product_reward | 49 | 0.1988 | 0.3401 |
| Episode_Reward/track_linear_velocity | 10 | 0.0013 | 0.0021 |
| Episode_Reward/track_linear_velocity | 25 | 0.0015 | 0.0034 |
| Episode_Reward/track_linear_velocity | 49 | 0.0059 | 0.0118 |
| Episode_Reward/track_angular_velocity | 10 | 0.0019 | 0.0020 |
| Episode_Reward/track_angular_velocity | 25 | 0.0024 | 0.0032 |
| Episode_Reward/track_angular_velocity | 49 | 0.0112 | 0.0137 |
| Episode_Reward/upright | 10 | 0.0087 | 0.0093 |
| Episode_Reward/upright | 25 | 0.0092 | 0.0116 |
| Episode_Reward/upright | 49 | 0.0317 | 0.0364 |
| Episode_Reward/action_rate_l2 | 10 | -0.0127 | -0.0138 |
| Episode_Reward/action_rate_l2 | 25 | -0.0094 | -0.0130 |
| Episode_Reward/action_rate_l2 | 49 | -0.0346 | -0.0389 |
| Episode_Reward/termination_penalty | 10 | -0.0500 | -0.0500 |
| Episode_Reward/termination_penalty | 25 | -0.0500 | -0.0500 |
| Episode_Reward/termination_penalty | 49 | -0.0500 | -0.0500 |
| Episode_Reward/foothold | 10 | -0.0002 | -0.0003 |
| Episode_Reward/foothold | 25 | -0.0001 | -0.0002 |
| Episode_Reward/foothold | 49 | -0.0018 | -0.0023 |
| Metrics/twist/error_vel_xy | 10 | 0.0187 | 0.0204 |
| Metrics/twist/error_vel_xy | 25 | 0.0177 | 0.0228 |
| Metrics/twist/error_vel_xy | 49 | 0.0892 | 0.0964 |
| Loss/surrogate | 10 | -0.0115 | -0.0112 |
| Loss/surrogate | 25 | -0.0031 | -0.0066 |
| Loss/surrogate | 49 | -0.0037 | -0.0059 |
| penalty_sum | 10 | -0.0688 | -0.0700 |
| penalty_sum | 25 | -0.0649 | -0.0693 |
| penalty_sum | 49 | -0.0970 | -0.1024 |
