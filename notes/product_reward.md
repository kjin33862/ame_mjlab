# AMPv2-Product: task × style reward (SMP-style gating) — design, offline check, smoke

Branch `amp`. Base task `Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Velocity-Rough-G1`
(d30_ampv2, `logs/rsl_rl/ame_g1/2026-11-23_05-01-53_d30_ampv2_1024`, 10k iters).

## 1. What SMP does vs what we do now

SMP (github.com/SUZ-tsinghua/smp @ 28d1dfd, `src/smp/rl/rewards.py:80`):
1. `task_smp_product(env, task_terms)` = `(Σ wᵢ·taskᵢ(env)) · r_smp`; `task_terms` = tuples `(func, w, kwargs)`; it is
   the env's **only** reward term (`env_cfg.py:171`: rewards dict "empty by design"; no penalties, no termination
   penalty — terminations are just time_out / self_collision / base_too_low).
2. Task terms are in [0, 1]: forward task = 1.0 × `steering_target_velocity` = `exp(-0.5·‖v_tar − v_xy‖²)` (world frame),
   zeroed when the velocity projects negatively on the target direction; steering task = 0.5 × that (scale 1.0)
   + 0.5 × `max(face_dir·heading, 0)` — i.e. still a weighted SUM inside the product.
3. `r_smp = exp(−ws · err/mean_err)` (ws 6), err = diffusion-prior denoising MSE over timesteps (8, 15, 22), normalised by a
   count-based running mean per timestep (`DiffNormalizer`, freezes after 5e7 samples). No clipping beyond that; no AMP
   discriminator — the "style" factor is a motion-prior likelihood, not a GAN reward.
4. Note: with the forward kernel width (0.5), standing still under 0.8 m/s keeps exp(−0.32) = 73 % of the task factor;
   SMP relies on high target speeds (0.5–5 m/s) rather than a sharp kernel. Our kernels are sharper (below).

Ours now (`src/ame/amp.py`):
5. `AmpDoubleCriticPPO.style_reward` (`amp.py:366`): `r_s = 0.1 · max(0, 1 − ¼(D−1)²)` per step (not dt-scaled);
   terminal step uses the pre-step frame as "next".
6. `AmpDoubleCriticPPO.group_rewards` (`amp.py:385`): group 1 (main critic) = `(1−lerp)·r_s + lerp·g1_task`, with
   `amp_task_reward_lerp` = **0.5** for AMPv2 (`rl_cfg.py:262`); `g1_task` = env reward minus the group-2 terms, i.e.
   Σ wⱼ·termⱼ·dt over all non-foothold terms (`double_critic.py:66`). Group 2 (`foothold`, w −1) untouched, own critic,
   advantage weight 0.25.
7. So group 1 = 0.05·style + 0.5·dt·(2·k_lin + 4·k_yaw + upright + pose + penalties + −50·terminated). Standing under a
   forward command still earns 4·k_yaw (=4) + upright + pose + style; only the 2·k_lin part (k_lin = 0.077 at 0.8 m/s) is lost.
8. Kernels: `track_linear_velocity` (mjlab) k_lin = exp(−(‖cmd_xy − v_xy,b‖² + v_z²)/0.5²);
   `track_ang_vel_z_world_exp` (ame) k_yaw = exp(−(cmd_wz − ω_z,torso)²/0.7071²).
9. Over d30_ampv2 training, raw style (r_s/0.1) is 0.17–0.31 (D_policy ≈ −0.7, D_expert ≈ +0.7): never near 0 or 1.
10. The discriminator draws each expert minibatch from ONE clip, cycling clips → every clip gets 1/17 of expert batches
    regardless of length (3 idle/turn clips = 17.6 % of expert data, 12.5 % of frames).

### Command ranges (training cfg)

`twist`: lin_vel_x (−0.3, 1.5), lin_vel_y (−0.5, 0.5), ang_vel_z (−1.0, 1.0), heading (−π, π); heading_command on
(30 % heading envs, wz from the heading controller), 5 % standing, 20 % forward-only (|vx| ≥ 0.3, vy = wz = 0),
resampled every 3–8 s. **1.5 m/s is the top of the training range (inside, at the edge).**

### AMP clips (17, `~/ref/amp_mjlab_npz/amp`, 50 Hz, 148.3 s total)

| clip | s | net speed m/s | net yaw ° |
|---|---|---|---|
| arc_walk_left_loop_001__A029 | 12.42 | 0.15 | +424 |
| walk_arc_cw_loop_002__A046 | 5.82 | 0.55 | −165 |
| walk_backward_loop_001__A022 | 10.40 | 0.60 | −1 |
| walk_backward_loop_001__A024 | 14.58 | 0.50 | +5 |
| walk_forward_loop_002__A022 | 9.10 | 0.64 | 0 |
| walk_forward_loop_002__A024 | 9.64 | 0.75 | 0 |
| walk_sideway_left_loop_002__A021 | 14.26 | 0.55 | −2 |
| walk_sideway_right_loop_001__A022 | 12.60 | 0.48 | +3 |
| arc_jog_left_loop_002__A029 | 6.90 | 0.18 | +406 |
| jog_arc_cw_loop_004__A045 | 8.86 | 0.13 | −384 |
| jog_backward_loop_002__A022 | 5.74 | 0.93 | −1 |
| jog_backward_loop_003__A023 | 5.70 | 1.09 | +6 |
| jog_forward_loop_003__A021 | 8.02 | 0.94 | +1 |
| jog_forward_loop_003__A022 | 5.72 | 1.07 | +1 |
| **idle_turn_270_001__A048** | 5.96 | 0.01 | turn in place |
| **idle_turn_360_001__A047** | 7.42 | 0.02 | turn in place |
| **step_rotate_idle_000_002__A026** | 5.20 | 0.00 | idle / stepping on the spot |

Turning-in-place / idle: the last three (18.6 s). (Net yaw of the arcs is a loop artefact; arcs do translate.)

## 2. Design (written before coding)

New task id `Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-Velocity-Rough-G1`,
new algorithm class `ame.amp:AmpV2ProductDoubleCriticPPO` (subclass of `AmpV2DoubleCriticPPO`), new cfg
`AmpV2ProductDoubleCriticPpoCfg`. Existing tasks/classes unchanged.

Group 1 per step:

    g1 = dt · [ W · r_task · r_style  +  Σ_{kept additive j} wⱼ·termⱼ ]
    r_task  = k_lin · k_yaw                       (same kernels/stds as now)
    r_style = max(0, 1 − ¼(D − 1)²) ∈ [0, 1]       (amp_reward_coef 1.0 instead of 0.1)
    no lerp mix (style enters only through the product)

Group 2 (foothold, own critic, advantage weight 0.25): unchanged.

- r_task as a product of kernels, as proposed: standing under vx = 0.8 gives k_lin = e^−2.56 = 0.077 → r_task ≈ 0.08
  (vs SMP's weighted-sum-inside, where the face/yaw term would keep 0.5). Nothing in SMP is better for this failure mode;
  its velocity kernel is wider than ours. Kept: our sharper kernels. Not adopted: SMP's "zero if moving backwards"
  (our k_lin is already ≈ 0 there).
- Implementation: the env keeps `track_linear_velocity` and `track_angular_velocity` as reward terms with **weight 1.0**
  (so `_step_reward` holds the bare kernel; mjlab skips weight-0 terms). The algorithm removes their additive
  contribution from group 1 and adds `W·k_lin·k_yaw·r_style·dt` (needs D, which only the algorithm has).
  `Episode_Reward/track_*` therefore still log the kernels (diagnostic, not part of the sum).
- W = 24: with typical r_style ≈ 0.25 (d30_ampv2 range), a perfectly tracking step earns 24·0.25 = 6 per second — the
  same as the old 2 + 4 tracking weights — so termination (−50) and the kept penalties keep roughly their old size relative
  to the walking reward. (Old group 1 also halved everything by the 0.5 lerp; per-group advantage normalisation makes a
  common scale irrelevant.) W is a cfg field.

Additive terms (group 1):

| term | w | keep? | why |
|---|---|---|---|
| termination_penalty | −50 | keep | asked; falling must stay expensive |
| dof_pos_limits | −1 | keep | hardware safety |
| action_rate_l2 | −0.1 | keep | actuator smoothness / sim2real; AMP does not see high-frequency jitter |
| self_collisions | −1 | keep | safety |
| undesired_contacts | −1 | keep | safety (knees/shins/hands on terrain) |
| foot_clearance | −2 | keep | terrain safety: toe-stubbing on stair/stone edges; AMP clips are flat ground |
| foot_swing_height | −0.25 | keep | same reason (one-sided, over the local height scan) |
| foot_slip | −0.1 | keep | slipping off stones/edges is a fall precursor |
| upright | +1 | **drop** | style-like positive bonus that pays for standing; fell_over termination stays |
| pose | +1 | **drop** | style-like (posture prior); AMP covers it |
| body_ang_vel | −0.05 | **drop** | trunk-wobble regulariser, style-like |
| angular_momentum | −0.02 | **drop** | same |
| soft_landing | −1e-5 | **drop** | negligible weight |
| air_time | 0 | **drop** | already off |
| foothold (group 2) | −1 | keep | unchanged, own critic |

Everything else identical to d30_ampv2: discriminator (AMPv2 schedule, lr 1e-3, 20 steps/iter, grad pen 10, clips,
observation, replay buffer), terminations, curriculum (`terrain_levels_sgs_edge`), terrain, commands, PPO, double critic.

## 3. Files changed (uncommitted)

`git diff --stat` (additions only; no existing line changed) + one new test file:

| file | change |
|---|---|
| `src/ame/amp.py` (+84) | `AMP_PRODUCT_TASK_TERMS`, `AMP_PRODUCT_WEIGHT = 24`, class `AmpV2ProductDoubleCriticPPO(AmpV2DoubleCriticPPO)`: `bind_reward_groups` (resolves the product terms, checks nonzero weight / not group 2), `product_terms`, `group_rewards` (g1 = task-only g1 − dt·Σ product terms + dt·W·Πk·r_style; no lerp), `_rollout_stats` (+ `amp_product_r_task`, `amp_product_reward`) |
| `src/ame/rl_cfg.py` (+24) | `AmpV2ProductDoubleCriticPpoCfg` (`amp_reward_coef` 1.0, `amp_product_task_terms`, `amp_product_weight` 24, class name), `ampv2_product_double_critic_ppo_runner_cfg()` |
| `src/ame/env_cfg.py` (+32) | `AMP_PRODUCT_DROPPED_REWARDS`, `apply_amp_product_rewards(cfg)` (track weights → 1.0, drop the 6 terms) |
| `src/ame/__init__.py` (+50) | docstring entry, imports, `FOOTHOLD_D30_AMPV2_PRODUCT_TASK` + `_ampv2_product_env_cfg(play)` (same args as AMPv2) + `register_mjlab_task` |
| `tests/test_amp_product.py` (new) | product formula on a stub reward manager; standing/walking ratio = k_lin; task = AMPv2 except the intended fields |

Checks: config hashes (`notes/amp_check/config_hashes.py`) of all 36 existing tasks identical before/after (HEAD exported
to scratch vs working tree), one task added. Structural diff new vs AMPv2: only the 6 dropped rewards, the two track
weights 2/4 → 1, and the algorithm class / `amp_reward_coef` 0.1 → 1 / two new fields. `pytest tests`: 168 passed, 1 skipped.

## 4. Offline check (d30_ampv2, deterministic actor, no training)

`tools_local/product_offline.py`: 3×3 tiles of one stepping-stones lattice (difficulty 0 = gap-free = flat), 16 envs
at the centre tile facing 0/90/180/270°, 10 s, command vx 0.8. **move**: policy sees 0.8. **stop**: policy sees 0 but
all rewards are scored with 0.8. D and r_style computed exactly as in training. W = 24.
"per s" = summed reward / 10 s (falls reset and keep scoring); "G" = mean discounted return per state (γ 0.99, cut at
termination = what the critic sees). Current = AMPv2 group 1 (0.5·0.1·style + 0.5·task); new = product group 1.
Group 2 (foothold) is the same in both and listed separately.

| ckpt / scene | move: vx, k_lin, style, falls/10 s | stop: vx, k_lin, style | **current** gap per s / G | **new** gap per s / G | foothold gap per s |
|---|---|---|---|---|---|
| 9999 flat | 0.20, 0.27, 0.80, 0 | 0.00, 0.08, 0.84 | +0.12 (2 %) / +0.22 | **+3.21 / +6.32** | 0 |
| 9999 stones gap 0.09 m (d 0.2) | 0.00, 0.08, 0.81, 0 | same | 0.00 / 0.00 | 0.00 / −0.02 | 0 |
| 9999 stones gap 0.225 m (d 0.5) | 0.01, 0.08, 0.82, 0 | same | 0.00 / 0.00 | 0.00 / −0.04 | 0 |
| 6000 flat | 0.05, 0.12, 0.75, 0 | −0.04, 0.07, 0.81 | −0.06 / −0.12 | +0.72 / +1.37 | 0 |
| 6000 stones gap 0.09 m | 0.24, 0.30, 0.73, 0.44 | 0.00, 0.08, 0.74 | +0.07 / **−0.30** | **+3.46 / +7.14** | −0.09 |
| 6000 stones gap 0.225 m | 0.43, 0.25, 0.69, 3.0 | 0.06, 0.10, 0.72 | −0.29 / **−4.11** | **+1.97 / +1.26** | −0.06 |

Absolute per second (stones 0.09 m, 6000): current move 4.78 vs stop 4.71; new move 4.86 vs stop 1.41.

Reading:
- **model_9999 does not move on stones at all, even when commanded** (any gap, incl. 0.07 m at d 0.15: vx 0.00), so its
  move and stop rollouts are the same and no reward can separate them there. To measure the stones gap I used
  model_6000, which does step onto stones.
- With a policy that moves, the **current** reward makes stopping *better* on stones (G gap −0.30 at 0.09 m, −4.1 at
  0.225 m); the **new** reward makes moving clearly better (+7.1, +1.3). On flat: +0.2 → +6.3. Gate passed.
- Caveat: under the new reward even crossing with **3 falls per 10 s** beats stopping (G +1.26). Termination (−50·dt = −1)
  is now small next to the walking reward; consider a larger termination penalty if reckless crossing shows up.
- Style on these clean deterministic rollouts is 0.7–0.84 (standing is the most "expert-like": idle clips), vs a
  training-rollout mean of 0.17–0.31; so W = 24 is sized for training statistics, not these numbers.
- d 0.25 is an invalid scene for centre spawn (even stone count → the centre is a gap → robots spawn into the pit);
  excluded. d 0.15 / 0.2 / 0.5 have a stone at the centre.

## 5. Smoke test (64 envs, 30 it) — mechanically fine

```
WANDB_TAGS=d30,amp,product uv run train Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-Velocity-Rough-G1 \
  --env.scene.num-envs 64 --agent.max-iterations 30 --agent.seed 42 --agent.run-name smoke_ampv2_product \
  --agent.logger wandb --agent.wandb-project ame-g1 --agent.upload-model False \
  --video True --video-length 200 --video-interval 2400
```
- W&B: https://wandb.ai/eojinkang-usc/ame-g1/runs/6cnhtfbi (tags amp, d30, product; video at step 8; no .pt/.onnx).
  Local: `logs/rsl_rl/ame_g1/2026-11-25_02-11-03_smoke_ampv2_product`. ~1.8 s/it, peak GPU 2.1 GB (whole card).
- No NaN/Inf anywhere in the log. Logged: `amp_style_reward` (now raw, [0,1]: 0.66 → 0.14), `amp_d_policy` −0.54 → −0.85,
  `amp_d_expert` 0.45 → 0.85 (same saturation as AMPv2's smoke), `amp_d_policy_rollout`, `amp_product_r_task` 0.04 → 0.05,
  `amp_product_reward` 0.69 → 0.23, disc updates 20 / minibatch 384 / lr 1e-3, all Episode_Reward terms of the kept stack.
- `--agent.wandb-tags d30 amp product` is rejected by the train CLI (its task-selection pass treats the extra values as
  stray positionals); `WANDB_TAGS=d30,amp,product` works (verified on the run).

## 6. Problem found: the product task collapses to instant termination

The smoke's episode length fell 10 → 3 steps. A 150-iteration A/B at 64 envs, seed 42, tensorboard only
(`tools_local/ab_150.sh`; logs `logs/rsl_rl/ame_g1/2026-11-25_02-15-00_ab150_ampv2`, `…_02-20-09_ab150_product`):

| it (5-it mean) | 4 | 29 | 59 | 89 | 119 | 149 |
|---|---|---|---|---|---|---|
| AMPv2 episode length (steps) | 11.9 | 4.0 | 3.7 | 4.7 | **14.1** | 10.3 |
| Product episode length | 10.7 | 3.2 | 3.1 | 3.1 | **3.2** | 3.2 |
| AMPv2 illegal_contact / episode-norm | 5.4 | 16.2 | 17.5 | 13.8 | 4.7 | 6.0 |
| Product illegal_contact | 5.8 | 20.0 | 20.6 | 20.5 | 20.2 | 20.1 |

The baseline recovers after ~100 it; the product task settles into ending every episode in ~0.06 s by an illegal contact,
and its action-rate penalty keeps shrinking (it is minimising the cost of being alive). Cause: with upright, pose and the
free 4·k_yaw removed, the only positive term is W·r_task·r_style ≈ 24·0.05·0.15 ≈ 0.2 per s early on, below the per-step
penalties (action rate, self/undesired contacts, swing), so a quick −1 termination beats staying alive. SMP does not have
this problem because its reward has no penalties at all (always ≥ 0).

**I have not changed the design.** Options (your call):
1. **Keep `upright` (+1) as the always-on alive term.** Offline it barely changes the gap (it pays ~0.9–1.0 /s moving and
   stopped): flat +3.21 → +3.18 /s, stones 0.09 m +3.46 → +3.44, stones 0.225 m +1.97 → +1.95; stop earns ~2.4 /s vs
   move ~5.7 /s. Smallest change; needs a 150-it A/B to confirm it is enough (the baseline had upright + pose + 4·k_yaw).
2. Add an explicit constant alive bonus (same effect as 1, without the posture shaping).
3. SMP-like: keep only the product + terminations (drop the per-step penalties, or scale them ×0.1); safety then rests on
   terminations and the foothold critic.
4. Raise W (e.g. 60–100) so the product dominates the penalties early (also enlarges the reckless-crossing issue above).

Recommendation: 1 (keep upright), re-run the 150-it A/B, then the 10k run.

## 7. 10k launch command (NOT launched — after the fix above and your OK)

```
cd ~/ame_mjlab_sgs && WANDB_TAGS=d30,amp,product nohup setsid uv run train \
  Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-Velocity-Rough-G1 \
  --env.scene.num-envs 1024 --agent.max-iterations 10000 --agent.seed 42 --agent.run-name d30_ampv2_product_1024 \
  --agent.logger wandb --agent.wandb-project ame-g1 --agent.upload-model False \
  --video True --video-length 200 --video-interval 2400 \
  > ~/train_d30_ampv2_product_1024.log 2>&1 < /dev/null &
```
(`--video-interval 2400` env steps = every 100 iterations. Expect ~10 s/it → ~28 h, like d30_ampv2.)

## 8. Option 1 (keep `upright`) — implemented, A/B → **NO-GO** (2026-11-25)

Change: `upright` (+1.0, same as d30_ampv2) removed from `AMP_PRODUCT_DROPPED_REWARDS`; product env now =
track_lin 1 / track_ang 1 (product kernels) + upright 1 + dof_pos_limits −1, action_rate −0.1, foot_clearance −2,
foot_swing_height −0.25, foot_slip −0.1, self_collisions −1, undesired_contacts −1, termination −50, foothold −1
(delta 0.30, unchanged). Config hashes: the 36 existing tasks identical to HEAD; only the product task's env hash
changed. `pytest tests`: 168 passed, 1 skipped.

A/B, same settings as before (`tools_local/ab_150.sh`: 64 envs, seed 42, 150 it, tensorboard only):
logs `logs/rsl_rl/ame_g1/2026-11-25_03-01-18_ab150_ampv2`, `logs/rsl_rl/ame_g1/2026-11-25_03-06-26_ab150_product`.

| mean episode length (steps) | it 50 | it 100 | it 150 (149) | 5-it mean at 125 / 149 |
|---|---|---|---|---|
| AMPv2 baseline | 3.56 | 6.59 | 8.56 | 11.50 / 8.25 |
| Product + upright | 3.20 | 3.26 | 3.28 | 3.26 / 3.24 |

| | illegal_contact at 50 / 100 / 149 | return_mean_g1 at 149 | NaN/Inf |
|---|---|---|---|
| AMPv2 | 17.2 / 9.4 / 8.0 | −0.52 | none |
| Product + upright | 20.1 / 19.8 / 19.5 | −1.14 | none |

**Decision: NO-GO.** The product task does not recover (flat at ~3.2 steps ≈ 0.06 s, every episode ending in an
illegal contact), while the baseline recovers to 8–11 steps by it 125–150. Not committed, not launched.

What the last-iteration per-episode reward terms show (Episode_Reward, same normalisation in both runs):
- Product: positive upright +0.0032 (+ product ≈ 24·0.06·0.13 ≈ 0.19/s, i.e. ~1/5 of upright) vs negatives
  action_rate −0.0093, self_collisions −0.0022, undesired_contacts −0.0013, clearance/slip/swing −0.0007 → being alive
  is still net negative per step, so a quick −1 termination remains the better deal.
- Baseline: positives upright +0.0078, pose +0.0035, track_ang (w 4) +0.0089, track_lin (w 2) +0.0042 = +0.024, about
  as large as its penalties, and it gets out of the early-termination basin around it 100.
- So `upright` alone (~1/s) does not replace the ~6/s of always-on positive reward that pose + 4·k_yaw provided early on.

Possible next steps (not done; your call):
a. **Warm-start** the product task from d30_ampv2 `model_9999.pt` (policy + critic + discriminator) instead of from
   scratch: the collapse is an early-training basin, and 9999 already walks; the product reward then only has to fix
   "whether it goes". Needs a resume path (`--agent.resume` with `--agent.load-run` / checkpoint), but the group-1 critic
   would need to re-fit to the new reward scale.
b. A larger always-on positive term (e.g. upright weight 3–5, or a constant alive bonus ~4–6/s ≈ what the baseline had);
   offline it shifts move and stop equally, so the gap stays ≈ +3/s, but the relative gap shrinks.
c. Scale the per-step penalties down (e.g. action_rate, self/undesired contacts ×0.2) for the product task, closer to SMP
   (no penalties); safety then rests more on terminations.
d. Raise W (60–100) so the product dominates penalties once r_task > ~0.1 — but early r_task is ~0.05, so this
   likely does not escape the basin by itself.
Each can be screened with the same 150-it A/B before any 10k run.

## 9. Real run launched anyway (user decision, 2026-11-25): judge from W&B at ~1000 it

The 150-it / 64-env screen was judged too short (the AMPv2 baseline was itself still recovering at it 149).
Code exactly as in §8 (product + `upright` +1, foothold delta 0.30 m), no weight changes, from scratch.

- **Commit (local only, not pushed):** `2c1b623` "Add D30-AMPv2-Product task: …" on `amp`
  (src/ame/{__init__,amp,env_cfg,rl_cfg}.py, tests/test_amp_product.py, this note; excludes
  notes/goal_reach/report.md and tools_local/).
- **Pre-launch:** GPU 496 MiB used (only rustdesk), 53 GiB RAM available. Launched 2026-11-25 16:32 PST.
- **Command:**
  ```
  cd ~/ame_mjlab_sgs && WANDB_TAGS=d30,amp,product nohup setsid uv run train \
    Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-Velocity-Rough-G1 \
    --env.scene.num-envs 1024 --agent.max-iterations 10000 --agent.seed 42 \
    --agent.run-name d30_ampv2_product_1024 \
    --agent.logger wandb --agent.wandb-project ame-g1 --agent.upload-model False \
    --video True --video-length 200 --video-interval 2400 \
    > ~/train_d30_ampv2_product_1024.log 2>&1 < /dev/null &
  ```
- **Log dir:** logs/rsl_rl/ame_g1/2026-11-25_16-32-30_d30_ampv2_product_1024
- **W&B:** https://wandb.ai/eojinkang-usc/ame-g1/runs/hs24qtg4 (tags amp, d30, product; state running).

### First ~50 iterations (checked at it 52)

| | it 0 | 10 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|
| product: mean episode length (steps) | 10.32 | 5.70 | 3.77 | 3.37 | 3.50 | 3.66 (3.80 at it 52) |
| d30_ampv2_1024 baseline, same it | 10.3 | 6.28 | 5.22 | 10.33 | 25.41 | 33.37 |
| product: illegal_contact terminations | 81 | 186 | 276 | 304 | 301 | 287 |
| baseline: illegal_contact | 81 | 172 | 195 | 100 | 35 | 26 |

- Running, no Traceback/NaN in the log. ~9.8 s/it (baseline ~10.0 s/it) → ETA ~27 h for 10k.
- VRAM 9.8 GiB / 11 GiB, GPU util 80–100 %; RAM 50 GiB available.
- W&B receives scalars: 56 history rows at check, incl. Train/mean_episode_length, Loss/amp_product_r_task
  (~0.10, up from ~0.04 in the A/B), Loss/amp_style_reward (~0.13–0.21).
- Read: the product run bottomed out at ~3.4 steps (it 30) and is creeping up slowly (3.8 at it 52), while the
  baseline was already at 33 by it 50. The baseline escaped the instant-termination basin at ~it 25–30; the product
  run has not yet. Not stopped or modified; decision at ~1000 it.

### Per-term reward per second alive, iterations 0–50 (from the ab150 TB logs, 64 envs)

Computed by tools_local/ab150_terms.py (→ tools_local/product_offline/ab150_terms_0_50.json):
`Episode_Reward/<t>` (episode sum, dt-scaled, ÷ 20 s) × 20 / (Train/mean_episode_length × 0.02), per iteration,
then averaged over it 0–50. It is a ratio of means, so it is approximate. Values are the reward-manager terms
(weight × value). They are not yet multiplied by the group-1 mix: AMPv2 group 1 = 0.5·style + 0.5·task, while for
Product the additive terms enter at ×1 and the track_* kernels enter only through the product.

| term (per s alive) | AMPv2 | Product |
|---|---|---|
| termination_penalty (episodic, inflated by ~5-step episodes) | −10.77 | −12.48 |
| **action_rate_l2** | **−4.85** | **−4.88** |
| self_collisions | −0.46 | −0.53 |
| undesired_contacts | −0.28 | −0.35 |
| foot_clearance | −0.18 | −0.19 |
| body_ang_vel | −0.16 | dropped |
| foot_swing_height | −0.05 | −0.04 |
| foot_slip | −0.03 | −0.02 |
| angular_momentum | −0.03 | dropped |
| dof_pos_limits | −0.02 | −0.01 |
| soft_landing / air_time | −0.00 / 0.00 | dropped |
| foothold (group 2) | −0.01 | −0.01 |
| upright | +0.96 | +0.97 |
| pose | +0.53 | dropped |
| track_angular_velocity (w 4 vs kernel only) | +0.83 | (+0.20, kernel; not summed) |
| track_linear_velocity | +0.42 | (+0.21, kernel; not summed) |
| product W·r_task·r_style (Loss/amp_product_reward) | — | +0.21 |
| style per step (Loss/amp_style_reward) | 0.018 (coef 0.1) | 0.157 (coef 1.0) |
| mean episode length, it 0–50 | 5.34 | 4.84 |

**Which penalty dominates:** `action_rate_l2` by a wide margin, about −4.9/s in both runs. That is ~5× everything
else that is paid while alive; self_collisions + undesired_contacts are next at ~−0.8/s. Group-1 net while alive,
excluding termination: AMPv2 ≈ 0.5·(2.74 − 6.05) + 0.5·0.018/0.02 ≈ −1.2/s; Product ≈ (0.97 + 0.21) − 6.03 ≈
−4.8/s. So the product run pays about 4× more net per second for staying alive. If it doesn't recover by ~1000 it,
the first lever is action_rate_l2. Its −0.1 weight is shared by every task, so a change would go in the Product task
only.

## 10. AR025 variant — prepared, NOT launched (2026-11-25)

The user had planned to stop hs24qtg4 at it 300 if episode length was < 10. When checked at it 247 it had
already recovered: mean episode length 3.4 (it 25) → 10.4 (75) → 24.2 (100) → 41.1 (125) → 51.4 (150) → 52.8 (200)
→ 54.2 (247), flat at ~51–54 since it 150. d30_ampv2_1024 at the same points: 65 (100), 92 (200). User decision:
keep hs24qtg4 running and don't launch AR025. If hs24qtg4 is still flat at ~50–60 at it 1000 while the baseline
keeps rising, switch to AR025.

**What the prepared change does (uncommitted, in the working tree):**
- `src/ame/__init__.py`: imports `apply_action_rate_weight` (an existing helper in env_cfg.py). It adds a docstring
  entry, `FOOTHOLD_D30_AMPV2_PRODUCT_AR025_TASK =
  "Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-Velocity-Rough-G1"` and
  `AMPV2_PRODUCT_AR025_ACTION_RATE = -0.025`. `_ampv2_product_ar025_env_cfg(play)` is `_ampv2_product_env_cfg(play)`
  followed by `apply_action_rate_weight(cfg, -0.025)`. It is registered with the same
  `ampv2_product_double_critic_ppo_runner_cfg()`.
- The only difference from the Product task is that `action_rate_l2` goes from −0.1 to −0.025, in both train and play
  configs. Every other reward, the env, the algorithm and the runner are identical. The existing Product task is not
  modified, so hs24qtg4 stays reproducible.
- `tests/test_amp_product.py`: new `test_ar025_is_product_with_smaller_action_rate`. It checks that the configs are
  equal once that one weight is put back, and that the rl cfgs are equal.
- Config hashes: all 37 existing tasks are unchanged. The new AR025 entry has env 5f2a1361591e76e0 / play
  2b3373abe3b91a19, and its rl hash 30a3794af6e48e5c equals the Product task's. tests/test_amp_product.py: 4 passed
  (CPU only; the full suite was not run while training holds the GPU).
- Expected effect, from the §9 table: action_rate is about −4.9/s alive at −0.1, so about −1.2/s at −0.025. That
  takes the Product group-1 net alive from about −4.8/s to about −1.2/s, roughly the AMPv2 baseline's level.

**Launch command (when told):** the §9 command with the AR025 task id,
`--agent.run-name d30_ampv2_product_ar025_1024`, `WANDB_TAGS=d30,amp,product,ar025`, and log
`~/train_d30_ampv2_product_ar025_1024.log`. The commit happens at launch time.
