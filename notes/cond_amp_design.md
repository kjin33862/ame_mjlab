# Conditioned AMP (CondAMP): design, dataset and checks (11-30)

## Summary

- **What it is.**
  - The AR025 task with the env, rewards, PPO settings and AMP settings unchanged.
  - The discriminator is told which kind of motion the robot should be doing, as a group label. It compares the
    robot only with expert clips of that kind.
  - The label comes from the command (standing, sideways, backward, slow, walk, jog, arc) and from the terrain tile
    the robot is on (stairs up, stairs down, gap).
- **Plan B (11-30).** walk_arc and jog_arc are merged into arc, and turn_in_place into standing, leaving 10 groups
  (7 command + 3 terrain).
- **Dataset (12-01).**
  - 61 original clips, 122 with mirrors, about 12.3 minutes in total.
  - The clips are cut into 0.02 s windows, and each window is labelled by how it actually moves.
- **The gap group is empty again (12-01).**
  - The KIT gap clips now come from fleaven (the original retargeting) instead of ember, which turned out to add
    joint offsets, zeroed ankle roll and one-frame snaps (`notes/kit_diagnosis.md`). The ember clip used on 11-30 is
    removed.
  - Under the keep rule (forward the whole clip, no pops, contact-point slip ≤ 2 cm, taps ≤ 1), **0 of 107** fleaven
    step_over_gap clips pass. The stance contact point travels a median 3.9 cm per stance, against 1.4 cm on our 17
    clips.
  - Stepping-stone tiles (41 % of envs) add no terrain group; those envs use their command group only.
- **fleaven KIT stairs (report only):** 0 of 187 pass, so the BONES stairs (4.46 min) stay.
- **Weak groups.**
  - jog: 28 s for 12 % of envs.
  - arc: 64 s for 47 % of envs.
- **Checks (12-01).**
  - The 50-iteration smoke run worked, and no group's style reward collapses (the lowest are arc and stairs_up at
    0.144).
  - Tests, the full suite and the config hashes all pass.
- **Not done.** Not launched and not committed; see `notes/cond_amp_launch.md`.

**W&B:**
- **"11-30 AMP groups"** (https://forge.coreweave.com/wandb/eojinkang-usc/ame-g1/runs/amp-groups-1130):
  - step 0: the first build;
  - step 1: plan B and the ember KIT diagnosis.
- **"12-01 KIT diagnosis"** (https://forge.coreweave.com/wandb/eojinkang-usc/ame-g1/runs/kit-diag-1201): ember vs
  fleaven.
- **"12-01 fleaven KIT"** (https://forge.coreweave.com/wandb/eojinkang-usc/ame-g1/runs/fleaven-kit-1201): the 15
  fleaven clips closest to passing (5 gap, 5 up, 5 down), plus a table with all clips' numbers.

## 1. Dataset (`~/ref/amp_groups`, built by `tools_local/amp_groups/build_groups.py`)

### Conversion

- Every clip is resampled to 50 fps, the same way AMP_mjlab's `csv_to_npz.py` does it.
- All 30 bodies are recomputed with MuJoCo FK on our G1, giving the link-origin position, orientation, and linear and
  angular velocity in the world frame.
- Every clip is stored together with its mirror.
- **KIT gap clips (12-01: fleaven source, `tools_local/fleaven_kit/fkit.py`):**
  - root quaternion xyzw → wxyz, root z + 0.793 m;
  - 100 fps → 50 fps by cubic spline (positions, joints) and slerp (root rotation), no filtering;
  - FK on our G1;
  - ground-aligned: root z shifted so the median, over stances, of each stance's lowest sole point is 0.
  - (The 11-30 ember pipeline, a 6 Hz low-pass at 30 fps, is still available as `--gap-source ember`.)
- **Check:** I converted the 17 AMP CSVs with this code and compared the result with AMP_mjlab's npz.
  - Frame counts are identical.
  - Body position error is at most 1.7 mm.
  - Velocity error has a median of 1e-5 and is at most 0.04 m/s.

### Labels

- **Labels are by actual motion, not by clip name.** For each discriminator window (one 0.02 s transition), I take
  the pelvis vx and vy in the heading frame and the yaw rate wz. Each is a 1 s centred mean, about one gait cycle. A
  single 0.02 s window would follow the in-step sway.
- These numbers go through the same thresholds as the policy's command (`ame.cond_amp_rules.command_group`).
- Terrain clips take their terrain group for every window.

### Trimming

- Trimming applies to the terrain clips only.
- At the start and end, a standing-still run is cut when the pelvis moves under 0.05 m/s (0.25 s smoothed) for more
  than 0.5 s.
- This cut 1 of the 12 stair-up clips at the start (1.1 s). It cut 7 of the 22 stair-down clips at the end
  (0.5–1.0 s each: six `*_stop` clips and one jog loop).

### Minutes per group (mirrors included; plan B groups; 12-01)

| group | minutes | seconds | where it comes from |
|---|---|---|---|
| standing | 1.31 | 79 | 17 AMP idle / start-stop phases, plus idle_turn_270 / 360 (turning in place, merged in) |
| sideways | 0.68 | 41 | 2 sideways clips |
| backward | 1.07 | 64 | 4 backward clips (+ a little sideways drift) |
| slow_forward | 2.33 | 140 | 10 BONES slow walks 128, AMP start-ups 12 |
| walk | 0.94 | 57 | AMP walks 15, faster parts of the BONES slow walks 41 |
| jog | **0.47** | **28** | AMP forward jogs + the fast part of walk_forward_002__A024 |
| arc | 1.07 | 64 | walk_arc_cw_loop_002, arc_jog_left, jog_arc_cw, arc_walk_left (was walk_arc 16 s + jog_arc 48 s) |
| stairs_up | 1.76 | 105 | 12 BONES stair-up clips |
| stairs_down | 2.70 | 162 | 22 BONES stair-down clips |
| gap | **0** | **0** | no fleaven KIT step_over_gap clip passes |

Earlier builds are kept:
- the first build (12 groups): `~/ref/amp_groups/{index,build_report}_v1_12groups.json` and `clips_v1/`;
- the 11-30 plan B build with the ember gap clip: `~/ref/amp_groups_backup_1201_ember_gap/`, with the ember clip's
  npz in `~/ref/amp_groups/clips_unused_ember_kit_gap/`.

Labelling by actual motion moves some clips away from what their names say:
- `walk_forward_loop_002__A024` is mostly over 0.9 m/s, so most of it lands in jog.
- Every start and stop phase lands in standing or slow_forward.

Per-clip seconds are in `notes/cond_amp_design/clips.csv`. The nearest-group fallback labelled 138 of about 37,000 windows (|vx| < 0.1 with
0.1 ≤ |vy| < 0.15, in the idle-turn and sideways clips).

### Stairs (BONES-SEED, previously "included")

| group | clips | pelvis rise / drop |
|---|---|---|
| stairs_up | 12 | +0.91 to +1.25 m |
| stairs_down | 22 | −0.63 to −1.47 m |

- **Up:** `stairs_climbing_up_start_R_{001,002,003}__A300`, `_R_{101,102,103}__A301`, and the same six with
  `jog_up_start`.
- **Down:**
  - `stairs_climbing_down_loop_R_{001,002}__A300`, `_R_{102,104}__A301`;
  - `down_stop_R_{001,002,003}__A300`, `_R_{101,102,103}__A301`;
  - `jog_down_loop_R_{001,002,003}__A300`, `_R_{102,103,104}__A301`;
  - `jog_down_stop_R_{001,002,003}__A300`, `_R_{101,102,103}__A301`.
- **Clean:** I searched the name, the content name, the descriptions and the temporal labels for slip, fall, slide,
  get-up, stumble and trip. None of the 34 clips matches.
  - The excluded `stairs_slip_R_*` clips (8) and `stair_slide_down_R_*` clips (7) are not used.

### Gap, 12-01: fleaven KIT step_over_gap, 0 of 107 kept

The ember files are a re-processed copy of fleaven that adds joint offsets, zeroed ankle roll, one-frame knee snaps
and a 10 % time stretch (see `notes/kit_diagnosis.md`). The gap clips are therefore taken from fleaven
(`~/ref/fleaven_kit/step_over_gap/`) with the conversion above.

**Contact-point metric** (replaces the ankle-link slip; `fkit.py`):
- **contact point:** the lowest of the 4 sole corners (heel at touchdown, toe at push-off);
- **contact speed:** that corner's own velocity, so a switch from heel to toe is not a jump;
- **stance:** contact speed < 0.25 m/s for ≥ 0.1 s;
- **slip:** the horizontal path of the contact point per stance (median over stances);
- **taps:** a stance or a swing shorter than 0.15 s;
- **pops:** one-frame ankle-link spikes.

**Calibration on our dataset:**

| source | slip median | p90 | max | pass slip ≤ 2, taps ≤ 1, 0 pops |
|---|---|---|---|---|
| 17 AMP clips | 1.40 cm | 2.02 | 2.46 | 14 of 17 |
| BONES slow walks | 2.09 cm | 2.44 | 2.84 | 3 of 10 |
| BONES stairs | 1.12 cm | 1.57 | 1.79 | 28 of 34 |

**Keep rule:** forward through the whole trimmed clip, 0 pops, slip ≤ 2.0 cm, taps ≤ 1 per clip; standing trimmed at
the start and end only. **Result: 0 of 107 kept.**

| median (quartiles) | value |
|---|---|
| contact slip | 3.9 cm (3.1–4.9) |
| taps per clip | 3 (1–4) |
| forward share | 0.89 (0.86–0.93) |
| sole pitch in stance | −7° (toe up) |
| ground shift applied | 1.4 cm down |

- **Failures:** slip 103, taps 69, forward 60, pops 5.
- **Closest clips:** subject 314 has slip 1.8–2.0 cm but 4–5 taps each.
- **Net drift per stance:** 1.4–1.9 cm, mostly sideways, against 0.7–1.0 cm on our walk clips. The other half of the
  path is wiggle.
- **Looser limits:**
  - slip ≤ 3.0, taps ≤ 2, forward ≥ 0.8 keeps 3 clips (0.44 min with mirrors);
  - slip ≤ 3.0, taps ≤ 3 keeps 5 (0.73 min).
- **Files:** per clip `notes/cond_amp_design/fleaven_kit_survey.csv`; limits `fleaven_sensitivity.json`; calibration
  `fleaven_calibration.json`.

**fleaven KIT stairs (report only; not added):**

| set | clips | pass |
|---|---|---|
| upstairs | 82 | 0 |
| downstairs | 71 | 0 |
| upstairs_downstairs | 34 | 0 |
| BONES stairs | — | stay in the dataset at 4.46 min |

- Most up and down clips fail the forward check: they climb at about 0.2 m/s, so the 1 s mean vx is often under 0.1.
- 167/upstairs03 misses only on slip (2.02 cm).
- With slip ≤ 3.0, taps ≤ 2, forward ≥ 0.8: 8 upstairs (1.14 min) and 3 downstairs (0.43 min) would pass.

### Gap, 11-30 (history): ember KIT step_over_gap, diagnosis, filtering, 1 of 107 kept (since removed)

Scripts in `tools_local/amp_groups/`:
- `kit_diag.py`: the numbers;
- `kit_plot.py` and `kit_media.py`: the plots and renders;
- `disc_stats.py`.

Outputs:
- `~/ref/amp_groups/kit_diag/`;
- per clip: `notes/cond_amp_design/ember_kit_step_over_gap.csv`;
- medians: `kit_diag_summary.json`.

**Metric** (unchanged, `tools_local/foot_jitter.py`):
- stance: the ankle-roll link's 3D speed < 0.25 m/s for ≥ 0.1 s;
- slip: the median horizontal path of the foot per stance;
- taps: a swing < 0.15 s or a stance < 0.15 s.

**a. Native fps.** All 107 retargeted files are **30 fps**. The source KIT mocap was 100 Hz (`poses_100`), but only the
30 fps retargeting is available.

| median over the 107 clips (quartiles) | native 30 fps | 50 fps lerp (first build) | 6 Hz low-pass, cubic 50 fps |
|---|---|---|---|
| slip per stance (cm) | 3.23 (2.48–4.82) | 3.43 (2.82–5.10) | 4.15 (3.19–5.26) |
| taps per minute | 46.8 (22–77) | 40.4 (22–73) | 31.0 (12–46) |
| clips with slip ≤ 2.5 cm | 30 | 19 | 9 |
| clips with 0 taps | 9 | 8 | 12 |

- Resampling did not create the numbers: at native fps they are the same or worse.
- One-frame foot pops are counted at 30 fps: one frame with foot speed > 0.6 m/s and both neighbouring frames < 0.35
  m/s.
  - Median rate: 22 per minute in our FK, and 21 per minute in the file's own stored body positions.
  - 75 of the 107 clips have at least one pop.
  - So the pops are in the source data, not created by our FK.

**b. Plots** (W&B `groups/gap_kit_diag/`, 3 clips with the most taps: 359/gap04, 359/gap10, 425/gap05; native 30 fps,
50 fps lerp and filtered, side by side):
- **Snaps.** During a stance the foot height creeps up by 2–3 cm. Then, in one frame, the knee angle jumps by 7–12°
  (second difference), and the foot pops back 3–6 cm forward and 1.5–2 cm down. Each pop is a one-sample speed spike
  of 1.1–2 m/s that splits the stance into two, which counts as a "short swing" tap.
- **Sliding.** The stance foot keeps moving at 0.1–0.25 m/s, close to the threshold. For example, 425/gap05's right
  foot drifts about 10 cm during one 1 s stance. Around the threshold the stance flickers on and off, which adds
  taps. A clean clip stays under 0.05 m/s in stance.
- In a 30 fps video a 4 cm pop lasting one frame is easy to miss, which explains why the videos look clean.

**c. Filtering.** Low-pass at 6 Hz at the native 30 fps, then cubic / slerp to 50 fps, then FK again (table above):
- **Taps fall by about a quarter** (median 40 → 31 per minute). A pop spread over about 0.15 s by the filter still
  goes above 0.25 m/s.
- **Slip rises** (median 3.4 → 4.2 cm). Stances that a pop used to split are now one stance, and that stance includes
  the pop's displacement.

**d. Slip after filtering is still above 2.5 cm for 98 of 107 clips.** The median is 4.2 cm; our clips are at 1.1–2.4.
- Subjects 183 and 348 have no pops at all but slip 4.8–6 cm per stance: continuous sliding.
- Foot locking was not tried, as asked.

**e. Renders** (W&B `groups/gap_kit_fixed/`): before (50 fps lerp) and after (filtered) side by side, for 5 clips:
- 317/gap02, the one kept;
- 359/gap04 and 3/gap02, snaps;
- 425/gap05, snaps plus sliding;
- 183/gap06, pure sliding.

**f. Keep rule, on the filtered clips:**
- median slip ≤ 2.5 cm;
- at most 1 tap in the clip (clips are 5 s, so that is ≤ ~12 per minute; 0 taps keeps nothing);
- forward through the whole trimmed clip: the 1 s mean vx is > 0.1 m/s for ≥ 90 % of the clip and never below −0.05.

Fails per criterion (a clip can fail several):

| criterion | clips failing |
|---|---|
| slip | 98 |
| taps | 74 |
| forward | 62 |

Only 1 clip passes both slip and taps, and it also passes forward.

**Kept:** `KIT_317_step_over_gap02_poses_100_jpos`:
- 4.88 s (9.76 s with its mirror);
- slip 2.26 cm, 1 tap (12 per minute), 11 stances;
- forward share 0.90, minimum 1 s mean vx +0.03, displacement 2.3 m;
- no trimming;
- added to `tools_local/bones_seed/review_list.csv` as G168.

**Dropped:** the other 106, each with its numbers and drop reason in `ember_kit_step_over_gap.csv`.

**Discriminator inputs of the kept clip against our 17 clips** (`disc_stats_gap.json`):
- **Method:** 195 AMP features per frame, 488 gap frames against 14,834 frames of the 17 clips with mirrors. For each
  feature, z = (gap mean − 17 mean) / 17 std.
- **No feature has |z| > 3.**
  - Largest: pelvis x relative to the torso −1.9, pelvis 6D-rotation component −1.8, both wrists' x −1.4. The torso
    leans forward over the pelvis and the arms are held further back, as expected when stepping over.
  - Median |z|: 0.19.
- **Frames with any feature beyond 3 std:** 27 % of gap frames, against 42 % for the 17 clips' own frames (multimodal
  data) and 57 % for the BONES stairs (also 0 features with |z| > 3).

## 2. Conditioned AMP (`src/ame/cond_amp.py`, `src/ame/cond_amp_rules.py`)

- **New task:** `Ame-Mjlab-Gap-Edge-AlphaNIST-AngW4Z-Contact-FootholdD30-AMPv2-Product-AR025-CondAMP-Velocity-Rough-G1`
  - The env config is AR025's own function, so the env and play hashes are identical to AR025's.
  - The runner config is AR025's with only the algorithm class swapped and two fields added: the data directory and
    the command name.
- **Routing:** each env, every step, gets exactly one command group from its current `twist` command, using the hard
  thresholds you gave.
  - Anything left over goes to the group whose region is nearest in (vx, vy, wz).
  - At most one terrain group is added, from the tile type assigned to the env (`terrain.terrain_types`, the
    column): pyramid_stairs_inv → stairs_up, pyramid_stairs → stairs_down, stepping_stones → gap. Wave and rough add
    nothing.
  - Row 0 of the stepping-stone column is a flat floor. It still counts as gap, because routing follows tile type,
    not geometry.
- **One discriminator:** the AMPv2 MLP (1024-512-256) with a 10-dimensional multi-hot mask appended to its input:
  `D(norm s, norm s', mask)`.
  - Policy transitions keep their env's mask in the replay buffer.
  - For each policy sample in a discriminator minibatch, one expert window is drawn from its routed pool: one of the
    pool's 1–2 groups at random, then a random window of that group.
  - **Design decision:** the expert window carries the same mask as the policy sample. Its own group is always one of
    the mask's groups.
  - Why: if expert windows carried a one-hot of their own group, a two-group policy mask (command + terrain) would
    never appear on the expert side. D could then score policy samples as fake from the mask alone, and the style
    reward on stairs would go to 0.
- **Logged to W&B** (`Loss/condamp_*`):
  - per group: the style reward of the envs routed to it, its env share, `D(expert)` by the expert window's group, and
    `D(policy)` by the policy sample's groups;
  - the share of commands routed by the nearest-group fallback.

## 3. Our AMP vs the AMP paper

Peng et al. 2021, arXiv 2104.02180. Nothing here was changed: CondAMP inherits all of it from AR025.

| item | AMP paper | ours (AR025 = CondAMP) | same? |
|---|---|---|---|
| reference state initialisation | yes: start from states sampled from all clips; early termination on non-foot ground contact (§6.3) | **no RSI**: default pose on terrain spawn patches; early termination on illegal contact | **different** |
| gradient penalty | (w_gp / 2)·E‖∇D‖² on dataset samples, w.r.t. D's input features, w_gp = 10 (§5.4, §8.1), i.e. 5·‖∇D‖² | 10·‖∇D‖² on expert samples (2× the paper), taken on the **unnormalised** states while D is trained on normalised ones (inherited from AMP_mjlab) | **different** |
| expert sampling | K = 256 transitions per discriminator batch, sampled from the dataset (Algorithm 1; no clip weighting stated) | AR025: each D minibatch (6144) from ONE clip, clips cycled in sorted order, frames uniform. CondAMP: per sample, from the routed groups (group uniform among the 1–2, window uniform within it) | **different** |
| policy samples | replay buffer, 10^5 | replay buffer, 10^5, uniform | same |
| discriminator loss / style reward | least squares with targets ±1; r = max(0, 1 − 0.25(D − 1)²) | the same | same |
| discriminator inputs, frames | one transition (s, s'). Φ: root linear and angular velocity (local), joint local rotations and velocities, hand and foot positions (local) | one transition (two frames at 50 Hz). 13 bodies: position and 6D rotation relative to the torso, each body's linear and angular velocity in its own frame (195 per frame). CondAMP adds the 10-dimensional mask | frames same, **features different** |
| discriminator optimiser | step size 1e-5, "SGD momentum 0.9" in Table 4 (not tied to a network), K = 256; network "similar to the policy" (1024-512) | its own Adam, fixed lr 1e-3, weight decay 1e-3 (trunk) / 1e-1 (head), 20 steps per iteration of 6144, no clipping; 1024-512-256 | **different** |
| task + style mix | w_G r_G + w_S r_S, 0.5 / 0.5 | product W·k_lin·k_yaw·r_style (SMP style) | different (not part of the audit list) |

The paper's appendix numbers come from the arXiv HTML version. The table was read through a summary because the PDF
did not render. Values were checked twice.

## 4. Coverage of the real training distribution

Script: `tools_local/amp_groups/coverage.py`; output: `notes/cond_amp_design/coverage.json`.

**Method:** the CondAMP env on CPU with 1024 envs (the training count), the tile per env as mjlab assigns it. Ten rounds
of the task's own command sampling give 10,000 (command, tile) pairs:
- vx −0.3..1.5, vy ±0.5, wz ±1;
- 5 % standing, 20 % forward-only, 30 % heading-controlled wz.

**Tiles:** stepping_stones 40.8 %, pyramid_stairs (down) 20.5 %, pyramid_stairs_inv (up) 20.2 %, wave 9.3 %,
rough 9.3 %.

| group | share of envs | expert seconds |
|---|---|---|
| arc | **47.4 %** | 64.0 |
| jog | 11.8 % | **28.3** |
| slow_forward | 9.9 % | 139.5 |
| sideways | 9.1 % | 41.0 |
| walk | 7.5 % | 56.7 |
| backward | 7.3 % | 64.3 |
| standing | 6.9 % | 78.6 |
| stairs_down (terrain) | 20.5 % | 162.2 |
| stairs_up (terrain) | 20.2 % | 105.4 |
| gap (terrain) | 0 % (wanted by 40.8 %) | **0** |

- **Pools:** 59.3 % of envs are routed to one group and 40.7 % to two. The largest are arc 28.3 %, arc + stairs_up
  9.7 %, arc + stairs_down 9.5 %, jog 7.0 % and slow_forward 6.1 %.
- **Nearest-group fallback:** used for 0.84 % of commands (|vx| < 0.1 with 0.1 ≤ |vy| < 0.15).
- **Groups under 30 s:**
  - jog: 28 s, for 11.8 % of envs;
  - gap: empty; the 40.8 % of envs on stepping stones fall back to their command group alone.
- **arc.** Uniform wz in ±1 makes |wz| ≥ 0.3 common, so arc is the most frequent command group, with 64 s of data
  (walk_arc alone had 16 s).

## 5. Tests, suite, hashes

- **New tests:** `tests/test_cond_amp.py`, 31 tests, all passing. They cover:
  - every routing rule (20 cases at and around the thresholds, updated for plan B: turning in place is standing, all
    forward arcs are arc) and the leftovers going to the nearest group;
  - 200,000 random commands: always exactly one command group, and the fallback only inside the gap band;
  - routing always gives 1 or 2 groups, with at most one terrain group from the tile type, and a terrain group with no
    data adds nothing;
  - the real task's columns map to the right groups;
  - AR025 is unchanged and CondAMP only swaps the algorithm (env and play configs serialise identically; the runner
    config differs only in the class and the two CondAMP fields);
  - expert windows always come from inside the mask, with a 50/50 split between two groups;
  - user drops remove a clip and its mirror;
  - the conditioned discriminator update and its per-group logs;
  - the real dataset loads with every command group present.
- **Full suite:** 215 passed, 1 skipped (onnxruntime is not installed; the skip predates this work).
- **Config hashes** (`notes/amp_check/config_hashes.py`, HEAD vs working tree, rerun on 12-01): all 40 existing
  tasks are unchanged.
  The one new task has the same env and play hashes as AR025 (`5f2a1361591e76e0`, `2b3373abe3b91a19`); its runner
  hash is `f13ac089d6695708` (AR025: `30a3794af6e48e5c`).

## 6. Smoke run (12-01, fleaven build with empty gap; 50 iterations, 1024 envs, seed 42, TensorBoard only)

The run ran from the scratchpad, so nothing was written to `logs/`. It finished all 50 iterations with exit code 0.
Timing: 10.3 s per iteration (collection 1.94 + learning 8.40), against AR025's 10.06 s. The numbers are in
`notes/cond_amp_design/smoke_fleaven.json`.

**Per group** (iteration 0 → mean of iterations 40–49):

| group | style | D(expert) | D(policy) | env share |
|---|---|---|---|---|
| standing | 0.81 → 0.191 | 0.53 → 0.82 | −0.70 → −0.83 | 9.0 % |
| sideways | 0.81 → 0.173 | 0.49 → 0.83 | −0.69 → −0.85 | 13.1 % |
| backward | 0.81 → 0.193 | 0.29 → 0.79 | −0.69 → −0.83 | 10.2 % |
| slow_forward | 0.81 → 0.184 | 0.57 → 0.82 | −0.69 → −0.83 | 12.7 % |
| walk | 0.81 → 0.192 | 0.52 → 0.78 | −0.69 → −0.81 | 6.9 % |
| jog | 0.81 → 0.180 | 0.58 → 0.83 | −0.68 → −0.82 | 7.2 % |
| arc | 0.81 → **0.144** | 0.68 → **0.90** | −0.70 → −0.88 | 40.8 % |
| stairs_up | 0.81 → **0.144** | 0.64 → **0.91** | −0.69 → −0.88 | 20.0 % |
| stairs_down | 0.81 → 0.164 | 0.46 → 0.80 | −0.69 → −0.85 | 20.0 % |
| gap | – (no data) | – | – | 0 % |

**Against AR025's first 50 iterations** (same seed; CondAMP vs AR025):

| quantity | iterations 40–49 | iteration 49 |
|---|---|---|
| episode length (steps) | 34.8 vs 42.5 | 38.7 vs 49.4 |
| overall style | 0.168 vs 0.169 | – |
| D(expert) / D(policy) | 0.85 / −0.85 vs 0.82 / −0.82 | – |
| r_task | 0.073 vs 0.070 | – |

- Episode length at iterations 0 / 10 / 20 / 30 / 40 / 49 is 10.5 / 10.6 / 9.3 / 21.4 / 27.3 / 38.7, against AR025's
  10.3 / 10.1 / 10.1 / 20.7 / 38.6 / 49.4. As in both earlier smoke runs, it lags from about iteration 40.
- **Collapse flag:** none. The lowest are arc and stairs_up (0.144, D(expert) 0.90 / 0.91).

## 6b. Smoke run (11-30, plan B with the ember gap clip; 50 iterations, 1024 envs, seed 42, TensorBoard only)

The run ran from the scratchpad, so nothing was written to `logs/`. It finished all 50 iterations with exit code 0.
Timing: 10.3 s per iteration (collection 1.93 + learning 8.39), against AR025's 10.06 s. The numbers are in
`notes/cond_amp_design/smoke_planB.json`.

**Per group** (iteration 0 → mean of iterations 40–49):

| group | style | D(expert) | D(policy) | env share |
|---|---|---|---|---|
| standing | 0.81 → 0.162 | 0.55 → 0.83 | −0.71 → −0.86 | 8.8 % |
| sideways | 0.80 → 0.153 | 0.45 → 0.84 | −0.70 → −0.87 | 13.3 % |
| backward | 0.81 → 0.161 | 0.25 → 0.79 | −0.69 → −0.86 | 9.6 % |
| slow_forward | 0.80 → 0.156 | 0.58 → 0.85 | −0.70 → −0.86 | 12.2 % |
| walk | 0.81 → 0.165 | 0.52 → 0.80 | −0.69 → −0.84 | 7.2 % |
| jog | 0.81 → 0.150 | 0.58 → 0.85 | −0.69 → −0.85 | 7.5 % |
| arc | 0.81 → **0.131** | 0.67 → **0.94** | −0.71 → −0.89 | 41.4 % |
| stairs_up | 0.81 → **0.133** | 0.63 → **0.92** | −0.70 → −0.89 | 20.0 % |
| stairs_down | 0.81 → 0.151 | 0.47 → 0.83 | −0.70 → −0.86 | 20.0 % |
| gap | 0.80 → 0.160 | 0.52 → 0.87 | −0.70 → −0.85 | 39.8 % |

**Against AR025's first 50 iterations** (same seed, from its TensorBoard; CondAMP vs AR025):

| quantity | iterations 40–49 | iteration 49 |
|---|---|---|
| episode length (steps) | 35.4 vs 42.5 | 40.6 vs 49.4 |
| overall style | 0.147 vs 0.169 | – |
| D(expert) / D(policy) | 0.87 / −0.87 vs 0.82 / −0.82 | – |
| r_task | 0.077 vs 0.070 | – |

- Episode length at iterations 0 / 10 / 20 / 30 / 40 / 49 is 10.4 / 10.7 / 11.0 / 21.8 / 32.0 / 40.6, against AR025's
  10.3 / 10.1 / 10.1 / 20.7 / 38.6 / 49.4. It lags AR025 from iteration 40, as the first CondAMP smoke run did (37.7
  vs 42.5); 50 iterations is too short to tell whether this lasts.
- The nearest-group fallback was used for 0.4–1.4 % of env steps.

**Collapse flag:** no group collapses to ~0.
- The lowest are arc (0.131, D(expert) 0.94) and stairs_up (0.133, D(expert) 0.92): the discriminator separates these
  most easily.
- gap, despite only 9.7 s of data, is at 0.160 with D(expert) 0.87, but memorising it takes longer than 50 iterations.
- In the first smoke run (12 groups) jog_arc was lowest at 0.109; merging it into arc raised that to 0.131.

## 7. Files

- **Committed with the task** (not yet committed):
  - `src/ame/cond_amp.py`, `src/ame/cond_amp_rules.py`;
  - `src/ame/rl_cfg.py` (new config class and function appended);
  - `src/ame/__init__.py` (task registration and docstring entry);
  - `tests/test_cond_amp.py`;
  - this note and `notes/cond_amp_launch.md`;
  - `notes/cond_amp_design/`: CSVs, coverage, KIT diagnosis summaries (ember and fleaven), discriminator-input stats,
    smoke numbers;
  - `notes/kit_diagnosis.md` (ember vs fleaven).
- **Not committed** (`tools_local/`):
  - `tools_local/amp_groups/{build_groups,render_groups,upload_groups,coverage}.py`;
  - `tools_local/amp_groups/{kit_filter,kit_diag,kit_plot,kit_media,kit_upload,disc_stats}.py`;
  - `tools_local/kit_diag/*.py`, `tools_local/fleaven_kit/*.py`;
  - `tools_local/condamp/{stones_diag,summarize,stones_driver,rename_run}.py`.
- **Dataset:** `~/ref/amp_groups/`:
  - `clips/{amp17,slow10,stairs}/*.npz` (no gap clips; `clips/fleaven_gap/` is used once a clip passes);
  - `index.json`, `build_report.json`, `coverage.json`;
  - `videos/`;
  - `kit_diag/` (numbers, plots, renders);
  - `*_v1_12groups.json` and `clips_v1/` (the first build).
- **Review sheet:** `tools_local/bones_seed/review_list.csv`, with rows G000–G168 and F000–F014 added (`my_decision` empty;
  F = the 15 fleaven clips closest to passing).
