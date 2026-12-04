# Goal reaching with CondAMP: design

Branch `condamp-h-goal`, started from `condamp-h-turn` (631eb87).

## Summary

- The robot gets one goal (a place and a facing direction) per 16 s episode, instead of a velocity command.
- Two new tasks. No existing task changed (all 32 config hashes from 631eb87 match, tested).
  - `Ame-Mjlab-Gap-Contact-FootholdD30-AR025-CondAMP-KIT32-Turn-GoalReach-Rough-G1` (the main one)
  - `...-GoalReach-SinEnc-Rough-G1` (same, with the sinusoidal goal encoding on)
- Reference: `leggedrobotics/ame2_minimal` at `34b6fe9` (GPL-3.0), read only. No code was copied. Paper: arXiv 2601.08485 (the paper itself was not re-read; every number below comes from the code).
- Not trained. The real motion dataset is not on this laptop, so nothing here was run on it.

## Choices

| Part | What we do |
|---|---|
| Goal input, actor | `[x, y, sin(yaw error), cos(yaw error)]` in the robot's yaw frame. Farther than 2 m: shown at 2 m, and the yaw error is a new random angle every step. No time left. |
| Goal input, critic | Same, with no 2 m cap and no random yaw, plus time left. |
| Sinusoidal encoding (off) | 4 frequencies added after the plain values (cap and random yaw applied first), for actor and critic. |
| Position reward | Weight 100. `1 / (1 + (d/2)^2) / 4` in the last 4 s. |
| Heading reward | Weight 50. `1 / (1 + e^2) / 2` in the last 2 s, within 0.5 m. |
| Move-to-goal reward | Weight 5. 1 within 0.5 m, or when moving toward the goal (within 60 degrees) at 0.3-2 m/s. |
| Stand-at-goal reward | Weight 5. Within 0.5 m and 0.5 rad; higher when still, upright, both feet down, near the default pose. |
| Fall penalty | `termination_penalty` -500 (-10 per fall), from ame2_minimal. CondAMP-H used -50. Decided (see "Decided"). |
| Kept | All other CondAMP-H rewards, action rate -0.025, foothold D30 with its own critic, all terminations. |
| Illegal contact (goal_v1) | Ends the episode only on contact with the TERRAIN (same non-foot bodies, same 1 N; new sensor `undesired_terrain_contact`, partner = terrain). Self-contacts (e.g. a hand on the thigh) do not end it; `self_collisions` (weight -1, now from 1 N instead of 10 N) penalises them, and the `self_contact` metric logs their share of steps. `undesired_contacts` still uses the any-partner sensor. |
| Removed | The product reward and the two velocity tracking terms. |
| Style reward | Added: `5.0 * r_style` per second, `r_style` from 0 to 1. Decided (see "Decided"). |
| Stall termination | Every 5 s: end if the robot moved < 0.5 m and is > 1 m from the goal. |
| Terrain levels | A per-robot success average `0.8 avg + 0.2 success` (success: within 0.5 m in the last 4 s). Up if within 0.5 m and average > 0.5. Down if > 2.4 m away. |
| Goal distance | Farthest goal grows from 20 % to 100 % of the range (1.0-3.5 m, stairs 2.0-3.5 m) over 2000 iterations. |
| Goal direction, start yaw | Cone 10 to 45 degrees and start yaw 0 to 180 degrees over 2000 iterations (ame2_minimal). |
| `gait` command | The kept walking regularizers need a velocity command to know if the robot should be walking. A hidden one points at the goal (0 once there). The policy never sees it. |

## AMP groups

- The group comes from the robot's own pelvis velocity in the heading frame, averaged over the last 1.0 s (50 steps, trailing; fewer after a reset). goal_v1: was 0.5 s.
- Rule set `goal` in `cond_amp_rules.py`. It reuses the turn branch's split code and changes one thing: "still" means speed < 0.15 m/s (the turn branch: |vx| and |vy| each < 0.1). Standing: |wz| < 0.3. Turn in place: |wz| >= 0.3. Still is checked first, so 0.10-0.15 m/s counts as still, not slow walking or backward.
- Expert clips are relabelled when loaded with the same velocity measure and rules, over a 1.0 s window CENTRED on each transition (goal_v1; was 0.5 s trailing). The expert label describes the motion the window belongs to; the policy can only average the past. The two differ by half a window around changes of motion (tested). Terrain clips keep their terrain group.
- Data (goal_v1): `~/ref/amp_groups_goal_v1` = `amp_groups_kit32_turn` with an arm-only fix (shoulder / elbow / wrist moved so the hand, wrist and elbow capsules stay >= 10 mm from the same-side hip_roll and thigh capsules; legs, feet, pelvis and root unchanged; `ame-tools/amp_groups/arm_fix.py`; report `~/ref/goal_v1_plan.md`).
- A test replays one motion both ways and checks that the policy's trailing labels equal the expert labels computed with the trailing window (`centred=False`), step by step; another checks the centred / trailing offset.
- `--agent.algorithm.amp-enabled False` turns AMP off: no data read, no style reward, no discriminator update.

## Differences from ame2_minimal

| ame2_minimal | Ours | Why |
|---|---|---|
| Terrain tile 12 m, goals up to 5.8 m from the centre | 8 m tile, goals up to 3.5 m | our board |
| Level down when > 4.0 m from the goal | > 2.4 m (4.0 x 3.5 / 5.8) | at 4.0 m, a robot that never moves would almost never go down |
| Goal distance does not grow | grows near to far | asked for in the design; `distance_start=1.0` turns it off |
| Goals are pre-found flat spots | direction and distance drawn directly; on stones, the nearest stone | our board has no flat-spot finder for goals; stair goals can land on a step |
| Start level up to 5 | up to 2 | our value, kept |
| Start: random base velocity, joints scaled 0.5-1.5, +-0.2 m | centre spawn (0.5 m disc) | our value, kept |
| Teacher actor sees base linear velocity | it does not | our deployment observations, kept |
| Action rate -0.01, its own penalty set | -0.025, our set | asked for |
| Ends on torso / pelvis contact > 400 N, hip acceleration, tilt, stall | our contact and fall terms, plus stall | asked for: keep ours |
| Fall penalty adds up when two end terms fire in one step | counted once | mjlab's term |
| Foot contact: force > 1 N, with history | mjlab contact sensor `found` | sensor difference |
| Height-map noise grows over training | our fixed noise | "height map stays the same" |
| Mirrored data for the critic only | for actor and critic | our value, kept |
| No AMP, one critic | AMP style, foothold critic | our method |
| Other PPO values (entropy 0.004 with decay, ...) | ours | kept |

## Differences from the design text (ame2_minimal won)

- Actor goal input is plain and has no time left; the sinusoidal encoding is an option.
- Stall distance is the 3-D root distance, checked once per 5 s, not a sliding window. A stall that starts mid-window can take up to about 10 s to end the episode.
- Move-to-goal measures the torso's speed and also pays 1 when already within 0.5 m.

## Checks

- `tests/test_goal_reach_condamp.py`: goal frame, reward windows, stall, curriculum, routing with turn_in_place, expert labels, AMP off, encoding mirror, old tasks unchanged. The full suite was run before the commit.
- Smoke, AMP off, 16 envs, 5 iterations, RTX 5060 laptop: both tasks finish, no NaN.
- AMP on, no policy training: 24 steps and 1 discriminator update on the 17 old clips (three given made-up terrain labels). Runs; every group had data. It does not show that the real data is good enough.
- Eval (`ame-tools/eval_watcher/eval_goal.py`, not part of this repo): runs on all three courses with an untrained policy (0/10 each, it falls at once). With the goal moved to 0.3 m from the start, 9/10 succeed; the other one started 0.529 m away (outside the 0.5 m limit) and fell.
- Eval time limit: 30 s on every course (training episodes: 16 s). The goal stays at the end of the course; the stones goal is 8.85 m away. At 0.3 m/s, the slowest speed the move-to-goal reward pays for, getting within 0.5 m takes 28 s (28.5 s from the farthest random start). `--seconds` changes it.

## Decided (goal_v1)

- **Style weight 5.0:** keeps the old AMPv2 ratio of style to task (0.5 x 0.1 per step against 0.5 x task) now that there is no product.
- **Fall penalty -500:** ame2_minimal's value (-10 per fall per step); the design asks for its weights.
- **Level-down distance 2.4 m:** ame2_minimal's 4.0 m scaled to our 3.5 m goal range (4.0 x 3.5 / 5.8); at 4.0 m a robot that never moves would almost never go down.
- **Stall check every 5 s:** ame2_minimal's check (moved < 0.5 m while > 1 m from the goal); a stall can take up to about 10 s to end an episode.
- **Eval time limit 30 s:** at 0.3 m/s, the slowest speed move-to-goal pays for, the farthest course start needs about 28.5 s to get within 0.5 m.

## Unsure

1. Eval goals are 4.9 m (stairs) and about 9 m (stones) away; training goals are at most 3.5 m. The 2 m cap should make far goals look the same to the actor, but this is untested.
2. Turn-in-place expert data stays small (goal rule, 1 s centred window: see `~/ref/goal_v1_plan.md`). Loading stops with an error only if a group is empty.
