# KIT clips: ember vs fleaven (12-01)

## Finding

- **ember** (`ember-lab-berkeley/AMASS_Retargeted_for_G1`, which we used until 12-01) is a re-processed copy of
  **fleaven** (`fleaven/Retargeted_AMASS_for_robotics`). The re-processing introduced the defects we measured on the
  KIT clips:
  - constant joint offsets in all 107 step_over_gap clips: hip pitch +0.165 rad (std 0.000 across clips), ankle pitch
    about +0.33, knee about −0.14, wrist roll about −0.14. Together they put the stance foot 12° toe-down with the toe
    about 2 cm inside the floor, which is the "tiptoe, toes sinking" look;
  - ankle roll set to exactly 0 in every clip;
  - one-frame knee snaps (median 21 pops per minute, also present in ember's own stored body positions);
  - every 3rd frame of the 100 fps source labelled as 30 fps, so every clip plays 10 % slow.
- **Not the cause:**
  - our loader: joint order, wxyz quaternion and radians are all right; every alternative mapping is worse;
  - the robot model: fleaven retargeted to Unitree's `g1_29dof_rev_1_0.xml`, whose kinematics are identical to our
    `g1.xml` (0 mm FK difference). On that model, ember's angles show the same pops and tilt.
- **fleaven on our G1:** no pops (102 of 107 gap clips), soles near flat (about 7° toe-up, heel strike), and up to
  about 2 cm of hover, which ground alignment removes.
- **fleaven is still not clean enough for the keep rule.** The contact point (lowest sole corner, so heel-to-toe
  rolling is not counted) travels a median 3.9 cm per stance on the gap clips, against 1.4 cm on our 17 clips. About
  half of that is net drift (1.4–1.9 cm, mostly sideways) and half is wiggle. The retargeting has no foot-contact
  constraint.

## Keep rule on fleaven KIT

Rule: walks forward through the whole clip (1 s mean vx > 0.1 for ≥ 90 % and never < −0.05), 0 pops, contact-point
slip ≤ 2.0 cm per stance (median), taps ≤ 1 per clip.

| set | clips | pass | min (with mirrors) |
|---|---|---|---|
| step_over_gap | 107 | **0** | 0 |
| upstairs | 82 | **0** | 0 |
| downstairs | 71 | **0** | 0 |
| upstairs_downstairs | 34 | **0** | 0 |
| BONES stairs (in the dataset) | 34 | — | 4.46 (stairs_up 1.76 + stairs_down 2.70) |

- **Failures, gap:** slip 103, taps 69, forward 60, pops 5.
- **Failures, upstairs:** forward 79 (they climb at about 0.2 m/s, so the 1 s mean vx is often under 0.1), taps 73,
  slip 61, pops 24.
- **Failures, downstairs:** forward 64, taps 61, slip 58, pops 8.
- **The same rule on our data** (forward check not applied): 14 of 17 AMP clips, 3 of 10 BONES slow walks and 28 of
  34 BONES stairs pass.
- **Looser limits** (clips, minutes with mirrors):

| limits | gap | upstairs | downstairs |
|---|---|---|---|
| slip ≤ 2.5, taps ≤ 1, forward 0.9 | 0 | 1 (0.13) | 0 |
| slip ≤ 2.5, taps ≤ 2, forward 0.8 | 1 (0.14) | 5 (0.74) | 0 |
| slip ≤ 3.0, taps ≤ 2, forward 0.8 | 3 (0.44) | 8 (1.14) | 3 (0.43) |
| slip ≤ 3.0, taps ≤ 3, forward 0.8 | 5 (0.73) | 13 (1.94) | 5 (0.70) |

## Where things are

- Data: `~/ref/fleaven_kit/{step_over_gap,stairs}/` (107 + 195 npy files); `survey.json`, `calibration.json`,
  `sensitivity.json`; `videos/`.
- Scripts:
  - `tools_local/kit_diag/`: ember vs fleaven, models, mappings, renders;
  - `tools_local/fleaven_kit/`: `fkit.py` (conversion, ground alignment, contact-point metric), `survey.py`,
    `render.py`, `upload.py`.
- Per-clip numbers: `notes/cond_amp_design/fleaven_kit_survey.csv` and `ember_vs_fleaven_summary.json`.
- W&B:
  - "12-01 KIT diagnosis": https://forge.coreweave.com/wandb/eojinkang-usc/ame-g1/runs/kit-diag-1201
  - "12-01 fleaven KIT", the 15 clips closest to passing plus all numbers:
    https://forge.coreweave.com/wandb/eojinkang-usc/ame-g1/runs/fleaven-kit-1201
