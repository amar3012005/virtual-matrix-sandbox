# Where every figure on the page comes from

Paths are relative to `virtual-matrix-sandbox/`. Numbers as of 2026-12-23.

## Charts

### Frozen controller: GEAR-SONIC against the one we had before
Source: teach/out/robust_bench.log (row oracle) and teach/out/sonic_robust_bench.log (row oracle)

| Row | ProtoMotions (earlier) | GEAR-SONIC (now) |
|---|---|---|
| 500 N push | 2/32 | 0/32 |
| 600 N push | 8/32 | 0/32 |
| 700 N push | 25/32 | 1/32 |
| 800 N push | 32/32 | 8/32 |

### Raw sensors against filtered sensors
Source: teach/out/sonic_robust_bench.log (QUIET STAND)

| Row | Gyro added up, no filter | Contact-aided InEKF |
|---|---|---|
| Quiet stand | 15/16 | 0/16 |

### Fix 1: the joint-velocity filter was adding delay
Source: RUN_LIVE.md lines 315-325; teach/out/aoc_fix_aoc.log (push at 5 s: 1/12 and 3/12); teach/out/aoc_late.log

| Row | Filter on (before) | Filter off (after) |
|---|---|---|
| Dance clip, push forward at 6 s | 5/12 | 0/12 |
| Same, push sideways | 3/12 | 0/12 |
| Same, push at 5.5 s | 2/12 | 0/12 |
| Same, push at 5 s (no gain) | 1/12 | 3/12 |
| Same, push at 5 s, 44-run retest | 3/44 | 3/44 |
| Twice the sensor noise | 4/12 | 0/12 |
| 15 ms delay | 11/12 | 1/12 |
| 20 ms delay | 12/12 | 7/12 |
| Standing, 500 N push (no gain) | 0/32 | 1/32 |
| Standing, 800 N push | 10/32 | 8/32 |

### Fix 2: predict the robot forward across the delay
Source: RUN_LIVE.md lines 339-349 (teach/out/delay_*.log, mismatch_check.log)

| Row | Without predictor | With predictor |
|---|---|---|
| 6 clips, 20 ms, model 10% wrong | 11/48 | 0/48 |
| Standing pushes, 20 ms, 10% wrong (2 random copies of the G1) | 29/48 | 1/48 |
| Pushed dance, model 20% wrong | 18/24 | 5/24 |
| Pushed dance, model 30% wrong | 23/24 | 9/24 |
| Pushed dance, twice the noise | 7/8 | 0/8 |
| Quiet stand, 20 ms | 3/12 | 0/12 |
| Quiet stand, 20 ms, twice noise | 5/12 | 3/12 |

### How much delay the predictor can absorb
Source: teach/out/delay_limit.log

| Row | With predictor |
|---|---|
| 30 ms | 0/12 |
| 40 ms | 1/12 |
| 50 ms | 2/12 |
| 60 ms | 2/12 |

### Video clips through noisy, delayed sensors
Source: teach/out/sonic_video_sensed.log (no-push and push columns, runs that stayed up)

| Row | Upper arm | Forearm |
|---|---|---|
| Heian Nidan kata | 6° | 6.1° |
| Moonwalk tutorial | 6.1° | 6° |
| Heian Godan kata | 6.8° | 6.4° |
| Walking, side view | 10.6° | 15.1° |
| Dance (Smooth Criminal) | 13° | 16.4° |
| Heian Shodan kata | 14.4° | 17.6° |

### Why one camera is the weak link
Source: RUN_LIVE.md lines 185-191 (teach/mvk.py, CMU Panoptic)

| Row | Upper arm | Forearm |
|---|---|---|
| 1 camera | 16.2° | 20.1° |
| 2 opposite (worse) | 18.5° | 24° |
| 2 at 90° | 8.8° | 11.5° |
| 3 spread out | 5.7° | 7.1° |
| 4 spread out | 4.9° | 5.3° |
| 6 spread out | 3.6° | 3.8° |

## 3D model and joint tables (sheets 1, 4)
| Figure | Source |
|---|---|
| Body tree, joint axes, ranges, torque limits, 29 + 14 = 43 joints | `third_party/menagerie_extra/unitree_g1/g1_with_hands.xml`, read through MuJoCo (`joint` ranges; `actuator forcerange`) |
| Mass 34.4 kg | sum of body masses in the same file |
| Height label 1.34 m | bounding box of the meshes with leg joints at zero (computed by the page; a model measurement, not a datasheet value) |
| Standing pose | keyframe `stand` in the same file |
| "What each joint does" sentences | general knowledge of the G1 |
| Group names, "one of the strongest motors" | torque limits above (139 N·m) |
| Position of the computer box in "Compute and control" | schematic, not from any file |
| Meshes | `.../unitree_g1/assets/*.STL`, vertex-clustered (5.5 mm, 2.2 mm for hands); BSD 3-Clause, see THIRD_PARTY.txt |

| Part numbers J01-J43 | joint order in the XML |

## Sensors and commands (sheets 2, 3)
| Figure | Source |
|---|---|
| D435 (0.0576235, 0.01753, 0.42987), pitch 0.8307767 rad = 47.6°; Mid-360; torso and pelvis IMU positions | `third_party/rax_humanoid/services/humanoid/g1/robot/g1_29dof_with_hand_rev_1_0.urdf` |
| Camera view angle 58° | `teach/rax_pick/env.py` (FOVY) |
| Encoders on every joint and their speed reading; five-number command (q, dq, kp, kd, τ) | general G1 knowledge (also noted, unverified, in RUN_LIVE.md line 97) |
| No foot force sensors; contact inferred from ankle torque on hardware | `RECORD_G1_LOG.md`, "Known gaps" |
| No base-velocity sensor; heading drifts | `teach/robust.py` header; RUN_LIVE.md line 219 |
| Simulator PD uses no target speed or feedforward | `teach/sonic.py` lines 121-123 (position servos) |
| PD presets: knee kp 99.1 / kd 6.3; shoulder 35.6 / 1.43; wrist 42 / 1.69 | `teach/sonic.py` lines 21-31, 56 (arms kp x2.5, kd x sqrt 2.5) |
| PD bench weight, arm length, inertia | illustrative, made up for the picture |

## Layers (sheet 4)
| Figure | Source |
|---|---|
| Encoder 1247 to 64, decoder 994 to 29, 10 future frames, 10 history frames, 640 inputs used | `teach/sonic.py` lines 31, 68-93 |
| 50 Hz policy, 1 kHz physics | `teach/pm_tracker.py` line 18 (DT 0.02, SUB 20) |
| Sensors 200 Hz, 10 ms latency | `teach/robust.py` (HS 0.005, latency 2) |
| Contact-aided invariant EKF | `teach/cpp/inekf_py.cpp`, RUN_LIVE.md lines 244-254 |
| Delay predictor | `teach/predictor.py` |
| Arm blend 0.5, stiffness x2.5; SONIC on CPU via ONNX Runtime | `teach/sonic.py` lines 56-62, 95-97 |
| "On a real G1 it would run onboard" | general knowledge, not tested |

## Video to motion, timeline, failures (sheets 5, 6)
| Figure | Source |
|---|---|
| MediaPipe 33 points; bone-direction retarget; exact arms; smoothing | `teach/sonic_video_run.py`, `teach/arm_dirs.py`, RUN_LIVE.md lines 67-90 |
| About 20° pose-finder error on real people | RUN_LIVE.md lines 169-182 (19.7 / 21.9°) |
| Root travel unreliable; 2.3 m path miss | RUN_LIVE.md line 78 |
| TWIST 10 s, no fall, 4.68° | RUN_LIVE.md line 32 |
| Arm error 11/25° to 4.6/4.5° | RUN_LIVE.md line 90 |
| ProtoMotions 40 s kata, no fall | RUN_LIVE.md line 104 |
| Raw 16/16 fall, filtered 0/16 (earlier tracker) | RUN_LIVE.md line 212 |
| RAX-lite reach, bow, squat, wave, 3/3 seeds | RUN_LIVE.md lines 292-296, `teach/rax/README.md` |
| Fall = pelvis below 0.45 m or tilt over 60° | `teach/sonic.py` line 146 |
| Horse-stance clip 4/4 falls at 5.22 s; knee 2.6 rad; pelvis below 0.2 m | `teach/out/sonic_video_sensed.log`; RUN_LIVE.md lines 289, 302 |
| 9/24, 5/24, 2/24, 0/24 (wrong model) | RUN_LIVE.md lines 342-343, 353; `teach/out/mismatch_check.log` |
| 3/12 quiet stand, 20 ms, 2x noise | RUN_LIVE.md line 348 |
| About 7% falls, push near 5 s; exact state 0/20 | RUN_LIVE.md line 329 |
| Specialist 12/16 at 200 N, exact sensing | `teach/out/robust_handoff.log` |
| 13 ms filter lag | RUN_LIVE.md line 309 |

Not charted on purpose: the SONIC comparison table in RUN_LIVE.md (lines 278-286) matches the older `sonic_robust_bench_before_arms.log`; the page uses the current `sonic_robust_bench.log`. The sensed SONIC push results in that log were measured with the old velocity filter on, so only its exact-state and quiet-stand rows are used.

## Hypothesis and RAX (sheets 7, 8, 9)
| Figure | Source |
|---|---|
| "Tests can fail" (weak policy, heavy payload, long delay) | RUN_LIVE.md line 44 |
| Arm-only test on other robot models | RUN_LIVE.md lines 49-55 |
| 25% to 79%, up to 241x | `third_party/rax/README.md` (the authors' claims) |
| Ball: 67 mm, 58 g, table 0.70-0.80 m, 10 cm, 2 s, 60 s, hidden rule | `teach/rax_pick/env.py` |
| 30 episodes, 30 rehearsals, tools, what the agent sees | `teach/rax_pick/tools.py` |
| Judged on 20 layouts | `teach/rax_pick/formal.py` usage line and the task brief |
| Ball path has no delay, InEKF, predictor or pushes | `teach/rax_pick/env.py`, `_run` and `quat` |
| Ball score and video | not known; `window.BALL` near the top of `index.html` |
| Sensor-log recipe | `RECORD_G1_LOG.md` |

## The vision sheets
- The seven ideas are the project vision given with the request for this page; they are labelled by how far each has got.
- Sheet badges: "measured" means a number or a working behaviour from our files (simulation) or from the research log.
- Sensor feeds list: teach/rax_pick/tools.py (g1_observe description) and teach/rax_pick/env.py. Snapshot on request; simulated time advances only with motion commands.
- "No CPU isolation today": teach/rax_pick/formal.py and teach/rax_mem/world.py start the program as an ordinary subprocess; the cloud model is as stated by the session that commissioned the page.
- Ball development rehearsals 26 of 30: reported by the test session, not checked against a file here. The judged score is not in yet.
- Ten-futures animation: scripted illustration built on the G1 kinematic tree. Not data from any run. 10x to 100x is a stated aim, not measured.
- Memory sheet: https://blog.singulancelabs.com, "Building a Memory Engine for Physical AI: A Research Log", dated 31 October 2026, read 2026-12-23. Used: phase 1 (0/30 vs 30/30), phase 4 table (Sawyer 13% / 53% / 100%, history list 100%), and its stated limits. Jump-learning figures deliberately left out: the log marks results from its old physics invalid.
