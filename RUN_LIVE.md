# G1 webcam perception test: how to run

1. Camera check (no sim; needs macOS camera permission for the app running the command):
   `.venv/bin/python live.py --camtest --seconds 20`
   Move, wave, jab toward the camera. It prints detected intents and grab-to-pose latency.
2. Full loop (G1 stands under gravity in MuJoCo, reacts to you; closes itself):
   `.venv/bin/mjpython live.py --view --seconds 90`

Responses: STRIKE -> both arms block; APPROACH -> block + lean back; WAVE -> G1 waves back;
GUARD (both hands at face) -> holds guard; otherwise relaxes. A fist sphere follows your wrist.

Offline checks (no camera): `.venv/bin/python offline_tests.py`, `.venv/bin/python sim_trials.py`
Logs: logs/live_*.jsonl (timestamps, intents, keypoint features; no video).
Open-source parts used: MuJoCo (Apache-2.0), unitree_g1 from mujoco_menagerie (BSD-3), MediaPipe Pose (Apache-2.0), OpenCV.

## Update: pretrained balance controller (reuse first)
- Legs: Unitree's pretrained G1 policy (`third_party/unitree_rl_gym/deploy/pre_train/g1/motion.pt`, BSD-3) via `unitree_policy.py` / `g1_policy_body.py`.
  It balances the 29-DOF menagerie G1; arms/waist are driven by our layer (block, mirror). `G1_CTRL=simple` falls back to the ankle feedback.
- Needs torch 2.5.1 (newer torch dropped `torch.jit.load`). Checks: `policy_baseline.py`, `policy_g1_test.py`, `policy_g1_reactions.py`.
- Run: `.venv/bin/mjpython live.py --view --seconds 90` (webcam) or add `--fake` for the synthetic skeleton.
- Responses: STRIKE -> two-arm block; APPROACH -> step back (policy walk command -0.3); everything else -> mirror your arms.
- Third-party code is in `third_party/` (read before use; not installed as a package).

## Still missing (from the swarm's research, reports are unverified beyond what is marked)
- Learning from video: GVHMR (video -> SMPL, non-commercial weights, no confirmed Mac support) -> GMR (MIT, retargeting) -> a whole-body
  tracking policy (TWIST ships `twist_general_motion_tracker.pt`, MIT; training needs an NVIDIA GPU). SMPL itself is non-commercial.
- Learned reaction/skill selection: no open library found for a G1; selection logic is ours to write.
- Real-footage detector tuning (the rule detector failed on real clips); a depth sensor for real depth accuracy.

## Update: video-to-G1 chain, first end-to-end run (headless, TWIST's own 25-DoF G1 model)
Boxing clip (Xsens BVH shipped in the GMR repo) -> GMR retarget (MIT) -> TWIST pretrained tracker (MIT) in MuJoCo, CPU:
- 10 s of sim, no fall, mean joint error 4.68 deg, pelvis z 0.725-0.793 m, max tilt 0.139 rad, ~24x real time.
- Not yet: our 29-DOF menagerie body (TWIST needs torque motors + sensors), real video input (needs SMPL-X, non-commercial), visual check of the motion.
- Files: third_party/gmr_work/{retarget_headless.py,g1_boxing.pkl,play_on_menagerie.py}, third_party/twist_work/{run_tracker_headless.py,g1_boxing_twist.pkl}.
  Re-run: `cd third_party/twist_work && venv/bin/python run_tracker_headless.py --motion g1_boxing_twist.pkl --seconds 10`
- Other new pieces (agents, tests re-run by me): skill_store.py (9/9), record_labeled.py + tune_detector.py (8/8, synthetic data only).
- Rerun (rerun-io/rerun) judged worth adding as an optional --rerun logging flag; not installed yet.

## Sandbox teaching test (physics only, no camera): third_party/twist_work/sandbox_rehearse.py
Demonstration = GMR boxing clip; controller = TWIST pretrained tracker; MuJoCo physics. Rule fixed before running:
verified if >=95% of randomised trials inside the envelope stay up and median joint error <= 8 deg.
- Envelope: push <= 60 N (0.1 s), payload <= 3 kg, friction 0.6-1.2, delay <= 20 ms, start jitter 0.02 rad.
- Result: 60/60 trials survived, median error 4.5 deg, worst tilt 15.7 deg -> VERIFIED, saved to third_party/twist_work/skills/boxing_demo_twist_v1.json.
- Negative controls (the test CAN fail): zero-action policy 0% survive; push 500 N 83%, >=1000 N 0%; payload 15 kg 0%, 20 kg 50%; delay 80 ms 88%, 100 ms 25%, >=120 ms 0%.
- Friction does not matter for this clip (standing, boxing in place) - that sweep proves nothing.
- Fresh-process replay reproduces the saved nominal result exactly; model/motion hashes are checked.
Re-run: `cd third_party/twist_work && venv/bin/python sandbox_rehearse.py --trials 60 --save` / `--replay skills/boxing_demo_twist_v1.json`

## Teach pipeline (no webcam): `.venv/bin/python -m teach.run_pipeline [clip.mp4|clip.bvh]`
video/mocap -> human motion (teach/video_to_motion.py) -> embodiment-agnostic skill (teach/skill.py) -> per-robot IK retarget (teach/retarget.py)
-> crop/slow-down adaptation + physics rehearsal (teach/agents.py, teach/sandbox.py) -> verified OWN skill per robot, or an honest refusal.
Result on the boxing mocap clip (fastest strike): G1 verified (1.3x slower than human), H1 verified (1.7x), T1 verified (2.5x), Apollo NOT verified
(IK cannot reach the clip's wide, low starting guard: residual ~18 cm in all frames, same on both arms; unresolved). Test: `python -m teach.test_agents`.
Drop real punch/karate videos in videos/ and run `python -m teach.run_pipeline videos/<file>`. The video path is untested on a real human punch video.
Limits: arms only (base pinned) for the four-robot test; G1 whole-body balance is the separate TWIST harness; skills are slowed to what each body's servos can follow.

## Whole-body punch (G1 own skill -> TWIST whole-body tracker)
`.venv/bin/python -m teach.whole_body --trials 20 --gravcomp --save` feeds the G1's verified arm-only punch (teach/skills_db/robots/g1/punch_v1.json) as the arm reference of the TWIST tracker (free base, gravity, torque-limited PD).
Result vs pre-fixed rule: no falls in 20 randomised trials, punch lands (reach ~117% of reference), controls fail as required, but wrist-path error p95 is just over the pinned-base threshold (0.060 vs 0.058 m with arm-gravity feedforward; 0.068 without) -> NOT VERIFIED by the strict rule. Error is a static sag in the held guard pose, not speed (extra slowdown does not change it).
Limits: left arm only, standing in place (no stepping), wrist link position (TWIST wrist-roll link), 2 wrist DoFs of the skill dropped (TWIST has 1).
Measure-and-correct (`--gravcomp --correct 2`, calibrated on the nominal run only): arm joint error 7.9 -> 3.7 deg, wrist err p95 across 20 random trials 0.058 m vs limit 0.0577 m (19/20 trials individually pass) -> still NOT VERIFIED by the strict rule. Nominal floor ~0.049 m does not improve with more iterations (4 iters: 0.059): remaining error is torso/waist motion of the balancing tracker, not arm tracking.
Waist fix (found by the swarm's diagnosis, re-run by me): the leftover wrist error was waist pitch (counterfactual FK: actual waist + reference arm = 0.049 m; actual arm + reference waist = 0.007 m). Extending the measure-and-correct pass to the 3 waist joints (`--gravcomp --correct 2`) gives nominal wrist err p95 0.014 m, 20 random trials 0.022 m (limit 0.0577), 20/20 up, reach ~101%, controls fail as required -> whole-body punch VERIFIED under the unchanged rule. Calibrated on the nominal run only; evaluated on random trials (also on 40 unseen seeds, see below).

## Pipeline visualisation
`.venv/bin/python -m teach.visualize` -> teach/out/punch_pipeline.mp4 (7 s + hold): panel 1 pose points from the clip (boxing mocap stands in for a video's pose output), panel 2 human arm lines scaled to the G1 over the G1's actual arm lines in the physics sim (wrist gap 3-5 cm, joint angles it solved), panel 3 the G1 in MuJoCo (free base, gravity, whole-body balance) running its own skill.

## Video imitation (any video, any camera direction)
`.venv/bin/python -m teach.imitate VIDEO [--seconds 12] [--subject x,y]` -> teach/out/<name>_imitation.mp4 (+ .json metrics): MediaPipe pose -> subject body frame (shoulder line + gravity, so the camera direction drops out) -> causal One-Euro smoothing -> bone DIRECTIONS rebuilt on the G1's segment lengths -> DLS IK -> rate-limited reference -> TWIST whole-body physics. Render camera turns with the subject's heading.
Tests (real clips in videos/internet, see SOURCES.md): Pexels boxer x3 (frontal, close, hips cropped): wrist within 6 cm of the IK target in 89-97% of frames, no falls; Heian Godan kata (subject turns to side/back): 92% within 6 cm, no falls. Pose 16-21 ms/frame + IK 0.4 ms (causal). Limits: arms only (legs/torso lean not imitated), upright camera assumed, mirrored footage unnoticed, depth from MediaPipe is the main error source, accuracy vs the true human pose not measured (no ground truth), 2D overlay sanity only.

## Full-body video imitation
`.venv/bin/python -m teach.imitate VIDEO --full [--smooth] [--seconds N] [--subject x,y]` adds legs (bone-direction IK on G1 segment lengths, flat feet), waist (torso lean/twist, arm targets expressed in the torso frame) and pelvis height (squat up to 20 cm) to the arm imitation. Legs are skipped automatically when hips/knees/ankles are not visible (cropped boxer clips -> arms only).
Kata clip (Heian Godan, 40 s, subject turns through all directions, wide stances, a kick): no fall, tilt <= 20 deg, arm wrist 3.3 cm median / 88% within 6 cm of the IK target, joint tracking 5.9 deg arms / 6.2 deg legs.
Smoothness vs latency (measured on the same clip, raw->filtered wrist): One-Euro 1.2/0.04 = 67 ms delay, accel rms 6.1; 0.6/0.02 = 167 ms, 3.4; 0.3/0.01 = 300 ms, 1.8. Default = live (1.2/0.04); --smooth = 0.6/0.02. Swarm findings used: tracker survives squats <=25 cm, waist lean <=30 deg, weight shift <=15 cm; single-leg lifts/kicks reach only ~20-25% of the commanded height (needs a real step); stepping works only with consistent walking legs + root velocity (not done yet).
Research notes (unverified web claims): better accuracy = 2D detector (RTMPose via rtmlib) + temporal 3D lifter (MotionBERT/MotionAGFormer, non-causal ~1.35 s window) or MediaPipe full/heavy models; GVHMR needs CUDA + has a restrictive licence; QP IK (Mink) with posture task, feasibility filter, velocity feedforward are the smoothness leads.

## Stepping / travel (experimental, NOT reliable yet)
`--travel` adds foot-lock root velocity (planted foot stationary in the world, WHAM idea), heading -> root yaw, speed cap 0.5 m/s, dead zone, flip filter. On the 40 s kata clip: no falls, arms/legs unchanged (wrist 3.2 cm median), but the G1 pelvis path misses the reference by 2.3 m mean (max 4.6 m), yaw error 58-67 deg mean; heading drifts to ~570 deg over the clip (front/back left-right swaps when the subject faces away) and the reference path is mostly noise (8 m of path for ~2 m net). The actual G1 travelled ~9.4 m regardless of the reference: the video-derived legs make it march, the root reference does not steer it. Conclusion: root travel from one static camera + MediaPipe is the weak link; use a world-grounded estimator (GVHMR/WHAM/TRAM, CUDA) or a velocity-command walking policy for the legs (unitree motion.pt we already have, or AMO) with arms/waist from the video.
Swarm findings: BD/RAI/ZEST (arXiv 2602.00401) = residual RL tracking policy + critically damped PD, kinematic retarget with scale/time optimisation, TRAM/MegaSaM for video; Atlas MPC details not public. Contact heuristic from the swarm: foot speed < ~0.3 m/s and height < ~5-8 cm, 3-frame hysteresis. Stepping assets: AMO (OpenTeleVision/AMO, vx/vy/yaw + torso commands, TorchScript), GEAR-SONIC ONNX (kick capability unverified), LAFAN1-G1 retargeted mocap (CC BY-NC-ND).

## Walking-policy hybrid (built 2026-12-21)
`.venv/bin/python -m teach.imitate VIDEO --hybrid --smooth [--seconds N]` -> teach/out/<name>_hybrid.mp4. Legs = Unitree `motion.pt` (vx, vy, yaw-rate commands from the video's foot-lock root velocity + heading), arms + waist = the video via position servos on the menagerie 29-DoF G1 (free base, gravity). Code: teach/hybrid.py (+ branch in teach/imitate.py).
Findings (40 s kata, re-run): policy alone obeys commands (fwd 0.5 -> 0.38 m/s achieved, stands at zero command). Big arm + waist motion makes it drift and eventually fall at 41 s (waist 17 deg: net drift 8.4 m, fell). Fixes that worked: waist clamped to +-0.1 rad in hybrid mode (no fall, tilt <= 17 deg) and an outer velocity loop on the commands (kp 1, ki 0.5; drift net 8.4 -> 4.2 m before the waist clamp). Result: no fall, wrist within 6 cm of target in 94% of frames (median 1.6 cm), yaw-rate following corr 0.99, vy 0.74, vx 0.47 (forward commands noisy). Limits: legs are the policy's generic gait (no stance imitation, no kicks, squats), commands come from the noisy foot-lock estimate so travel path vs the true subject path is unverified, waist capped at ~6 deg, simulation only, dark scene (no skybox).

## Honest error breakdown of the hybrid (2026-12-21) and walking clips
The earlier "wrist within 6 cm / median 1.6 cm" was measured against the IK TARGET, which is already rebuilt on G1 segment lengths: it hides the real error. Real metric now printed ("ARM DIRECTION ERROR vs the human", angle between G1 and human bone directions in the torso frame, kata clip): upper arm / forearm = 11 / 25 deg with the old +3/+6 cm outward fist offsets; 5.9 / 15.6 deg after setting the offsets to 0 (`--off`, default 0) and weighting the elbow 1.0. Against the raw (unfiltered) human pose the error is larger (walking clip 10.7 / 20.5 deg raw vs 4.7 / 12.1 filtered): pose-estimator jitter + the filter lag (~170 ms with --smooth) are the rest. Legs are not imitated in hybrid (generic gait) and forward speed is capped at 0.5 m/s (a walker does ~1.3).
Walking clips (Pexels/Mixkit in videos/internet/walk_*): image-speed contact test found 0-2% contact on tracking-camera clips (camera moves) -> replaced by "stance foot = foot at the floor" (camera independent). Profile walker (Mixkit 4855): command vx 0.48 m/s mean (cap 0.5), G1 walked 6.5 m in 12 s, command-following corr vx 0.96. Toward/away-camera walkers are poor (depth axis of the world landmarks is noisy: commands ~0 for the toward clip). None of the walking clips is a static camera, so the true path is still unmeasured.

## IK fix + ground-truth test of the estimator (2026-12-21)
Fault found in the arm solver: position-target DLS IK (pull to default pose, +3/+6 cm outward offsets, weighted elbow, 12-16 iterations) never matched the human bone directions. Replaced by `teach/dirik.py` (exact bone-direction solver, default `--ik direction`): residual 0.01 deg, 0% of frames limited. Arm direction error of the G1 vs the filtered human pose: kata 11/25 deg -> 4.6/4.5 deg, walking 12/13 -> 4.7/5.3 deg (upper/forearm).
BUT the human pose itself is the dominant error: `teach/groundtruth_test.py` renders a G1 with KNOWN arm joints from 5 camera azimuths and runs the real pipeline: MediaPipe-lite arm direction error 22-33 deg (upper) / 26-50 deg (forearm), worst from the side/back (az 90: 29/40, az 0: 33/50); no global-rotation bias (it is noise, not a frame bug). Heavy model, bone-length depth lift, and Depth-Anything depth sign did NOT help (heavy 27-35 deg; lift/depth same or worse). 2D joint error is itself 7-11 px median (p90 46-60 px on a ~78 px torso). Caveat: subject is a robot render, so this is domain-gapped; real-human accuracy remains unmeasured (needs a clip with 3D ground truth).
New flags: --model heavy (downloaded pose_landmarker_heavy.task, 30.7 MB, Google MediaPipe bucket), --lift, --ik position.

## Research swarm round 2 (2026-12-21; web research, nothing run): what to do for whole body + feet
- Atlas/RAI (ZEST arXiv 2602.00401): video -> TRAM+MegaSaM (smoothed) -> spacetime-optimisation retarget (scale+time, no-penetration, joint-velocity penalty) -> PPO tracker (obs = next ref frame + IMU/joints, residual actions q_ref + s*a, critically damped PD, keybody/ankle tracking reward, no contact labels) -> zero-shot hardware. Atlas MPC details and code not public.
- Video pose: GVHMR (best documented; restrictive licence, needs SMPL licence), WHAM/TRAM (MIT code), all SMPL-family = non-commercial body model. Frame-wise models need post-smoothing. No numbers on fast punches/kicks.
- Control: G1 LowCmd per motor q, dq, tau, kp, kd; driver torque = tau + kp(q_des-q) + kd(dq_des-dq); locomotion service must be released. Fixes ranked: Mink QP IK with limits + posture task, smooth bone directions, 1-3 frame prediction, 80% velocity limits + accel cap, tracker trained on noisy refs, log desired/commanded/measured.
- Trackers with public G1 weights: ProtoMotions unified_pipeline.onnx (22 MB, joint-space reference 29 DoF at 20/40/80/160 ms ahead, outputs targets+gains, plain MuJoCo script exists, same g1_29dof_rev_1_0 model family as menagerie) -> integrate first; GEAR-SONIC g1 mode (joint-space, TensorRT-only official runtime, third-party onnxruntime port as template). TWIST2 = same family as TWIST. None verified to do kicks.
- Validation: build own ground truth by rendering CMU BVH boxing/karate/walk-turn in Blender (Blender MCP available); AIST++ for real static-camera dance with truth.

## ProtoMotions G1 tracker integrated (2026-12-21)
Downloaded (approved) from NVlabs/ProtoMotions (official repo, Git LFS media URL): third_party/protomotions_g1/model/{unified_pipeline.onnx 22.6 MB, .yaml, MODEL_CARD.md, NOTICE.txt, LICENSE.pdf (NVIDIA Open Model License: keep NOTICE + LICENSE when redistributing)}; reference code read in ref_code/. `uv pip install onnxruntime` (1.32.0) into .venv.
Code: teach/pm_tracker.py (PMTracker: 50 Hz policy, 1 kHz physics, reference joints+torso quat at +1,2,4,8 steps, policy outputs targets AND kp/kd, menagerie 29-DoF G1 free base). Run: `python -m teach.imitate VIDEO --full --smooth --tracker pm [--armblend 0.5]`.
Results (re-run): stands 10 s with no fall (tilt 3.8 deg, drift 2 cm). Kata clip 40 s: no fall, max tilt 16.8 deg, pelvis drift 0.37 m. With policy-owned arms the arm joint error is 11 deg (policy keeps soft arms, kp 14); overriding arms fully (stiff PD) gives 2-3 deg error but the robot falls at 23-28 s (the policy relies on its own arm motion for balance); blending 50% of our arm target into the policy's keeps balance: arms 4.1 deg, legs 10.6 deg, waist 5.4. Arm bone-direction error vs filtered human pose 7.6/7.5 deg (upper/fore), vs raw 14/15 deg. Walking clip: arms 3.7 deg, legs 7.7, no fall.
Open problem = feet: the tracker straightens the knees (right knee ~16 deg less flexion than the reference), wide stances/horse stance are not reproduced, offline ILC made it unstable (fell). The policy has no root-height/velocity input, so stance depth and steps must be consistent in the joint reference.

## View-dependence test (2026-12-21): "tracking in a different view, image-relative distances taken as absolute"
Hypothesis checked on the ground-truth render bench (known G1 arm joints, 5 camera azimuths, MediaPipe lite). Facts: bone-direction error grows with how much the bone points along the camera axis: 22.6 deg (<30% along view) -> 33.6 (50-70%) -> 41.2 (70-85%) (n=3800 bones). Fixes tried, none helped: (1) using the TRUE body frame instead of the estimated one: 32/35 deg (front), 28/32 (120), 30/40 (side) vs 25/29, 31/36, 29/40 estimated -> the body frame is not the culprit, the landmark 3D positions are; (2) heading-smoothed body frame: same; (3) view-aware (reliability-weighted) temporal filtering: 27-28/34-36 vs unfiltered 28/35 -> the error is systematic bias, not jitter; (4) bone-length depth lift with estimator sign / Depth-Anything sign: no gain; (5) projection fitting (teach/projik.py: fit G1 arm joints so the projected arm matches the 2D joints under the modelled camera, with limits/continuity): worse at front/120 (45/44, 42/42), only better at side-on (22/36). Conclusion: no post-hoc geometric/filter fix recovers what the estimator got wrong; needs a better estimator (body-model regressor with rotations, or a second view/depth sensor) and a human ground-truth clip to know the real-person error (this bench is a robot render).

## GitHub search for real 3D pose from 2D video (2026-12-21, 4-agent swarm + my tests)
- Mac-native: Apple Vision VNDetectHumanBodyPose3DRequest works from Python (pyobjc-framework-Vision installed; teach/apple3d.py; 17 joints, root-relative metres, ~50 ms/frame, bodyHeight fixed 1.8 m without depth). Ground-truth robot bench: bone error 20-51 deg (no better than MediaPipe). On REAL human clips Apple Vision and MediaPipe disagree on arm bone directions by: kata 28/24 deg (upper/fore), walk 12/17, boxer 41/21 -> single-frame estimators are not reliable to better than ~10-40 deg even on real people.
- No-registration 3D: rtmlib RTMW3D-x (Apache-2.0, ONNX 369 MB at HF Soykaf/RTMW3D-x, CoreML via device='mps', per-frame, root-relative); MotionBERT (Apache-2.0, 2D->3D lifter, H36M-trained: weak on sports per AthletePose3D 214-237 mm); NLF (code MIT, weights non-commercial, CUDA demo). Sports2D/Pose2Sim: plane-of-motion / multi-camera only.
- Rotations (best): GVHMR (`pip install "gvhmr[preproc]"`, `gvhmr auth smpl`, `gvhmr demo clip.mp4 -s`; MPS supported by the PyPI wrapper, archived upstream; SMPL-X signup required = user action). SMPL-free: Meta MHR (Apache, no signup) but SAM 3D Body weights are gated + image-only + no MPS.
- Pipelines: GMR gvhmr_to_robot.py (MIT) + GVHMR is the combination PBHC/video2robot use; VideoMimic is the only one with contact/gravity/scene reconstruction (CUDA heavy); PHUMA paper (PhySINK) for foot-skate/ground handling.

## KungfuBot / PBHC (TeleHuman/PBHC, NeurIPS 2025, CC BY-NC 4.0: research test only) — what it does and what I ran
Pipeline: video -> GVHMR -> SMPL npz -> optional physics motion filter (IPMAN CoM/CoP stability, drops infeasible video motions) -> Mink/PHC retarget to G1 (23-DoF lock-wrist model) with contact-mask correction (contact = foot speed^2 < 0.002/frame AND ankle height < 0.12-0.15 m; root z shifted so the lowest foot vertex touches the floor in contact frames, EMA alpha 0.3 on root z) -> per-motion RL policy in IsaacGym with an adaptive tracking-tolerance reward and contact-mask reward -> MuJoCo sim2sim. Repo ships example motions (Horse-stance, Roundhouse/Side kick, Bruce Lee pose, Hooks punch) and a pretrained horse-stance policy (ONNX 1.5 MB). Training needs IsaacGym + RTX GPU.
Downloaded ~2 MB into third_party/pbhc_examples/ (motions + horse-stance ONNX + licence). Loaded with teach/safe_pickle.py (whitelist unpickler, refuses any callable). teach/pbhc_test.py feeds the retargeted motions to the ProtoMotions general tracker (re-run):
 Horse-stance pose: no fall, legs 10 deg, knee flexion err 15 deg | Horse-stance punch: no fall, knee err 17 deg | Hooks punch: no fall | Side kick: no fall but tilt 46 deg, foot lift 119 vs 130 cm ref | Roundhouse kick: FELL at 4.3 s | Bruce Lee one-leg pose: FELL at 6.7 s.
=> the general tracker survives stances/punches/side kick but not high roundhouse kicks or single-leg balance; per-motion specialist policies (KungfuBot) are what handle those.

## Foot-contact floor correction (teach/footfix.py, `--footfix` in imitate, `FOOTFIX=1` in pbhc_test)
PBHC recipe in joint space (the ProtoMotions tracker has no root-height input): FK of the 29-DoF reference, pelvis height = lowest sole point on the floor (EMA 0.3), contact = foot slow (<0.3 m/s in pelvis frame) and <10 cm high (hysteresis, min 3 frames), then DLS leg IK plants all four sole points on the floor, keeping foot xy/heading and staying near the original joints.
Geometry (measured on the reference): PBHC Horse stance planted-foot gap 15.4->3.9 mm, double-stance height mismatch 30.9->8.1 mm, sole tilt 8.5->4.7 deg; Side kick 14.3->4.4 mm; Roundhouse 6.7->2.3 mm. Video kata: mismatch 12.8->2.8 mm; walking clip 4.0->2.3 mm.
Effect on the tracker: NEUTRAL. Falls identical (Roundhouse 4.34->4.36 s, Bruce Lee 6.66->6.76 s), horse-stance knee error 15->14 deg, Side kick tilt 46->56 deg (worse), Bruce Lee knee error 14->19 deg (worse); kata legs 10.9->10.4 deg, pelvis drift 1.41->1.74 m; walk 9.2->9.0 deg. Conclusion: the knee under-bend and the kick falls are tracker limits, not floor inconsistency in the reference. The correction is kept as an opt-in flag because it makes the reference physically consistent (needed once GVHMR-quality poses arrive).

## KungfuBot's own horse-stance policy in plain MuJoCo (teach/pbhc_policy.py)
Obs contract taken from PBHC humanoidverse/deploy/urcirobot.py + the policy's config.yaml: actor_obs 380 = keys SORTED alphabetically [actions, base_ang_vel*0.25, dof_pos-default, dof_vel*0.05, history_actor(304), projected_gravity, ref_motion_phase=t/T]; history = same six keys (scaled), previous 4 steps, key-sorted, NEWEST FIRST; action -> default + 0.25*a, PD kp/kd from config (hip 100/2, knee 150/4, ankle 40/2, waist 400/5, arms 100/50), torque limits from dof_effort_limit_list, 200 Hz sim / decimation 4, 23 DoF (wrists held), starts from the default pose at identity quat. First attempt with the wrong layout (unsorted keys) fell at 0.6 s in every variant; the sorted layout works.
Result (menagerie G1 29-DoF, wrists locked, no noise): Horse-stance pose 7 s, NO fall, tilt max 16 deg, joint error legs 3.8 / arms 5.2 / waist 3.5 deg, knee flexion error 4.1 deg, pelvis height 0.674 m vs reference 0.676 m, drift 0.37 m. Same motion on the general ProtoMotions tracker: legs 10.2, arms 16.1, knee error 15 deg. (oldest-first history ordering: also stands, slightly worse: legs 4.2, knee 4.9 -> newest-first confirmed.)
Control: with the phase input forced to 0 it just stands upright (knee error 45 deg, pelvis 0.785 m): the clock input is what drives the stance, so this is a per-motion policy, not a general imitator.

## KungfuBot horse-stance PUNCH policy (model_33000.onnx 1.48 MB + config, downloaded with user OK; raw fetch needed, the contents API returned an empty file)
Same runner, same observation layout (confirms the layout is not specific to one policy): Horse-stance punch 6.7 s, NO fall, tilt max 13 deg, legs 8.2 / arms 3.5 / waist 4.0 deg, knee flexion error 4.0 deg, pelvis 0.716 m vs ref 0.722 m, drift 0.02 m. General ProtoMotions tracker on this motion: knee error 17 deg, arms 6.9, legs 10.5. Control (phase input 0): falls at 6.2 s. Legs error 8.2 deg is higher than the pose policy's 3.8 (stepping/weight shift during the punch, not investigated).

## Skill router (teach/router.py)
Slides a window (time scales 0.8-1.25) over the video joint reference (imitate.py PM_DUMP array), resamples to each library motion (horse_stance_pose / _punch, the two with pretrained policies), mean-abs joint distance on legs+arms; under THRESH 0.25 rad -> specialist policy, else general tracker. `python -m teach.router DUMP.npy [--run]`, `--selftest`.
Self-test: real clips (Heian Godan kata, Heian Shodan kata, walking) best distance 0.31 / 0.36 / 0.36 -> all stay with the general tracker (correct, none contain a horse stance as far as the library is concerned). Positives = PBHC motion + smooth random-walk joint error inserted in 12 s of real kata: noise 3/6/9/14 deg -> label correct 12/12 each, distance 0.06/0.09/0.12/0.21 (max 0.26), start time found within 0.1 s. End-to-end: synthetic kata + noisy punch (inserted at 6.0 s) -> routed to Horse-stance_punch at 6.0-12.6 s (dist 0.117), specialist ran: no fall, arms 3.5, knee 4.0 deg.
Limits: NOT tested on a real video of a horse stance (none available); the noise model is synthetic (estimator error on our leg IK may be larger, and video legs under-reach: hip roll ~0.19 vs 0.39 rad for the library); the specialist performs the LIBRARY motion from standing, it does not copy the video's own deviations; only two skills in the library; no live hand-off between controllers (segments run separately).

## Real clips from YouTube (user asked: search YouTube, not only karate, MJ dance too) -> videos/youtube/ (SOURCES.md; research only, not redistributed)
Downloaded with yt-dlp (user's go-ahead): cfYTnmJTx2Y Kiba Dachi tutorial (Afshin Karate, 13 MB, 6:57), pDTvqS2GMVo MJ moonwalk 1-min tutorial (DNCR, 4 MB), AOC_wlHjWcM Smooth Criminal with the lean (Michel Atie, 15 MB), UOF1G6eNx5w Heian Nidan (Seamus O'Dowd, 15 MB), gzkEEp7vCQs MJ Smooth Criminal breakdown (9 MB, not processed). 403 errors: oCdUBsIdRlg, wsDGJoJduxU, YMcSMgAkYCQ.
Chain run (imitate --full --smooth --tracker pm, then router) on the first 56-120 s of each:
 - general ProtoMotions tracker FELL on two: kiba tutorial at 5.3 s (deep stance moment), Heian Nidan at 16.3 s (tilt 61 deg); moonwalk and Smooth Criminal: no fall (tilt 10 / 18 deg).
 - Window-matching router (arms+legs): NO match on the real horse-stance clips (best 0.276-0.30 vs threshold 0.25): the tutorial holds hands on hips, the library stance has guard arms, and the video legs under-reach. The synthetic selftest had hidden this. Leg-only matching is not discriminative either (Heian Godan scores 0.22, the kiba tutorial 0.24).
 - FIX: stance-hold detector (router.stance_holds): both knees > 0.8 rad AND both hips abducted > 0.22 rad for >= 2 s (90% of window). Finds kiba tutorial 39-46 s, Heian Godan 8-11 s, Heian Nidan 97-100 s (all three checked by eye on the frames: genuine horse/wide stances); nothing on moonwalk, Smooth Criminal, Shodan, walking. The segment is handed to horse_stance_pose: no fall, legs 3.8, arms 5.2, knee 4.1 deg (it performs the library stance, not the video's arm pose).
 - MJ moves: no specialist (library has none); general tracker did them without falling, tilt <=18 deg.
Caveat: 3 positives / 5 negatives, thresholds picked after seeing the data (tuned on the same clips), so treat as a demonstration, not a validated detector.

## Controller hand-off (teach/handoff.py) + reference guard -- real clips
CORRECTION to the previous section: the general tracker's fall on the kiba tutorial at 5.3 s was NOT a deep stance; the clip opens with a flame-effect intro and the pose estimator hallucinated knee 2.5 rad / hip pitch -2.3 rad there. The Heian Nidan fall (16.3 s) is a long front stance (hip pitch -0.97, hip roll 0.55) with the arms out: ablation -> arms=default survives, hips limited survives, waist/hip-yaw changes do not.
Guard (reference competence limiter): hip pitch [-0.6, 0.4], |hip roll| <= 0.35, knee [0, 1.3] rad. Both falls disappear (kiba 12 s: fell 5.3 -> none; Nidan full 100 s: fell 15.8 -> none, max tilt 23 deg). Cost: it alters 29-46% of frames, so joint-error numbers vs the guarded reference flatter the tracker; the guard also removes wide-stance depth, which the specialist hand-off is meant to restore.
Hand-off: general tracker -> (1.0 s ease to the specialist's standing pose + 0.5 s hold) -> horse_stance_pose specialist for 7 s on the same MuJoCo model (timestep/armature/force limits/gains swapped in and out) -> general tracker resumes with its reference eased from the robot's actual joints over 1 s. Aligned so the library hold sits on the detected video hold.
 - Kiba tutorial 56 s: no fall; knee flexion during the video's stance hold: video ref 1.03 rad, general-only 0.84, with hand-off 1.02. Tilt at switches: hand-off 16.1 / 8.7 deg vs 14.7 / 7.0 general-only.
 - Heian Godan 35 s: no fall; hold knee: video 1.10, general-only 0.78, hand-off 1.13. But entering the specialist the tilt reached 19.7 deg (vs 5.7 general-only): the 1.0 s ease to the stand pose is abrupt. Resume 6.6 vs 6.9 deg.
 - Heian Nidan 100 s: clip's only stance hold is in the last 3 s, no room for a hand-off; guarded general tracker survives the whole clip, hold knee 0.38 vs video 0.97 (the guard flattens it).
Limits: one specialist (horse stance pose, library hold ~2.8 s vs video hold 7 s so the specialist's stance does not last the whole video hold); performs the library arms, not the video's; hand-off positions come from the same detector tuned on these clips; sim only.

## Hand-off entry transition: diagnosis and small fix
The Godan entry tilt (19.7 deg vs 5.7 general-only) is NOT an abrupt-approach problem: ease 1-3 s / hold 0.5-3 s gave 18.5-19.7 deg in every case. The specialist on its own (standalone, no hand-off) does the same thing: pelvis pitch jumps 3.7 -> 13-15 deg within 0.1-0.2 s and stays at ~15 deg (waist pitch -16..-26 deg keeps the torso upright), steady-state 11 deg. The reference's own pelvis tilt is 1-3 deg and the policy has no root-orientation input, so this is the policy's own balance posture. Not model-specific: the PBHC XML has the same 33.34 kg G1; using the XML's joint params (armature .01, damping .001, frictionloss .1) and stiff floor (solref .005) changes nothing (first-second tilt 14.4-14.8 deg in all three settings).
What helped a little: fading the specialist's targets in from the handoff pose over 0.3 s (default now): peak tilt 19.7 -> 17.3 deg (Godan), kiba 16.1 -> 17.6 (no gain there; the earlier 16.1 had no ramp, so the ramp is within noise on kiba); 0.6 s ramp is worse (18.7), 1.0 s ramp makes it fall. Stance depth unchanged (knee 1.13 / 1.02). Net: the earlier "abrupt entry" weak spot was mis-attributed; the remaining ~15 deg pelvis lean is the specialist's normal posture. The general tracker's own tilt (5.7 deg) is a different posture, so the comparison number overstated the transient.

## RTMW3D (rtmlib) tried as the pose estimator -- NOT adopted (user gave full access; installed rtmlib 0.0.16, models cached in ~/.cache/rtmlib: YOLOX-m 101 MB + RTMW3D-x 369 MB, both rtmlib's own default sources, Apache-2.0)
Adapter teach/rtm3d.py (maps COCO-WholeBody -> MediaPipe-33, root-centred world array, z scale from the model's own z_range), 341 ms/frame on CPU (~3 fps, not live).
Test 1, robot-render ground truth (teach/gt_rtm.py, 5 azimuths, raw bone-direction error upper/forearm): MediaPipe lite mean 27.0/32.3 deg; RTMW3D best setting (zsign +1, zscale 1.5) 40.3/54.3; with z = 0 (pure 2D) 46/56 -> its 2D points alone are off on a robot render (domain gap), depth helps a bit, the sign matters (-1 is worse). Robot bench is uninformative for human-trained models, so:
Test 2, real clips, bone-length consistency (teach/bonecv.py, CV% of bone/torso length, lower = more consistent depth): Heian Godan MediaPipe 8.6 vs RTMW3D 15.1; Heian Nidan 12.2 vs 15.0 (MP detects 125 of 250 frames, RTM 507 of 507 sampled); moonwalk 6.9 vs 7.5. RTMW3D is not more consistent than MediaPipe in my adapter; its advantage is detection coverage and multi-person handling only. Conclusion: no gain from swapping the estimator; leave MediaPipe as default, the rtm3d code stays as an option. The real depth fix still needs a body-model route (GVHMR; needs the user's own SMPL-X registration) or a real human ground-truth set.
Also: rendered the full chain on a real clip -> teach/out/handoff_godan.mp4 (source video | G1, label switches general tracker <-> KungfuBot specialist; `python -m teach.handoff DUMP VIDEO SECS OUT --render`).

## Real-human multi-view benchmark (teach/mvbench.py) -- first ground truth on people
Data: CMU Panoptic 'boxes' sequence as preprocessed by ethz-vlg/mv3dpt-datasets (Hugging Face; first ~1.8 GB of the 7.7 GB archive streamed and only that sequence used; third_party/panoptic_mv; Panoptic original = research use). The CMU servers (domedb, SNU mirror) were unreachable (timeout / 502). 27 calibrated 640x360 cameras x 150 frames, one person moving boxes.
GT = 3D joints triangulated from ~15 views (DLT + RANSAC on RTMW 2D): median 15 views per joint, mean reprojection 2.1 px, 13 frames (stride 10) x 27 cameras = 351 test images. Caveat: the GT uses RTMW 2D, which can favour RTMW slightly.
Score = arm bone-direction error in the robot pipeline's BODY frame (degrees, upper arm / forearm), by camera angle from the person's front [detection rate]:
 view 0-30: MP lite 17.9/24.0 [98%] | MP heavy 17.1/32.9 | RTMW3D 16.9/30.6 [100%]
 view 30-60: 17.7/17.6 | 16.4/26.0 | 18.8/41.6
 view 60-90: 18.2/13.6 | 20.1/21.8 | 25.0/61.5
 view 90-120: 19.1/18.2 | 22.8/21.6 | 37.2/77.8
 view 120-150: 23.7/27.5 [73%] | 26.8/24.1 [73%] | 38.1/60.4 [100%]
 view 150-180 (from behind): 27.0/46.7 [52%] | 26.7/25.8 [52%] | 40.2/64.4 [100%]
 ALL: MP lite 19.7/21.9 [88%] | MP heavy 20.8/25.4 | RTMW3D 29.2/56.3 [100%]
=> confirms on real people: error grows with camera angle (front 18/24 -> back 27/47 upper/forearm) and MediaPipe loses the subject in half the back views. RTMW3D (my adapter; every z sign/scale tried, best 29/52) is clearly worse than MediaPipe on arms: not adopted (consistent with the earlier robot-render and bone-length tests).
Variants on identical 304 images: MP lite 19.3/21.4, heavy 20.4/25.1, ensemble lite+heavy 18.2/21.0, HYBRID RTMW 2D x,y + MP-lite depth 16.5/19.5 (-15% / -9%), hybrid with heavy 18.2/25.1.
Added: `imitate.py --hybrid-pose` (rtm3d.extract_pose_hybrid; works end to end on Heian Godan 14 s: no fall, arms 4.2 deg; ~5x slower pose step). The chain's own error metric compares against the estimator, so it cannot show this gain; the Panoptic bench is the judge. Still open: from-behind views (27/47 deg, 52% detection) need a body-model route or a multi-view input.

## Multi-view test: how many cameras? (teach/mvk.py, Panoptic bench)
Subset of k cameras triangulated from RTMW 2D only (known calibration), scored against ground truth triangulated from the cameras NOT in the subset (held out); arm bone-direction error in the pipeline's body frame (deg upper arm / forearm; mean | p90; n trials 60-104 each, 13 frames x 8 draws):
 1 camera (hybrid RTMW2D+MP depth): 16.2 / 20.1 | p90 27.8 / 43.0
 2 cameras ~180 deg apart: 18.5 / 24.0 | p90 37 / 47 (WORSE than one camera: opposed rays give poor depth)
 2 cameras clustered (~35 deg): 11.2 / 16.6 | p90 23 / 36
 2 cameras 90 deg apart: 8.8 / 11.5 | p90 16.4 / 24.7
 3 cameras clustered: 9.2 / 11.6 | spread (120 deg): 5.7 / 7.1 | p90 8.9 / 10.9
 4 cameras clustered: 8.0 / 10.6 | spread (90 deg): 4.9 / 5.3 | p90 8.3 / 8.6
 6 cameras clustered: 7.7 / 10.2 | spread (60 deg): 3.6 / 3.8 | p90 5.6 / 6.4
=> placement matters as much as count: 3 well-spread cameras cut arm error ~3x vs one camera and remove the bad tail (p90 43 -> 11 deg); 2 cameras only help if they are ~90 deg apart; clustered cameras plateau around 8-10 deg.
Caveats: lab studio, calibrated cameras, one person, RTMW 2D both in subset and held-out GT (correlated 2D bias possible, probably small), triangulation needs synchronised frames and calibration (the user's webcam/phone rig would need a calibration step), 13 frames only.

## Multi-camera front end (teach/multicam.py, teach/calibrate_rig.py; `imitate.py --cams v1,v2,v3 --calib rig.json`)
multicam: N synchronized videos + calibration json -> RTMW 2D per camera -> per-joint DLT + RANSAC triangulation -> metric root-centred joints in a gravity-aligned canonical frame (x = subject's left, y down, z away; up from the calibration or the subject's own torso vector) in the MediaPipe-33 layout, so the existing chain (body_frame, DirIK, leg IK, trackers) runs unchanged. Single subject. 0.7-1.0 s per frame for 3 cameras on CPU (offline, not live).
End-to-end on Panoptic (cameras written out as ordinary mp4 files + calib json, scored per frame on all 150 frames against GT from 8 held-out cameras; teach/mc_test.py):
 - 3 spread cameras [8, 23, 22]: arm error 8.2 / 10.4 deg (p90 15.5 / 16.4), 150 frames; only 75% of joints available (median 2 views per joint: from these positions the person is partly out of frame/occluded in some cameras), arms complete in 95% of frames.
 - single camera, same three videos (hybrid estimator): cam 8 25.0/30.1, cam 23 12.0/20.8, cam 22 12.7/15.8 (p90 up to 36/43). Mean of the three 16.6 / 22.2.
 => ~2x better on average and ~2.5x better in the tail, less than the 5.7/7.1 of the 13-frame bench (this rig sees each joint from only 2 cameras in places; more cameras or better placement closes it).
 - an earlier run with a buggy camera pick (cameras only 31-87 deg apart, rig [0,1,2]) gave 7.1 / 8.3 deg; not a claim about spread cameras.
 - Full chain on the 5 s 3-camera clip (rig [0,1,2]): `imitate --cams ... --tracker pm`: no fall, arms 3.4 deg, tilt 16 deg; pelvis drift 2.41 m (large, not investigated).
calibrate_rig.py: checkerboard intrinsics per camera and rig extrinsics from one board image per camera (board on the floor = world, z up; flips the board frame if its z pointed into the floor). Synthetic test (teach/calib_test.py): intrinsics f 900.0 (true 900), principal point within 0.3 px; extrinsics relative rotation error <= 0.04 deg, baseline error <= 1.3 mm. NOT tested on real cameras; real rigs also need synchronized frames (offsets option exists, no auto-sync) and lens distortion is stored but not yet applied to the 2D keypoints before triangulation.

## Sensing, state estimation and balance feedback (teach/robust.py, teach/robust_bench.py)

Question: every earlier result fed the policy exact simulator state. What happens with IMU/encoder-grade sensing, latency and pushes, and does an estimator + reflex help?

Built: sensor model (200 Hz gyro/accel with white noise, turn-on bias 0.02 rad/s and bias walk, encoder noise, 10 ms latency, 3% contact-flag flips), Mahony attitude filter with bias estimation, adaptive accelerometer gain and a *kinematic tilt* correction (foot orientation through the leg encoders when the feet are planted, innovation-gated at 5 deg), contact-aided linear Kalman filter (base position, velocity, two foot positions, accelerometer bias), capture-point reflex (ankle pitch/roll, hip pitch, waist roll offsets on the policy targets). The tracker policy never sees base velocity or height; it sees attitude, gyro and joint pos/vel, which is what the filters clean up.

Findings (full log teach/out/robust_bench.log; unseen seeds 400+/500+/600+; 32 pushes per cell, so +/-3 falls is noise):
- Quiet standing, 40 s, 16 noise seeds: raw sensors (gyro integration only) fell 16/16 (median 10 s; x2 noise median 6 s). Filtered ("est") 0/16 at x1 and 0/16 at x2. Attitude error 0.3 deg tilt, velocity error 0.024 m/s rms, height 0.5 mm.
- First attempt failed: accel gain kp=2.0 let lateral sway leak into the tilt estimate, velocity error was as large as the signal (0.12 m/s). kp=0.6 -> 0.041; adding the kinematic tilt -> 0.020. The kinematic tilt alone, ungated, made pushes worse (a rocking foot is not flat); the 5 deg gate fixed it.
- Ablation at 500 N: exact attitude 0/32 falls vs estimated 15/32 (before the kinematic fix): attitude error under dynamics is the dominant sensing cost. Latency, encoder noise, joint-velocity filtering and gyro noise each moved it by only a few falls.
- Pushes on a standing reference (0.1 s impulse on the pelvis, falls of 32): 500 N oracle 2, raw 14, est 2; 600 N 8/14/11; 700 N 25/16/18; 800 N 32/26/27. Estimated sensing matches exact state within noise; raw sensors lose at low force mainly through drift.
- Reflex: with EXACT state it cut 700 N falls 25 -> 10 (tuned on other seeds), at 500/600 N it was neutral to slightly worse. With the ESTIMATED state it did not help: 500 N 2 -> 11, 700 N 18 -> 15, 800 N 27 -> 25. A wider dead band did not fix it. The estimated capture point is right in sign but off by 20-30% in the first 100 ms of a push, and the reflex needs that window. Not enabled by default.
- Motion clips (kata, kata, walk, MJ moonwalk; 15 s, 3 seeds): raw falls 1/3 on three clips with no push; est 0/3 on all; with a 500 N push at 6 s est is within one run of oracle on every clip.

Not done: the PBHC specialists and the hand-off are not yet wired through the sensor layer (they need gyro, projected gravity, joint pos/vel, all of which the estimator provides); yaw is not observable and drifts (the policy tolerated 27 deg); the sensor numbers are my choices for a G1-class IMU, not measured on a real robot; no real-robot test.

## Specialist + hand-off through the sensor layer (teach/robust_handoff.py)

Reuse: teach.handoff.run / Specialist and teach.robust.Robust (a PMTracker subclass) unchanged except two optional arguments (run(tracker=, push=), Specialist.step(rb=)). With rb=None or mode=oracle the original path is bit-identical (standing hand-off: max tilt 16.5 deg both ways). In sensed modes the specialist gets gyro, gravity from the attitude filter and encoder pos/vel, with the same 200 Hz sensor stream and latency as the general tracker; a push is applied in both controllers. Full log teach/out/robust_handoff.log.

- Standing -> specialist (~7 s) -> general, 20 s, no push: oracle 0/4 falls, raw 2/4 (specialist falls at ~3 s), est 0/4, est x2 0/4.
- Push of 0.1 s at the middle of the specialist: 200 N: oracle 12/16 falls, raw 15, est 12, est x2 11; 350 N and above: all fall in every mode. The same push on the general tracker standing: 500 N, 2/32 falls. The specialist is much more brittle than the general tracker with exact state already; sensing is not what limits it.
- Real clips with hand-off, 4 noise seeds (no push): kiba oracle 0/4, est 0/4 (hold knee flexion 1.03 rad = video 1.03), est x2 2/4, raw 4/4. Heian Godan oracle 0/4, est 4/4 falls, est x2 3/4, raw 4/4. A 400 N push inside the specialist: 4/4 fall except est kiba (3/4).
- The Godan falls (19-21 s, plus one at 7.6 s inside the specialist) are the general tracker on the dynamic kata, not the hand-off: general-only with est sensing falls 4-5/8 on the same 20 s; with exact tilt (everything else still noisy) 0/8. Variants that did NOT fix it: two-foot floor-normal consistency check (3-4/8), kinematic-only correction (6-7/8), weaker accelerometer (3/8), no kinematic term (4/8). The remaining tilt error is 5-7 deg during the front stance (true tilt 13-15 deg).
- Looked for an existing estimator to replace my Mahony+KF: contact-aided InEKF (Hartley, UMich-BipedLab/Contact-Aided-Invariant-EKF; mayataka/legged_state_estimator with pybind bindings) exists only as C++ needing cmake, Eigen and Pinocchio (none installed), nothing on PyPI. Not tried.

## Making the sensed stack hold without training (estimator defaults + specialist supervisor)

Correction to the sensing section above: the "est within one run of oracle on every clip" line used 3 seeds and the old attitude filter. With 6 fresh seeds est fell 2-4/6 on shodan, moonwalk and Godan even with no push and no hand-off. Diagnosis (Godan, 17-21 s): the robot is already stumbling there (feet rocking 5-25 deg, contact flags flickering, |accelerometer| 4-13 m/s^2), so the accelerometer and the foot normals are both unreliable and a 2-4 deg tilt error is enough to tip it; exact tilt -> 0 falls.

Changes (no training, no new dependency): accelerometer weight also falls with body rotation rate (w_sigma 1.0 rad/s) and with |f|-g (f_sigma 1.5 instead of 2.5); the kinematic tilt is used only when both feet are loaded and their floor normals agree within 3 deg (the 5 deg gate against the estimate removed, it could lock out). Ablation on 8 seeds x 4 clips: falls 2/2/4/1 -> 1/0/3/0, standing 500 N pushes 4/32 -> 2/32, quiet 40 s still 0/8.

Final benchmark (logs teach/out/robust_bench.log, robust_handoff.log; clip seeds 600-607, hand-off seeds 900-917, never used for tuning):
- Clips, first 15 s, no push, falls /8: raw 6/6/4/5 (shodan/Godan/walk/moonwalk); est 0/1/0/0; oracle 0/0/0/0. With a 500 N push at 6 s: oracle 0/8, 8/8, 0/8, 8/8; est 7/8, 8/8, 1/8, 5/8. So est now stands the clips up, but a hard mid-kata push on shodan is still lost (7/8 vs oracle 0/8).
- Standing pushes /32: 500 N oracle 2, est 5, raw 14; 600 N 8/12/14; 700 N 25/17/16; 800 N 32/26/26. Reflex with estimated state: neutral to negative (as before).
- Specialist supervisor (hand back to the general tracker when ESTIMATED tilt > 22.5 deg, gyro > 2.9 rad/s or capture-point distance > 0.53 m; thresholds just above everything seen in undisturbed specialist runs): push in the middle of the specialist, falls /16, est vs est+supervisor: 200 N 12 -> 8, 350 N 16 -> 8, 500 N 16 -> 5, 650 N 16 -> 3; no false aborts on 16 clean synthetic runs; at 2x noise 13/16/16/16 -> 11/10/8/7. The specialist alone still cannot take 200 N; the supervisor works because the general tracker can.
- Real clips with hand-off (8 seeds, no push): kiba est 2/8 falls, hold knee 1.03 rad (= video 1.03); Heian Godan est 6/8, est+supervisor 5/8 (falls are the general tracker after the hold, 19-21 s). Not solved: Godan under sensing, hard pushes mid-kata.
- Signals alone cannot supervise the general tracker: in clean kata the estimated tilt reaches 22 deg and capture-point distance 0.5-0.9 m, the same as in runs that go on to fall.

## Contact-aided invariant EKF (Hartley et al.) as the attitude/velocity estimator

Reuse: RossHartley/invariant-ekf (C++, BSD-3, Eigen only: no cmake or Pinocchio needed after all) cloned into third_party/inekf_src together with Eigen 3.4 headers (24 MB + 98 MB of sources), wrapped with pybind11 (teach/cpp/inekf_py.cpp, build with teach/cpp/build.sh, module teach/_inekf). In teach/robust.py it is mode "inekf": IMU propagation at 200 Hz, contact flags from the same noisy detector, and a body-frame foot-position correction through the leg encoders; it replaces my Mahony + Kalman pair behind the same attributes. Noise parameters (gyro 0.003, accelerometer 0.5, contact 0.05, kinematic std 3 cm) were tuned on seeds 730-745; every variant around that point gave 0 clip falls, tight contact noise (0.005) was much worse (7/8 falls).

Final comparison on never-used seeds (1000+/1100+/1200+/1300+/1400+; logs teach/out/robust_bench.log, robust_handoff.log):
- Quiet stand 40 s, 16 seeds: est 0/16 (0/16 at 2x noise), inekf 0/16 (1/16 at 2x). Velocity estimate: both are as large as the signal in a quiet stand; the InEKF has worse height (2.8 mm vs 0.6 mm, it has no floor anchor) and attitude (1.0 vs 0.3 deg). On a quiet stand mine is better.
- Standing pushes /32 (500/600/700/800 N): est 3/9/18/24, inekf 3/13/21/27, oracle 2/8/25/32. No real difference.
- Clips, 15 s, no push, falls /8 on shodan/Godan/walk/moonwalk: est 0/0/0/0, inekf 0/0/0/0, raw 7/7/5/8. With a 500 N push at 6 s: est 7/8/1/4, inekf 8/8/0/2, oracle 0/8/0/8.
- Specialist inside the hand-off, push in the middle of its run, falls /16 at 200/350/500/650 N: est+supervisor 6/7/4/1, inekf+supervisor 1/6/4/0, inekf alone 12/16/16/16.
- Real clips with hand-off, 8 seeds, no push -> with a 400 N push inside the specialist: Heian Godan est+sup 6/8 -> 5/8, inekf 0/8 -> 8/8, inekf+sup 0/8 -> 2/8. Kiba est+sup 2/8 -> 3/8, inekf 4/8 -> 8/8, inekf+sup 2/8 -> 2/8. Hold knee flexion with the supervisor 0.94-1.02 rad (video 1.03/1.10): aborts shorten the hold a little.
- Verdict: the InEKF is what fixes Godan with the hand-off (est+sup 6/8 falls -> inekf+sup 0/8) and it is the best specialist-push result; it is not better than my filter on a quiet stand, standing pushes or the plain clips. The supervisor only exists in sensed modes, so oracle has no supervised counterpart here (oracle falls 8/8 on the 400 N push inside the specialist).

## Trace of the two remaining failures (kiba hand-off, mid-kata push)

1. Kiba hand-off, InEKF + supervisor, 2/8 falls. Traces: seed 1403 = the specialist collapsed 3.4 s into its hold (tilt 8.8 -> 25.6 deg in 0.2 s; estimate 22 deg, so not an estimate error; the supervisor tripped at 22.5 deg, too late); seed 1404 = general tracker fell at 54.8 s, 16.8 s after an abort. Without the supervisor the specialist collapsed in 7/16. Ablation: with sensor noise set to zero it fell 16/16 at the same instant (40.9 s), and removing ANY ONE of latency, the 4-sample encoder average, the joint-velocity low-pass, or the attitude/gyro error made it stable (0/8). Exact attitude+gyro+dq+q: 0/16. Cause: the sensing chain added ~25 ms of lag (10 ms latency + 7.5 ms averaging + low-pass) to a 50 Hz policy that was trained with none; the specialist loop has little delay margin (3 samples of latency = 15 ms made Godan worse, 3/12). Fix: use the latest delayed encoder sample instead of averaging (Robust(avg=False), now default): kiba without supervisor 4/12 -> 2/12 falls, with supervisor 1/12 -> 0/12, others unchanged. Final benchmark: kiba inekf+sup 0/8 falls, hold knee 1.03 rad (= video), Godan 0/8.
2. Mid-kata 500 N push: not one failure. Shodan: exact state falls as often as sensed (4/16 over 4 push directions each); the earlier "0/8 vs 6/8" was one forward push at one phase and is withdrawn. Walk: real sensing failure (inekf 7/16, oracle 0/16; exact attitude alone -> 0/16): the impulse reads as gravity in the accelerometer. Fix: inflate the InEKF accelerometer noise when |f| differs from g (acc_infl; noise * (1 + k * max(0, | |f|-9.81 | - 1.5))). k=1: walk push falls 6/24 -> 2/24, standing 600 N 6 -> 4/32, quiet stand at 2x noise unchanged (0/12); larger k (8) gave walk 0/24 but quiet 2x noise 6/16 falls, so k=1 was frozen.

Final numbers (logs teach/out/robust_bench.log, robust_handoff.log, seeds never used for tuning):
- Standing pushes /32 (500/600/700/800 N): oracle 2/8/25/32, est 4/4/10/20, inekf 0/4/11/21, inekf+reflex 0/4/7/14.
- Clips with a 500 N push at 6 s, falls /8 (shodan/Godan/walk/moonwalk): oracle 0/8/0/8, est 5/8/2/6, inekf 5/8/1/4, inekf+reflex 7/8/0/4. No-push clips: inekf 0/0/0/0.
- Specialist push /16 at 200/350/500/650 N: inekf alone 12/16/16/16, inekf+sup 4/4/4/0, est+sup 8/5/3/0.
- Hand-off real clips, no push -> 400 N push inside the specialist: Godan inekf+sup 0/8 -> 1/8 (est+sup 3/8 -> 5/8), kiba inekf+sup 0/8 -> 3/8 (est+sup 0/8 -> 3/8).
- Regressions: at 2x sensor noise the InEKF is worse than my filter: quiet stand 3/16 falls (est 0/16), kiba hand-off inekf x2+sup 5/8 (est x2+sup 6/8), Godan 1/8. The reflex stays neutral to negative.

## General tracker upgrade: GEAR-SONIC (frozen, no training) + RAX-lite coding agent

**Why.** The goal is a general G1 stack that runs video-derived motion with no training. NVIDIA GEAR-SONIC (`nvidia/GEAR-SONIC`, low-latency G1 variant, ONNX encoder 46 MB +
decoder 150 MB, NVIDIA Open Model License; read `third_party/gear_sonic/LICENSE` before any commercial use) is a motion-tracking foundation policy.
`teach/sonic.py` is a Python port of its C++ deploy path (NVlabs/GR00T-WholeBodyControl `g1_deploy_onnx_ref`: observation layout, IsaacLab<->URDF joint maps, kp/kd, action scale),
reusing `PMTracker`'s MuJoCo model. `teach/robust_sonic.py` runs it through the same noisy-sensor + estimator stack (`Robust._policy` is now a hook).
Self-check: it holds a stand and tracks SONIC's own shipped dance reference (9.9 s) without falling.

**Results (frozen policies, nothing trained; exact state unless stated; `teach/sonic_bench.py`, `teach/sonic_robust_bench.py`, logs in `teach/out/`):**

| Test | ProtoMotions | GEAR-SONIC |
|---|---|---|
| 8 video clips (<=20 s), falls, no push | 3/8 | 1/8 (kiba) |
| same, 500 N push at 6 s | 6/8 | 1/8 (kiba) |
| mean joint error on those clips | ~9 deg | ~6 deg |
| standing pushes, oracle, falls/32 at 500/600/700/800 N | 2/8/25/32 | 0/0/3/8 |
| standing pushes, inekf, falls/32 | 0/4/11/21 | 0/4/5/10 |
| clips through sensors (inekf), 500 N push, falls/8 (shodan/godan/walk/moonwalk) | 5/8/1/4 | 0/0/0/0 |
| clips through sensors (inekf), no push | 0/8 each | 0/8 each |
| quiet stand 40 s, 16 sensor seeds: raw / est / inekf | 15 / 0 / 0 | 15 / 0 / 0 |

The one remaining clip failure (kiba, both trackers) is the REFERENCE: it calls for knee flexion up to 2.59 rad (a full sit-down), pelvis goes below 0.2 m; SONIC tracks it to 2.6 deg until it falls.
**Delay cliff:** through the InEKF stack SONIC holds at 10 ms sensing latency and falls 6/6 on every run at 20 ms+ (`teach/sonic_latency.py`). Real G1 latency is unmeasured (see RECORD_G1_LOG.md).

**RAX-lite** (`teach/rax/`, README there): RAX (arXiv 2610.22496, github.com/robot-agent-exploration/rax, Apache-2.0) = a coding agent explores a robot through MCP tools over a frozen
whole-body controller, then compiles what worked into `controller.py:main(ctx)`; their humanoid backend is a G1 under frozen SONIC. Built on our MuJoCo SONIC: `world.py` (RaxEnv: observe/step/move_to/reach-IK,
proprioceptive only), `server.py` (MCP, verified with a real stdio client), `run_controller.py` (rehearsal gate with hidden checks), `tasks.py` (reach/bow/squat/wave), `controllers/*.py` (compiled by exploring),
`gate_all.py`. All four controllers pass with exact state and 3/3 sensor seeds through the InEKF. Exploration findings that went into the code: arm-only IK leaves 1.4 cm residual at the
reach target, waist assist 1 mm; the arm PD sags, so reach uses measure-and-correct (3 mm final error); deep squat needs knee 2.2 / hip -1.3 / ankle -0.9 / waist 0.4 (pelvis 0.54 m).

### SMPL path, arm error, and the video-clip run (2026-12-22)
- **SONIC smpl encoder mode** (`teach/smpl_adapter.py`: MediaPipe skeleton -> 24 SMPL joints, `Sonic.run_smpl`) works mechanically (no fall on the video clips; convention self-test passes at human scale: skeleton scale 1.3x takes the noise-free arm error 24 -> 15.7 deg) but is NOT robust: on real Xsens mocap (`teach/smpl_gt_test.py`, boxing 0-10 s, truth = clean skeleton) it falls at 7 s even on a clean skeleton, leg error ~40 deg, and falls within 1 s with video-like noise unless canonicalised. GMR (the existing retargeter, `third_party/gmr_work/g1_boxing.pkl`) -> SONIC g1 mode does not fall, legs 6-8 deg. SMPL mode stays experimental/unused.
- **Arm fix, no training** (`teach/arm_dirs.py`, `Sonic` defaults): (1) arm measure-and-correct: blend our reference into the policy's arm targets (0.5) and stiffen arm PD (x2.5): arm-joint tracking error 9.3 -> ~4 deg on 7 clips, no extra falls even with a 500 N push (`sonic_arms_bench.py`); on mocap torso-frame upper-arm error 22.7 -> 8.7 deg. (2) exact bone-direction arms rebuilt from the skeleton (`exact_arms`, smoothed 0.18 s; unsmoothed it toppled karate at 8.3 s).
- **Video clips, frozen SONIC, exact state** (`teach/sonic_video_run.py`, videos `teach/out/sonic_<clip>.mp4`): 6/7 clips no fall; torso-frame arm error vs the human, upper/fore: godan 6.7/6.2, moonwalk 6.2/6.0, UOF 6.0/6.1, AOC 12.9/16.4, walk 10.8/15.3, karate 14.6/17.6. kiba falls at 5.2 s (reference sits down to knee 2.6 rad).
- Metric caveats: error is vs the same MediaPipe skeleton (itself noisy); the karate dump reference was built for a different subject/front-end setup than the default pick, which caps that clip.

### Video clips through the sensed stack (noisy delayed IMU/encoders -> InEKF -> frozen SONIC, exact arms, blend 0.5 / kp x2.5), 4 sensor seeds, `teach/sonic_video_sensed.py`
Falls no push | 500 N push at 6 s; torso-frame arm error up/fore (sensed): shodan 0/4|0/4 16.6/20.5; godan 0/4|0/4 7.4/7.5; walk 0/4|0/4 11.3/15.9; moonwalk 0/4|0/4 6.2/6.4; UOF 0/4|0/4 6.3/6.9; AOC 0/4|3/4 14.3/17.8; kiba 4/4|4/4 (reference sits down). Exact-state arm error is within ~1-2 deg of the sensed one. Weak spot: AOC clip under a push.

## AOC push falls: traced and fixed (2026-12-23)

**Cause:** lag, not balance or arms. `Robust` low-passes joint velocity (`dq_alpha=0.4`), which adds about 13 ms on top of the 10 ms sensing latency. SONIC falls off a cliff between 10 and 20 ms. One-factor trace on 12 seeds (`teach/aoc_trace.py`): baseline 6/12 falls; exact joint velocity, zero latency or no filter 0/12 each; exact attitude, tilt, yaw or gyro still 5-6/12.

**Fix:** `RobustSonic` defaults to `dq_alpha=0.0`. `Robust` (ProtoMotions, specialist) keeps 0.4, because its numbers were measured there.

Falls, filter on -> off, on seeds that did not pick the fix (`teach/aoc_fix_check.py`, InEKF sensors, 500 N for 0.1 s unless noted):

| Test | Before | After |
|---|---|---|
| AOC, push +x at 6 s | 5/12 | 0/12 |
| AOC, push -y at 6 s | 3/12 | 0/12 |
| AOC, push +x at 5.5 s | 2/12 | 0/12 |
| AOC, push +x at 5 s, exact and jittered (`aoc_late.py`) | 3/44 | 3/44 |
| AOC, +x at 6 s, 2x sensor noise | 4/12 | 0/12 |
| AOC, +x at 6 s, 15 ms latency | 11/12 | 1/12 |
| AOC, +x at 6 s, 20 ms latency | 12/12 | 7/12 |
| Standing pushes 500/600/700/800 N | 0/1/8/10 of 32 | 1/0/5/8 of 32 |
| Quiet stand 40 s, 1x and 2x noise | 0/12, 0/12 | 0/12, 0/12 |

All 7 clips rerun (`sonic_video_sensed.log`; old one kept as `sonic_video_sensed_before_filter_fix.log`): AOC with push 3/4 -> 0/4, the other five still 0/4, kiba still 4/4 (infeasible reference). Arm error is slightly lower on every clip that stays up.

**Still open:** a push near 5 s on AOC still falls about 7% of the time, about 0.75 s after impact. Exact state gave 0/20 there. Arm blend 0 is worse there (5/20 vs 0/20), so keep 0.5. 20 ms latency is still not safe.

**Older SONIC sensed numbers above this section were measured with the filter on.**

## Delay compensation: predict the robot forward (2026-12-23)

`teach/predictor.py`, on by default in `RobustSonic` with the InEKF (`predict=None` turns it off). A nominal MuJoCo copy starts from the delayed estimate, replays the motor commands sent during the delay, and gives SONIC the resulting state. No training. It uses only estimated state, our own commands and the nominal model. Cost at 20 ms delay: 0.45 ms median, 1.6 ms p99 on this Mac (before the depth change; the step count is the same).

Falls without -> with the predictor (InEKF sensors; "mismatch" = random error in body mass, motor strength, joint damping, friction, plus a trunk payload). Final version, seeds not used for tuning:

| Test | Without | With |
|---|---|---|
| 6 clips, 20 ms, 10% mismatch, push and no push | 11/48 | 0/48 |
| Standing pushes 500-700 N, 20 ms, 10% mismatch (2 robots only) | 29/48 | 1/48 |
| AOC 500 N, 20 ms, 20% mismatch (`mismatch_check.py`) | 18/24 | 5/24 |
| AOC 500 N, 20 ms, 30% mismatch | 23/24 | 9/24 |
| AOC 500 N, 20 ms, assumed delay wrong by 5-10 ms | - | 1/32 |
| AOC 500 N, 20 ms, 2x noise | 7/8 | 0/8 |
| AOC push near 5 s, 10 ms, 10% mismatch | 2/40 | 0/40 |
| Quiet stand 40 s, 20 ms, 1x / 2x noise | 3/12, 5/12 | 0/12, 3/12 |
| AOC 500 N, 30/40/50/60 ms, 10% mismatch | 6/6 at 30 and 40 ms (no mismatch) | 0, 1, 2, 2 of 12 |

At 10 ms all six feasible clips stay 0/4 and 0/4, arm error is within about 0.4 deg of exact state, and the RAX-lite controllers still pass 3/3.

**Limits:** exact state falls 0/24 and 2/24 on the 20% and 30% mismatched robots, so model error is now what costs robustness: calibrate the model from real G1 logs. Quiet stand at 20 ms with 2x noise still falls 3/12. Not modelled: varying delay from step to step, actuator lag, dropped packets. Simple extrapolation (`predict="kin"`) is worse than nothing at 20 ms. The foot start depth (4 mm) stops the copy rocking on one corner; it reduces state error, but falls are not measurably different from 0.5 mm.

## Live viewer (2026-12-23)
One window for every trial: `.venv/bin/python teach/live/viewer.py` then open http://127.0.0.1:8791. Shows published motion (`teach/live/publish.py`, used by the ball task and `RobustSonic.episode`), the working agent's log and camera, rehearsals and final scores. Read-only; local to this Mac.

## RAX agent picks up the ball (2026-12-23)
A cloud coding agent (Claude Opus 5.6 by launch settings) wrote `teach/rax_pick/workspace/code/pick_ball/` from sensors only, using 30 practice episodes and 30 rehearsals. Frozen code, judge on 20 unseen layouts (seeds 900000-900019): **18/20**, 0 falls. Failures: 900002 (ball lost, rolled off), 900014 (lifted, then dropped). Simulation only, no sensor delay. Rerun: `PYTHONPATH=. .venv/bin/python -m teach.rax_pick.formal teach/rax_pick/workspace/code/pick_ball --seeds 900000 20 --out teach/out/rax_pick/formal_1 --workers 6`.
Hidden ball weight (`teach/rax_mem/`): squeeze 0.72 picks the normal ball (6/6) and failed on 700 g (0/2); 0.88 picks the normal ball 1/6 and 700 g 3/6; 0.80 is a middle setting (5/6 and 4/6).

## Arm sag: soft arms with no gravity term (2026-12-23)
Fault is in our arm layer on top of SONIC: arm kp is 14-17 (x2.5 as we run it), feed-forward torque unused, arm targets half SONIC. `teach/arm_gravity.py`, simulation, table removed, no push. Error of hand / arm joints when still:
16 poses (seeds 40000+): base 2.3 cm / 2.7 deg; gravity term alone 4.2 cm; direct targets alone 7.8 cm; BOTH 1.4 cm / 0.1 deg. 8 new poses (41000+): base 2.7 / 3.2; both 1.5 / 0.0; gravity term 20% too small 2.3 / 0.6; 40% too small 3.8 / 1.2. 0 falls in all.
So it needs an arm weight model better than about 20%; at 40% it is worse than now. The remaining 1.4 cm is not arm joint error (waist sag is the likely cause, not tested). NOT yet tested: pushes, delay, load in the hand, video imitation. Not switched on by default.

## Fast lane: ten robots at once (2026-12-23)
`teach/fast/`. Why the Mac overloaded: each robot carried its own copy of the SONIC network; one copy takes 1.8 ms alone, ten at once 17.8 ms each. Also camera pictures for every robot, and two batches running at the same time.
Now: one shared brain on the graphics chip (`brain.py`), no pictures in imagined runs (ball position given with 1 mm noise), workers kept alive, one batch at a time (lock). 10 futures: about 11 s (24 s with separate brains), 16-18x real time together.
Check against 80 saved slow futures (`check.py`, old 2 s rule): same outcome 68/80; held 43 slow, 51 fast, so the fast lane is optimistic. Final claims still need the camera path.
**Judge fault:** the 2 s hold rule passes grips that drop the ball later. Of 19 heavy-ball "successes" in one shared-learning set, 3 still held it at the end. New rule: 8 s without a break (`kept`). All earlier ball numbers in this file use the 2 s rule.
Skill as written, 8 s rule, fresh tables 7350000-14: light 15/15, heavy 0/15.
Shared learning (`learn.py`, `hive.py`): 38/60 shared vs 28/60 alone, but by the 2 s rule and two sets only; to be repeated with the 8 s rule.
Repair loop for a coding agent: `repair.py`, workspace `teach/fast/rax_ws`, fresh-table test `final.py`.
Viewer: "All robots" view; pictures are fetched one by one, so a broken stream no longer leaves it blank.

### RAX repairs of the grip (2026-12-23, 8 s rule, simulation, no sensor delay, no Kalman filter)
Version 1 (`rax_ws/version_1`): heavy ball 0/15 -> 13/15 on fresh tables 7350000-14, light 15/15; camera path (7370000+) light 9/10, heavy 9/10. But 350 g fell from 7/10 to 4/10.
Version 2 (`rax_ws/version_2`): squeeze follows the load on the outer finger joints, short hard bursts, hand rolls up to 58 deg. Practice tables 10/10 at all three weights (tuned there).
Fresh tables 7350100-07, version 1 -> version 2: 58 g 8 -> 8, 200 g 3 -> 8, 350 g 4 -> 8, 500 g 3 -> 7, 700 g 6 -> 6 of 8; total 24/40 -> 37/40. 200 g and 500 g were never shown to the agent.
Camera path 7380000-06, version 2: light 5/7, 350 g 7/7, 700 g 7/7. Version 1 also misses both light tables (7380001, 7380002), so the misses are not new.
Time per try: about 35 s writing + 55 s testing (30 runs).
RAX link: `teach/rax_pick/formal.py` runs the skill through RAX's own `runtime.py` (third_party/rax_humanoid, Apache-2.0); palm centre in `rax_pick/env.py` is RAX's too. Credit both.
Those runs had no InEKF, sensor delay or delay prediction; see the next section. Fast grip reflex is off.

### One combined robot: Kalman filter + late sensors + prediction on demand (2026-12-23)
`teach/fast/senses.py` connects `robust.py` (sensor model, InEKF) and `predictor.py` to the ball robot; chosen with `G1_SENSES` (use `auto:4`; unset = old near-perfect senses). All sensors 20 ms late; camera delay and slow motors NOT modelled. Skill = `rax_ws/version_2`, 8 s rule, tables 7350000-07 and 7350100-07, five weights.
| senses | ball kept | fell, 700 N pushes (no ball, table away) |
|---|---|---|
| old: small noise, no delay | 77/80 | - |
| raw: gyro only, late | 0/40 (all fell) | - |
| kf: InEKF only | 78/80 | 7/24 |
| full: InEKF + prediction always | 69/80 | 0/24 |
| legs: arms not predicted | 71/80 | 1/8 |
| **auto: InEKF, prediction only when body speed > 0.4 m/s** | **78/80** | **0/24** |
Camera path with `auto:4`, tables 7380000-06: light 6/7, 350 g 6/7, 700 g 6/7 (all three misses on table 7380002); old senses 19/21.
Why constant prediction costs balls is not known; leaving the arms out did not fix it. Hands weigh 0.78 kg, the plain model 0.25: corrected in the filter's model. In the push test prediction sometimes comes on during start-up, before the push.
Checks: `python -m teach.fast.senses_check`, `python -m teach.fast.push_check 4`.

### Reach repair, version 3: not proven better, version 2 stays (2026-12-23)
Loop: `teach/fast/repair_reach.py` (real camera, `auto:4`), brief `rax_ws/BRIEF_REACH.md`, evidence with pictures and true positions `rax_ws/evidence_reach`. Practice tables 9/14 -> 13/14.
Causes found: (1) hand came down on a timer while about 1 cm off and knocked the ball away; (2) table 7380002: elbow winged up high, pressing down pushed the robot over 1.5 m backwards. Version 3 comes down only while centred and keeps the elbow below 24 cm.
Fresh tables 7390000-13, camera, 58/200/700 g: version 2 36/42 (13, 13, 10 of 14), version 3 38/42 (13, 13, 12 of 14); 5 gained, 3 lost: within luck. 80 grip tables with `auto:4`: version 2 78/80, version 3 76/80. Sum 114/122 for both.
Version 3 did fix table 7390013 at all three weights. It loses others, mostly the ball slipping or being missed. Saved as `rax_ws/version_3`; `rax_ws/accepted` and `skill` hold version 3 too. Use `rax_ws/version_2` as the main skill.

## Salsa from a video (teach/salsa.py)
Clip yQSNo38nWVg, sections 4-34 s ("long") and 28-36.5 s ("short"). `PYTHONPATH=. .venv/bin/python -m teach.salsa test` (about 45 s) and `... film long turn`. Nothing is trained: SONIC tracks the reference, InEKF, sensors 20 ms late.
`legs()` replaces imitate.py's leg joints (its live filter and speed cap made the steps 120 ms late and smaller); `heading()` gives the dancer's turns (0 = back to the camera).
Long section with turns, 3 noise seeds: no falls, arms 8/11 deg off, legs 10/11 deg, step match 0.75-0.79 (old legs 0.70-0.71), step size 86-90 % of his.
Weak: turning. RMS facing error 37-78 deg over two full spins; robot wanders 2-5 m (his travel across the floor is not copied). One earlier exact-state run with turns (old legs, turn direction still mirrored) fell at 19.5 s; not repeated since the fix.

## Coding agent owns the salsa (teach/salsa_agent)
`BRIEF.md` (task), `skill/dance.py` (the only file the agent edits), `judge.py` (locked score 0-100: facing 30, steps 25, sideways path 15, arms 15, legs 15), `history.jsonl`, `versions/`, `accepted/`. 6 tries + 3 rounds, about 6 minutes.
Six robots each, mean score, hand-written -> agent: practice 66.6 -> 78.5; same routine later in the video (hidden) 63.9 -> 79.5; Michael Jackson clip pDTvqS2GMVo, first 20 s (hidden) 74.1 -> 79.2. No falls. Facing error 42 -> 14, 46 -> 14, 15 -> 10 deg.
Cause: the InEKF's facing goes wrong when a foot on the floor pivots. Fix: sum the turn sensor, learn its offset from standing feet, ignore pivots; lean the feet up to 6 cm to travel sideways. The fix is general (heading() in `accepted/dance.py`), not wired into RobustSonic yet.
Open: steps/arms/legs unchanged; backward slide 1.5-4 m (practice), not scored. Film: `python -m teach.salsa_agent.film repeat 16 teach/salsa_agent/versions/baseline teach/salsa_agent/accepted out.mp4`.
Correction to the salsa section above: delay prediction IS on (RobustSonic turns it on with the InEKF).
