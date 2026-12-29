# G1 webcam punch-defense: final plan (simulation only)

Date: 20 Dec 2026. Supersedes the "thrown object" framing in `virtual-matrix-webcam-sense-plan.md`.
Status: plan. Nothing here is built. Figures marked (est) are research estimates, not measurements.
Scope: MuJoCo G1 + MacBook webcam. You are the sparring partner; the robot only blocks or dodges. No physical robot.

## Goal
You jab or cross toward the webcam. The G1 in MuJoCo sees you through that webcam, recognises "a strike is coming", and raises its arms to block before the fist reaches it.

## Is it possible?
Yes in simulation, with two honest limits.
1. Latency: capture (50-100 ms est) + pose (15-35 ms est) + detect + sim means about 90-160 ms typical (est). A jab takes about 150-300 ms. So it only works if the detector fires on the wind-up and extension, not on arrival. Realistic usable lead is 50-150 ms (est). The block pose must be short and fast.
2. Depth: one RGB camera gives estimated, not measured, depth. Use shoulder-width scaling and wrist/hand scale growth for "coming toward me". Report depth error; do not gate on it.

## Architecture
- Process A (perception): OpenCV AVFoundation capture, MediaPipe Pose Landmarker, strike detector. Stamp every frame with `time.monotonic_ns()` at grab. Keypoints only leave this process, never frames.
- Process B (sim): `mjpython` with the MuJoCo viewer, stepping in the main thread, G1 from `mujoco_menagerie`.
- Link: `multiprocessing.shared_memory` ring buffer with sequence numbers carrying keypoints, trigger and per-stage timestamps.
- The person in the sim: a mocap capsule avatar (fist and forearm) driven by keypoints, so contact is measurable with `mj_contact`.

## Milestones (each has an exit test; a miss is a failed result)
**M0. Latency spike (1 day).** Capture + MediaPipe + timestamps + on-screen clock test. Exit: measured p95 capture-to-keypoint latency recorded. Decision: proceed only if p95 under 100 ms, otherwise tune resolution/exposure first.
**M1. Block motion, scripted.** Pelvis stays pinned (reuse `physics_g1.py`). Keyframe block poses for both arms with minimum-jerk blends. Add the left arm. Exit: from rest to block pose within 150 ms with no self-contact; check the 25 N·m shoulder limit is not saturated (unverified, measure).
**M2. Scripted attacker in sim.** Mocap fist on a scripted jab path. Exit: with no reaction the fist contacts head/torso 10/10; with the oracle trigger block succeeds at least 8/10.
**M3. Strike detector, offline.** Record your own clips, store keypoints only, label onset and fist-plane time. Rule v1: wrist speed above about 1 shoulder-width/s (tune), forward extension growth for 3 frames, elbow angle past about 150 degrees, 0.5 s hold-off. Exit on a held-out set: recall at least 0.90, precision at least 0.90, median lead at least 150 ms and p10 at least 100 ms, false triggers at most 0.05/min idle and 0.2/min ordinary motion. Thresholds fixed before the test set is touched.
**M4. Live closed loop.** Webcam keypoints drive the mocap avatar and the trigger; the G1 blocks. Exit: end-to-end capture-to-actuator p95 at most 100 ms; block success at least 0.80 of detected attacks, and at least 3x each no-perception baseline.
**M5. Hardening.** Distances 0.5/1.0/1.5 m, lighting, clothing sweeps. Report cropped-fist failures at 0.5 m as their own category.
**M6 (v2, optional). Balanced reaction.** Add a pretrained G1 balance/locomotion policy (unitree_rl_gym BSD-3 or MuJoCo Playground Apache-2.0); confirm a pretrained G1 policy exists and runs on Apple Silicon first (unverified). Feed it the block command; add fall rate as a metric.
**M7 (v2). Learned detector.** 8-12 frame window of normalised keypoints into a small TCN or GBM, ONNX export. Training data: your own recordings plus BoxingVI (licence unstated, treat as unverified) and negatives.

## Evaluation
- Attacks: jab, cross, hook. Negatives: feint, wave, reach, clap, stand still.
- Reps: 10 per attack and distance cell; lighting and clothing one-factor sweeps at 1.0 m; 60 min idle and ordinary-motion recording.
- Controls: no-perception block at fixed 1 s intervals, no-perception random-time block, and a ground-truth oracle upper bound.
- Log one JSONL line per trial: commit, config hash, seed, scenario, distance, lighting, clothing, ground-truth onset and fist-plane times, trigger, actuator time, outcome, contact, keypoint confidence.
- Replay: recorded keypoints with fixed seeds and timestep, outputs hashed. Replay tests logic, not capture latency; only live runs measure that.
- Report every missed threshold as a failure. Do not rerun until one passes, and do not loosen thresholds after seeing test results.

## Privacy
Frames stay in RAM; store keypoints and timestamps only. Raw video only behind an explicit flag, kept local and deleted after annotation. No network upload.

## Pose and depth options
- Primary: MediaPipe Pose Landmarker (Python Tasks API, `pip install mediapipe`). 33 landmarks in image coordinates and in metres with the hip midpoint as origin. Google publishes no latency figures and Apple Silicon fps is unverified, so M0 benchmarks full vs lite vs heavy. Weakness: world z is not true camera depth, so a punch straight at the camera is poorly observed; wrist accuracy on fast motion is likely weak (unverified).
- Fallback: Apple Vision `VNDetectHumanBodyPose3DRequest` (about 17 joints in metres, camera-relative). Swift/ObjC only, so it needs a bridge; macOS version and fps unverified. Switch to it if MediaPipe z is too noisy.
- Others: RTMPose/RTMO via rtmlib (2D, strong accuracy, CoreML builds exist, no published Mac fps); MoveNet (2D only). Avoid YOLO-pose (Ultralytics, AGPL-3.0) unless AGPL is acceptable.
- Depth: cheapest is shoulder-width scaling (assume about 0.40-0.45 m, needs webcam intrinsics, fragile when turned sideways) plus hand/wrist scale growth as the "coming toward me" cue. If absolute depth is needed, Depth Anything V2 Small Core ML (Apache-2.0, about 25-33 ms on M3/M1 Max per Apple's page) is relative-only and needs scaling; the metric variant's licence is unverified.
- Pose libraries give no strike logic; the detector in M3 is ours.

## Open risks
- No published benchmark for punch-toward-webcam anticipation exists that the agents found; detector numbers are design targets.
- Jab duration figures conflict across sources (150-300 ms vs about 405 ms in one snippet); measure your own.
- A photographed stopwatch can be off by about 80 ms; use it only as a rough check.
- Sim success says nothing about real-robot physics or safety.

## Next action
M0 latency spike. Decisions for you: keep the pelvis pinned for v1 (recommended), and use MediaPipe as the first pose model.
