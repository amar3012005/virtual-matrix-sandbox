# Virtual Matrix: G1 webcam sense plan (goal checkpoints)

Date: 20 Dec 2026 (IST). Status: plan, not built. Scope: simulation and MacBook webcam only. No physical robot, no flight, no weapons, no targeting.

## Goal
A Unitree G1 in MuJoCo reacts to a real object thrown in front of the MacBook webcam. The webcam is the robot's eye: the object is seen, tracked, its path predicted, and the right arm moves to meet it.

## Where we are
- G0 (partly done): physics step 1 runs. `physics_g1.py` steps with `mj_step`, the right arm is driven only by its position servos, and the pelvis is pinned.
  - Arm, gravity on: joint error 2.15 mrad RMS (4.5 mrad max), wrist error 2.8 mm, peak actuator load 10% of the 25 N·m limit, no self-contacts, no warnings.
  - Gravity off (control): joint error 0.0.
  - Free base, no balance controller: no fall, pelvis tilt 1.4° at end, 8 floor contacts (the feet on the floor).
  - Source: `physics_results/physics_step1_results.json` on the Mac.
- Not done: IK reach, standing control, webcam, detection, prediction.

## Checkpoints

**G0. Physics baseline** (partly done)
- Exit test: arm tracks a joint goal under gravity with `mj_step`; gravity-off control is exact; no arm-to-torso contact.
- Status: met for the pinned arm. Open: the joint goal is not reachable from IK yet.

**G1. Stable standing**
- Exit test: free-base G1 stands 60 s with no push and under 5° tilt.
- Needs a standing controller. Check its licence before use.

**G2. Arm control**
- Exit test: 10 of 10 reach targets within 2 cm, zero arm-to-torso contacts, no NaN warnings.
- Includes a reachability pre-check. Note: the G1 right shoulder roll has a tight range; unreachable targets diverge.

**G3. Virtual head camera**
- Exit test: a MuJoCo camera at the G1 head renders frames whose pixel positions match the known object positions (ground truth).
- This gives a test bench for perception before the webcam is used.

**G4. Webcam capture**
- Exit test: stable 30 fps for 60 s, with a calibrated intrinsic matrix and measured capture latency.

**G5. Detection and tracking**
- Exit test: 90% of frames detected on 100 labelled throws, median latency under 100 ms.
- Candidate tools (unverified, to be confirmed): Grounded-SAM-2 or SAM 2 with a detector. Ultralytics is AGPL-3.0, which matters for a commercial product.

**G6. 3D state and prediction**
- Exit test: predicted landing point within 10 cm on 20 throws.
- Depth comes from a metric depth model (for example Depth Anything 3 or Metric3D) or a known-size reference object. A webcam alone gives no scale. Depth error is logged.

**G7. Closed loop in sim**
- Exit test: the arm reaches the predicted point within 300 ms in 8 of 10 throws.
- Start with a rule-based reflex. A learned policy comes later.

**G8. Physical contact**
- Exit test: the thrown object is a simulated body with real collision. Contact in 8 of 10 trials, plus a no-perception control for comparison.

**G9. Evidence**
- Exit test: every run logs config, latency and failures, and is compared against the baseline. A logged fall is a valid result.

## Decisions needed from AMAR
1. Reflex rule first (G7), or a learned policy later?
2. Which object to throw? Default: a soft ball.
3. Are these thresholds acceptable?

## Limits to plan around
- The webcam is RGB only: scale and depth come from a model or a known object size, with error.
- Camera, detection and control latency set the reaction limit. The sim does not show this unless measured.
- The G1 may fall under impact.
- Actuators are ideal position servos (kp 500), not real motors.
- Milestone 1 is not complete (the 11 tests, docs, reach-2 pass, and the wiki correction are open).

## Next step
G1 (standing control), after the licence check. In parallel, G4 (webcam capture) can start, since it does not depend on G1.
