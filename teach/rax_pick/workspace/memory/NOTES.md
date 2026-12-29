# Pick up the ball: notes

Code: code/pick_ball/{perception,motion,controller}.py. Budget used: 30/30 episodes, 30/30 rehearsals.

## Method
1. See: table = biggest horizontal layer in depth; ball = blob 1-9 cm above it that fits a 2-5 cm sphere. Learn its colour.
2. Track: colour + fixed-radius sphere fit. When hidden, carry the last position with the floor/table (optical flow + depth, RANSAC).
3. Grasp from above: fingers 45 deg down on the far side, thumb on the near side, preshape 0.30.
   Align with the hand centre 22 mm above the ball centre, drop to 10-16 mm, close to 0.72 in 25 ticks, lift 17 cm.
4. Held = any finger torque > 0.15 Nm. Otherwise open, stand, look again, retry.

## Facts learned
- Body tracks joints with a constant error (up to 0.27 rad at the wrist, 5 cm at the hand): integrate measured error per joint.
  Do it on our own IK (g1_fk is ~0.07 ms). Integrating against g1_ik output ran away.
- Observing costs no robot time. Positions sway 2-3 mm std when still, several cm while the arm/waist moves.
- Full fist (1.0) squeezes the ball out sideways; 0.72 holds. Sideways window is about +-5 mm.
- Side grasp (palm inward): thumb knocks the ball away, hand cannot get low enough. Abandoned.
- Thumb tip touches the table at about +13 mm hand-centre height. Servoing in contact slides the hand 1-3 cm off the ball.
- Closing with the hand still at +24 mm grips the upper half and loses the ball.
- Sphere fit on 200 visible pixels is still within 1 mm; the carried position can be 10 mm off. Trust any accepted fit.
- Reopening after a poor grip rolls the ball towards the table edge: do not "regrasp", lift instead.

## Runs (S success, F failure; unattended)
- Rehearsals 1-8: S F S S S S S S | 9-16 (+scene carry): S S F S S S S S | 17-22 (+blend): S S S S S S (18 and 21 dropped the ball after the 2 s)
  | 23-26 (+yaw, regrasp): S F S S | 27-30 (+slow reopen, stuck check): S S F S. Total 26/30, across changing versions.
- Final design had no rehearsals left. Exploration episodes 27-29: S S S; then the drop-height check was added, episode 30: S.
