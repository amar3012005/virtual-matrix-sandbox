# The robot

    ./robot run skill/FILE.py [--layout 1,2,3] [--from BOOKMARK]
    ./robot judge skill/restack.py --layout 1,2,3        whole job from the start; says how many parts are right at the end

FILE.py defines `main(bot)`; what it returns is printed. Practice layouts are 1 to 6. Several layouts run at the same time (about as fast as one). The first one is shown live to people. A run takes seconds: about 5 times faster than real time. Files in `skill/` can import each other. Allowed: numpy, cv2, math, time and the bot. An episode ends when the robot falls or after 600 s.

Room axes, metres: x forward from where the robot starts, y to its left, z up. The robot starts at (0, 0) with heading 0 (radians, positive to the left): the left wall is towards +y (heading pi/2), the right wall towards -y (heading -pi/2).

## Senses
- `bot.capture(camera="front"|"down", name=None)` takes a photo with distances. Returns `dict(image, file, id)`; image is RGB, 480 rows x 640 columns. Open the file with Read to look at it yourself. `front` looks straight ahead from the head, `down` looks 48 degrees down at the hands.
- `bot.locate(shot, u, v)` gives the room position [x, y, z] of what is at pixel column u, row v (on its visible surface), or None.
- `bot.where()` gives x, y, heading of the robot on the floor (about 1 cm noise).
- `bot.sense()` gives time, hand (room position of the centre of the grip), fingers_heading, palm_tilt_deg, finger_loads (7 joints of the right hand: 3 thumb, 2 index, 2 middle; an empty hand reads below 0.1), finger_angles, closed, lean_deg and where().

## Moves
Walking works forward and by turning on the spot. It cannot step sideways or backwards; turn and walk instead.
- `bot.turn(heading)` turns on the spot.
- `bot.walk(x, y, heading, speed=0.4)` walks forward along the line through (x, y) with that heading, and stops there. It corrects small sideways errors on the way, so it needs some run-up; it runs on 3 to 4 cm after stopping.
- `bot.wait(seconds)` stands still.

Only the right hand is used. Its fingers point along a heading, level, with the palm to the left of them; the open thumb sticks out to the left near the wrist. So a thing is gripped from its right side: hand beside it, move left until it touches the palm, close.
- `bot.swing(xyz, heading, seconds)` moves all arm joints and the waist at once to a comfortable posture with the hand at xyz. The path is not straight. `planned_error` above 0.01 means the place is out of comfortable reach from here.
- `bot.reach(xyz, heading, seconds=1, tol=0.01, extra=1.5)` moves the hand in a straight line and corrects itself with the joint sensors for up to `extra` seconds more. Returns the remaining error in metres. It starts from the posture it is in, so a bad starting posture gives a bad reach.
- `bot.tuck()` puts the hand in front of the chest, turned inwards, and the left arm out of the way. Good for walking, also with a part in the hand.
- `bot.grip(close)` 0 is open, 1 a fist, up to 1.3 squeezes harder. Returns the finger loads.
- `bot.tuck(roll=1.6, level=-1)` with a part in the hand: shoulder, elbow and wrist then keep the part level by themselves, also while walking. Level it does not slide; upright it slides 3 to 4 mm each second. `level` is in degrees; a little below 0 lets it creep back into the hand. The next `reach`, `swing` or opening of the hand ends it.
- `bot.lift(up, seconds, level)` raises a held part from the chest to shoulder height, level all the way. Only with free space in front: stand back from the rack first, lift, then walk up.
- `bot.close_at(close, xyz, heading, seconds)` closes the fingers while the arm keeps the hand in place. With `grip` alone the hand drifts up to 2 cm.
- `reach`, `swing` and `tuck` also take `roll` (radians, 0 to 1.4): turns the palm upwards about the finger direction, so a held thing rests in the hand.

## Practice
- `bot.bookmark(name)` saves this moment, with everything in the room and `bot.memory` (a dict for your own notes). `--from name` starts there, for the same layouts.
- `bot.note(text)` prints a line and shows it to the people watching.

## My own memory
- `bot.remember(about, lesson, **facts)` writes a lesson in my own words, with numbers, into lasting memory. It is still there in the next run.
- `bot.recall(about)` returns every lesson I wrote about that, oldest first. Read them before trying again.

## Bending down
- `bot.bend(seconds)` bends me down and turns my chest and eyes to my right; my right arm is folded up high. It moves my hips about 12 cm back: plan the standing spot for that. `bot.rise(seconds)` stands me up again.
- `bot.reach_low(xyz, heading, seconds, tol, extra, near, below)`: hand, palm down, to a place near the floor. `near=True` keeps my posture and goes in a straight line. `extra` is the time to settle.
- `bot.walk(..., hold=True)` and `bot.turn(..., hold=True)` stop and return `lost: True` when my fingers stop feeling the part.

## Rewards and losses
- `bot.finish(step, part, at=None)` says that a small step is finished: find (with `at`, the middle of the part), stand, bend, above, down, grip, lift, rise, chest. Call `stand` after bending.
- The judge scores the step from the true physics. The skill gets nothing back: in a job I only have my own senses.
- The best try of each step counts, so trying again never costs points. Fines: knocked .5, dropped 1, fell 3.
- After a run the table shows reward and loss per step, the best score so far, and what to work on next.

## Walking and seeing
- `bot.go(x, y, heading, avoid=[(x, y, radius)], hold=False)`: I say where and which way to face; my body does the rest (turning, side steps, stepping back from a rack, a straight walk-up to a rack).
- `bot.look(name)`: one tiled picture of all I see: ahead, down, and a close-up of my right hand. Points on my own body are left out of the distance picture.
