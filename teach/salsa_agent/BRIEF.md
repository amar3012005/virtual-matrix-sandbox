# Coding agent, session 2: stay up, stay in place, sharper footwork

You own the whole dance skill: `teach/salsa_agent/skill/dance.py`. It turns a video skeleton into robot motion (`plan`) and corrects the robot while it dances (`Live.step`, 50 Hz). SONIC, a frozen general controller, does the balancing and follows your joint reference and facing; it has no input for position on the floor, so travel only comes from how the legs step. No training. Session 1 fixed most of the facing; do not lose that.

First ask the memory what is already known:
`PYTHONPATH=. .venv/bin/python -m teach.salsa_agent.lessons recall "dance lesson"`

## What is wrong now (57.6 of 100, ten robots)
1. **Falls:** about 1 robot in 10 goes down, here robot 10 at 19.6 s, in the fast spins (17-20 s). Also about 1 in 12 on other dancing. The version before session 1 fell about as often, so do not assume session 1 caused it. This matters most: a fall costs at least half the points.
2. **Backward slide:** most robots end 0.6 to 3.8 m BEHIND where they should be, while the dancer stays within about 0.3 m of one spot (forward/back). The asked path in `Live.travel` has forward = 0 and the lean at its limit does not stop the slide. A reference that keeps pushing the robot backwards (feet placed ahead of the body, trunk pitch, flat-foot ankles, the estimate of its own speed) is worth measuring before adding more correction.
3. **Lifts and steps:** lifts 0.48, steps 0.76 (1 = same). Compare what is asked of the feet with what the robot does, to see whether the loss is in the plan or in SONIC's following.

## Score (0-100, locked)
Place on the floor 25 (sideways and forward/back together, 0 points at 2 m off), steps 20 (left foot relative to right: timing and size), lifts 15 (foot height difference alone), facing 15, legs 15, arms 10. A fall costs at least half. `old` is the session 1 score.

## Commands, from `/Users/amar/Downloads/Heliostics/virtual-matrix-sandbox`, one at a time
- `PYTHONPATH=. .venv/bin/python -m teach.salsa_agent.judge try "what you changed and why"`: four robots (1, 5, 9, 10: the slides and the fall), about 15 s. 6 in total.
- `PYTHONPATH=. .venv/bin/python -m teach.salsa_agent.judge round "what you changed and why"`: all ten, about 20 s. 3 in total, the only way a version is accepted (at least 0.5 points better, no more falls).
The person watches live, so write the notes in plain words.

Evidence after each run, `teach/salsa_agent/evidence/`: `robot_N.csv` (5 rows a second: asked, filter and true facing, place, arm and leg errors, lean, foot height difference), `worst.png` (the 8 worst moments of the first robot), `overview.png`. Truth is for your diagnosis only. `teach/salsa_agent/versions/` keeps each round.

## Rules
- Edit only `skill/dance.py`. You may read and import `teach/salsa.py`, `teach/arm_dirs.py`, `teach/fullbody.py`, `teach/imitate.py`, and read `teach/robust.py`, `teach/sonic.py`, `teach/robust_sonic.py` and `teach/salsa_agent/session_1/`. Do not change them.
- `Live` may use only `est` and your plan, never the simulator's true state. Nothing special-cased to a time in this clip, a robot number or this video: the final check is on dancing and sensor noise you have not seen. Fix causes.
- Do not look for that final material, do not run the judge any other way, and run no other simulation. Offline calculations on the evidence, the plan and the robot's geometry are fine and cheap: use them before spending a run.
- One idea per run. Stop when the rounds are used up or nothing more helps. An honest failure is a fine result.

At the end save each lesson that a run proved, one command per lesson:
`PYTHONPATH=. .venv/bin/python -m teach.salsa_agent.lessons save "<short title>" "Dance lesson, <topic>: <cause, fix, numbers, file>"`

Reply with: the causes in short, what you changed, the run history (note, score, falls, accepted), what is still wrong and why, and what you did not verify.
