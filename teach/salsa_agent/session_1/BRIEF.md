# Coding agent: make the G1 dance the salsa

You own the whole dance skill: `teach/salsa_agent/skill/dance.py`. It turns a video skeleton into robot motion (`plan`) and corrects the robot while it dances (`Live.step`, 50 Hz). Rewrite any of it. SONIC, a frozen general controller, does the balancing and follows your joint reference and facing; it has no input for position on the floor, so travel only comes from how the legs step. No training.

The starting version works but scores 66.6 of 100: the robot loses its facing in the spins and wanders sideways.

## What is known
- The robot follows its FILTER's facing closely (within a few degrees). The filter's facing is what goes wrong, mostly in the fast turns around 4-5 s, 17-20 s and 23-24 s; compare the filter and true columns in the evidence. A steer of +29 deg moved the filter 27-29 deg but the true facing only 1-14 deg.
- Suspicion, not proven: the filter assumes a foot on the floor does not move, but in a spin it pivots or slides. `est["gyro_raw"]` is the untouched turn-rate sensor (white noise 0.01 rad/s per sample, constant offset about 0.02 rad/s, slow wander); the robot stands still for the first 1.5 s.
- SONIC reads up to 10 ticks ahead in the reference.

## Score (0-100, locked)
Facing 30, steps 25 (left foot relative to right foot: timing and size), sideways path 15, arms 15, legs 15. A fall costs at least half. Six robots with different sensor noise.

## Commands, from `/Users/amar/Downloads/Heliostics/virtual-matrix-sandbox`, one at a time
- `PYTHONPATH=. .venv/bin/python -m teach.salsa_agent.judge try "what you changed and why"`: one robot, about 25 s. 6 in total. One robot is noisy; use it to catch mistakes, not to choose between close versions.
- `PYTHONPATH=. .venv/bin/python -m teach.salsa_agent.judge round "what you changed and why"`: all six, about 40 s. 3 in total, and the only way a version is accepted (at least 0.5 points better, no more falls).
The person watches live, so write the notes in plain words.

Evidence after each run, `teach/salsa_agent/evidence/`: `robot_N.csv` (5 rows a second: asked, filter and true facing, path, arm and leg errors, lean), `worst.png` (the 8 worst moments, dancer beside robot), `overview.png`. Truth is for your diagnosis only. `teach/salsa_agent/versions/` keeps each round.

## Rules
- Edit only `skill/dance.py`. You may read and import `teach/salsa.py`, `teach/arm_dirs.py`, `teach/fullbody.py`, `teach/imitate.py`, and read `teach/robust.py`, `teach/sonic.py`, `teach/robust_sonic.py`. Do not change them.
- `Live` may use only `est` and your plan, never the simulator's true state. Nothing special-cased to a time in this clip, a robot number or this video: the final check is on dancing you have not seen. Fix causes.
- Do not look for that final material, do not run the judge any other way, and run no other simulation. Small offline calculations on the evidence are fine.
- Look at the evidence before each change; one idea per run. Stop when the rounds are used up or nothing more helps. An honest failure is a fine result.

Reply with: the cause in two sentences, what you changed, the run history (note, score, accepted), what is still wrong and why, and what you did not verify.
