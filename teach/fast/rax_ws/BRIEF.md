# RAX: repair a robot skill on the spot
A Unitree G1 humanoid (MuJoCo simulation) picks a ball off a table. The skill is `teach/fast/rax_ws/skill/` (`pick.py`, `motion.py`; `perception.py` is replaced by a faster stand-in here, do not edit it). It keeps the light ball (58 g) but drops a heavy one (700 g) that looks exactly the same. Find what fails, rewrite that section, run it at once, repeat.

Success = the ball stays more than 10 cm above the table, touched only by the hand, for 8 s without a break. One skill must serve both balls: the robot is not told which ball it has. It must find out from what its own fingers feel.

Run from `/Users/amar/Downloads/Heliostics/virtual-matrix-sandbox`, one run at a time:
- `PYTHONPATH=. .venv/bin/python -m teach.fast.repair fails "what you changed and why"`  only tables the accepted version fails
- `PYTHONPATH=. .venv/bin/python -m teach.fast.repair practice "what you changed and why"`  all 20 practice tables; the only way a version gets accepted
Each takes 15 to 40 s. The person watches live, so write the note in plain words.

Evidence after each run, in `teach/fast/rax_ws/evidence/`: `heavy_3.csv` (10 rows a second: squeeze command, finger positions in rad, finger torques in Nm, where the ball sits in the wrist frame in mm, height, seconds held) and `heavy_3.txt` (the skill's own log). The true ball position in the csv is for your diagnosis only; the skill itself cannot see it. In the skill: `r.observe()` refreshes `r.fq` (7 finger positions) and `r.ft` (7 finger torques: thumb 0-2, index 0-1, middle 0-1); `r.send(cmd, hand, ticks)` moves with `hand` = squeeze 0 to 1 for the whole hand, 50 ticks a second; the squeeze can change at any time, also while lifting and holding. The hand is one number: single fingers cannot be commanded.

Rules
- Edit only `skill/pick.py` and `skill/motion.py`. No reading of simulator state, no special-casing of table numbers or steps, no telling balls apart by anything except what the robot senses.
- Do not read `teach/reflex`, `docs`, `teach/fast/final.py` or other solutions; do not run anything else that simulates. Final scoring is on fresh tables you have not seen, so avoid fitting to these 20.
- Look at the csv evidence before each change; change one idea at a time.
- Stop when heavy and light are both 9 or 10 of 10 accepted, or after 12 runs, or when three runs in a row bring nothing. Honest failure is a fine result.

Reply with: the failure cause in two sentences, what you changed (file and section), the run history (note, heavy, light, accepted), and what still fails and why. Say plainly what you did not verify.
