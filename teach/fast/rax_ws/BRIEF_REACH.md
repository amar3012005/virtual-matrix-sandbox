# RAX: repair the reach
The grip is good now. On some tables the robot never gets the ball because the REACH goes wrong: it closes on nothing, or the ball ends far away. Find out why, rewrite that section, run it at once, repeat. Start from `teach/fast/rax_ws/skill/` (same as `version_2`).

What is different from the grip rounds
- The robot uses its own camera (`perception.py` is really used now, and you may edit it) and its own late sensors (20 ms, Kalman filter). `r.observe()` therefore gives estimates, not truth.
- A run takes about 1 to 3 minutes, so think before each one.

Success is unchanged: ball more than 10 cm above the table, touched only by the hand, 8 s without a break, any weight, weight not told.

Run from `/Users/amar/Downloads/Heliostics/virtual-matrix-sandbox`, one run at a time:
- `PYTHONPATH=. .venv/bin/python -m teach.fast.repair_reach fails "what you changed and why"`: only practice tables the accepted version misses
- `PYTHONPATH=. .venv/bin/python -m teach.fast.repair_reach practice "what you changed and why"`: all practice tables, the only way a version gets accepted
- `PYTHONPATH=. G1_SENSES=auto:4 .venv/bin/python -m teach.fast.repair practice "..."`: the 30 fast grip tables without a camera. Run it once at the end: it must stay at 27 of 30 or better. CAUTION: it copies the skill over `accepted` if it scores higher, which is fine for your final version only.
The person watches live, so write notes in plain words.

Evidence, `teach/fast/rax_ws/evidence_reach/<ball>_<table>/`: `skill_log.txt` (the skill's own log), `step_*.png` (every picture the robot took), `truth.csv` (10 rows a second: where ball and hands really were, in cm, x forward and y left of where the robot started, z above the table; what touched the ball). Truth is for your diagnosis only.

Rules
- Edit only `pick.py`, `motion.py`, `perception.py` in `rax_ws/skill`. No simulator state, no special-casing of table numbers or steps.
- Do not read `teach/reflex`, `docs`, `teach/fast/final.py` or other solutions; run no other simulation. Final scoring is on tables you have not seen: fix causes, not tables.
- Look at the evidence before each change; one idea at a time.
- Stop when all practice tables but one are kept, after 8 runs, or when three runs in a row bring nothing. Honest failure is a fine result.

Reply with: the cause in two sentences, what you changed (file and section), the run history (note, kept, accepted), what still fails and why, and what you did not verify.
