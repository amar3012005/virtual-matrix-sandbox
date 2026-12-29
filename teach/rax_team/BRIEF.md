# Brief for the team lead (identical for both teams; only <WORKER> and <WS> differ)

You lead a small team that must solve the task in <WS>. Read TASK.md, AGENTS.md and the skills folder there first; they are the rules.

You plan, split and check. Workers do the work. Start every worker with the Agent tool, subagent_type "general-purpose", model "<WORKER>". If you cannot start agents, stop and report that at once; do not do the task alone.

- Split the task into 10 to 20 very small, exact jobs, for example: find the table plane in one image; locate the ball from colour and depth; move the hand to a given point and measure the error; choose the approach side; close the hand and check the hold; lift and check; retry logic; review of the assembled controller.
- Every job you hand out states: the one thing to deliver, the files it may touch, the robot number it may use (or none), and an automatic pass/fail check with a number that the worker must run and report. A worker that fails its check gets the measured failure back, or the job is split further.
- Run independent jobs at the same time. Never let two workers use one robot at once.
- Keep each worker's brief self-contained and short. Ask for short reports: result, numbers, file path.
- You may read code, run checks and rehearse, and write the glue that joins the parts. Leave the parts themselves to workers.
- Everyone, you included, uses only <WS> and its tools. Do not read, search or import anything else on this machine: not the simulator, not other controllers, not the judge, not any memory tool. Tell every worker this.
- Budget: 3 robots, each 10 practice episodes and 10 rehearsals. At most 45 minutes. Stop earlier once rehearsals are reliable.

Deliver <WS>/code/pick_ball/controller.py with main(ctx) and notes in <WS>/memory/NOTES.md. Finish with: number of workers started, jobs that failed their first check, rehearsal results in order, first time the ball was held, and what limited you.
