# Virtual matrix sandbox

The simulation side of the Heliostics G1 work: the robot, its senses, the balance controller wrapper, rooms built in code, and the earlier experiments. The harness that uses it is [g1-harness](https://github.com/amar3012005/g1-harness).

Research code, simulation only. **This repository holds source and notes only.** Models, videos, recordings, run output and third-party code are not in it, so a fresh clone does not run until they are put back.

## Layout

| Folder | What |
|---|---|
| `teach/` | everything that makes the robot do things: `sonic.py` (balance controller), `robust_sonic.py`, `predictor.py` (delay), `pm_tracker.py`, pose and video imitation |
| `teach/rax_pick/`, `teach/rax/`, `teach/rax_team/`, `teach/rax_mem/` | coding-agent experiments on grasping |
| `teach/restack/` | car-part restack room |
| `teach/out/restack/explore/` | skills the agents wrote, with every version |
| `teach/fast/`, `teach/salsa_agent/`, `teach/live/`, `teach/reflex/` | parallel runs, salsa from video, live window, reflexes |
| `virtual_matrix/` | the first design: perception, scene, skills, rehearsal |
| `docs/` | research notes and the G1 blueprint page |
| `RUN_LIVE.md` | the long running log of experiments and numbers |

The files at the top level (`main.py`, `live.py`, `g1_defense.py` ...) are the earliest webcam experiments.

## Putting it back together

Python 3.12, on macOS (Apple silicon was used):

```bash
uv venv --python 3.12
```

```bash
uv pip install -r requirements.txt
```

`requirements.txt` is what the development environment had installed; a clean install from it has not been tried.

Clone or download into `third_party/`, each under its own licence:

| Folder | Source | Commit used | Needed for |
|---|---|---|---|
| `gear_sonic/` | https://huggingface.co/nvidia/GEAR-SONIC (`low_latency`) | | balance, **needed by the harness**. Weights: NVIDIA Open Model License |
| `menagerie_extra/` | https://github.com/google-deepmind/mujoco_menagerie | c78175e | robot models |
| `unitree_rl_gym/` | https://github.com/unitreerobotics/unitree_rl_gym | 276801e | walking policy |
| `rax/`, `rax_humanoid/` | https://github.com/robot-agent-exploration/rax | db744f5, 5d39d24 | agent experiments |
| `inekf_src/` | https://github.com/RossHartley/invariant-ekf, Eigen 3.4.0 | ef16e8a, 3147391 | state estimator, build with `sh teach/cpp/build.sh` |
| `twist_work/repo`, `gmr_work/GMR` | https://github.com/YanjieZe/TWIST, https://github.com/YanjieZe/GMR | 42d8c13, 25f56db | video imitation |
| `protomotions_g1/`, `pbhc_examples/`, `panoptic_mv/`, `Depth-Anything-V2/` | their projects | | imitation and vision tests |

Some code still points at a MuJoCo Menagerie checkout outside this folder (`~/SINGULANCE Proactive/mujoco_menagerie`), and at absolute paths on the development machine. Cleaning that up is on the harness [roadmap](https://github.com/amar3012005/g1-harness/blob/main/ROADMAP.md).

`models/` holds pose and depth models (MediaPipe, RTMW3D, Depth Anything V2). Videos are listed in `videos/*/SOURCES.md`; they belong to whoever made them.

See [NOTICE.md](NOTICE.md) for copied files. No licence has been chosen for this repository yet.
