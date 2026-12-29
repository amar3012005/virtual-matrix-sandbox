# 14 carry_disturbed: humanoids and legged manipulators that hold or carry while disturbed

## Summary
1. Force-adaptive whole-body RL on real humanoids is now real: FALCON (G1, T1), HULK (G1), HAFO (G1) all report hardware tests with external loads or carried objects.
2. Spill-free or end-effector stabilisation while walking has direct evidence on G1 in SoFTA (acceleration of the held end-effector, not spill counts) and SteadyTray (tray with unsecured objects, success rates in sim only; real world qualitative).
3. Unknown-payload adaptation exists (HALO, identification of mass on real G1; SplitAdapter, load-aware locomotion), but mostly identifies mass rather than reflexively correcting a held object.
4. No source I opened reports spill rates, drop rates or slip-and-re-catch rates on real robots. This is the main gap. Trial counts are small (4 to 10 per task).
5. Compliance under contact on real G1 is limited: CHIP uses only unidirectional end-effector stiffness on hardware, because proprioception is not accurate enough.

## Read status
All sources below were read through the arXiv HTML version using a summarising fetch. Numbers are as extracted, not checked line by line against the page. Treat them as UNSURE until verified in the PDF. Quotes and table numbers were taken from that summary.

---

### Source 1: FALCON
- **Title:** FALCON: Learning Force-Adaptive Humanoid Loco-Manipulation. Zhang et al. (LeCAR Lab). arXiv 2505.06776 (v1 May 2025, v2 Nov 2025). Proc. L4DC 2026, PMLR v331.
- **URL:** https://arxiv.org/html/2505.06776v2 ; project https://lecar-lab.github.io/falcon-humanoid
- **What was built:** Dual-agent RL: a lower-body agent for locomotion under end-effector force, an upper-body agent tracking hand pose. Jointly trained in sim with a 3D force curriculum that respects torque limits.
- **On what:** Real: Unitree G1 and Booster T1. Sim: IsaacGym, MuJoCo.
- **Loop speed:** Not reported in the extracted text.
- **Key results:**
  - Payload transport 0 to 20 N vertical; cart pulling up to 100 N; door opening up to 40 N (Sec. 4, the force ranges). Handheld gauge peaks: cart 107.9 N, door 47.3 N (Appendix A.4).
  - Real G1 with 1.2 kg per hand: upper-body error FALCON 0.39 ± 0.08 vs M-WB-RL-Force-Curr 0.81 ± 0.11 vs Upper-PD-Force-Curr 1.81 ± 0.13 (Table 4).
  - Sim L-Force upper-body error 0.37 vs 0.60 and 0.73 (Table 1).
  - Wrist motors overheated above about 2 kg per arm at default posture (Appendix A.6).
  - No success rates, no drop or spill counts.
- **Read:** full text (HTML), via summary.
- **Open code?** Not checked.
- **Fit:** Covers force-adaptive whole-body control of the arms and legs under unknown end-effector force. Does not cover spill, slip, or a reflex layer. Explicitly limited to end-effector forces; ignores external torques and contacts on other body parts (Sec. 6).

### Source 2: HULK
- **Title:** HULK: Learning Whole-Body Forceful Loco-Manipulation for Humanoids. Dang, Flores Alvarez, Chen et al. (Univ. Michigan, UCLA, Amazon, Caltech). arXiv 2610.08970 (2026).
- **URL:** https://arxiv.org/html/2610.08970
- **What was built:** Whole-body forceful loco-manipulation with wrist-force teachers, distilled into a student for hardware. Includes a CP-CBF safety term.
- **On what:** Real Unitree G1; sim for teachers.
- **Loop speed:** 50 Hz (rollouts and observation stacks, appendix).
- **Key results:**
  - Sim: carrying 10 kg per arm; standing torso push survival up to 130 N (HULK + CP-CBF) vs 80 N (Thor, FALCON) and 50 N (AMO) (Table I).
  - Real (Table III): cart push/pull 5/6 success, max 300 kg (FALCON 3/6, max 200 kg); payload carry 4/4, max 12.25 kg (AMO 4/4); fridge carry 4/4, max 7.0 kg (AMO 2/4, max 6.0 kg); canister carry 4/4, max 6.1 kg (AMO 0/4, max 2.6 kg).
  - Thor and FALCON 0/4 on fridge carry.
- **Read:** full text (HTML), first 100k characters via summary; last 9.6k not read.
- **Open code?** Not checked.
- **Fit:** Strongest real-robot evidence for carrying heavy loads with the whole body under force. No spill or slip measure. Trial counts small (4 to 6 per task). No reflex-like hot/cold recruitment described.

### Source 3: SoFTA ("Hold My Beer")
- **Title:** Hold My Beer: Learning Gentle Humanoid Locomotion and End-Effector Stabilization Control. Li, Zhang, Xiao, Pan, Weng, He, He, Shi (CMU). arXiv 2505.24198 (v2). CoRL 2025 (PMLR v305).
- **URL:** https://arxiv.org/html/2505.24198 ; https://proceedings.mlr.press/v305/li25i.html ; project https://lecar-lab.github.io/SoFTA
- **What was built:** Two agents: upper-body agent (end-effector stabilisation) and lower-body agent (gentle locomotion), decoupled and run at different rates.
- **On what:** Real Unitree G1 (main), Booster T1 (cross-embodiment). Sim at 200 Hz.
- **Loop speed:** Upper-body 100 Hz, lower-body 50 Hz. Ablation: 33.3, 50 and 100 Hz upper-body; response time 0.598, 0.338, 0.167 s (Table 9).
- **Key results:**
  - Real end-effector mean acceleration (m/s²), Table 2: tapping default 4.67, whole-body RL 1.86, SoFTA 1.35; trajectory tracking default 4.88, WB-RL 2.95, SoFTA 1.51; turning default 5.55, WB-RL 4.21, SoFTA 1.61.
  - Tracking ablation (Table 3): Sim2Real 1.35 with EE tracking vs 2.91 without.
  - Abstract claims "2 to 5x" lower acceleration; introduction and conclusion say "50 to 80%". The paper is internally inconsistent here.
  - Payload: "almost full cup of water", bottle, cola can. Mass and fill level not given.
  - No spill, drop or success counts reported.
- **Read:** full text (HTML), via summary.
- **Open code?** Not checked.
- **Fit:** Direct evidence for end-effector stabilisation while walking (the hot hand, cold legs idea is partly present: the arm agent does the work, the legs stay gentle). It is not a reflex: no slip detection, no re-catch. Lower-body 100 Hz caused oscillation in real Stop trials.

### Source 4: SteadyTray (ReST-RL)
- **Title:** SteadyTray: Learning Object Balancing Tasks in Humanoid Tray Transport via Residual Reinforcement Learning. Huang, Wu, Atar, Zhi, Yip (UC San Diego). arXiv 2603.10306 (11 Mar 2026).
- **URL:** https://arxiv.org/html/2603.10306
- **What was built:** Residual RL adapter (student-teacher, FiLM) added to a frozen whole-body locomotion policy, so a tray with unsecured objects stays level while walking and under pushes.
- **On what:** Sim (Isaac Lab) and real Unitree G1.
- **Loop speed:** Not reported.
- **Key results:**
  - Sim success (Table II, FiLM WB): command tracking 96.9%, robot push 84.6%, object push 74.6%. Base policy 47.4, 9.1, 25.2%.
  - Projected gravity XY tilt 0.043 to 0.046 vs 0.18 base.
  - Tray mass 0.3 to 0.7 kg; sim objects 0.05 to 1.0 kg (Table V).
  - Real world: coffee cup, wine glass, surgical tools, sealed food container; recovery from kicks and object pushes shown in Fig. 9. No quantitative real metrics, no trial counts, no baseline.
  - Text and table disagree on push success (74.4 vs 84.6; 73.9 vs 74.6). UNSURE which is right.
- **Read:** full text (HTML), via summary.
- **Open code?** Not checked.
- **Fit:** Closest to "carry something while being pushed, walking" with unsecured objects. Covers whole-body compensation of a held payload. No spill count on real hardware. No reflex or slip-catch.

### Source 5: HAFO
- **Title:** HAFO: Humanoid Force-Adaptive Control for Intense External Force Interaction Environments. Dong, Xu, Feng, Wang, Zhou, Zhao, He (Tongji). arXiv 2511.20275 (v1 Nov 2025; v4 later).
- **URL:** https://arxiv.org/html/2511.20275v1
- **What was built:** Force-adaptive humanoid control using a spring-damper model of external pulling force; upper-body and lower-body policies.
- **On what:** Real Unitree G1; sim MuJoCo and Isaac Gym.
- **Loop speed:** Not stated.
- **Key results:**
  - Sim hand force 10, 30, 50 N (labels inconsistent in Table 1). Upper-body error 0.22, 0.41, 0.46 rad; FIX-lower baseline fails at higher levels.
  - Real G1 with 1 kg per hand, Table 3: one 1 kg load upper error 0.16; two 1 kg loads 0.39. Best baseline 0.28 and 0.53.
  - Rope suspension: "preliminary exploratory work"; no success rates.
  - Thrust tests: figure only.
- **Read:** full text (HTML), via summary; Table 2 text and table disagree (UNSURE).
- **Open code?** Not checked.
- **Fit:** Force-adaptive response to hand and pulling disturbances. Real loads are small (1 kg). No spill or drop measures.

### Source 6: HALO (heavy payload identification)
- **Title:** Closing Sim-to-Real Gap for Heavy-loaded Humanoid Agile Motion Skills via Differentiable Simulation. Wang, Zhang, Xie, Yu, Song, Bai, Zhu. arXiv 2603.15084 (16 Mar 2026).
- **URL:** https://arxiv.org/html/2603.15084v1
- **What was built:** Two-stage calibration of a nominal model, then identification of unknown mass and CoM from a differentiable simulator.
- **On what:** Real Unitree G1 (35 kg nominal) with 6 kg torso and 2 kg per wrist counterweights.
- **Loop speed:** Not reported.
- **Key results:**
  - Real mass identification: torso 13.83 ± 0.43 kg (two-stage) vs 12.93 ± 0.32 (one-stage); ground-truth torso mass for the loaded setting was not stated in the summary.
  - Sim: torso +5.9989 kg (truth +6.0) for HALO vs +6.0366 for CMA-ES in Setting 1.
  - Real scenario 2 success (10 trials): swallow balancing HALO 10/10, CM 5/10, WDR 0/10; kicks 10/10 vs 7/10 (side) and 5/10 (roundhouse) for CM.
  - Only one payload configuration on hardware.
- **Read:** full text (HTML), via summary.
- **Open code?** Not checked.
- **Fit:** Unknown-payload adaptation (identifies mass, not reflexes). Useful as the "unknown payload" input to a reflex layer. Does not handle held objects slipping.

### Source 7: CHIP (adaptive compliance)
- **Title:** CHIP: Adaptive Compliance for Humanoid Control through Hindsight Perturbation. Chen, Cao, Luo, Castañeda, Li, Wang, Yuan, Fan, Liu, Zhu (NVIDIA, Stanford, UT Austin). arXiv 2512.14689 (v2 Feb 2026).
- **URL:** https://arxiv.org/html/2512.14689
- **What was built:** Controller giving the humanoid adaptive end-effector compliance (1/k stiffness set per task) so it absorbs contact shocks, trained with hindsight perturbation.
- **On what:** Real Unitree G1 with head camera; sim MuJoCo.
- **Loop speed:** State estimator 50 Hz; policy rate not stated.
- **Key results:**
  - Training perturbations 0 to 40 N, 1 to 3 s.
  - Sim tracking local position error 0.02 m (CHIP) vs 0.04 (GentleHumanoid stiff) (Table I).
  - Real multi-robot grasp, 5 trials per setting: average success CHIP 0.8, no-perturbation 0.4, FALCON 0.05 (Table II). Box 35 cm: 0.8 vs 0.0 for FALCON.
  - Autonomous VLA tasks, 20 rollouts: whiteboard wipe 60%, holding and wiping 80%, box lifting with bimanual compliance 90%.
  - Real robot uses only unidirectional stiffness for end-effector compliance (no accurate wrist force sensing).
- **Read:** full text (HTML), via summary.
- **Open code?** Not checked.
- **Fit:** Compliance under contact on a real G1. Partial: it is a stiffness shaping, not a slip or spill reflex. No payload mass given for the real objects.

---

### Not opened (seen in search only)
- HAFO v4 (2511.20275v4): newer version, not checked.
- "Learning Force-Reactive Humanoid Loco-Manipulation" arXiv 2610.35862: title only.
- RAMBO (quadruped with arm, plate balancing): mentioned in a search snippet only; no numbers.
- "Manipulator as a Tail" (Chimera, arXiv 2305.01648): quadruped with 5-DoF arm, stability under strong disturbance on A1; no tray or spill numbers, not read.
- Quadruped disturbance predictive control with arm (no ID).
- SplitAdapter arXiv 2606.03297 and load-aware locomotion arXiv 2603.14308: search snippets only. SplitAdapter reports a 6 kg transport case (snippet).
- Adaptive whole-body MPC under unknown payloads arXiv 2610.12972: snippet only; 7 kg and 10 kg static lifts.

---

## What nobody seems to have done
Searched neutral terms (force-adaptive humanoid loco-manipulation; legged manipulator spill-free carrying; humanoid unknown payload adaptation; FALCON; tray transport disturbance; compliant arm impedance humanoid; quadruped arm tray payload). Across these, no real-robot study reports spill rate, drop rate, or slip-and-re-catch rate. SteadyTray reports sim success only. SoFTA reports acceleration only. Quadruped spill-free carrying appears almost absent in the results.
Also absent: a reflex-layer design where the held-object disturbance triggers a hot-part response that recruits the wrist, elbow, trunk and legs in turn. The closest is SoFTA (arm agent) and SteadyTray (whole-body residual), both fixed rather than recruited. Search was limited (about 7 queries), so this is a gap in my search, not proof.

## Best three to copy first
1. **SteadyTray** (https://arxiv.org/html/2603.10306): residual adapter over a frozen locomotion policy, with unsecured payloads and tilt metric. Copy the residual-on-frozen-policy structure. Add the spill and slip metrics it lacks.
2. **SoFTA / Hold My Beer** (https://arxiv.org/html/2505.24198): two-rate upper and lower agents; real EE-acceleration table. Copy the rate split and the acceleration metric as a spill proxy.
3. **HULK** (https://arxiv.org/html/2610.08970): 50 Hz wrist-force teacher-student, real-robot carry trials with max-load sweeps, and CBF safety. Copy the teacher-student distillation and the max-load protocol.

## Numbers gap summary for the reflex idea
- Control rates on real robots: SoFTA 100/50 Hz; HULK 50 Hz; CHIP state estimator 50 Hz; FALCON, HAFO, SteadyTray not reported.
- Payloads on real robots: 1 kg per hand (HAFO); 1.2 kg per hand (FALCON); up to 12.25 kg carry (HULK); tray 0.3 to 0.7 kg with cups and wine glass (SteadyTray); unspecified cup (SoFTA).
- Forces on real robots: FALCON 0 to 20 N vertical, cart 100 N; HULK sim pushes to 130 N, real cart 300 kg; CHIP training 0 to 40 N.
- Spill, drop, slip rates: none reported.
