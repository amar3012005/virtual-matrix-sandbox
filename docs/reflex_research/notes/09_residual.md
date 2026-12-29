# 09 Residual correction layers on a frozen controller

## Five-line summary
1. Residual RL and residual-on-tracker methods are the closest existing match to the reflex idea: a small learned correction sits on top of a working controller.
2. Keeping the base frozen is common (ResMimic-style GMT + residual, SteadyTray, ResiP, RMA's phase 2), but ASAP and RobotDancing do not freeze the base the same way (ASAP freezes the delta model, RobotDancing trains end-to-end).
3. Bounds are rarely stated. Only ResiP gives a scale (0.1), RobotDancing describes quantile-based bounds without values, and most papers give no magnitude limit at all.
4. Real-robot gains are shown mostly for one or two tasks. ASAP: about 18% and 30% lower global MPJPE on the G1 (Table V). SteadyTray and ResMimic show big sim gains; their real-robot results are qualitative.
5. Nothing found reads a human-style hot/cold recruitment or a per-joint contact trigger. Residual layers correct a fixed reference; they do not switch on by body part.

## Sources

**1. Residual Policy Learning (RPL)**, Silver, Allen, Tenenbaum, Kaelbling; 2018 (arXiv v1 Dec 2018, v2 Jan 2019); arXiv:1812.06298; https://arxiv.org/abs/1812.06298
- **What was built:** A residual added to a hand-designed or MPC controller, trained with model-free deep RL.
- **On what:** Simulation only (six MuJoCo tasks per the abstract).
- **Loop speed / reaction time:** Not stated.
- **Key result:** "Consistently and substantially improves" the initial controllers. No numbers on the abstract page.
- **Read:** abstract page only.
- **Open code?** Not checked.
- **Fit to the idea:** Establishes the residual-on-controller pattern. Does not cover humanoids, reflexes, or frozen-base guarantees (not stated).

**2. RMA: Rapid Motor Adaptation for Legged Robots**, Kumar, Fu, Pathak, Malik; RSS 2021; arXiv:2107.04034; https://arxiv.org/abs/2107.04034 and https://arxiv.org/html/2107.04034v1
- **What was built:** Base policy plus an adaptation module that estimates environment extrinsics from the last 50 steps of state and action history (2-layer MLP, 3-layer 1D CNN).
- **On what:** Unitree A1 (quadruped, about 12 kg) real robot, plus simulation.
- **Loop speed:** Base policy 100 Hz; adaptation module about 10 Hz, asynchronous.
- **Key result:** Real-robot numbers averaged over 5 trials (some trials cut short for failing baselines). Stepping down 15 cm: 80% success. Payload: stock A1 controller degrades from 8 kg; RMA carries up to 12 kg. Oily patch: 90% (Sec. V-D). Sim: 73.5% for RMA vs 76.2% for oracle (Table II). Figure 2 bar values are not in the text.
- **Read:** full text (HTML v1).
- **Open code?** Not checked.
- **Fit to the idea:** This is online adaptation, not a per-joint correction. Phase 2 trains only the adaptation module, so the base is effectively frozen (Algorithm 1; the paper never says "frozen"). It has no magnitude bound because it changes the policy's input, not its output. It covers the "adapt to changing conditions" part, not fast contact reflexes.

**3. ASAP: Aligning Simulation and Real-World Physics for Learning Agile Humanoid Whole-Body Skills**, first author not verified (18 authors per arXiv listing); 2025 (Feb submit, Apr revision); arXiv:2502.01143; https://arxiv.org/html/2502.01143v1 and https://www.ri.cmu.edu/project/asap/
- **What was built:** A delta-action model (residual) trained on real-robot rollouts to close the sim-to-real gap, then used to fine-tune a motion-tracking policy in sim. The delta model is removed at deployment (Sec. III-D).
- **On what:** Unitree G1 real robot (real experiments use a 4-DoF ankle delta model trained on 100 clips), plus sim-to-sim tests.
- **Loop speed:** Not stated. The action is a target joint position to a PD controller.
- **Key result (Table V, G1):** Global MPJPE Eg-mpjpe Kick: Vanilla 61.2 vs ASAP 50.2 (about 18% lower). LeBron (OOD): 159 vs 112 (about 30% lower). Table V has no success rates, variance, or number of trials. The conclusion claims "up to 52.7% in sim-to-real", which I could not reproduce from Table V (UNSURE). Two G1s were damaged during data collection.
- **Read:** full text (HTML v1, first 100k of 110k characters; the last 10k were not read).
- **Open code?** Not checked.
- **Fit to the idea:** The base tracker is NOT frozen. The delta model is frozen while the tracker is fine-tuned. Correction is an additive joint-target offset with no stated bound (Δa is simply added; regularized by action-norm reward, weight conflicts between Table II (−0.2) and Sec. V-A (0.1)). Covers model mismatch, not fast reaction. Not a reflex.

**4. ResMimic: From General Motion Tracking to Humanoid Whole-body Loco-Manipulation via Residual Learning**, Amazon FAR and co-authors (first author not verified); 2025 (arXiv Oct); arXiv:2510.05070; https://arxiv.org/html/2510.05070v2, https://resmimic.github.io/
- **What was built:** A pretrained GMT policy plus a 29-dimensional residual policy for loco-manipulation with object interaction. Final action a = a_gmt + Δa_res.
- **On what:** Unitree G1 (29-DoF, 1.3 m) real robot, plus MuJoCo sim-to-sim.
- **Loop speed:** Not stated.
- **Key result (Table I, MuJoCo):** Mean success: Base policy 10%, from scratch 0%, finetune 7.5%, ResMimic 92.5%. Per task: Kneel 90%, Carry 100%, Squat 80%, Chair 100% (base policy: 0/0/40/0). Real G1: carries 4.5 kg box and lifts 4.5 and 5.5 kg chairs (Sec. IV-C). Real-world comparisons are qualitative (Fig. 6), with no real success rates.
- **Read:** full text (HTML v2, first part; the rest is the same paper's experiments and was not separately checked).
- **Open code?** Not checked.
- **Fit to the idea:** Whether GMT is frozen during residual training is NOT stated (UNSURE). No residual bound is described; the only control is small-gain initialization. Covers loco-manipulation only when the object is present. Not a per-body-part reflex.

**5. ResiP (Residual Policy on a frozen chunked BC model)**, 2024 (v4 Dec 2024); arXiv:2407.16677; https://arxiv.org/html/2407.16677v4
- **What was built:** A frozen diffusion-style BC base plus a closed-loop residual trained with RL, for precise assembly. Residual is added to the base action.
- **On what:** Franka Panda arm simulation (the 7-DoF arm at 10 Hz; biman-insert uses two arms at 50 Hz). Real-world tests on one task only.
- **Loop speed:** Arm 10 Hz / 50 Hz; differential IK with PD at 1 kHz.
- **Key result (Table I, success % Low/Med randomization):** one_leg: DP base 54/26 → ResiP 98/76; round_table: 12/4 → 94/77; lamp: 7/2 → 97/70; peg-in-hole (Low): 5 → 99; biman-insert (Low): 33 → 93. Real one_leg (Table II): Real+Sim 5/10 and 6/10 vs Real-only 2/10 and 3/10 (text: roughly 50–60% vs 20–30%).
- **Read:** full text (HTML v4, first 100k of 154k characters).
- **Open code?** Not checked.
- **Fit to the idea:** Base frozen: yes (Sec. V-A). Residual scale: 0.1 (Table IX), and how it is applied is not explained. This is the clearest "bounded residual" in the set, but it is manipulation, not humanoid. No contact-triggered gating.

**6. RobotDancing: Residual-Action RL for Long-Horizon Humanoid Motion Tracking**, 2025 (Sep); arXiv:2509.20717; https://arxiv.org/html/2509.20717v1
- **What was built:** Residual actions added to a reference motion's joint targets (q_tar = q_ref(t+1) + a), trained end-to-end with PPO. Residuals are applied selectively (hip/knee pitch in the SELECTIVE variant).
- **On what:** Unitree G1 real robot (dance sequences), plus H1 and H1-2 checks.
- **Loop speed:** PD at 50 Hz; policy at 50 Hz on Orin NX (TorchScript).
- **Key result (Table I, sim):** Global MPJPE 574.7 mm (NONE) → 484.7 mm (SELECTIVE), about −16%; joint MPJPE −20.5%. Real G1 (Table II): 5 of 8 dance sequences succeed (3 untested for maintenance). Real-robot tracking error not reported. No push or disturbance numbers.
- **Read:** full text (HTML v1, first 100k of its length; enough for the tables used).
- **Open code?** Not checked.
- **Fit to the idea:** No frozen base (base is end-to-end). Residual bounded by projection onto joint limits; "per-DOF quantiles" are mentioned without values. Good evidence for selective per-joint residuals (which parts are corrected), but nothing on disturbance response.

**7. SteadyTray / ReST-RL (residual on a frozen locomotion base)**, 2026 (Mar); arXiv:2603.10306; https://arxiv.org/html/2603.10306
- **What was built:** Frozen whole-body locomotion base plus a residual adapter (FiLM, action-WB, or action-JT variants) for tray stabilisation under push.
- **On what:** Unitree G1 (29 DoF) real robot; simulation in Isaac Lab.
- **Loop speed:** Not stated.
- **Key result (Table II, sim):** Command track success 47.4% → 96.9%; push robot 9.1% → 84.6%; push object 25.2% → 74.6%. Tilt halved to a quarter (push robot 0.190 → 0.043). Abstract's 74.5% disturbance figure disagrees with Table II (84.6/74.6); the text gives 74.4/73.9 (UNSURE which is right). Real-world results are qualitative (Sec. IV-D).
- **Read:** full text (HTML).
- **Open code?** Not checked.
- **Fit to the idea:** This is the best match for "frozen base + correction layer + disturbance." Base frozen: yes. Scale parameters α_base, α_residual exist but their values are not given. Adapter γ clamped to ±3. Covers push recovery on a G1 in sim; no fingers, no per-body-part recruitment.

**8. ADAPT: Analytical Disturbance-Aware Policy Training for Humanoid Locomotion**, 2026 (ID 2606); arXiv:2606.16542; https://arxiv.org/html/2606.16542
- **What was built:** An analytical whole-body disturbance observer (no F/T sensors) whose estimate is fed to the RL locomotion policy as an observation and used in reward shaping.
- **On what:** Unitree G1 real robot plus sim (MuJoCo and Pinocchio backends).
- **Loop speed:** Observer 50 Hz, policy 50 Hz; physics 200 Hz.
- **Key result:** No numeric real-robot results in the text; figures are qualitative or lateral-drift curves (3 trials per condition, 4 kg case is OOD). The paper says ADAPT drifts less, without listed values.
- **Read:** full text (HTML).
- **Open code?** Not checked.
- **Fit to the idea:** The observer does not correct torque (the test notes the output does not affect control). Stage 2 continues training the policy; freezing not stated. Covers disturbance sensing for a G1 but not correction.

**9. Disturbance-observer and learned-torque literature (search snippets only)**
- MOB-Net, arXiv:2402.11221 (learned model-uncertainty torque on top of a momentum observer, real humanoid). Snippet only; not read.
- Proprioceptive external-torque LSTM, arXiv:2309.04138 (learned uncertainty torque, real robot). Snippet only; not read.
- SEEC, arXiv:2509.21231 (model-enhanced acceleration-level residual for lower-body disturbances on Booster T1). Snippet only; not read.
- These are estimator-side residuals, not joint-command corrections. I did not verify their numbers.

## Other papers seen in search, not opened
- FAST, arXiv:2602.11929 (residual adaptation with orthogonality and KL constraints, OOD motions).
- "Beyond Kinematic Tracking", arXiv:2610.19393 (residual over a frozen tracker to keep expressive style).
- "Gated Residual Body-Hand Coordination", arXiv:2609.18763 (residual over a frozen SONIC base for teleop).
- Residual MPC, arXiv:2510.12717 (RL on MPC, MIT Humanoid hardware).
- Accelerating residual RL with uncertainty, arXiv:2506.17564; RRLfD, arXiv:2106.08050; RESPRECT, arXiv:2401.14858.
These may be worth a follow-up; they were not opened, so no numbers are claimed.

## Answers to the brief's three questions

**Which keep the base frozen?**
- Frozen: RMA (phase 2 trains only the adaptation module; the paper never says "frozen"), ResiP, SteadyTray/ReST-RL, and ASAP's delta model (the tracker is fine-tuned, not the delta model).
- Not frozen: RobotDancing (end-to-end), ADAPT (stage 2 continues training), ResMimic (GMT freezing not stated, UNSURE).

**How large may the correction be?**
- ResiP: residual scale 0.1 (Table IX), mechanism unexplained.
- SteadyTray: α_base and α_residual scales exist but values are not given; adapter gamma clamped to ±3.
- RobotDancing: projection onto joint limits, quantile bounds mentioned but not valued.
- ASAP, ResMimic: no bound stated; the only control is action-norm regularization (ASAP) or small-gain initialization (ResMimic).
- RMA: no output bound; it changes the policy's input.

**How much did it help?**
- ASAP (real G1, Table V): Global MPJPE about 18% (kick) and 30% (LeBron OOD) lower. No success rates or trial stats.
- ResMimic (sim, Table I): 10% → 92.5% success. Real: qualitative only.
- SteadyTray (sim, Table II): push robot 9.1% → 84.6%; tilt 0.190 → 0.043.
- RobotDancing (sim, Table I): joint MPJPE −20.5% with residuals on selected DOFs. Real: 5/8 dance sequences.
- ResiP (sim, Table I): one_leg 54% → 98%; real one_leg 2/10 → 5/10 (Real+Sim).
- RMA (real A1): payload 8 kg → 12 kg; 15 cm step 80%.

## What nobody seems to have done
Searches run (neutral terms, no project names): residual policy with frozen humanoid tracker; residual RL on pretrained controller for manipulation; RMA legged adaptation; ASAP and ResMimic follow-ups; disturbance observer with learned residual torque on humanoids; residual on frozen humanoid tracker hardware 2026. I found no paper that applies a bounded per-joint residual with contact-triggered, body-part-local gating (the "hot and cold" idea), and no paper that promotes a practised residual into the base. Every method either trains the residual on a fixed reference or treats the whole body equally. No humanoid paper reports a bounded residual with a stated magnitude and real-robot disturbance numbers together. (Search coverage: 6 queries plus 9 page fetches; not exhaustive.)

## Best three to copy first
1. **SteadyTray / ReST-RL** (https://arxiv.org/html/2603.10306): frozen base, zero-initialized adapter, disturbance test on G1, clear sim numbers.
2. **ASAP** (https://arxiv.org/html/2502.01143v1): learned correction trained on real rollouts, removed at deploy time, real G1 Table V. Check the 52.7% claim before citing.
3. **ResiP** (https://arxiv.org/html/2407.16677v4): frozen base with an explicit residual scale (0.1) and clean real-vs-sim numbers. Manipulation, not humanoid.

## UNSURE list
- ASAP's "up to 52.7%" sim-to-real claim: not reproduced from Table V.
- ASAP action-norm weight: −0.2 (Table II) vs 0.1 (Sec. V-A).
- SteadyTray disturbance figure: 74.5% (abstract) vs 84.6% / 74.6% (Table II) vs 74.4% / 73.9% (Sec. IV-C).
- ResMimic: whether the GMT is frozen during residual training.
- RMA: "frozen" inferred from Algorithm 1, not stated.
- Author lists for ASAP and ResMimic: first names not verified.
- All code-availability checks were not done (not asked in the brief's scope for this pass).
