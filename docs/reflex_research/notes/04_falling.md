# 04 Falling: protective falling, get-up, unified fall-and-recover (Unitree G1 focus)

Summary in plain words:
1. Fall prediction: the 410 ms lead time for SafeFall is a simulation figure on G1, not a real-robot measurement. The only real-hardware lead-time study found is on Agility's Digit (not G1): 1.04 s average lead, over 13 trials, standing only, with 4 of 8 abrupt and 3 of 6 incipient faults caught.
2. Damage reduction is large in simulation (SafeFall: peak contact force 4036 N to 1279 N, about 68%; peak joint torque 613 to 132 N m, about 78%). The only real G1 damage number found is a 22.1% peak-impulse reduction (SafeFall, Sec. IV-D). No paper reports real G1 fall-damage counts.
3. Get-up works on real G1: HumanUP reaches 78.3% from supine (manufacturer controller 41.7%) and 98.3% prone-to-supine roll, about 6 s to stand, over six real terrains.
4. Unified fall-and-recover policies on G1 now exist (FIRM, VIGOR, UniReLo, KAB, Lu et al. 2026). Their hardware evidence is small (5 to 10 trials per cell, or qualitative only) and they do not share a success metric.
5. Hand/arm bracing: SafeFall reports elbow bracing and wrist reorientation on real G1 qualitatively, with no contact sensing and no trial counts. The self-protective policy learns a triangle arm brace in sim with one real demo. No paper found has a hot/cold recruitment of neighbour joints.

---

## Sources

### 1. SafeFall: Learning Protective Control for Humanoid Robots
- Authors: Ziyu Meng et al. (Ziyu Meng, Tengyu Liu, Le Ma, Yingying Wu, Ran Song, Wei Zhang, Siyuan Huang); arXiv 2511.18509, submitted 23 Nov 2025; venue not stated
- URL: https://arxiv.org/html/2511.18509v1 (abs: https://arxiv.org/abs/2511.18509)
- **What was built:** GRU fall predictor (single layer, 64 hidden units, binary output) that triggers a protective RL policy only when a fall is judged unavoidable, with a damage-aware reward protecting the head, torso and hands.
- **On what:** Unitree G1 (29 DoF). Simulation plus real-world perturbation tests (pushes, 30 cm step-off, trip at 3 m/s; Sec. IV-D).
- **Loop speed / reaction time:** Predictor inference under 0.5 ms; predictor and policy at 50 Hz; PD at 200 Hz. Lead time 410 ms in simulation (Sec. IV-A; Table III lists 0.41 s for a related masked variant).
- **Key results:**
  - Sim, Table IV (nominal vs SafeFall): peak contact force 4036 N to 1279 N (about 68.3%); peak joint torque 613 to 132 N m (about 78.4%); peak joint reaction force 4096 to 1361 N (about 66.8%); illegal contacts on protected regions 99% to 0.7%.
  - Sim false alarm rate "well below 0.1%" (Sec. IV-A); 0.06% in Conclusion.
  - Real: "zero false positives during controlled push experiments" (Sec. IV-D), trial count not stated. Peak impulse over 100 ms 286.1 vs 367.1 for the damping baseline, a 22.1% reduction (unit text garbled in extraction, UNSURE on unit).
  - Hardware success rate not reported. Qualitative elbow bracing and wrist reorientation.
- **Read:** full text (HTML) and abstract page.
- **Open code?** None shown on the abs page.
- **Fit to the idea:** Covers fall prediction, damage-reducing fall, and hand/elbow bracing (qualitatively). Does not cover get-up, whole-body recruitment, or fast locomotion. Limits: about 280 GPU hours of training; flat or near-flat terrain only; generalisation tested on one unseen nominal policy, in sim.

### 2. Discovering Self-Protective Falling Policy for Humanoid Robot via Deep Reinforcement Learning
- Authors: not captured (only the arXiv abs was requested for other sources); arXiv 2512.01336, Dec 2025
- URL: https://arxiv.org/html/2512.01336 (abs: https://arxiv.org/abs/2512.01336v1)
- **What was built:** Large-scale deep RL (PPO plus Lipschitz-constrained policies, curriculum, regularised online adaptation) that discovers its own protective fall without hand-designed fall rules.
- **On what:** Unitree G1, 29 DoF. Simulation in Isaac Gym; one real-robot demonstration (Sec. V-E).
- **Loop speed:** Policy 50 Hz, PD 200 Hz.
- **Key results:** Learned a triangle configuration with the upper arms to brace and spread impulse; expands legs to lower centre of mass; protects head, torso, pelvis. Impact metrics (contact force, motion energy, actuation impulse) appear only in Figure 5 with no numbers in the text. Pelvis still collides in all fall modes. Real hardware: one qualitative push demonstration, no trial count or success rate. An explicit arm-bracing reward drove the arms into the ground, a hardware-risk finding (Sec. IV-B).
- **Read:** full text (HTML).
- **Open code?** Not checked.
- **Fit to the idea:** Covers protective falling with learned arm bracing. Does not cover get-up or neighbour recruitment. Hardware evidence is one demo.

### 3. Learning Getting-Up Policies for Real-World Humanoid Robots (HumanUP)
- Authors: Xialin He, Runpei Dong, Zixuan Chen, Saurabh Gupta; arXiv 2502.12152; RSS 2025 (venue from abs page)
- URL: https://arxiv.org/html/2502.12152v2 (abs: https://arxiv.org/abs/2502.12152; project page https://humanoid-getup.github.io/)
- **What was built:** Two-stage RL. Stage I discovers a getting-up or rolling motion with sparse reward and simplified collisions; Stage II tracks an 8x slowed version under strong regularisation with terrain, dynamics and posture randomisation.
- **On what:** Unitree G1, 23 DoF used (wrists disabled). Real hardware.
- **Loop speed / time:** Real get-up about 6 s vs nearly 11 s for the manufacturer controller (Sec. VI-B2).
- **Key results:**
  - Real supine get-up: 78.3% success vs 41.7% manufacturer controller (Fig. 3 caption; Sec. VI-A1).
  - Real prone roll to supine: 98.3% success; manufacturer controller cannot do it (Sec. VI-A2).
  - Sim held-out get-up: 95.34% supine, 92.10% prone; roll 94.40% (Table I).
  - Real terrains: concrete, brick, stone tiles, muddy grass, 10 degree grass slope, snow.
- **Read:** full text (HTML) and abs page.
- **Open code?** None shown on the abs or project page.
- **Fit to the idea:** Covers automatic get-up. The two-stage flow (discover a motion, then distil into a deployable tracker) is a loose match to the "promotion" idea, not a practised skill moving into a reflex layer. Does not cover fall prediction, damage reduction, or hand contact. Limits: no stairs or uneven surfaces; reward hacking seen (unnatural hand raising for balance).

### 4. Standing Tall: Sim to Real Fall Classification and Lead Time Prediction for Bipedal Robots
- Authors: Prabhakaran, Grizzle, Mungai (per search result; not checked on abs); arXiv 2506.01141, 2025
- URL: https://arxiv.org/html/2506.01141v3
- **What was built:** Online 1D CNN fall classifier, lead-time classifier and lead-time regressor, extended from the offline work to run on hardware.
- **On what:** Agility Robotics Digit (30 DoF, 20 actuated). Real hardware and simulation. Not G1.
- **Loop speed / reaction time:** Runs at 40 Hz; average runtime about 0.0045 s in sim, 0.0061 s on hardware. Response time 0.42 s in sim.
- **Key results:**
  - Sim Table I (abrupt and incipient faults, 200 tests): predicted lead 1.14 s (true 1.17 s), FPR 0.0, response 0.42 s, recovery rate 0.97.
  - Hardware (Sec. III-D2): average predicted lead 1.04 s; only 4 of 8 abrupt and 3 of 6 incipient faults detected as critical; FPR not determinable. The paper says it tested "online on the physical Digit (13 trials)" (Sec. III-C); the fault counts 8 + 6 = 14 do not match 13, so the trial count is UNSURE.
  - Nominal model FPR rose to 0.08 under omnidirectional faults; fine-tuning brought it to 0.0 and 0.003 (Table II).
  - Abstract: average lead 1.1 s, zero FPR, minimum required lead 0.2 s.
- **Read:** full text (HTML).
- **Open code?** Not checked.
- **Fit to the idea:** Covers fall prediction (how early a fall is known). Does not cover protective motion, bracing or get-up. Standing only; intermittent faults not tested directly.

### 5. The Standing Phase (earlier Digit fall prediction work)
- Authors: not captured; arXiv 2309.14546, 2023
- URL: https://arxiv.org/html/2309.14546v2
- **Read:** search result only; not opened. Offline predictor on Digit, from the 2025 paper's own description. Numbers not checked, so none are given here.
- **Fit:** Baseline for source 4 only.

### 6. UniReLo: Learning a Unified Humanoid Policy from Fall Recovery to Locomotion across Diverse Terrains
- Authors: not captured; arXiv 2606.08922, 2026
- URL: https://arxiv.org/html/2606.08922
- **What was built:** One PPO policy for fall recovery flowing into velocity-commanded walking, using three gated AMP discriminators (1-, 5-, 10-frame) blended by recovery progress, plus terrain-conditioned support guidance.
- **On what:** Unitree G1, 29 DoF; sim and hardware (indoor flat, outdoor gravel, grass, 10 and 15 degree slopes). Proprioceptive actor only, 50 Hz.
- **Key results:** No hardware success rate or trial count reported; recovery times in Fig. 11 are not given in the text. Success criterion: recovers, resumes command-following locomotion, avoids a secondary fall. Hard-gated routing failed in the real world (Fig. 10).
- **Read:** full text (HTML).
- **Fit:** Covers the unified fall-and-recover idea on G1 with locomotion continuation. Does not cover fall prediction, impact reduction or bracing. Hardware evidence qualitative only.

### 7. Unified Humanoid Fall-Safety Policy from a Few Demonstrations (FIRM)
- Authors: Zhengjie Xu, Ye Li, Kwan-yee Lin, Stella X. Yu; arXiv 2511.07407, submitted 10 Nov 2025; arXiv preprint (the 2026 ICRA listing from an earlier search is not confirmed on the abs page)
- URL: https://arxiv.org/html/2511.07407v1 (abs: https://arxiv.org/abs/2511.07407; project page https://firm2025.github.io/)
- **What was built:** One policy for fall prevention, impact mitigation and recovery; 5 sparse human videos turned into a keyframe codebook plus a diffusion memory of safe reactions, with RL.
- **On what:** 23-DoF Unitree G1; sim and real (fall recovery comparisons and payload tests).
- **Key results:**
  - Real, Table V (10 trials per cell): flat mat, G1 stock controller 10/10, HoST 1/10, FIRM 10/10. Slippery: stock 7/10, HoST 0/10, FIRM 8/10.
  - Sim, Table II: flat SR 96.29% (FIRM) vs 99.40% (HoST); uneven 93.20% vs 23.20%; wave 55.86% vs 10.20%. Time to stand 2.37 s (FIRM) on wave; 2.86 s on uneven.
  - Sim peak internal force, Table IV: FIRM 41.23 N, ablations 41.01 to 43.07 N, within the SD, so no clear impact-reduction win.
  - Real impact force not measured.
  - Table VII lists 43.87 N for the Diffusion w/o Adaptor ablation, which conflicts with 43.07 N in Table IV.
- **Read:** full text (HTML) and abs page.
- **Open code?** None shown on the abs or project page.
- **Fit:** Covers the most complete unified list (prevent, mitigate, recover) on real G1. Does not cover fall prediction lead time or explicit hand bracing. Limits: no vision or tactile sense; keyframe nearest neighbour may fail out of distribution; flat-floor demos only.

### 8. Kung Fu Athlete Bot (KAB): fall recovery and motion tracking in one policy
- Authors: not captured; arXiv 2602.13656, 2026
- URL: https://arxiv.org/html/2602.13656
- **What was built:** One policy that sums a motion-tracking reward and a recovery reward, gated by shoulder-height deviation from the reference. Fall states are gravity-randomised; no recovery reference data and no mode switch.
- **On what:** 29-DoF Unitree G1. Simulation (MuJoCo) and real hardware. Text says "On the physical Unitree G1 the policy recovers from all four fall families."
- **Loop speed / time:** Recovery time 0.692 ± 0.136 s (Table 6, "about 0.7 s"); unclear whether sim or hardware.
- **Key results:** Sim tracking Table 5: KAB 6/6 success on seven motions; baselines TWIST, GMT and SONIC 0 to 5 of 6. Hardware trial counts not stated (paper says "average three repeated trials" where a hardware baseline exists). Hardware results mostly qualitative.
- **Read:** full text (HTML), first 100k characters; the remaining 2k were not read.
- **Open code?** Not checked.
- **Fit:** The closest match found to "unified fall-and-recover with tracking" on G1, and it has a sub-second recovery figure. Limits: correction needs manual annotation of local minima (Conclusion); hardware evidence thin.

### 9. Ukemi-SafeFall: An Ukemi-inspired Injury-Aware Falling and Recovery
- Authors: not captured; arXiv 2612.08058 (ID implies December 2026)
- URL: https://arxiv.org/html/2612.08058
- **What was built:** Rolling (ukemi) falls with condition-gated rewards on tilt and head height, a 150 N peak-contact-force limit in the near-ground phase, and a diffusion motion prior.
- **On what:** MiniMotion humanoid (1.11 m, 32 kg, 23 actuated DoF), not G1. Real hardware used (kick while walking, 0.08 m obstacles, 0.6 m platform jump; Fig. 7).
- **Key results:** Sim normalised peak contact force mean 10.83 passive, 7.35 Ukemi-SafeFall, 32.1% reduction (Table VI, sim). Hardware: no trial counts or success rates; one logged fall-and-recover about 1 s (Fig. 6).
- **Read:** full text (HTML); some Table V and VI values garbled in extraction (UNSURE on exact means).
- **Fit:** Covers protective rolling and an injury metric. Not G1; no hardware damage numbers.

### 10. RecoverFormer: End-to-End Contact-Aware Recovery for Humanoid Robots
- Authors: not captured; arXiv 2604.22911, 2026
- URL: https://arxiv.org/html/2604.22911
- **What was built:** Causal transformer over a 50-step history (1 s), latent switch among 4 recovery modes, and a contact affordance head scoring 8 contact regions (walls, railings, table edges), so the arms can brace.
- **On what:** Unitree G1 in MuJoCo simulation only. No real hardware; sim-to-real is listed as future work.
- **Key results:** Open floor recovery success 100% at 50 and 100 N, 85% at 150 N, 68% at 250 to 300 N (Table I, 200 episodes per force). Walled, zero shot: 100% from 100 to 300 N (Table II). Dynamics mismatch at 150 N: nominal 93.5%, +25% mass 75.5%, 30 ms latency 89.0% (Table III). Torso tilt peaks 0.05 to 0.15 s after push; recovery about 1 to 1.5 s.
- **Read:** full text (HTML).
- **Open code?** Not checked.
- **Fit:** Covers contact-based bracing and recovery on G1, in sim. Does not cover fall prediction or hardware. Affordance head has no direct supervision.

### 11. Soft Responsive Materials Enhance Humanoid Safety
- Authors: not captured; arXiv 2601.02857, 2026
- URL: https://arxiv.org/html/2601.02857
- **What was built:** Passive soft protectors (non-Newtonian material, placement tuned by MuJoCo and FEM) plus an active mimic-based RL fall policy that orients the knees to first contact.
- **On what:** ENGINEAI PM01 (1.38 m, 42 kg, 22 actuated joints), not G1. Real hardware.
- **Key results:** Impulse peak force 86.8 kN to 25.8 kN with 6 mm material (70.0%); 12 mm gives 87.1% (to 11.2 kN). Unprotected joint failed at about 20 drops; protected joint survived more than 40. Whole-body falls: unprotected failed after 1 to 2 dynamic falls; protected completed more than 30 consecutive falls. Vanilla RL "failed to converge" (Supplementary).
- **Read:** full text (HTML).
- **Inconsistencies:** The main-text CE test (5 kg from 1 m) differs from the Supplementary (55 kg from 11 m).
- **Fit:** Strongest real-hardware damage numbers found, but the reduction is passive (material), and the robot is not G1.

### 12. VIGOR: Visual Goal-In-Context Inference for Unified Humanoid Fall Safety
- Authors: Osher Azulay, Zhengjie Xu, Andrew Scheffer, Stella X. Yu; arXiv 2602.16511, Feb 2026; IEEE RA-L (accepted, per abs page)
- URL: https://arxiv.org/html/2602.16511 (abs: https://arxiv.org/abs/2602.16511; project page https://vigor2026.github.io/)
- **What was built:** Vision-conditioned unified fall safety (stand-up, fall recovery, protective upper-body contact) via teacher-student distillation.
- **On what:** Unitree G1 (23 DoF) with head-mounted RealSense depth at 30 Hz; proprioception 500 Hz; policy 50 Hz. Real hardware; zero-shot claimed (no real fine-tuning).
- **Key results:** Real: 5 trials per setting; success results only in the Fig. 9 bar chart, not in text. Sim Table VI: peak contact force 2.0 kN (VIGOR), 3.3 kN blind student, 1.8 kN teacher; re-fall rate 7.3% VIGOR vs 22.1% blind student. Unitree stock controller succeeds only on flat face-up stand-up.
- **Read:** full text (HTML) and abs page.
- **Open code?** None shown on the abs or project page.
- **Fit:** Unified fall safety with perception on real G1, the closest to the "eyes plus reflex" idea. Limits: 5 trials per setting, no real impact numbers, teacher-student gap.

### 13. Lu et al.: single policy for walking, running and fall recovery
- Authors: Yidan Lu, Yichao Zhong, Liu Zhao, Wanyue Li, Peng Lu; arXiv 2605.18611, submitted 18 May 2026
- URL: https://arxiv.org/html/2605.18611 (abs: https://arxiv.org/abs/2605.18611)
- **What was built:** Extension of Adversarial Motion Priors with a state-dependent gate that routes training transitions to a recovery discriminator or a velocity-conditioned locomotion discriminator. A single frozen ONNX policy runs at 50 Hz.
- **On what:** Unitree G1; hardware experiments on prone and supine falls and walk-to-run transitions.
- **Key results:** Gate threshold is fixed on projected gravity: recovery discriminator active when body tilt exceeds about 37 degrees (|g_z+1| > 0.6). No hardware success rates were found on the abs page; the full text was not opened.
- **Read:** abstract page only.
- **Open code?** None shown.
- **Fit:** The tilt-gated switch is a simple fall-detector analogue to the reflex layer. Does not cover prediction, impact reduction or bracing.

### 14. Learning a Unified Control Policy for Safe Falling (classic origin)
- Authors: Visak C. V. Kumar, Sehoon Ha, C. Karen Liu; arXiv 1703.02905, March 2017 (v2 April 2017); arXiv preprint
- URL: https://arxiv.org/abs/1703.02905 (ar5iv: https://ar5iv.labs.arxiv.org/html/1703.02905)
- **What was built:** RL policy that chooses the sequence of body-part contacts (feet, then hands, and so on) to minimise maximal impulse during a fall.
- **On what:** Abstract mentions humanoids only; the abs page does not say whether the experiments were sim or hardware. Not verified in the full text.
- **Key result:** Reward "comparable to, and sometimes higher than" dynamic programming, with a "50 to 400 times of speed gain during online execution" (abs).
- **Read:** abstract page only.
- **Fit:** Origin of the learned contact-sequence idea (hands as brace). No G1 relevance. Real-hardware status UNSURE.

### 15. Reactive humanoid multi-contact (learned stability model for hand placement)
- Authors not captured; arXiv 2610.00823, 2026
- **Read:** search result only. The 89% impulse-resilience gain seen in a search summary is not verified and is not used here.
- **Fit:** Hand-contact selection for low-stability states; worth a full read.

### 16. Other search-result-only leads (not opened, no numbers used)
- ReLoco, arXiv 2611.23916: unified locomotion and get-up, on the Tiangong 3.0 (not G1). Numbers not verified.
- AHC, arXiv 2511.06371: adversarial priors plus distillation; real G1 result per search summary, not opened.
- X-Loco, arXiv 2603.03733: distils three specialists into one vision-based G1 policy; not opened.
- D-Reflex (2022): hand placement on a wall to prevent falls, in sim on TALOS; not opened.
- Robot Crash Course, arXiv 2511.10635: stylised soft falls with a user end-pose; not opened.
- Learning to Get Up Across Morphologies, arXiv 2512.12230: zero-shot get-up over seven kid-size MuJoCo humanoids (0.48 to 0.81 m, 2.8 to 7.9 kg). No G1 and no hardware (Conclusion: "testing of the policy on hardware is in progress"). Wolfgang leave-one-out 72 ± 21%; NUGUS 81 ± 6%; headline 86 ± 7% uses four training robots. Read: full text.

---

## What nobody seems to have done

Searched (about 10 neutral queries across two rounds): fall prediction on hardware, get-up from any state, fall damage RL, arm bracing RL, unified fall and recovery on G1, impact force learning, fast or dynamic falls (soccer, high-speed tracking). Found no paper that:
- Reports a real G1 fall-damage measurement (peak force or torque on hardware) over repeated falls with a success count. Hardware damage numbers come from other robots (PM01, MiniMotion) or from a single impulse figure on G1 (SafeFall).
- Predicts a fall on G1 with a measured real lead time and false alarm rate over many trials. Digit is the only hardware lead-time study found (13 trials).
- Uses hot/cold recruitment: a local reflex (wrist, elbow) that escalates to trunk and legs when the local response fails. Papers use one global policy or one gate.
- Measures fall-protection and fast-motion tracking together on real hardware with a shared metric. KAB combines recovery and tracking on G1, but its hardware numbers are qualitative.
- Tests sensor loss or intermittent faults during a fall. Digit excludes intermittent faults; SafeFall has no sensor-loss test.

UNSURE: this covers about 10 queries and 14 opened pages. Gaps may be in papers this search did not surface (e.g., Chinese lab preprints on G1 falls, Unitree's own work, the full texts of sources 5, 15 and 16).

## Best three to copy first

1. **SafeFall** (https://arxiv.org/html/2511.18509v1): predictor (GRU, under 0.5 ms, 410 ms sim lead) gates a damage-aware protective policy. Copy the gating (reflex only when a fall is unavoidable) and the protected-region reward. Verify on hardware before trusting the sim numbers.
2. **FIRM** (https://arxiv.org/html/2511.07407v1): one policy for prevent, mitigate and recover on real G1, built from 5 demonstrations. Copy the "few demos, then promote into one policy" pattern. Its Table V (10 trials) is the best real-G1 comparison available.
3. **HumanUP** (https://arxiv.org/html/2502.12152v2): two-stage discovery then deployable get-up on real G1 (78.3% supine, 98.3% prone roll, about 6 s). Copy the two-stage recipe for the get-up layer.

Honest note: no source shows the full loop (prediction, bracing with hands, get-up, locomotion resume) on a real G1 with a repeated trial count. Build in this order: predictor (SafeFall), protective policy (SafeFall or the self-protective policy), get-up (HumanUP), and a unified test (FIRM or KAB protocol).
