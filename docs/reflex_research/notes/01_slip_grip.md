# 01 slip_grip: slip detection and automatic grip correction

## Summary
1. Tactile slip reflexes are now fast: SlipSense (2026) detects slip with a median of 20.8 ms on a Tesollo DG-5F, and Ayral et al. (2026) measure 20.4 ms onset on a tendon gripper.
2. Controller rates reported in the sources vary: 240 Hz (SlipSense), 500 Hz slip detector (FORTE), 12 Hz whole reflex loop (TactileReflex), 3.3 Hz deployed (Ayral).
3. Skin-free methods exist but are weak: "Current as Touch" (2026) uses motor current and joint state for contact feedback on Dex3 and LEAP, but has no slip module. A blind encoder-only grasp reflex (2026) is simulation-first and does not test slip.
4. Motor-current torque proxies are used (xHand, 2026) but the paper gives no accuracy numbers and no control rate.
5. No source I read performs slip detection AND grip correction from motor current or joint encoders alone on a real humanoid hand with reported success rates. This is the gap.

## Sources

### 1. SlipSense: Multimodal Tactile Learning for Low-Latency and Generalized Slip Detection
- Tong Jian et al. (Analog Devices), 2026, arXiv:2609.15910v1
- URL: https://arxiv.org/html/2609.15910 (also https://arxiv.org/pdf/2609.15910)
- **What was built:** Multimodal tactile slip detector plus re-grasp controller. Real robot: Tesollo DG-5F dexterous hand (deployment), UMI parallel gripper (training).
- **Loop speed or reaction time:** Median 20.8 ms detection (excluding inference); 76% of events detected within 23.1 ms including inference (Abstract, Sec. 5.2, Fig. 7a, App. G). Classifier at 240 Hz per frame; inference 2.3 ms within a 4.17 ms budget (Sec. 4.2, 5.2).
- **Key result:** Slip detected in 100/100 trials; object loss prevented in 95/100 (Sec. 5.3, App. H). Five failures attributed to the prevention strategy, not to missed detection.
- **Object weights:** Not reported.
- **Read:** full text (HTML).
- **Open code?** UNSURE, not checked.
- **Fit to the idea:** Covers slip detection and re-catch on a real dexterous hand, fast. Needs a 32x32 piezoresistive skin and an accelerometer. Does not cover skin-free sensing.

### 2. Reactive Slip Control in Multifingered Grasping: Hybrid Tactile Sensing and Internal-Force Optimization
- Théo Ayral, Saifeddine Aloui, Mathieu Grossard, 2026, arXiv:2602.16127v3 (rev. 21 Mar 2026)
- URL: https://arxiv.org/html/2602.16127
- **What was built:** Four-finger tendon-driven gripper, three phalanges per finger, slip detection and internal-force QP.
- **Loop speed or reaction time:** Slip onset detection 20.4 ± 6 ms; slip offset 127.2 ± 130 ms (Abstract, Sec. V-A). Deployed end-to-end response 100–400 ms; trials at 220 ms, 130 ms, ~500 ms (Sec. IV-D, V-B, Figs. 5–6). Slip detection ran at 3.3 Hz in the deployed setup; grasp-model update <5 ms, QP ~4 ms (Sec. IV-D).
- **Key result:** Onset detection 20.4 ± 6 ms (Abstract, Sec. V-A). Success rate NOT reported; only qualitative stabilisation.
- **Object weights:** Not reported. Loads: 1–5 N initial, 10–12 N perturbation (Sec. V-A); 2→6 N (Fig. 5); 10 N (Fig. 6); 20 N (Sec. V-B). Cylindrical objects.
- **Read:** full text (HTML).
- **Open code?** Not checked.
- **Fit to the idea:** Good on slip onset timing and internal-force correction. Uses piezoelectric and piezoresistive tactile layers plus a motor-current proxy for joint torque, so not skin-free. The 3.3 Hz deployed rate is a weakness.

### 3. TactileReflex: Noise-Statistics-Driven Vision-Tactile Reflex Control for Force-Sensitive Manipulation
- Ziyan Feng et al. (HKUST Guangzhou and others), 2026, arXiv:2605.23568v4
- URL: https://arxiv.org/html/2605.23568
- **What was built:** Three-channel reflex controller (anti-slip, weight-adaptive release, force protection) on a Piper parallel gripper with two MC-Tac vision-based tactile sensors on opposing fingertips (640x480).
- **Loop speed or reaction time:** Reflex loop ~12 Hz (Abstract, Sec. III-B). Anti-slip response 170–340 ms in every trial (Sec. V-A2, Exp. 2); Fig. 2 caption ~0.34 s for one trial. No separate detection latency reported.
- **Key result:** Slip detection (Phase 1) 100% TPR, 0% FPR (Sec. IV-C, V-A2). Soft-cup ablation, N=5 per config (Table V, Sec. V-B2): Sy-only 0/5; Sy+Prot 0/5; Sy+Rel 1/5; Full 5/5. Dynamic pouring (Table VI, Sec. V-C4): 9/10 with reflex (5/5 at 45 ml, 4/5 at 90 ml), 0/5 and 0/5 without.
- **Object weights:** Soft cup 3.5–5 g (Sec. I, V-A1). Hard 100 mL cup: no weight. Water 45 ml and 90 ml (Sec. V-C2), total mass not given.
- **Read:** full text (HTML).
- **Open code?** Not checked.
- **Fit to the idea:** The closest match to a "reflex layer" with explicit hot-path gating and protection channels. Vision tactile, so not skin-free. Very small trial counts (N=5) and light objects.

### 4. Current as Touch: Proprioceptive Contact Feedback for Compliant Dexterous Manipulation
- Chenyang Ma et al. (with Yunchao Yao, Zhenyu Wei, Ruogu Li, Daniel Szafir, Mingyu Ding), 2026, arXiv:2607.03529v1 (3 Jul 2026)
- URL: https://arxiv.org/html/2607.03529
- **What was built:** Learned policy using only motor current and joint states, no tactile skin. Hardware: LEAP Hand on Franka Research 3; Unitree Dex3 on Unitree G1.
- **Loop speed or reaction time:** Controller rate UNSURE. Data recording rates 30.0 / 28.6 / 27.9 Hz (Table 5, App. A.1). No reaction time.
- **Key result:** No slip module. Slip only as outcome "Slipped %" in bottle holding (Table 3). Foam-cup stacking novice grasp failure 76.7% without current vs 6.7% with (Table 1); board wiping 46.7% to 100% success (Table 2); single-card picking strict 55.8% to 76.9%, tolerant 65.4% to 90.4% over 52 trials (Table 4); bottle holding stable at 250 g 16.7% to 100% and 350 g 0% to 41.7% (Table 3).
- **Object weights:** Poured water 0, 150, 250, 350 g; bottle mass UNSURE.
- **Read:** full text (HTML).
- **Open code?** Not checked.
- **Fit to the idea:** Strongest skin-free evidence on a real Dex3 hand, and it runs on the G1 hand the brief names. Gives no slip detection time or controller rate, and it is a learned policy, not a reflex. Its numbers are proprioceptive contact feedback, not a slip reflex.

### 5. See to Reach, Feel to Grasp: Learning A Blind Grasp Reflex for Anthropomorphic Robotic Hands
- Alexander Alexiev et al. (MIT with Yonsei and SNU), 2026, arXiv:2609.31323v1 (25 Sep 2026)
- URL: https://arxiv.org/html/2609.31323
- **What was built:** Blind grasp policy from encoders only (5-step history of joint positions and measured minus commanded). Teacher privileged, distilled to student.
- **Hardware:** Robotis HX5-D20-MRT 20-DoF hand on Flexiv Rizon 4 arm (real). Headline numbers are simulation.
- **Loop speed or reaction time:** Hand policy 11.9 Hz (84 ms period); low-level 11 kHz; arm 200 Hz (Sec. IV-A). Reaction or slip time UNSURE, not reported; time-to-hold 3.9 s (Table III).
- **Key result:** Simulation, YCB (n=78): 96%; GraspXL (n=3028): 95%; dynamic grasps 92%; object pose 90% (Table II). Baseline RobustDexGrasp 98% YCB, 8% dynamic. Real world: all 29 objects grasped, no repeated trials, no rate given (Sec. IV-C).
- **Object weights:** Mass domain-randomised in sim; no real weights (UNSURE).
- **Read:** full text (HTML).
- **Open code?** Not checked.
- **Fit to the idea:** The only encoder-only reflex-like policy I found that covers regrasp and dynamic grasp. Does not test slip explicitly, is simulation-first, and the 11.9 Hz rate is slow for a reflex.

### 6. Learning Purely Tactile In-Hand Manipulation with a Torque-Controlled Hand
- Leon Sievers, Johannes Pitz, Berthold Bäuml, 2022, ICRA 2022, arXiv:2204.03698
- URL: https://arxiv.org/abs/2204.03698
- **What was built:** Purely tactile in-hand rotation on DLR Hand-II, using joint position and torque only, no cameras.
- **Loop speed:** Not stated.
- **Key result:** More than 46 full 2π cube rotations in a single run (Abstract). Slip not addressed explicitly.
- **Object weights:** Not stated.
- **Read:** abstract page only.
- **Open code?** Not checked.
- **Fit to the idea:** Shows joint-torque-only contact control on a torque-controlled hand. Not a slip reflex. Abstract read only.

### 7. Closing the Reality Gap: Zero-Shot Sim-to-Real Deployment for Dexterous Force-Based Grasping and Manipulation
- Haoyu Dong et al. (ByteDance Seed), 2025, arXiv:2601.02778 (22 Dec 2025)
- URL: https://arxiv.org/html/2601.02778v1
- **What was built:** xHand (12-DoF) sim-to-real force-based policy. Motor current mapped to a normalised torque proxy (I_norm = I_real / I_max; F ≈ α·I, Eqs. 15–17, Sec. 3.6.3).
- **Loop speed:** Not reported.
- **Key result:** In-hand rotation with full observation: average 25.1 consecutive successes (median 22.0, 10 trials), average success time 3.36 s (Table 4, Sec. 4.2). Torque estimation accuracy NOT reported.
- **Object weights:** Not reported.
- **Read:** full text (HTML).
- **Open code?** Not checked.
- **Fit to the idea:** Current-to-force proxy exists, but the system uses 600 fingertip tactile sensors, so not skin-free. No slip reflex.

### 8. Calibration-free per-finger force-feedback slip control for grasping by anthropomorphic hand with tri-axial tactile sensors
- Dickson Chiu Yu Wong, Zheng H. Zhu, 2026, Frontiers in Robotics and AI 13:1735467 (published 9 Feb 2026)
- URL: https://www.frontiersin.org/articles/10.3389/frobt.2026.1735467/full
- **What was built:** Per-finger closed-loop force-increase slip control on a Seed RH8D cable-driven hand (4 DoF used) on a KUKA iiwa 14. Tri-axial piezoresistive FTS3 fingertip sensors at 50 Hz; xy tangential force change for slip; motor current for protection.
- **Loop speed or reaction time:** Motor response time 0.02–0.30 s (Table 4, Sec. 3.5); 0.02–0.19 s across lifting speeds (Table 5, Sec. 3.6). Controller rate not reported.
- **Key result:** "Successfully stopped on all tested objects" (Sec. 3.5); no count or percentage.
- **Object weights:** Aluminium rod 380 g, sponge 41 g, water bottle 745 g (Table 1, Sec. 3.4).
- **Read:** full text (HTML), first 100,000 characters.
- **Open code?** Not checked.
- **Fit to the idea:** Closest to the brief's "tighten on slip" reflex with real weights, but needs fingertip tactile sensors. Motor current is only a safety limit.

### 9. Fast Reflexive Grasping with a Proprioceptive Teleoperation Platform
- Andrew SaLoutos et al. (with Elijah Stanger-Jones, Sangbae Kim), 2022, IROS 2022, arXiv:2208.04487
- URL: https://arxiv.org/abs/2208.04487
- **What was built:** Bimodal force sensors (3-axis force and 2D contact location) on quasi-direct-drive manipulators with a gripper; anti-slip and re-grasp reflexes.
- **Reaction time:** 150 ms to correct inaccurate grasps (Abstract).
- **Control rate, success rates, object weights:** Not found on the abstract page.
- **Read:** abstract only.
- **Fit to the idea:** Reflex timing benchmark for re-grasp. Depends on contact-location sensing.

### 10. FORTE: Tactile Force and Slip Sensing on Compliant Fingers for Delicate Manipulation
- Siqi Shang, Mingyo Seo, Yuke Zhu, Lillian Chin, 2025 (v3 Jan 2026), arXiv:2506.18960
- URL: https://arxiv.org/html/2506.18960v3
- **What was built:** Fluidic barometric tactile fingers on a Franka Panda with fin-ray fingers.
- **Slip detection time:** Below 100 ms (Abstract, Sec. IV-B, V-A). Slip detection rate 500 Hz; force estimate 100 Hz; lift control 20 Hz (Sec. III).
- **Key result:** Overall grasp success 91.9% (285/310) versus 52.6% without slip control and 60.0% on-off (Table II, Sec. V-B). Slip detection accuracy 0.93, precision 1.00, recall 0.84, F1 0.91 (Table II, Sec. V-C). Abstract says 92%.
- **Object weights:** Not stated; apple 2.27 N, jam jar 1.42 N (Sec. IV-B).
- **Read:** full text (HTML).
- **Open code?** Not checked.
- **Fit to the idea:** Strong success numbers with a fast slip loop, but a parallel-style gripper with pneumatic skin. Not skin-free.

### Also looked at, not read in full
- Ray and Engeberg 2018, human-inspired slip prevention on a prosthetic hand (PMC6035834). The page was blocked by a browser check, so no numbers were taken. Only a search snippet says it used six objects and 12 subjects.
- Nazari et al., Nature Machine Intelligence 2025 (predictive trajectory adjustment instead of grip increase). Seen only in a search snippet; not read.
- Patent family on brake-and-play-coupling slip detection (motor movement while braked). Patents, not papers; no numbers.

## What nobody seems to have done
Searches run (neutral terms only): slip detection with tactile, motor current, and sensorless; reflex controller arXiv; sensorless slip joint torque; motor-current slip without force sensor; human-inspired grasp reflex; regrasp slip encoder torque without tactile skin. Result: every fast slip reflex with reported numbers (SlipSense, Ayral, TactileReflex, FORTE, Wong) uses tactile sensing. The skin-free papers (Current as Touch, blind grasp reflex, Sievers) do not detect slip or measure time-to-correct. Gap: a real humanoid hand that detects slip and re-tightens from motor current or encoder signals alone, with a reported detection time, controller rate, success rate and object mass. This search was limited to a few queries, so treat "nobody" as "not found in this search".

## Best three to copy first
1. SlipSense (https://arxiv.org/html/2609.15910): clean timing budget (20.8 ms median, 240 Hz classifier) and a re-grasp controller on a real dexterous hand.
2. TactileReflex (https://arxiv.org/html/2605.23568): the three-channel reflex structure (anti-slip, weight-adaptive release, protection) maps onto the hot/cold idea.
3. Current as Touch (https://arxiv.org/html/2607.03529): the only real Dex3/G1 skin-free contact signal, to test whether current alone can drive the grip-correction loop.

## Notes on reading
- All numbers above were taken from the pages listed. Items marked UNSURE or "not reported" were not found on the pages read.
- Control rates are stated as each paper reports them. "Controller rate" and "classifier rate" are different things; I kept them separate.
