# 13 · football_dance: disturbance recovery during fast whole-body motion

## Summary
1. Real-robot evidence for recovering from a push or hit DURING a dynamic skill is thin. Most papers test disturbances in simulation, or do not test them at all.
2. The best real-robot numbers are a Booster T1 kick policy (66.7% kick success, no hardware push tests) and a G1 punch-evasion policy (76% safe arrivals, 2 falls in 25 punches, median recovery 0.47 s).
3. Recovery is usually handled by training with random pushes and by a constrained or residual policy that keeps the skill going. No paper I read measures how much a recovery disturbs the skill's own motion.
4. The DeepMind OP3 soccer work is the only real-robot study with a whole-game context. Its push and trip results are qualitative only.
5. Partner dance and partner contact on hardware report contact-establishment rates, not perturbation-recovery rates. That is a gap for this idea.

Method note: I ran 9 web searches and fetched 13 arXiv pages (HTML where available). Numbers below are from the fetched text. Where a fetch covered only part of a long paper, I say so. Several sources were read through a summarising fetch, not by reading the raw text, so the figures should be checked against the paper before they are quoted.

---

## Sources

### 1. Learning Agile Soccer Skills for a Bipedal Robot with Deep Reinforcement Learning
- Haarnoja et al. (first author Haarnoja, et al.), 2023, Science Robotics. URL: https://arxiv.org/abs/2304.13653 (HTML read: https://arxiv.org/html/2304.13653v2)
- **What was built:** 1v1 soccer skills (walk, turn, kick, get-up, block shots) trained in MuJoCo and deployed zero-shot on a small 20-joint humanoid.
- **On what:** Real robot: Robotis OP3 (knee-height miniature humanoid), plus simulation.
- **Loop speed or reaction time:** Policy acts at 40 Hz. Paper's "nominal" step is 25 ms, but the agent often missed it in practice (Limitations). Observation delay randomised 10 to 50 ms.
- **Key results (Table 1 and Reliability section):**
  - Real get-up time 0.93 s (s.e. 0.12 s), simulation 0.73 s, scripted baseline 2.52 s.
  - Set piece in 50 real episodes: 29 goals (58%); simulation 35/50 (70%). Mean time to first touch 4.7 s real, 4.6 s sim.
  - Training disturbance: external impulse "5 to 15 Nm", 0.05 to 0.15 s, on a random torso point every 1 to 3 s. The unit is written as Nm; probably a typo for Ns, UNSURE.
  - Without randomisation and perturbations, zero-shot transfer "would fall over with every one or two steps".
  - Real push and trip recovery: NO quantitative result. The abstract and text say "easily recover from falls when tripped" but give no numbers.
- **Read:** full text (first 100k of 142k characters; the rest was not read).
- **Open code?** Not checked.
- **Fit to the idea:** Covers the whole-body recovery and promotion side: a fall or trip is folded into the learned policy (get-up, reactive first step), and perturbations are randomised in training. It does NOT separate a hot body part from cold parts, and it has no measured push response on hardware. It is a game-level skill, not a reflex layer.

### 2. HITTER: A HumanoId Table TEnnis Robot
- Authors not confirmed from the fetch (UC Berkeley group, per search summary). 2025, arXiv (v2 read). URL: https://arxiv.org/html/2508.21043v2
- **What was built:** Whole-body table-tennis policy, with onboard tracking of the ball.
- **On what:** Real robot: Unitree G1 (29 DoF), with OptiTrack motion capture (9 cameras, 360 Hz). Plus simulation.
- **Loop speed or reaction time:** Policy 50 Hz, PD-torque conversion. Opponent's hit to robot return: 0.42 s. End-to-end latency not reported.
- **Key results:** Real hardware, 26 balls thrown: 24 returned (92.3% return, 96.2% hit). Human rally up to 106 consecutive shots. Sim: 943/1000 roll-outs succeeded (94.3%).
- **Read:** full text (partial via summarising fetch).
- **Open code?** Not checked.
- **Fit to the idea:** Real G1 doing fast whole-body motion, with balance recovery after each stroke as a training goal. It does NOT test any external push or contact on the robot. The paper says so (Sec. VI-C). It is a motion-level skill; no disturbance measurement at all.

### 3. OmniInteract: Towards Unified Whole-Body Interaction Control for Dual Humanoids
- Authors not confirmed from the fetch. 2026 arXiv (2610.26043). URL: https://arxiv.org/html/2610.26043
- **What was built:** Partner-aware residual policy on top of a frozen whole-body base (SONIC). Tasks: High-Five, Hug, Shoulder Hold, Fencing.
- **On what:** Real robot: two Unitree G1s. Plus simulation.
- **Loop speed or reaction time:** Not found in the portion read (Appendix B.2 not reached).
- **Key results (Table 3, contact establishment, not recovery):**
  - High-Five: SONIC 28.6% (4 of 14), OmniInteract 85.7%.
  - Hug: SONIC 22.7%, OmniInteract 72.7% (of 22).
  - Shoulder Hold: SONIC 11.1%, OmniInteract 77.8% (of 18).
- **Pushes on hardware:** "we apply pushes during interaction execution." No force, direction or duration given. Qualitative: the residual "restores task-relevant contacts online" (Fig. 6(a)).
- **Read:** partial full text (first 100k of 160k characters).
- **Open code?** Not checked.
- **Fit to the idea:** This is the only partner-contact, real-hardware source found. It covers contact and push during a coupled motion, and online correction of the motion. It does NOT measure disturbance size, recovery delay or recovery success. The success numbers are for reaching contact, so they do not answer the question.

### 4. Slow waltzing with REEM-C: a physical-social human-robot interaction study of robot-to-human communication
- Authors not confirmed from fetch. 2024 arXiv (v2 read). URL: https://arxiv.org/html/2408.05301v2
- **What was built:** Robot leads a box-step dance (not a waltz; the waltz is only in related work) with an upper-body admittance/impedance controller. Lower body is a standard walking controller with stabiliser.
- **On what:** Real robot: PAL REEM-C (1.65 m, 76 kg, 28 position-controlled joints, 6-axis F/T sensors at wrists and ankles). Human study.
- **Loop speed or reaction time:** Not stated in the portion read.
- **Key numbers (Sec. 6.2):** Hand displacement 5 cm, virtual wrench 1.5 N, wrench threshold ε_F 5 N and 1.5 N·m, hand-deflection stop threshold 0.15 m, gain transition 500 ms, one step per second.
- **Push recovery:** none. "The paper describes no separate push-recovery strategy." Impedance gains drop when the measured wrench is high; the robot stops dancing above a deflection threshold. This threshold was never triggered on purpose.
- **Read:** full text (partial via summarising fetch).
- **Open code?** Not checked.
- **Fit to the idea:** The clearest picture of how a partner's force is turned into a compliance change (admittance vs impedance), and of a safety stop. It does NOT cover recovery from a disturbance of the robot's own balance. The lower body is not reactive to the human's push.

### 5. Bracing for Impact: unified walking and push recovery with arms and walls (humanoid)
- Authors not confirmed from fetch. 2025 arXiv (2505.11495, v1 read). URL: https://arxiv.org/html/2505.11495v1
- **What was built:** Walking with SRB-MPC plus HLIP. When predicted velocity or angular velocity departs from the reference by more than 0.4 m/s or 0.2 rad/s, the hand is driven to a wall to brace.
- **On what:** SIMULATION ONLY (MuJoCo). Hardware is listed as future work. Robot: 20 kg, 24 DoF, CoM 0.7 m.
- **Loop speed:** SRB-MPC at ≥250 Hz. Stepping frequency rises from 3 to 5 Hz during recovery.
- **Key results:** Abstract: recovers from pushes up to 100 N for 0.2 s at walking speeds up to 0.5 m/s. 1440 simulated push tests: HLIP-only handled 16.8%, SRB-MPC-HLIP 70.6% of cases. (Text calls this a "420%" increase; it is a ratio of about 4.2x, and Fig. 4(a) caption says 225%. Conflicting, UNSURE.)
- **Whether walking is preserved after bracing:** only qualitative (Fig. 5 shows walking continues). No walking metric during or after bracing.
- **Read:** full text (partial via summarising fetch).
- **Open code?** Not checked.
- **Fit to the idea:** This is the cleanest "arm joins the recovery, trunk and legs continue" design. It matches the hot/cold idea: the arm is recruited when the base cannot fix the state. It is NOT soccer or dance, and it is not on hardware.

### 6. Learning to Improve Capture Steps for Disturbance Rejection in Humanoid Soccer
- Missura, Behnke et al. (first author Missura), 2018, RoboCup-era arXiv 1809.11072. Read via ar5iv HTML: https://ar5iv.labs.arxiv.org/html/1809.11072
- **What was built:** Learned adjustment of capture-step timing and size for lateral pushes, in the context of humanoid soccer.
- **On what:** SIMULATION (13.5 kg humanoid, physics sim). Walking on the spot.
- **Loop speed:** Not stated.
- **Key results:** Lateral push impulses ±9.0 Ns, 400 pushes per controller. Open-loop walk handled pushes up to about 3 Ns. Step-energy absorption efficiency: timing alone 21%, timing + step size 51%, + learning 68%. No real-robot numbers. Paper says the method is used only in the lateral on-the-spot setting, not in competition play.
- **Read:** full text (ar5iv HTML; summarising fetch).
- **Open code?** Not checked.
- **Fit to the idea:** The only paper that frames push recovery in soccer as a learned step response. It covers the stumble and capture-step part of the idea. It does NOT run on hardware and does not cover dance or the whole body.

### 7. Learning Agile Striker Skills for Humanoid Soccer Robots from Noisy Sensory Input (Booster T1)
- Authors not confirmed. 2025 arXiv (2512.06571 v2 read). URL: https://arxiv.org/html/2512.06571v2
- **What was built:** RL kicking policy trained with random pushes on the body and the ball, so the policy learns to recover from missed kicks and tilted postures. Distilled to a student with noisy perception.
- **On what:** Real robot: Booster T1 (1.18 m, 23 DoF, AGX Orin, ZED 2i). Plus simulation.
- **Loop speed:** Policy 50 Hz. Proprioception updated every 0.02 s; ball position at about 10 Hz. No end-to-end latency given.
- **Key results (Table III, real hardware):** 15 kicks across 5 ball positions; overall 10/15 = 66.7% success. Kick accuracy 0.94 to 0.99.
- **Pushes on hardware:** not described. Push magnitudes in training not given (only randomised force and torque inputs). Ball disturbance: random velocity in [-0.1, 0.1] m/s every 4 s.
- **Keeping recovery from breaking the kick:** Constrained RL (N-P3O) caps regularisation cost at 1.5x the walking-gait average. Ablation (Table IV): N-P3O 79.5% vs PPO 64.8% and 43.4%. UNSURE whether Table IV is sim or real.
- **Read:** full text (partial via summarising fetch).
- **Open code?** Not checked.
- **Fit to the idea:** A real robot kicking with disturbance training and a constraint that protects the motion. It does NOT measure a disturbance on hardware, and gives no recovery delay.

### 8. Locomotion-Grounded Humanoid Soccer: Task-Gated RL of a Multi-Directional Kicking Library
- Authors not confirmed. 2026 arXiv (2609.38852). URL: https://arxiv.org/html/2609.38852
- **What was built:** A command-conditioned locomotion policy trained with push randomisation, then a multi-kick skill library attached, with a task gate.
- **On what:** Unitree G1 (29 DoF), stated as all experiments. Sim-to-sim and hardware both mentioned; which setting the push test ran in is NOT stated (UNSURE).
- **Loop speed:** 50 Hz.
- **Key results:** Push recovery pass rate 100.0% for both the locomotion-only substrate and the one with the library attached (Table XI, Δ = +0.0). No push magnitude, direction, timing or recovery time.
- **Kicking during push recovery:** not tested. Kick-to-locomotion handoff is described, not push-during-kick.
- **Read:** full text (partial via summarising fetch).
- **Open code?** Not checked.
- **Fit to the idea:** Shows the skill layer sits on a locomotion layer that does push recovery, and that the skill does not remove it. This is close to "promotion" (the kick skill attached below the locomotion). It does NOT give a disturbance size or delay, and the 100% is not interpretable without the setting.

### 9. Vision-Based Punch Evasion and Rapid Stance Recovery for Humanoid Boxing Defence
- Authors not confirmed. 2026 arXiv (2612.08611). URL: https://arxiv.org/html/2612.08611
- **What was built:** End-to-end visuomotor RL policy that reads glove depth from a head camera and dodges punches, then returns to a stable stance. No reference motion.
- **On what:** Real robot: Unitree G1 (29 DoF). Plus hardware-matched simulation.
- **Loop speed:** 50 Hz on hardware. Visual delay randomised 40 to 80 ms in training. No measured hardware latency.
- **Key results (Sec. V, Table II, 25 punches on hardware):**
  - 19 safe arrivals (76%), 4 clearance failures (16%), 2 falls (8%).
  - Jabs: 11 of 14 safe. Crosses: 8 of 11 safe, 2 falls.
  - Median projected time-to-contact 0.47 s (minimum 0.37 s).
  - Recovery lag after a punch, median 0.47 s (IQR 0.25 to 0.80 s), max 3.6 s. 18 of 19 successes recovered within 3 s.
  - Hardware-matched sim 75.9% vs hardware 76.0%.
- **Impact or contact force:** not reported.
- **Read:** full text (partial via summarising fetch).
- **Open code?** Not checked.
- **Fit to the idea:** The best real-robot number for "recovery delay after a disturbance during a fast motion", and it has a stance-recovery layer. It does NOT measure impact, does not say whether the attack continues after a hit, and its disturbance is a visual threat, not a contact or push.

### 10. Robust and Generalized Humanoid Motion Tracking
- Authors not confirmed. 2026 arXiv (2601.23080). URL: https://arxiv.org/html/2601.23080v1
- **What was built:** Motion tracker trained with randomised unstable starts and annealed upward assistance force, so it learns recovery from falls.
- **On what:** Real robot: Unitree G1 (29 DoF). Plus simulation.
- **Loop speed:** Not stated.
- **Key results:** Simulation ground-interaction success 90.1% with fall recovery vs 70.5% without (Table I(c)). Hardware: real dance tracking with fall recovery (Fig. 4); a push "that causes the robot to fall" is followed by recovery and resumed tracking. No push magnitude, delay, or success rate on hardware.
- **Read:** full text (partial via summarising fetch).
- **Open code?** Not checked.
- **Fit to the idea:** Shows dance and breakdance-style motion on the real G1 with a recovery layer built into the tracker. It does NOT quantify disturbances on hardware. The upward assistance magnitude (0 to 200, units not given) is a training aid, not a reflex.

### 11. KungfuBot2 (versatile martial arts, dance, kicks) on G1
- Authors not confirmed. 2025 arXiv (2509.16638). URL: https://arxiv.org/html/2509.16638v1
- **What was built:** One policy for martial arts, dance and kicks, with a segment-level tracking reward.
- **On what:** Real robot: G1 (23 DoF). Sim for all numbers.
- **Key results:** Push domain randomisation range [-0.5, 0.5] in training. NO real-robot push or disturbance test. Table III tracking errors are simulation only.
- **Read:** full text (partial via summarising fetch).
- **Fit to the idea:** Negative finding for this question. Martial-arts and dance motion on hardware, with no measured disturbance. Not used as evidence for recovery.

---

## Sources seen only in search snippets (NOT read; no numbers quoted)
- KungfuBot / PBHC, arXiv 2506.12851: G1 kung fu and dance tracking. Push tests not seen.
- RoboStriker, arXiv 2601.22517: boxing, G1, zero-shot claimed. Numbers not read.
- X-Box, arXiv 2611.40488: cross-embodiment boxing, real A3 and G1 claimed "no falls". Not read.
- Vision-based soccer reactive kicks, arXiv 2511.03996: real-world, claimed RoboCup 2025 win. Not read.
- Capture-step push recovery on iCub (arXiv 1705.10579): real iCub, not soccer. Not read.
- NimbRo RoboCup push tests (arXiv 1809.04928, 1909.02385): competition push tests on walking in place. Not read.

---

## What nobody seems to have done
Searched: about 9 neutral queries on soccer push recovery, dance partner contact, G1 table tennis and badminton, DeepMind soccer, G1 motion tracking with disturbance, humanoid kicks with push, and humanoid boxing with contact. Read or fetched 13 pages.
- No paper I read reports the disturbance size, recovery delay and success together, on real hardware, during fast whole-body motion (soccer, dance or martial arts).
- Partner dance and partner contact on real robots report contact-establishment rates, not recovery from partner pushes.
- None of the table tennis or badminton papers I read measures a body disturbance on hardware (HITTER does not; Phybot badminton not read).
- Hot/cold recruitment (hand reacts first, then wrist, elbow, trunk, legs) is not implemented in any paper here. The closest is the bracing arm in Bracing for Impact (sim only), and the arm-and-wall pattern is not tied to a per-joint escalation.
- Finger-level slip and re-catch do not appear in any of these papers (outside this topic).
- Whether recovery ruins the skill motion is measured only indirectly (Booster T1 kick accuracy; HITTER rallies). No paper reports the skill's own error before and after a disturbance.

## Best three to copy first
1. **Vision-Based Punch Evasion and Rapid Stance Recovery** (arXiv 2612.08611): real G1, 50 Hz, 25 hardware punches, recovery delay median 0.47 s. Copy its measurement set and its visual-to-recovery timing.
2. **Bracing for Impact** (arXiv 2505.11495): hand-to-wall recruitment only when a deviation threshold is exceeded, with the walk kept running. Copy the escalation trigger (0.4 m/s, 0.2 rad/s). Sim only, so treat the numbers as UNSURE for hardware.
3. **Learning Agile Striker Skills for Humanoid Soccer Robots** (arXiv 2512.06571): real T1 kicks with push and ball disturbance in training, and a constraint (N-P3O) that keeps the kick motion smooth. Copy the constraint idea.

Also worth reading in full: DeepMind OP3 soccer (2304.13653) for the get-up numbers, and OmniInteract (2610.26043) for the partner-contact setup, with its push protocol in the appendix.
