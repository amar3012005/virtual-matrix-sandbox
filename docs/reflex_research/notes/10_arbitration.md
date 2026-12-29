# 10 - Arbitration: how a reflex and the main task decide who wins

## Five-line summary
1. Arbitration is done four ways: strict priority (null-space or hierarchical QP), safety filters (a CBF-QP that acts only near the boundary), switching by a learned or viability-based selector (Simplex-style, VAPS, ANYmal behaviour selector), and additive blending (a reflex offset summed into the policy output).
2. Real-hardware evidence exists for strict-priority WBC (Walker3, 1 kHz budget), CBF constraints on Digit, a CBF filter on a Unitree G1 (SHIELD, no hardware counts), policy selection with fall protection on a LimX Oli humanoid (VAPS, 15 of 18 trials), a learned behaviour selector on ANYmal (over 97% success in 50 trials per behaviour), and an additive tactile reflex on a G1 (ReflexArc). Most switch-gate and Simplex work is simulation only.
3. Formal guarantees exist, but only for abstract or reduced models: Black-Box Simplex safety (Theorem 1, proof given, assumes a correct decision module and an accurate model), behaviour-tree convergence (Theorem 4, with a proof sketch, no numbers), a probabilistic CBF bound (SHIELD, reduced-order model), and a single-integrator CBF bound (CBF-RL). No source gives a closed-loop guarantee for a humanoid on hardware.
4. Hand-over smoothness is handled by swapping priorities, recursive projection with continuous priority weights (simulation), learned switch-success estimators, and training-time CBF filtering that removes the runtime filter (CBF-RL), or one policy that learns recovery (HANDOFF). None of the sources I opened measured the torque or velocity jump at a switch instant.
5. Gap: none of the sources I opened measures the torque or velocity transient at a reflex-to-skill hand-over on real hardware, and none proves a closed-loop guarantee for a humanoid. ReflexArc is the nearest, and its arbitration is additive, not a switch.

## Sources read in full text (13) or abstract (1)

### 1. Learning When to Switch: Composing Controllers to Traverse a Sequence of Terrain Artifacts
- **Authors:** Tidd, Cosgun, Leitner, Hudson. 2021 (arXiv original 2020). **Venue:** arXiv preprint (cs.RO), none stated.
- **URL:** https://arxiv.org/abs/2011.00440 (full text: https://arxiv.org/html/2011.00440)
- **What was built:** One DRL policy per terrain (walk, jump, gaps, stairs). A learned switch estimator gives the probability that a switch succeeds from the current state. The switch fires when the estimator exceeds 0.85.
- **On what:** Simulation only (PyBullet), 12-actuator biped.
- **Loop speed / reaction time:** Not reported.
- **Key result:** Table II (2,500 trials, 7 artifacts): proposed estimator 82.4% distance and 71.4% success, against 42.7 / 10.1 for random switching and 76.3 / 59.0 for a lookup table. Estimator trained on 100,000 points per terrain. Without RoA overlap, success falls to 0.7%. Single-policy success from standing: jumps 87.8%, gaps 56.3%, stairs 52.1% (Table I). No formal guarantee; the RoA is estimated, not computed. Terrain oracle assumed.
- **Read:** full text.
- **Open code?** Not checked.
- **Fit to the idea:** Covers hand-over safety directly: switching works only where the two controllers' regions overlap. Does not cover reflexes or give a guarantee.

### 2. Runtime Learning of Quadruped Robots in Wild Environments
- **Authors:** Cai, Mao, Sha, Cao, Caccamo, Wei. 2025 (arXiv v2 Sep 2025). **Venue:** arXiv preprint.
- **URL:** https://arxiv.org/abs/2503.04794 (full text: https://arxiv.org/html/2503.04794)
- **What was built:** A Simplex-style split. A DRL student (high performance) runs unless a coordinator condition hands control to a physics-based teacher (high assurance) for a teaching horizon. The teacher's model is updated online.
- **On what:** Simulation only (Unitree Go2, Isaac Gym). The paper lists real-robot validation as future work.
- **Loop speed / reaction time:** Control frequency not reported (symbolic period only). Teaching horizon tau = 10.
- **Key result:** Table I: falls 0 for ours and for HA-Teacher; CLF-DRL falls at all 3 checkpoints; Phy-DRL 1 fall. Ours reached 2, 4, 4 waypoints at 1500, 3000, 4500 episodes. Switch count not reported. Theorem 1 (LMI conditions for the teacher gain, "assured safety") and Theorem 2 (lower bound on the teaching horizon) are stated; proofs are deferred to a cited reference. Assumes a locally Lipschitz model mismatch with bound kappa.
- **Read:** full text.
- **Open code?** Not checked.
- **Fit to the idea:** The closest Simplex on a legged robot (fast learned module, verified slow module, switch rule with return to a safe set). Not a reflex: it supervises the whole gait. Guarantee is conditional and simulation-only.

### 3. Modular Safety-Critical Control of Legged Robots
- **Authors:** Tosun, Samur (Bogazici University). 2023 (arXiv 4 Mar 2023). **Venue:** arXiv preprint.
- **URL:** https://arxiv.org/abs/2303.02386 (full text: https://arxiv.org/html/2303.02386)
- **What was built:** An inverse-dynamics CBF-QP that minimally modifies the nominal trot command. Constraints: equations of motion, unilateral contact, friction pyramid, CBF, torque limits, and an exponential CBF for swing-foot clearance active only in flight.
- **On what:** Simulation only (Unitree A1; PyBullet, Pinocchio, OSQP). The paper says the work "is limited to simulation."
- **Loop speed / reaction time:** Control rate not stated. Dataset dt = 0.03 s.
- **Key result:** Ground reaction force mean absolute error 3.051 N (vertical) and 1.847 N (lateral), Sec. VI-A. Friction prediction MAE 0.0720 (Sec. VI-C). No success rates, violation counts or solve times. The QP can become infeasible under aggressive obstacle profiles because of torque limits (Sec. VI-B). No forward-invariance proof.
- **Read:** full text.
- **Open code?** Not checked.
- **Fit to the idea:** A filter that acts only near the safe-set boundary, which is the reflex-over-skill pattern. No hardware, no success numbers, no proof.

### 4. HANDOFF: Humanoid Agentic Task-Space Whole-Body Control via Distilled Complementary Teachers
- **Authors:** Yang, Li, Poddar, Hou, Huh, Griffin, Gkioxari, Ames. 2026 (arXiv v4, Sep 2026). **Venue:** arXiv preprint.
- **URL:** https://arxiv.org/abs/2606.06493 (full text: https://arxiv.org/html/2606.06493)
- **What was built:** Distilled whole-body, locomotion and fall-recovery teachers into one 29-DoF student via soft mixture-of-experts gating. The paper states the controller does not switch policies at runtime.
- **On what:** Unitree G1. Quoted numbers are from simulation (mjlab/MuJoCo). Hardware is shown (Fig. 6, Sec. IV-D) but no hardware success rates are given.
- **Loop speed / reaction time:** Policy at 50 Hz; actions tracked on hardware at 500 Hz (Sec. III-G).
- **Key result:** Fall recovery (Table III(b), 500 starts): with the recovery expert 49.8% recovery, 1.5 s mean; with stabilisation plus recovery 89.6%, 3.2 s. Non-recovery variants 0%. Table III(a), simulation: bimanual object handover task 77.6% cumulative success through handover (an object passed between hands, not a controller hand-over). Gate weight: recovery expert 92% during get-up, 5% during walking (Sec. IV-A).
- **Read:** full text.
- **Open code?** Not checked.
- **Fit to the idea:** An alternative to hard switching: one policy learns when to recover, so there is no seam to measure. Covers fall recovery and locomotion; the paper measures no switch time or dwell.

### 5. Dynamic Balancing of Humanoid Robot Walker3 with Proprioceptive Actuation
- **Authors:** Xie, Wang, Dong, Ren, Huang (UBTECH); Zhao (Tsinghua). 2021 (arXiv 9 Aug 2021). **Venue:** arXiv preprint.
- **URL:** https://arxiv.org/abs/2108.03826 (full text: https://arxiv.org/html/2108.03826)
- **What was built:** Four priority levels (floating base with torque limits; foot and posture with CoP and friction; momentum; torso and contact force). Each level is a QP in the null space of the levels above.
- **On what:** Real hardware (Walker3, 1.6 m, 43 kg, 12 leg DoF, EtherCAT).
- **Loop speed / reaction time:** Target 1 kHz loop (not measured). Whole algorithm average 0.363 ms, maximum 0.639 ms. Whole-body control average 0.321 ms (Sec. VI-C, Fig. 14).
- **Key result:** Push recovery up to 12 Ns on the ground, with torso pitch peaking at 25.7° (Sec. VI-A, Table II). At 12 Ns the lowest-priority task error spikes to about 10^3, and higher impulses cause failure when torso pitch exceeds joint limits. Seesaw inclination up to 6° (Sec. VI-B). Slack variables were zero in all their experiments (Sec. IV-A). No success rates, no trial counts.
- **Read:** full text.
- **Open code?** Not checked.
- **Fit to the idea:** The best hardware evidence for strict priority on a humanoid, with solve times. It does not switch between a reflex and a skill, and it reports no failure rate.

### 6. Safe Whole-Body Task Space Control for Humanoid Robots
- **Authors:** Paredes, Hereid (Ohio State). 2023 (arXiv 12 Oct 2023). **Venue:** arXiv preprint.
- **URL:** https://arxiv.org/abs/2311.08409 (full text: https://arxiv.org/html/2311.08409)
- **What was built:** Acceleration-based exponential CBFs (A-ECBFs) as linear constraints inside the inverse-dynamics QP on Digit. Constraints: fist-height limit and swing-foot lateral clearance.
- **On what:** Digit. Squat and bow in sim and hardware; arm motion with height limit on hardware; walking and collision avoidance in MuJoCo simulation only.
- **Loop speed / reaction time:** Not reported, including QP solve time.
- **Key result:** The fist-height limit is shown on hardware (Fig. 9; unconstrained fist crosses at t = 30 s). No success rates, no violation counts. Forward invariance is taken from Ames et al. Theorem 1 (cited, not proven here), under smoothness, relative-degree and root-positivity assumptions. Not addressed: QP feasibility, model error, and the disturbances used in the experiments.
- **Read:** full text.
- **Open code?** None. The fetched text has no code repository or project page, only a video link.
- **Fit to the idea:** Real humanoid hardware with the safety constraint inside the task QP: arbitration by constraint, not by switching. The guarantee is exact-model only, and the paper does not study the transient.

### 7. Recursive Hierarchical Projection for Whole-Body Control with Task Priority Transition
- **Authors:** Han, Wang, Ju (UBTECH); Zhao (Tsinghua). 2021 (arXiv v2 22 Sep 2021). **Venue:** arXiv preprint.
- **URL:** https://arxiv.org/abs/2109.07236 (full text: https://arxiv.org/html/2109.07236)
- **What was built:** A hierarchical QP with recursive projection matrices and a priority matrix with continuous values in [0,1], so tasks gain or release degrees of freedom gradually.
- **On what:** Simulation only (Webots, upper body of Walker X). Hardware is ongoing work.
- **Loop speed / reaction time:** Control rate not reported. Solve times average 0.053 to 0.063 ms across cases (Table III and text).
- **Key result:** Max RSS error in a constant strict hierarchy: RHP-HQP 0.032e-3 rad and 0.34 mm; generalised projector (GHC) 1.5e-3 rad and 12.7 mm (Case 1). Case 2 integrated hand-position error 0.32 m.s (RHP-HQP) vs 0.58 (GHC) (Table II). Computation time rises 3.4% during transition for RHP-HQP and 56.6% for the HQP-based method (Case 2).
- **Read:** full text.
- **Open code?** Not checked.
- **Fit to the idea:** The smooth priority-transition question, answered with continuous weights and with transition-time cost measured. Simulation only, with no hardware results.

### 8. Continuous-Time Behavior Trees as Discontinuous Dynamical Systems
- **Authors:** Sprague, Ogren (KTH). 2021 (arXiv v2 10 Nov 2021). **Venue:** arXiv preprint.
- **URL:** https://arxiv.org/abs/2109.01575 (full text: https://arxiv.org/html/2109.01575)
- **What was built:** A continuous-time formulation of behaviour trees as discontinuous dynamical systems, with a convergence result.
- **On what:** Theory. One inverted-pendulum example with symbolic bounds only.
- **Loop speed / reaction time:** No tick period or rate reported.
- **Key result:** Theorem 4 (Sec. VI): under invariance and finite-time leaf conditions, trajectories reach the success region within a bounded time t' and a bounded number N of transitions. The paper gives a proof sketch for Theorem 4, and proofs for Theorems 2 and 3 (coverage; Filippov existence). The pendulum example gives t' = tau1 + tau2 and N = 2, with no numbers. No robot experiments.
- **Read:** full text.
- **Open code?** Not checked.
- **Fit to the idea:** A convergence result (with a proof sketch) for a priority-ordered controller set. Abstract model, no humanoid, no rates. A template for proving return from a reflex to a skill.

### 9. The Black-Box Simplex Architecture for Runtime Assurance of Autonomous CPS
- **Authors:** Mehmood, Sheikhi, Bak, Smolka, Stoller (Stony Brook). 2021 (arXiv 2102.12981; year inferred from ID). **Venue:** arXiv preprint.
- **URL:** https://arxiv.org/abs/2102.12981 (read at https://ar5iv.labs.arxiv.org/html/2102.12981)
- **What was built:** A Simplex variant with no need to verify the advanced controller. A decision module (DM) checks each proposed command sequence for permanent safety via reachability, and falls back to a stored safe sequence when a check is rejected or does not finish in time.
- **On what:** Simulation only: multi-robot MPC coordination (up to 12 robots) and multi-aircraft F-16 collision avoidance (3 to 15 aircraft, 6-DOF model).
- **Loop speed / reaction time:** Multi-robot dt = 0.3 s. Runtime about 1.5 ms (sensor-uncertainty case) and 2 ms (with disturbances) on a laptop; the aircraft case runs about 55 times real time (Sec. on results).
- **Key result:** Theorem 1 (safety): if the DM is correct, execution is safe whatever the advanced controller outputs; proof by induction. Theorem 2 (transparency): if the advanced controller's commands are recoverable and the baseline and DM are optimal, its command is used at every step. Both are proven theorems, not empirical. Numbers: 12-robot test, DM rejected 10 times, minimum separation 1.724, no explicit collision count. F-16 3 aircraft: minimum separation 1602 ft vs 175 ft for the original system (1500 ft safety distance). No explicit collision counts anywhere.
- **Read:** full text.
- **Open code?** Not checked.
- **Fit to the idea:** The clearest proven guarantee for an arbitration structure among opened sources. It assumes a correct DM and an accurate model, so it does not cover model error. It is not a humanoid or a hardware result, and the time budget is outside the theorem.

### 10. Robust Recovery Controller for a Quadrupedal Robot using Deep Reinforcement Learning (ANYmal)
- **Authors:** Lee, Hwangbo, Hutter (ETH Zurich, Robotic Systems Lab). 2019 (arXiv 1901.07517; page shows IEEE 2019 notice). **Venue:** Not stated.
- **URL:** https://arxiv.org/abs/1901.07517 (read at https://ar5iv.arxiv.org/html/1901.07517)
- **What was built:** A learned behaviour selector that chooses among three behaviours (self-righting, standing up, locomotion) from recent observations, commands and the previous behaviour, output as a softmax over the three. Trained with TRPO and GAE, with the pre-trained behaviours treated as part of the environment.
- **On what:** ANYmal (dog-sized, 12 DoF) on hardware.
- **Loop speed / reaction time:** Self-righting policy 20 Hz; standing-up 100 Hz; locomotion 200 Hz; behaviour selector 50 Hz; height estimator 400 Hz.
- **Key result:** Success rate higher than 97%. Recovery maneuver tested more than 100 times; both experiments 50 times each. Self-righting: 50 configurations, upright within 5 s in all of them; recovery failed only three times (Sec. III-A). No formal guarantee.
- **Read:** full text.
- **Open code?** Not checked.
- **Fit to the idea:** The best hardware evidence in my set for a learned selector between a recovery and a locomotion behaviour, with trial counts and a failure count. Quadruped, not humanoid, and it does not measure the switch transient.

### 11. Continue, Abort, or Fall: Viability-Aware Policy Selection (VAPS) for Safe Humanoid Acrobatics
- **Authors:** Ju, Liu, Peters, Arenz. 2026 (arXiv 2610.01397, Oct 2026). **Venue:** arXiv preprint.
- **URL:** https://arxiv.org/abs/2610.01397 (full text: https://arxiv.org/html/2610.01397). Project page: https://vaps-r-al.github.io/
- **What was built:** Three candidate policies: nominal motion tracking, abort (controlled feet-first landing), and protective fall. A learned viability predictor (probability of no fall within H = 50 steps, from the last N = 20 observations) selects the policy every control step: nominal if its viability exceeds 0.2 (0.3 in the hardware trials), abort if it exceeds 0.87, otherwise protective fall. Thresholds chosen for at most 1% false alarms on stable episodes.
- **On what:** Simulation (Unitree G1 front flip; LimX Oli side flip) and real LimX Oli hardware.
- **Loop speed / reaction time:** 50 Hz, simulation and hardware (Sec. IV). Mean predictor lead time 0.416 s in simulation (Table II) and 0.544 s on hardware.
- **Key result:** Simulation, G1 front flip (Table III): nominal-only success 62.1% with 27.7% head contact; full-hierarchy VAPS 59.6% success, 1.6% head contact, 26.1% fall rate. Hardware: predictor classified all 13 side-flip trials correctly with no false alarms; in 18 full-VAPS trials the selected specialist achieved its goal in 15 (83.3%); abort returned to stance in 17/19; protective fall protected head and hands in 12/16. Not reported: a hardware nominal baseline, hardware fall rate, and false-alarm rate beyond 13 trials.
- **Read:** full text.
- **Open code?** None in the text; project website only.
- **Fit to the idea:** The most direct humanoid hardware example of arbitration between a skill and a protective reflex, with a fall predictor and explicit thresholds. Covers protective falling and the switch rule. Small hardware trial counts, no guarantee. Does not cover per-joint reflexes or the switching transient.

### 12. SHIELD: Safety on Humanoids via CBFs In Expectation on Learned Dynamics
- **Authors:** Yang, Werner, Cosner, Fridovich-Keil, Culbertson, Ames. 2025 (arXiv 2505.11494 v2, 1 Aug 2025). **Venue:** arXiv preprint.
- **URL:** https://arxiv.org/abs/2505.11494 (full text: https://arxiv.org/html/2505.11494v2)
- **What was built:** A safety layer that modifies the reference velocity above a learned RL locomotion policy. A conditional VAE models the dynamics residual; a stochastic discrete-time CBF gives a probabilistic safety bound (Freedman inequality, Thm. 1), with the user setting the risk level P.
- **On what:** Unitree G1 hardware (Jetson Orin NX, LiDAR) and simulation.
- **Loop speed / reaction time:** Locomotion rate not stated. CVAE queried at 0.83 Hz; command filtered at 100 Hz (Sec. V). Simulation dt 0.01.
- **Key result:** Hardware obstacle avoidance and outdoor tests described qualitatively (Fig. 6, Figs. 1-2). No hardware trial counts, no violation rates. Simulation: 100 trials of 2,000 steps with a failure metric, numbers not given in the text. Learned-tracking improvement "noticeable" only (Fig. 4). The probabilistic bound assumes a variance bound and a per-step bound from footstep distance, and holds for the reduced-order model; multi-obstacle cases are not covered.
- **Read:** full text.
- **Open code?** None in the fetched text; only an experiment video and an SDK reference.
- **Fit to the idea:** A runtime safety layer on a real G1 over a learned policy, with a stated probabilistic guarantee. It acts on velocity commands, not joints, so it is not a per-joint reflex. Hardware numbers missing.

### 13. CBF-RL: Safety Filtering Reinforcement Learning in Training with Control Barrier Functions
- **Authors:** Yang, Werner, de Sa, Ames. 2025 (arXiv 2510.14959, revised Mar 2026). **Venue:** arXiv preprint.
- **URL:** https://arxiv.org/abs/2510.14959 (full text: https://arxiv.org/html/2510.14959v5)
- **What was built:** A CBF filter applied only during PPO training, plus a barrier-inspired reward that penalises filter interventions. The trained policy is deployed without a runtime filter.
- **On what:** Unitree G1 (lower-body 12-DoF policy); IsaacLab simulation with 4,096 environments and zero-shot transfer to hardware.
- **Loop speed / reaction time:** Policy at 50 Hz; simulation dt 0.005 s (Sec. IV).
- **Key result:** Hardware results are qualitative: obstacle avoidance under a commanded collision course (Fig. 5), and 0.3 m risers that the nominal policy trips on (Fig. 6). Table I's 99.0% vs 51.4% success is from a 2D single-integrator simulation, not the humanoid. Theorem 1 bounds the discretised single integrator under stated assumptions (C^1 CBF, compact forward-invariant set, 1 - dt*alpha in [0,1)). No formal guarantee for the humanoid policy.
- **Read:** full text.
- **Open code?** Single-integrator demo repository only (lzyang2000/cbf-rl-navigation-demo); none for the humanoid training.
- **Fit to the idea:** Training-time filtering means no runtime arbitration is needed, which is one answer to the hand-over problem. Shows CBF-shaped rewards carry safety into a learned humanoid policy on hardware. Hardware results qualitative.

### 14. Safety-Critical Whole-Body Control for Humanoid Robots via Input-to-State Safe CBFs (abstract only)
- **Authors:** Lee, Park, Park, Kim, Park. 2026 (arXiv 2605.25546, submitted 25 May 2026; listed as published in IJCAS).
- **URL:** https://arxiv.org/abs/2605.25546. The full HTML text returned 404, so I read the abstract page only.
- **What was built:** A three-part hierarchy: kinematic WBC, an ISSf-CBF safety filter that minimally adjusts joint references under bounded disturbances, and a dynamic WBC. The authors say the filter's parameters are tuned so guarantees carry over to full dynamics.
- **On what:** The abstract says simulation and real-robot experiments were done. The robot is not named in the text I could read.
- **Loop speed / reaction time:** Not available (abstract only).
- **Key result:** Abstract claim: "Simulation and real-robot experiments demonstrate that the proposed framework improves safety margins under model mismatch." No numbers in the text I could read.
- **Read:** abstract only.
- **Open code?** Not checked.
- **Fit to the idea:** The strict-priority-plus-filter structure (a kinematic safety filter in the middle of the stack), with real-robot claims. Needs the full text before use.

### 15. Humanoid Self-Collision Avoidance Using Whole-Body Control with Control Barrier Functions
- **Authors:** Khazoom, Gonzalez-Diaz, Ding, Kim (MIT). Year not stated on the page; arXiv 2207.00692.
- **URL:** https://arxiv.org/abs/2207.00692 (read at https://ar5iv.labs.arxiv.org/html/2207.00692)
- **What was built:** A QP whole-body controller with acceleration-level CBFs for joint limits and self-collision, and a heuristic "swing leg reflex" that shortens the step period as leg-collision risk rises (Sec. IV.C.1).
- **On what:** MIT Humanoid, simulation only (MATLAB ode45).
- **Loop speed / reaction time:** Control rate not stated. CBF-WBC and LMPC QPs average about 0.2 ms with qpSWIFT on an i9-11900K (Sec. IV.A).
- **Key result:** No trial counts. Walking with the swing reflex recovers without collision; without it the robot falls (Fig. 6). CBFs prevent arm-torso penetration (Fig. 7). No numeric success or collision counts.
- **Read:** full text (ar5iv).
- **Open code?** Not checked.
- **Fit to the idea:** The only reflex-like rule (step-period shortening) placed next to a CBF filter in a humanoid QP. Simulation only, no rates.

## Snippet-only sources (not opened; treat as UNSURE, no numbers used)
- **Sentis and Khatib (2004, ICRA 2006)**: prioritised humanoid control with nested null-space torque. Classic origin. PDF not opened.
- **Jarquin et al. (2013, Humanoids)**, smoothSwaps: swapping two consecutive task priorities to avoid velocity jumps. PDF not opened.
- **Lee et al. (IROS 2021, TOCABI)**: operational-space HQP to cut solve time. The DLR PDF came back as unreadable binary.
- **Sha (2001, IEEE Software)**, Simplex origin: only secondary slides were found. The core claim (a simple verifiable core and a high-performance subsystem) comes from those; wording UNSURE.
- **Neural Simplex (arXiv 1908.00528)**: retrains the unverified controller online while keeping Simplex switching; not opened.
- **SOTER (arXiv 1808.07921)**: robotics runtime-assurance framework; not opened.
- **2603.08619** (RL with classical balance signals, H1-2 stand-up, preliminary hardware): not opened.
- **2409.14342** (hierarchical NMPC push recovery): not opened.
- **2505.11495** (SRB-MPC-HLIP arm bracing): not opened.
- **2604.21355** (humanoid fighting hybrid expert gating): claims fluid switching; not opened.
- **Sprague and Ogren** is read above (item 8); no other BT sources opened.

## Caveats
- Thirteen sources read in full text and one abstract only (item 14). Snippet-only items are listed separately above and carry no numbers.
- Loop rates are reported only where the paper gives them: Walker3 1 kHz target; HANDOFF 50/500 Hz; ReflexArc 50 Hz policy and 10 ms reflex; VAPS 50 Hz; CBF-RL 50 Hz; SHIELD 0.83 Hz CVAE and 100 Hz filter; ANYmal selector 50 Hz.
- VAPS hardware sample is 13 predictor trials and 18 full-VAPS trials; treat its rates as small-sample. The ANYmal counts are 50 trials per experiment.
- Gap statements are limited to the sources opened. Searches for torque discontinuity at switching, humanoid CBF on learned policies, humanoid runtime assurance, and fall-triggered switching returned no humanoid hardware transient measurement in their snippets, but those snippets were not all opened.
- The G1 takeover-gap figure (100-200 ms) I had from a search snippet could not be verified: the source page returned 404, so it is not used.

## What nobody seems to have done
Queries run (neutral technique words only):
1. hierarchical whole-body control humanoid task priority null-space quadratic program
2. control barrier function safety filter legged robot quadratic program hardware
3. Simplex architecture runtime assurance learning-enabled controller legged robot
4. continuous task transitions hierarchical control bumpless priority switching
5. learned policy switching fall recovery humanoid controller gating hand-over
6. behaviour tree reactive robot control tick rate formal guarantees
7. humanoid robot control barrier function hardware experiment safety-critical whole-body QP
8. Digit biped exponential control barrier function inverse dynamics hardware experiments
9. Sha 2001 using simplicity to control complexity simplex architecture
10. reflex layer humanoid balance recovery whole-body reactive controller disturbance rejection hardware
11. torque discontinuity controller switching humanoid hardware transition smooth handover
12. control barrier function safety filter learned locomotion policy humanoid hardware
13. runtime assurance fallback controller humanoid robot switching verified backup
14. fall detection triggers recovery controller switch legged robot humanoid learned policy

What the searches and opened sources show:
- No opened source reports a measured torque or velocity transient at a controller switch on a humanoid.
- Humanoid policy selection with a fallback on hardware: VAPS only (small trial counts). No verified-backup Simplex on a humanoid was found; Black-Box Simplex and the Cai et al. Simplex are simulation only.
- CBF safety on humanoid hardware: Digit (fist height, Paredes), G1 (SHIELD, CBF-RL; qualitative). Lee et al. ISSf claims real-robot tests but its text could not be read.
- Proven guarantees exist for Black-Box Simplex (Theorem 1, assumes a correct DM and accurate model), BT convergence (Theorem 4, sketch), SHIELD (probabilistic, reduced-order model), and CBF-RL (single integrator). None covers closed-loop humanoid hardware with actuator saturation and model error together.

## Best three to copy first
1. **VAPS (arXiv 2610.01397)**: humanoid hardware switch among skill, abort and protective fall, using a learned viability predictor with explicit thresholds at 50 Hz. Copy the predictor and threshold design and its trial-based evaluation.
2. **ReflexArc (arXiv 2611.04424)**: additive reflex on the same joints of a real G1, with measured latency (10 ms reflex, 50 Hz policy). Copy the additive arbitration and the latency ablation.
3. **Black-Box Simplex (arXiv 2102.12981)**: the proven safety theorem for a fallback-on-reject arbitration, with the assumptions made explicit. Copy the decision-module and backup-sequence structure, and check its assumptions against a humanoid model before using it.

Other useful references: Paredes and Hereid (arXiv 2311.08409, CBF inside the task QP on Digit hardware; no code link); Tidd et al. (switch-success estimator); Sprague and Ogren (BT convergence sketch).
