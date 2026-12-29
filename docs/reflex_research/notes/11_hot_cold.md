# 11 · hot_cold: local activation with neighbour recruitment

## Five-line summary
1. The closest systems are ReflexArc (arXiv 2611.04424, Unitree G1, full-body tactile suit) and Babayeva et al. (arXiv 2607.22249, UR10e with skin). Both fire a reflex from the touched region. Neither gates activity to the touched body part: ReflexArc's solver moves all 29 joints, and Babayeva's uniform reflex moves the first four joints wherever the touch is.
2. Several works share parts of the idea: shared per-joint or per-limb modules with neighbour message passing (Shared Modular Policies, Body Transformer, MERL 2026), per-leg multi-agent RL (MASQ), body-part policies (Thor), idle-until-event protective falling (SafeFall), and a per-DOF neighbour-coupled posture controller (DEC). None combines local hot activation, outward escalation on failure, and an idle rest of body.
3. Biology supports the outward ladder: withdrawal reflex strength grows with stimulus intensity and spreads across spinal segments (snippets only). Human balance uses an ankle-to-hip-to-stepping sequence (snippets only). The classic robot pipeline is isolate-then-react (Haddadin 2017 survey, snippet).
4. Nothing I found covers motion-triggered hotness (a part that is hot because it is moving, not because it was hit). Event-triggered control gates timing, not body parts.
5. Gap as far as these searches go: no learned controller that activates the disturbed region, escalates to neighbours when that fails, leaves the rest cold, and is tested on hardware under fast whole-body motion. Searches were not exhaustive, and several sources are snippet-only.

Method note: full text read for ReflexArc (including a narrow re-read of the solver), Babayeva et al., Shared Modular Policies, Body Transformer, Suzuki/MERL 2026, SafeFall, MASQ, TARC. Abstract pages only for Thor, DEC, and Wang et al. 2025. Everything else is from search snippets and is marked snippet only. Two PDFs (Mittendorfer 2015 and the DEC PDF) could not be decoded by the fetch tool.

## Comparison table (how close each one is)
Columns: **local trigger** (reaction starts from the touched or moving region) / **only local joints act** (the reaction moves joints near the trigger) / **escalates outward on failure** / **rest of body idle** (cold parts do nothing until needed).

| Source | Local trigger | Only local joints act | Escalates outward | Rest idle |
|---|---|---|---|---|
| ReflexArc (A) | yes, per patch | no, all 29 joints in solver | no | no, policy runs |
| Babayeva et al. (B) | yes, per pad | no, uniform reflex on first 4 joints; location weights favour shoulder and elbow | no | no |
| Shared Modular Policies (C) | no | partly, each module outputs its own limb; all always on | no | no |
| Body Transformer (D) | no | partly, 1-hop attention mask | no | no |
| MERL 2026 kinematic tokens (E) | no | partly, 1-hop mask | no | no |
| SafeFall (F) | no, global fall predictor | no, all 29 joints when triggered | no | yes, idle until flagged |
| MASQ (G) | no | per leg, always on | no | no |
| Thor (H) | no (per abstract) | body-part policies, always on | no | no |
| DEC (I) | per-DOF disturbance estimate | yes by design (neighbour links) | not reported | not reported |
| TARC (J) | no | no, whole action | no | no, rate changes only |
| Human withdrawal and balance (K, L) | yes | graded spread (snippet) | yes (snippet) | yes (snippet) |

## Sources

### A. ReflexArc: Bottom-Up Integration of Instantaneous Tactile Reflexes into Whole-Body Humanoid Control
- **Authors:** Mingyu Wang et al. **Year:** 2026 (arXiv 2611.04424, Nov 2026 posting). **Venue:** arXiv preprint. **URL:** https://arxiv.org/abs/2611.04424 (full HTML: https://arxiv.org/html/2611.04424)
- **What was built:** Tactile startle reflex on a Unitree G1 with a full-body tactile suit. Patches on wrists, elbows, knees, chest, back and both feet, 128 taxels each at 300 Hz. Contact location and withdrawal direction come from connected-component centroids and surface normals. A whole-body solver (local QPs, optimising over the full 29-DoF pose) computes the reflex. The reflex feeds a PPO tracking policy as an observation (per-patch flag, location, direction, applied delta-q), with a transparency term and a DAgger-style counterfactual term.
- **On what:** Real robot (Unitree G1), plus a box-mounted tactile patch for impact measurement.
- **Loop speed / reaction time:** Detection within 5 ms of onset. Solver under 4 ms onboard. Reflex-to-motor under 10 ms.
- **Key result:** Adding a 20 ms delay raised the first force peak from 14.25 N to 21.64 N (34.1% reduction without delay); impulse 0.1225 to 0.2632 N·s (2.15x). Ablation Table I: full ARC survival 99.2%; without reflex-in-the-loop 82.0%. Full ARC reaches 1.5 m in 63.0% of trials; explicit reference instead of AMP reaches 1.5 m in 14.1%. Real-world tasks are qualitative only (more than ten motion-tracking tasks, no success rates).
- **Read:** full text, including a narrow re-read of the solver.
- **Open code?** None linked. Project page minusmodulo.github.io/reflexarc-website (not opened).
- **Fit to the idea:** Covers local contact localisation, a local reaction, a whole-body solve, and a reflex-aware policy. Does not cover: local joint gating (the solver moves all 29 joints; the paper says "even a hand withdrawal can require coordinated motion of the rest of the body"); neighbour escalation (not described, not listed as future work); the rest of the body staying cold (the policy always runs); promotion of practised skills; fast whole-body motion. Tactile coverage is limited to convex regions; the paper says contacts elsewhere remain unprotected.

### B. Design and Human Evaluation of Tactile Withdrawal Reflexes for a Skin-Covered Robot Arm
- **Authors:** Laura Babayeva, Lukas Rustler, Matej Hoffmann (CTU Prague). **Year:** 2026 (arXiv 2607.22249, 24 Jul 2026). **URL:** https://arxiv.org/abs/2607.22249 (HTML: https://arxiv.org/html/2607.22249)
- **What was built:** Three withdrawal reflexes on a UR10e with AIRSKIN whole-body skin (10 pressure pads, one pressure value per pad, about 25 Hz, ROS Noetic). Pressure change maps to a pain gain G in [0,1]: discrete thresholds at 2, 6 and 12 hPa, or a sigmoid between 6 and 20 hPa; reflexes trigger only above 6 hPa. Three reflex types: Uniform (fixed increment on the first four joints regardless of touch location); Location-dependent (location-specific weight matrix, shoulder and elbow dominant even for distal touches); Cartesian (moves the touched pad along its normal via resolved-rate control, all joints, 0.5 s).
- **On what:** Real robot (UR10e, skin). Human evaluation with 15 participants.
- **Loop speed / reaction time:** Not reported. Only sensor rate (~25 Hz) and the 0.5 s Cartesian duration are given.
- **Key result:** Human ratings only, no task success. Uniform reflex rated most natural and safest; Godspeed differences significant vs Cartesian on all three measures. Authors caution against over-reading small vote margins.
- **Read:** full text (figures not seen).
- **Open code?** Yes: https://humanoids-ctu.github.io/Nociceptive-Reflexes (code, data, video). No software licence stated; AIRSKIN is not open source.
- **Fit to the idea:** This is the most direct real-robot test of the reflex-from-touch question. It is a useful negative for the strict hot/cold rule: the reflex that people judged most natural moved proximal joints (shoulder and elbow) regardless of where the touch was. This suggests the "hot" region may need to be a proximal chain, not only the touched part, and that the outcome should be measured by task success, not only by human ratings. It does not test recovery or recruitment, and it has no per-joint activation gating.

### C. One Policy to Control Them All: Shared Modular Policies for Agent-Agnostic Control
- **Authors:** Wenlong Huang, Igor Mordatch, Deepak Pathak. **Year:** 2020 (arXiv 2007.04976). **Venue:** ICML 2020. **URL:** https://arxiv.org/abs/2007.04976 (HTML: https://arxiv.org/html/2007.04976)
- **What was built:** One sensorimotor module shared across every actuator of every agent. Each module sees only its limb's sensors, outputs that limb's torques, and passes 32-dim messages along the limb graph (both-way passing is best).
- **On what:** Simulation only. Planar Gym MuJoCo variants (Walker2D, Humanoid, Hopper, HalfCheetah): 12 walkers, 8 humanoids, 15 cheetahs, 3 hoppers.
- **Loop speed / reaction time:** Not reported.
- **Key result:** Zero-shot generalisation to held-out morphologies (Figure 5, 20% held out). No numeric values in the text.
- **Read:** full text.
- **Open code?** No code link. Project videos at huangwl18.github.io/modular-rl. No code licence.
- **Fit to the idea:** The cleanest per-joint, neighbour-only information flow. Differences: every module is always active; no hot or cold; no disturbance, no contact, no real robot. Disabled limbs were not tested (the nearest test removes leaf nodes to build new morphologies).

### D. Body Transformer: Leveraging Robot Embodiment for Policy Learning
- **Authors:** Carmelo Sferrazza et al. (UC Berkeley; the search snippet listed Huang, Liu, Lee and Abbeel; full author list not verified). **Year:** 2024 (arXiv 2408.06316; CoRL 2025 per the PMLR entry). **URL:** https://arxiv.org/abs/2408.06316 (HTML: https://arxiv.org/html/2408.06316)
- **What was built:** Transformer in which each graph node (sensor or actuator) attends only to itself and its direct neighbours (mask I + A, BoT-Hard). BoT-Mix interleaves masked and unmasked layers.
- **On what:** Simulation (MoCapAct humanoid imitation, Adroit hand, Isaac Gym humanoids and A1 walking). Real: one walking policy on a real Unitree A1, 5 of 5 rollouts of 10 s succeeded on flat ground.
- **Loop speed:** Not reported.
- **Key result:** MoCapAct validation normalised return 0.650 (BoT-Hard) vs 0.576 (Transformer) vs 0.534 (MLP), Figure 3a. BoT-Mix beats MLP and Transformer in RL sample efficiency, Figure 5a.
- **Read:** full text.
- **Open code?** Stated as https://sferrazza.cc/bot_site. Licence not on the page.
- **Fit to the idea:** Neighbour-restricted attention is a structural form of "recruit neighbours". Differences: no reflex, no disturbance, no contact, no gating over time, no per-joint activation analysis.

### E. Embedding Morphology into Transformers for Cross-Robot Policy Learning
- **Authors:** Kei Suzuki, Jing Liu, Ye Wang, Chiori Hori, Matthew Brand, Diego Romeres, Toshiaki Koike-Akino (MERL). **Year:** 2026 (arXiv 2603.00182). **URL:** https://arxiv.org/abs/2603.00182 (HTML: https://arxiv.org/html/2603.00182)
- **What was built:** Per-joint kinematic tokens in a pi0.5 vision-language-action policy, with a topology-aware attention mask (1-hop neighbours; Mix-Mask best) and FiLM conditioning from joint attributes.
- **On what:** Simulation only (DROID Franka; Unitree G1 Dex1 in IsaacLab; LeIsaac multi-embodiment). 300 rollouts per condition.
- **Loop speed:** Not reported.
- **Key result:** DROID single-embodiment success 19.7% (baseline) to 47.4% (KT + Mix-Mask + FiLM). G1 Dex1 24.7% to 28.0%. SO101 slightly worse with the method (0.250 vs 0.200).
- **Read:** full text.
- **Open code?** No authors' code. Third-party datasets and checkpoints only.
- **Fit to the idea:** Structurally close (per-joint tokens, 1-hop attention). Differences: a task VLA, not a reflex layer; no disturbances; no gating.

### F. SafeFall: Learning Protective Control for Humanoid Robots
- **Authors:** not captured in the fetch. **Year:** Nov 2025 (arXiv 2511.18509). **URL:** https://arxiv.org/abs/2511.18509 (HTML: https://arxiv.org/html/2511.18509v1)
- **What was built:** A GRU fall predictor (64 hidden units, 50 Hz, under 0.5 ms) runs continuously. When a fall is judged unavoidable, a PPO mitigation policy takes over: targets for all 29 joints at 50 Hz on a 200 Hz PD loop. Arms and elbows brace, legs retract to lower the pelvis, the waist rotates, and wrists flip to protect the head and hands. Nominal controller stays in control until then.
- **On what:** Unitree G1 (29 DoF), simulation and real.
- **Loop speed:** Predictor 50 Hz; policy 50 Hz; PD 200 Hz.
- **Key result (sim, vs nominal):** peak joint torque down 78.4%, joint reaction force down 66.8%, contact force down 68.3%; illegal contacts 99% to 0.7% across more than 5,000 scenarios. Real: peak impulse over 100 ms 286.1 vs 367.1 N·s for the damping baseline (22.1%). Unseen locomotion controller: joint force down 48.9%, no policy retraining. No success rate. The fetch noted small inconsistencies between text and Table III (FAR, lead time), so exact figures are UNSURE.
- **Read:** full text (figures not visible).
- **Open code?** Not stated. Project page safefall.github.io (not opened).
- **Fit to the idea:** Closest to event-triggered sparse activation: the policy is idle until a fall-event is flagged, and it uses arms and legs in distinct roles. Differences: the trigger is whole-robot fall prediction, not a local contact; no hot part is localised; no escalation; one-shot protection, not a continuous reflex.

### G. MASQ: Multi-Agent Reinforcement Learning for Single Quadruped Robot Locomotion
- **Authors:** not captured. **Year:** 2024 (arXiv 2408.13759, v2). **URL:** https://arxiv.org/abs/2408.13759 (HTML: https://arxiv.org/html/2408.13759v2)
- **What was built:** Each of four legs is an agent; one shared actor; one global critic.
- **On what:** Real Unitree Go2 quadruped, plus Isaac Gym.
- **Loop speed:** Not stated.
- **Key result:** Recovers from heavy impacts and side kicks "within one gait cycle"; no numbers; no leg-failure experiments.
- **Read:** full text.
- **Open code?** None linked. CC BY 4.0 on the paper only.
- **Fit to the idea:** Per-limb decomposition with real disturbance tests. Every leg stays on; no escalation; disturbance evidence is qualitative.

### H. Thor: whole-body reactions on Unitree G1 during contact-rich tasks
- **Authors:** not captured. **Year:** 2025 (arXiv 2510.26280). **URL:** https://arxiv.org/abs/2510.26280 (abstract page; HTML version returned 404).
- **What was built:** Three jointly trained policies: lower body (locomotion and force adaptation), waist (posture), upper body (motion tracking). Shared whole-body observations, body-specific rewards.
- **On what:** Unitree G1, real.
- **Key result:** Mean peak dual-hand pulling force 167.7 N backward and 145.5 N forward, 68.9% and 74.7% above the best baseline. Real demos: one-handed fire-door opening; towing a 1.7-ton car.
- **Read:** abstract only.
- **Open code?** Not stated.
- **Fit to the idea:** Body-part-wise split on real hardware. Abstract does not say any part activates only on contact (UNSURE). No hot or cold switching.

### I. Bio-inspired disturbance compensation for humanoid posture (DEC)
- **Authors:** Vittorio Lippi, Thomas Mergner, Georg Hettich. **Year:** posted 2021 (arXiv 2112.02356); IROS 2013 Workshop on Neuroscience and Robotics. **URL:** https://arxiv.org/abs/2112.02356
- **What was built:** One DEC module per degree of freedom; neighbouring modules linked by vestibular information and joint angle/torque; distal links handled as one by the proximal module.
- **On what:** Matlab/Simulink simulation for the multi-DOF design; earlier proof of principle on 1- and 2-DOF robots. Multi-DOF hardware status UNSURE.
- **Key result:** None in abstract or page.
- **Read:** abstract page only (PDF not decodable).
- **Open code?** Not stated.
- **Fit to the idea:** Historically one of the closest per-joint modules with neighbour coupling driven by disturbance estimates. No hot or cold switching, no contact, no promotion, no numbers.

### J. TARC: Time-Adaptive Robotic Control
- **Authors:** not captured. **Year:** 2025 (arXiv 2510.23176). **URL:** https://arxiv.org/html/2510.23176v1
- **What was built:** Policy outputs an action and a hold duration; control frequency = base / duration.
- **On what:** RC car (sim and hardware); Unitree Go1 quadruped (MuJoCo Playground and hardware).
- **Loop speed:** Go1 base 50 Hz; drops to 16.7 Hz at standstill, back to 50 Hz when pushed; at least halved versus baseline.
- **Key result:** Switch cost 0.005 for Go1; 5 seeds.
- **Read:** full text.
- **Open code?** No TARC code. Project site arnavsukhija.github.io/projects/tarc/.
- **Fit to the idea:** Sparse activation in time, not in body. Duration is shared across the 12-dim action, so no per-joint gating. Supports learned sparse timing on a real quadruped.

### K. Withdrawal reflexes: intensity grading and spread (snippets only)
- **Sources:** Withdrawal reflex overviews and primary studies (PMC7679129; PMC4521152; Springer BF00232194; statpearls). Authors not captured.
- **What the snippets say:** Reflex strength tracks reported pain, and the threshold often matches pain onset. In rats, grading stimulus intensity showed input from cutaneous nociceptors to each hind-limb muscle, suggesting separate reflex paths per muscle. The reflex is intersegmental; a review proposes the optimal response may involve both lower limbs, the trunk, and possibly the whole body. In a human study, two simultaneous stimulation sites gave a larger withdrawal than one (spatial summation).
- **Read:** snippets only. No numbers used.
- **Fit to the idea:** Biology supports graded, spreading withdrawal, which is the escalation ladder the idea needs. It does not give a rule for when a neighbour should be recruited.

### L. Human balance strategies (ankle, hip, stepping) and unified MPC (snippets only)
- **Sources:** Kiemel (TU Delft thesis, TUlip humanoid); Aftab, Robert, Wieber (unified MPC); Kim et al. (model predictive capture point); Shen, Chemori, Hayashibe (kinematic motor synergy, human). Authors partly captured from snippets.
- **What the snippets say:** Human strategies are used in order, with each used when the previous nears its limits. A unified MPC covers ankle, hip and stepping in one scheme.
- **Read:** snippets only. UNSURE on exact claims; no quantitative result is used here.
- **Fit to the idea:** The best model for the escalation ladder (ankle, then hip, then stepping), but a static switch, not a learned, local hot part.

### M. Robot collision pipeline: detect, isolate, identify (snippet only)
- **Authors:** Haddadin, De Luca, Albu-Schäffer. **Year:** 2017 (IEEE Transactions on Robotics, "Robot Collisions: A Survey on Detection, Isolation, and Identification"). **URL:** https://iris.uniroma1.it/bitstream/11573/1071580/5/Haddadin_Postprint_Robot-Collisions_2017.pdf (snippet only).
- **What the snippet says:** Model-based detection, isolation (which link is involved, which matters for choosing a reaction) and identification (force), using proprioception only. The momentum observer's residuals become nonzero for joints upstream of the contact.
- **Fit to the idea:** This is the classic "which link was hit, then react" chain. It is proprioceptive, not skin, and it is not a learned or hot/cold controller.

### N. Robot skin pain and withdrawal (snippet only)
- **Kuehn and Haddadin (Leibniz Hannover, 2016):** Artificial robot nervous system turns tactile input into graded pain levels and reflex motion. Light pain: mild withdrawal; moderate: faster and farther; severe: switches to passive mode. Snippet only; numbers not read.
- **Wang et al. (arXiv 2505.17724, 2025):** Heat-evoked neuromorphic nociceptive withdrawal reflex model for an upper limb. Abstract page read: a spiking model, not a robot controller; no reaction time; claims human-like spatial and temporal summation. Robot not stated. Licence CC BY-NC-ND 4.0; no code.
- **Fit to the idea:** Graded pain with a passive fallback is useful for the "escalate or go passive" design. Neither source covers recruitment of neighbours.

### O. Distributed or decentralised legged control (snippets only)
- **Walknet (decentralised hexapod controller):** Neighbouring-leg influences coordinate local pattern generators; force is an analog input to its selector network.
- **Tegotae interlimb coordination (Owaki et al., 2017, Frontiers in Neurorobotics, 10.3389/fnbot.2017.00029):** Decentralised local sensory feedback per leg; validated on a physical hexapod, per snippet. Numbers not read.
- **Distributed learning of decentralised policies for articulated robots (arXiv 1901.08537):** Groups of joints sense torque and adapt locally; a body section reacts to impact without central commands. Robot details not read.
- **DMAP (cited in a morphology search):** distributed policy with one controller per joint; benefits grow under larger perturbations. Paper ID not confirmed; not read.
- **MASQ and SafeFall** are above.

### P. Sparse action and action-space limits (snippets only)
- **Reinforcement Learning With Sparse-Executing Actions via Sparsity Regularization (arXiv 2105.08666):** Actions that can only run for limited time; regularised toward sparse execution. General tasks, not locomotion.
- **APRL (arXiv 2310.17634):** Action-space regularisation for real quadruped locomotion so the policy does not explore falls. Snippet only.
- **MaskAdapt (arXiv 2603.29272):** Body-part masking with residual learning for physics characters; masking both legs is the hardest case without regularisation. Snippet only.
- **Fit to the idea:** These are the closest RL tools for sparse actuation, but none gates body parts from a trigger.

### Q. Synergy-based RL (snippets only)
- **SOLAR (NeurIPS 2022, arXiv 2210.15479, UNSURE id):** synergies over actuators with a low-dimensional action space.
- **Devyn-style learnable synergy matrix (NeurIPS 2026 poster):** policy in a reduced latent space mapped by a learnable synergy matrix; gains over SAC on humanoid and musculoskeletal benchmarks. Not read.
- **Fit:** Global low-dimensional action spaces, not region-based activation. A different axis from hot/cold.

### R. Minimal intervention and freezing-freeing (snippets only)
- **Todorov and Jordan (NIPS 2002), minimal intervention principle:** Deviations are left alone unless they threaten the goal; corrections can backfire under multiplicative noise. Uncontrolled-manifold framework by Scholz and Schoner. Valero-Cuevas et al. (2009) found consistent structured variability. A newer paper reports counterexamples (snippet).
- **Freezing and freeing DOFs (Bernstein; Latash review; arXiv 1712.05249 on scheduling):** Learners first fix DOFs, then release them. Evidence is contested. A 2017 arXiv paper notes robot models hard-code freezing schedules and proposes that they can emerge from optimisation.
- **Fit to the idea:** The minimal-intervention principle supports leaving cold parts alone. Freezing-freeing supports the promotion idea (practise frees more DOFs) but is contested. Neither is a robot reflex.

---

## Searches run (neutral terms, no names)
Modular and per-limb policies for damage and morphology; shared modular policies with graph structure; decentralised per-joint reflex control; whole-body tactile skin reactive control; event-triggered and sparse actuation for legged locomotion; synergy recruitment for humanoid balance and hip-ankle-stepping; body-transformer and graph policies; humanoid contact-triggered reflexes on G1; learned protective falls; per-leg MARL with limb failure; event-based humanoid RL with learned gating; collision detection, isolation and identification; withdrawal reflex intensity and spread; Walknet and Tegotae; action sparsity regularisation; robot pain reflex on skin; minimal intervention and uncontrolled manifold; freezing and freeing degrees of freedom.

## What nobody seems to have done
What I did not find, as a single system: a learned controller that (1) keeps the rest of the body cold, (2) activates only the part where contact or motion starts, (3) recruits adjacent joints outward in sequence when the local reaction fails, (4) keeps the trigger local rather than whole-robot, and (5) is tested on hardware under fast whole-body motion. Each piece exists separately: local contact reflex (ReflexArc, Babayeva; real robots, but no local joint gating and no escalation); graph-local messages (SMP, BoT, MERL; sim); per-limb decomposition (MASQ, Thor; always on); idle until a whole-robot event (SafeFall); graded withdrawal with spread (biology, robot pain models; snippets); collision isolation (classic model-based pipeline).

The absence is my search result, not a proof. Not every result was opened, and the motion-triggered variant (a part hot because it is moving) got no source at all.

## Best three to copy first
1. **ReflexArc** (https://arxiv.org/html/2611.04424): contact-to-reflex pipeline, 5 ms detection, reflex-as-observation with transparency, and the ablation design. Copy the localisation and the policy interface. Do not copy its all-joint solver if you want locality.
2. **Babayeva, Rustler, Hoffmann 2026** (https://arxiv.org/html/2607.22249, code https://humanoids-ctu.github.io/Nociceptive-Reflexes): skin-covered arm with graded pain gain, a trigger threshold, and three reflex variants to compare. Their result that the uniform, proximal reflex was judged most natural is the strongest reason to test whether neighbour recruitment should be proximal. Their own limit: no task-success test.
3. **SafeFall** (https://arxiv.org/html/2511.18509v1): the idle-until-event structure and the 50 Hz policy on a 200 Hz PD loop, as the template for the cold state.

Second tier: Body Transformer (https://arxiv.org/html/2408.06316, code https://sferrazza.cc/bot_site) for neighbour-only attention; Shared Modular Policies (https://arxiv.org/html/2007.04976) for per-joint module design.
