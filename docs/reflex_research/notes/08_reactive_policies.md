# 08 Reactive policies: slow visual policy + fast touch/force correction

## Summary
1. Several 2025-2026 policies split a slow visual planner from a fast tactile or force correction path. The best-documented is Reactive Diffusion Policy (RDP, arXiv 2503.02881), real hardware.
2. Slow rates in these papers are 1-2 Hz (RDP latent policy), 10 Hz (M2-ResiPolicy, FA-RDP low mode), and about 9 Hz effective (TIDAL, sim). Fast rates are 24 FPS sensor-driven with interpolation above 500 Hz (RDP), 60 Hz (M2-ResiPolicy), 30 Hz (FA-RDP high mode), and 117.7 Hz (Fast-in-Slow System 1).
3. Gains from removing the fast layer are reported directly only in M2-ResiPolicy (+3 to +17 points, real robot) and, weakly, in TIDAL (sim). RDP's perturbation gains are against Diffusion Policy baselines, not against an RDP with the fast layer removed.
4. Most VLA "fast" work is about latency or asynchronous inference, not a reflex. Only ForceVLA fuses force, and it runs at one rate with no separate reflex head.
5. None of these reports a slip, stumble, or whole-body recovery test on a humanoid. Coverage of the hot/cold, recruitment, and promotion ideas is essentially absent.

## Sources

### 1. Reactive Diffusion Policy: Slow-Fast Visual-Tactile Policy Learning for Contact-Rich Manipulation
- Xue et al. (Han Xue first author), 2025, RSS 2025. https://arxiv.org/html/2503.02881v3 (also v1 abstract https://arxiv.org/abs/2503.02881). Project: https://reactive-diffusion-policy.github.io
- **What was built:** Slow latent diffusion policy predicts action chunks at low rate. A fast asymmetric tokenizer (AT) refines them from tactile/force input. Also TactAR, an AR teleop system with tactile/force feedback. **Real robot:** two Flexiv Rizon 4 arms, Flexiv Grav grippers, GelSight Mini, modified MCTac, joint torque sensors.
- **Loop speed / reaction time:**
  - Slow policy (LDP): 1-2 Hz (Intro; Appendix F). Inference 100 ms on RTX 4090 (Table I). Diffusion Policy inference 120 ms (Table I).
  - Fast policy (AT): tactile/force input at 24 FPS (Sec. V-A5), capped by the GelSight 25 FPS limit. Intro says "20-30 Hz". Appendix F says interpolated actions go to the robot at over 500 Hz. AT inference under 1 ms (Table I).
  - Internal inconsistency: 20-30 Hz (Intro) vs 24 FPS (Sec. V-A5). I use 24 FPS.
- **Key result (perturbation, perturbation after contact, Table II Peeling):** DP 0.19; DP w. tactile emb. 0.15; RDP (GelSight) 0.80; RDP (MCTac) 0.79; RDP (Force) 0.88.
- **Key result (perturbation after contact, Table III Wiping):** DP 0.25; DP w. tactile emb. 0.15; RDP (GelSight) 0.50; RDP (Force) 0.80.
- **Key result (all conditions, Table II Peeling):** DP 0.44; RDP (Force) 0.95.
- **Key result (Table III Wiping, All):** DP 0.57; RDP (Force) 0.87.
- **Key result (Table IV Bimanual Lifting, All):** DP 0.00; RDP (GelSight + MCTac) 0.48; RDP (Force) 0.70.
- **Gain without the fast layer:** No direct run of RDP with the AT removed was visible. Closest: AT with action and tactile concatenated into the encoder drops average score 0.95 to 0.58 (Appendix G, Table VI). Force-only drops 0.95 to 0.48. The paper says "over 35%" improvement against DP baselines (Sec. V-B).
- **Scores, not success rates:** the paper reports task scores in 0-1. Perturbation is "human moves the object after contact" (Sec. V-A4).
- **Read:** full text (v3 HTML; last 5 k characters of ~105 k not read).
- **Open code?** Code and videos linked from project page. No code licence stated.
- **Fit to the idea:** Covers slip and contact-state correction with touch/force (wiping, peeling, insertion-like contact). It is a single-arm/bimanual hand-level correction, not whole-body. No notion of recruitment outward, no promotion. Tactile is in the fast path only, not a reflex with its own policy.

### 2. Master-Micro Residual Correction with Adaptive Tactile Fusion and Force-Mixed Control for Contact-Rich Manipulation (M2-ResiPolicy)
- Li et al. (Xingting Li first author), 2026-03-16, arXiv 2603.15152. https://arxiv.org/html/2603.15152
- **What was built:** Master-guidance policy (MGP) at 10 Hz produces a 7D end-effector action chunk. Micro-residual corrector (MRC) at 60 Hz adds residuals using TCP wrench. Force-mixed PBIC execution layer at 125 Hz. Hybrid impedance layer. **Real robot:** UR7e arm, GELLO teleop, two RealSense D435, two fingertip XENSE-G1 visuotactile sensors.
- **Loop speed / reaction time:** Slow 10 Hz; MRC 60 Hz; execution 125 Hz (Abstract; Sec. III-C; Fig. 2 caption). Wrench logged at 60 Hz, aligned to 10 Hz steps by strided convolution (Sec. III-A, III-C).
- **Key result (Table I, average score):** DP 0.55; RDP (Tactile) 0.87; RDP (Force) 0.82; M2-ResiPolicy 0.94.
- **Key result (Table II, full model vs removing the fast correction):**
  - Chip Transfer: full 93% vs w/o MRC 90% (+3).
  - Surface Wiping: 97% vs 93% (+4).
  - Plug Insertion: 80% vs 67% (+13).
  - Block Assembly: 87% vs 70% (+17).
  - Other removals (adaptive fusion, impedance) also reported in Table II.
- **Disturbance tests (Sec. IV-D):** chip stiffness/shape variation, wiping material variation, vertical position error (+0.8 cm), lateral offset (1 cm). **Qualitative only**, no numbers. "Regulates downward motion" under premature contact.
- **Read:** full text.
- **Open code?** None stated.
- **Fit to the idea:** This is the closest to a "fast reflex correction on top of slow skill" with a measured fast-layer ablation. It is arm/gripper-level, not whole-body. Disturbance evidence is qualitative only.

### 3. FA-RDP: A Frequency-Adaptive Reactive Diffusion Policy for Contact-Rich Manipulation
- Zhuo et al. (Lifeng Zhuo first author), 2026-07-30, arXiv 2607.28596. https://arxiv.org/html/2607.28596
- **What was built:** RDP extension. A low-frequency mode and a high-frequency mode with an indicator that switches between them; high-frequency mode distilled. A 100 Hz command layer interpolates and applies force compensation. **Real robot:** Flexiv Rizon 4R leader, Rizon 4s follower, follower F/T sensor, wrist iPhone fisheye camera, third-view USB camera.
- **Loop speed / latency:** Low-frequency mode 10 Hz (horizon 16). High-frequency mode 30 Hz (horizon 48). Inference below 50 ms (low), below 30 ms (high). Command layer 100 Hz (Sec. IV-D).
- **Key result (Table I, 20 trials per method per task):** DP 10.0%; RDP 35.0%; ImplicitRDP 51.7%; Regression policy with force 20.0%; FA-RDP 81.7% (Box 14/20, Button 18/20, Switch 17/20).
- **Gain without the fast layer:** No ablation labelled "without the fast layer". Table II: high-frequency distilled-only policy averages 61.7%, so switching adds +20.0 points. Table III: undistilled high-frequency-only 20.0%.
- **Disturbance tests:** none described.
- **Read:** full text.
- **Open code?** Code and demos at fa-rdp.github.io. No licence stated.
- **Fit to the idea:** Covers frequency adaptation (fast when contact). It does not report a disturbance test and is not a separate reflex layer.

### 4. TIDAL: Temporally Interleaved Diffusion and Action Loop for High-Frequency VLA Control
- Sun et al. (Yuteng Sun first author), 2026-01-21, arXiv 2601.14945. https://arxiv.org/html/2601.14945v1
- **What was built:** A VLM runs once per 16-step macro cycle (semantic cache). A high-frequency micro loop interleaves single-step flow integration with execution. **Platform:** simulation only (RoboCasa, MuJoCo); Jetson AGX Orin with TensorRT. Authors say real-robot deployment is in progress.
- **Loop speed / latency:** Micro inference about 19 ms; 4-step chunks at 50 Hz (about 80 ms). Effective about 9 Hz (weighted inference about 30 ms plus 80 ms execution). Baseline 93 ms + 320 ms, about 2.4 Hz (Sec. IV-A4). Intro says 110 ms cycle, Sec. IV-A4 says about 100 ms: internal inconsistency. Paper claims "4x" but 9/2.4 is about 3.75x.
- **Key result (Table I, Dynamic Easy, paused):** baseline 0.31; TIDAL 0.61 (+0.30, about 2.0x). Dynamic Hard: 0.16 vs 0.36. Static Official: 0.5925 vs 0.5094 (regression).
- **Disturbance / reactivity (Table V, non-paused):** baseline 0.31 to 0.09 (about 29% retained); TIDAL 0.61 to 0.30 (about 49% retained). Benchmark: moving targets 0.04-0.06 m/s, 90-degree turns.
- **Gain without the fast loop:** not directly measured. Table II ablation (Dynamic Easy): TIDAL without motion features 0.33; base + motion 0.44; full 0.61.
- **Read:** full text.
- **Open code?** None linked. CC BY-SA on the HTML page only.
- **Fit to the idea:** Speed/interleaving for a VLA, sim only, no touch or force. Covers the "fast reactive loop" for moving targets. Not a contact reflex.

### 5. Fast-in-Slow: A Dual-System Foundation Model Unifying Fast Manipulation within Slow Reasoning (FiS-VLA)
- Chen et al. (Hao Chen first author), 2025-06-02, arXiv 2506.01953. https://arxiv.org/html/2506.01953v1
- **What was built:** A VLM (System 2, slow) with an embedded fast execution module (System 1) that shares parameters. **Platforms:** RLBench/CoppeliaSim with Franka Panda (sim); AgileX and AlphaBot dual-arm (real).
- **Loop speed:** System 1 117.7 Hz on RTX 4090 with chunk 8 (Abstract). Table 1: FiS-VLA 21.9 Hz at chunk 1, vs π0 13.8, CogACT 9.8, OpenVLA 6.3 Hz. Ratio 1:4 System 2 to System 1. No System 2 Hz stated. No latency in ms.
- **Key result:** sim mean 0.69 vs CogACT 0.61 and π0 0.55 (Table 1). Real: 68% AgileX (π0 59%); 74% AlphaBot (π0 61%) (Table 2).
- **Gain without the fast module:** not found in visible text (appendix truncated). Removing autoregressive loss: 69% to 62% (Sec. 4.2).
- **Disturbance tests:** none (generalisation to objects, backgrounds and lighting only).
- **Read:** full text, first 100 k characters of ~114 k.
- **Open code?** Not stated. Project page fast-in-slow.github.io.
- **Fit to the idea:** Fast action path inside a VLA. No touch or force, no disturbance test.

### 6. ForceVLA: Enhancing VLA Models with a Force-aware MoE for Contact-rich Manipulation
- Authors UNSURE (not captured in fetched text), 2025, NeurIPS 2025. arXiv 2505.22159 (v3 HTML). https://arxiv.org/html/2505.22159v3
- **What was built:** π0-based VLA with force tokens fused via a force-aware MoE (FVLMoE) during action decoding. Single rate: no separate fast layer. **Real robot:** Flexiv Rizon 7-DOF with Dahuan gripper; force is an estimated external wrench (Sec. 6).
- **Loop speed:** not stated. Only camera rates (30 FPS).
- **Key result:** average success 60.5% over five tasks vs 37.3% (or 40.2%; the paper is inconsistent) for π0 without force. Cucumber peeling: 14.12 cm length, 7 strokes vs 13.17 cm / 10 strokes for π0 with force.
- **Gain without FVLMoE:** Table 3: linear before VLM 55%, MoE before VLM 0%, concatenate after VLM 60%, ForceVLA 80%. Task set not named in the table. Not directly comparable with the Figure 5 numbers.
- **Disturbance (Table 2):** Unstable Socket: ForceVLA 20%, π0 w/o F 10%, π0-fast w/ F 30%. Visual Occlusion: 90% vs 60%. Average 63.78%.
- **Read:** full text (v3 HTML).
- **Open code?** "Code and data will be released" at sites.google.com/view/forcevla2025. No licence stated.
- **Fit to the idea:** Force input for a VLA, not a reflex. Relevant as a force baseline. Its Unstable Socket result shows a force-fused VLA does not beat the fast-force baseline there.

### 7. Reflex: Real-Time Vision-Language-Action Control through Streaming Inference
- Guo and Liu (Yuanchun Guo first author), arXiv 2607.14695 (v2 page dated 2 Dec 2026). https://arxiv.org/html/2607.14695
- **What was built:** Asynchronous streaming for flow-matching VLAs; vision thread (VLM) and policy thread decoupled; a learned or heuristic future-state predictor for latency compensation. Not a fast reflex head. **Platforms:** AgileX PiPer real robot (180 episodes); LIBERO and Kinetix sim.
- **Loop speed / latency:** 50 Hz stable streaming. Reaction latency (Table 1): Pi0.5 LIBERO 156.5 ms to 82.5 ms (-47%); Pi0 LIBERO-Long 226.8 to 105.2 ms (-54%). Inference speedup 2.58x on Pi0.5 (Table 7).
- **Key result (real, Table 2, Sync / Async-naive / Reflex):** Pick-Place 65 / 62 / 76; Articulated 52 / 48 / 66; Dynamic Recovery 38 / 32 / 55 (% ±).
- **Key result (sim, Table 3):** LIBERO-Long Pi0.5 68.8 to 72.4; Pi0 71.0 to 75.0.
- **Disturbance:** "Dynamic Recovery" real task; no quantified perturbation metric. Figure 9 delay ablation (values only in figure): +11 pp over removing predictor.
- **Read:** full text.
- **Open code?** github.com/9yc/Reflex. No code licence stated (CC BY-NC-SA 4.0 on the paper).
- **Fit to the idea:** Latency and asynchronous loop, not a touch or force reflex. Useful as the "no fast layer, just async" baseline in the same spirit.

## Gain over the version without the fast layer (summary)
| Source | Fast layer removed | Result |
|---|---|---|
| M2-ResiPolicy | w/o MRC (60 Hz residual) | +3 Chip, +4 Wiping, +13 Plug, +17 Block (real) |
| TIDAL | no fast loop / motion features | 0.33 to 0.44 to 0.61 (sim; not a clean removal) |
| FA-RDP | high-frequency-only vs switching | +20.0 pts (not a clean removal) |
| RDP | AT with action+tactile concatenated; force-only | 0.95 to 0.58; 0.95 to 0.48 (not a full removal) |
| ForceVLA | no FVLMoE | 80% vs 60% (task set unclear) |
| Reflex | async-naive vs Reflex | Dynamic Recovery 32 to 55 (real) |

## Disturbance tests (summary)
- RDP: human moves object after contact. Peeling 0.19 (DP) to 0.88 (RDP Force). Wiping 0.25 to 0.80.
- TIDAL: moving target, non-paused. Retention 29% (baseline) vs 49% (TIDAL).
- ForceVLA: unstable socket 20% (best VLA) vs 30% (π0-fast with force).
- M2-ResiPolicy: lateral 1 cm and vertical +0.8 cm; qualitative only.
- Reflex: real "dynamic recovery" task, no metric.
- None tests a stumble, push, or whole-body fall.

## What nobody seems to have done
Searched: "Reactive Diffusion Policy slow fast visuotactile", "slow fast policy tactile force feedback", "vision-language-action fast reflex residual head", and the follow-up names above. None of the papers opened (RDP, M2-ResiPolicy, FA-RDP, TIDAL, FiS-VLA, ForceVLA, Reflex) reports:
- a whole-body or humanoid reflex (only arms and grippers);
- a hot/cold or neighbour-recruitment scheme;
- promotion of a practised skill into the fast layer;
- a slip-and-re-catch or pain/withdrawal test;
- a quantified disturbance with a fast-layer-removed control on the same task, except M2-ResiPolicy's real-robot ablation.
Search depth: 3 WebSearch calls and 7 WebFetch calls. Not exhaustive; no humanoid-specific search was run.

## Best three to copy first
1. **M2-ResiPolicy (arXiv 2603.15152):** 10 Hz guidance plus 60 Hz residual corrector, with a measured removal ablation on a real arm.
2. **RDP (arXiv 2503.02881):** the reference slow-fast touch/force design, with the perturbation-after-contact protocol.
3. **TIDAL (arXiv 2601.14945):** interleaved slow-fast loop with a dynamic (moving-target) disturbance benchmark; sim only.
