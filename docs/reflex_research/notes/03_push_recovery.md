# 03 Push and stumble recovery (humanoid)

1. Real-robot push recovery exists for G1 and H1-2, but almost all G1 results are qualitative videos or sim-only numbers.
2. Quantified hardware pushes are rare. Booster T1 took a 10 kg ball from 1.3 m (about 50 N·s, estimated). Poddar et al. got 10/10 upright recoveries on H1-2 with no push magnitude given.
3. Simulation numbers go far higher: RecoverFormer reports 100% recovery at 50-100 N and 68% at 250-300 N on a G1 model (sim only).
4. Classic ankle/hip/stepping and capture-point control is well established (SURENA-Mini, 100 Hz, hardware, qualitative). Learned policies now cover the same strategies end to end.
5. Missing everywhere: a reflex-layer benchmark with push size, delay, and success on the same hardware, and any hot/cold or neighbour recruitment design.

Notation: "N·s" is impulse. Where a paper gives only force (N), the duration is stated in the notes. UNSURE marks anything not confirmed on a page I opened.

---

## Sources

### 1. Reactive Stepping for Humanoid Robots using RL: Application to Standing Push Recovery on the Exoskeleton Atalante
- Duburcq, Schramm, Boéris, Bredeche, Chevaleyre. 2022. IROS 2022.
- URL: https://arxiv.org/abs/2203.01148 (full text: https://arxiv.org/html/2203.01148)
- **What was built:** RL standing push-recovery policy with stepping, on a lower-limb medical exoskeleton (Atalante). Not a free humanoid.
- **On what:** Real robot (Atalante exoskeleton) plus simulation.
- **Loop speed:** Policy outputs velocity targets at 25 Hz; low-level PD at 100 Hz. Episodes 60 s.
- **Key result:** Training pushes are 800 N peak, 400 ms, bell-shaped, every 3 s with 2 s jitter (Sec. IV-A4). Sim impulse about 190 N·s for sagittal pelvis pushes (Sec. V-C). Hardware results are qualitative ("out-of-the-box" transfer on several units, Sec. V-D). No hardware success rate or force limit reported.
- **Read:** full text.
- **Open code?** Not checked.
- **Fit:** Stepping push recovery with sim-to-real transfer and proprioception only. Does not cover humanoid whole-body, hot/cold, or delay tests.

### 2. Push Recovery of a Position-Controlled Humanoid Robot Based on Capture Point Feedback Control
- Shafiee-Ashtiani, Yousefi-Koma, Mirjalili, Maleki, Karimi. Year not on page; arXiv 1710.10598 (2017). Venue not checked.
- URL: https://arxiv.org/abs/1710.10598 (read via https://ar5iv.labs.arxiv.org/html/1710.10598)
- **What was built:** Capture-point feedback push recovery on the kid-size SURENA-Mini using ankle and hip strategies.
- **On what:** Real robot (SURENA-Mini, position-controlled).
- **Loop speed:** 100 Hz from the embedded PC to Dynamixel servos (Sec. IV-A).
- **Key result:** Push size not given ("severe", ball released from a constant height). Without the controller the robot fell; with it, it recovered using ankle and hip (Fig. 6). No success rate or trial count.
- **Read:** full text (HTML via ar5iv).
- **Open code?** Not checked.
- **Fit:** Ankle and hip strategy with capture-point feedback on real hardware, not learned. Covers the classic baseline. No delay or stepping-threshold numbers.

### 3. On the Emergence of Whole-body Strategies from Humanoid Robot Push-recovery Learning
- Ferigo, Camoriano, Viceconte, Calandriello, Traversaro, Rosasco, Pucci. 2021. arXiv 2104.14534.
- URL: https://arxiv.org/abs/2104.14534 (full text: https://arxiv.org/html/2104.14534)
- **What was built:** Deep RL push-recovery policy with whole-body (ankle, hip, stepping, and momentum-like) strategies emerging.
- **On what:** Simulation only (iCub model, Ignition Gazebo, DART). Real transfer listed as future work.
- **Loop speed:** Policy 25 Hz; physics and PID at 1000 Hz; joint velocity limit ±180 deg/s.
- **Key result:** Training push 200 N for 200 ms every about 5 s (Sec. IV-D; about 40 N·s). Planar tests 50-700 N in 25 N steps. Counteracted 0-200 N in training range; robust to 200-300 N out-of-sample in all directions and up to 400 N in some (Sec. VI-C). Random base pushes: average 9 consecutive 300 N, 0.2 s pushes withstood (Sec. VI-D). Per-cell success rates only in Fig. 3.
- **Read:** full text.
- **Open code?** Not checked.
- **Fit:** Whole-body strategies from learning, with push counts. Not on hardware. Relevant to chest/elbow compensation (Sec. VI-E: 17 pushes for base, 10 for elbow, 5 for chest, sim).

### 4. Reactive Stepping / Valkyrie transfer (Yang et al., Humanoids 2018)
- Yang et al. 2018. Humanoids 2018. Full text not opened.
- URL: not verified (cited in the Duburcq abstract text that was read).
- **What was built:** Sim-trained policy transferred to a real Valkyrie humanoid; ankle, hip, stepping and foot-tilt behaviour emerged.
- **On what:** Real robot (Valkyrie) per search snippet; UNSURE.
- **Key result:** Snippet claims a 108 N·s shin impulse test, not in training, produced stepping. UNSURE: not checked against the paper.
- **Read:** search snippet only.
- **Fit:** Potentially the strongest real humanoid stepping evidence with impulse. Needs verifying before use.

### 5. Stubborn: A Streamlined and Unified RL Framework for Robust Motion Tracking and Fall Recovery for Humanoids
- Yang, Ren, Weng, Liu, Kong (SUSTech). 2026. arXiv 2606.12814 (v2).
- URL: https://arxiv.org/abs/2606.12814 (full text: https://arxiv.org/html/2606.12814)
- **What was built:** One RL policy for motion tracking and fall recovery.
- **On what:** Simulation for quantitative results; physical 29-DoF Unitree G1 for qualitative deployment (Sec. IV-D, LAFAN1 and AMASS motions).
- **Loop speed:** 50 Hz (Sec. III-A).
- **Key result:** Sim recovery table (Table II, 40 perturbations): 90.0% at 0.15 m threshold, 100% at 0.25 m for "Ours". Pushes described as "5 m/s" in sim, application method not stated (UNSURE). No real push magnitudes, no real success rates, no delay tests.
- **Read:** full text.
- **Open code?** Not checked.
- **Fit:** Fall recovery and get-up on real G1, qualitative. Stumble recovery partly. No hardware numbers.

### 6. RecoverFormer: End-to-End Contact-Aware Recovery for Humanoid Robots
- Zihui Liu (Stanford). 2026. arXiv 2604.22911 (v1, 24 Apr 2026).
- URL: https://arxiv.org/abs/2604.22911 (full text: https://arxiv.org/html/2604.22911)
- **What was built:** Transformer policy using a 50-step history of proprioception and contact-region distances, outputting 29 joint targets. Contact-aware recovery, including walls.
- **On what:** Simulation only (MuJoCo, G1 model). Sim-to-real is future work.
- **Loop speed:** Policy 50 Hz; physics 200 Hz; PD tracking at 50 Hz (Sec. III, V).
- **Key result:** Torso impulses 50-300 N over 0.1 s, 8 directions (Sec. V). Open-floor recovery (Table I): 100% at 50 and 100 N, 85% at 150 N, 79% at 200 N, 68% at 250 and 300 N. Table III at 150 N: nominal 93.5%, mu=0.3 91.5%, 30 ms latency 89.0%, +25% mass 75.5%. Note: 150 N is 85.0% in Table I but 93.5% in Table III; the paper does not explain. No N·s or m/s given.
- **Read:** full text.
- **Open code?** Not checked.
- **Fit:** The best-documented push-size-to-success curve for a G1, with delay (30 ms only). Sim only, so it does not prove hardware success.

### 7. BFM-Zero: A Promptable Behavioral Foundation Model for Humanoid Control Using Unsupervised RL
- 2025 (arXiv 2511.04131). Authors and venue not checked.
- URL: https://arxiv.org/abs/2511.04131 (full text: https://arxiv.org/html/2511.04131)
- **What was built:** Zero-shot behavioural foundation model; real G1 kicks, pushes and yanks, with recovery and resumed tracking.
- **On what:** Real Unitree G1 plus IsaacLab/sim.
- **Loop speed:** Sim 200 Hz; "control frequency is 50 Hz" (Sec. 3), hardware rate not stated separately.
- **Key result:** Real-robot disturbance tests are qualitative: "absorbs a hard push with one smooth rear step" and "naturally stands up" after a yank (Sec. 3.2, Fig. 7). No force, impulse, or success numbers. Appendix G has only tracking error (MPJPE 1.14 real vs 0.78 sim). Appendix H mentions pushes qualitatively.
- **Read:** full text (ends at about 100k characters; Appendix G/H read).
- **Open code?** Not checked.
- **Fit:** Shows a G1 real push-recovery behaviour from a foundation policy, not quantified. Covers "promotion"-like reuse, not reflex timing.

### 8. Embedding Classical Balance Control Principles in RL for Humanoid Recovery
- Poddar, McCrory, Penco, Clark, Sevil, Griffin. 2026. arXiv 2603.08619.
- URL: https://arxiv.org/abs/2603.08619 (full text: https://arxiv.org/html/2603.08619)
- **What was built:** RL recovery that embeds classical balance principles (ankle/hip/stepping-style) with zero-shot deployment.
- **On what:** Real Unitree H1-2 plus MuJoCo sim-to-sim.
- **Loop speed:** 50 Hz on hardware (Sec. IV-C), policy run via OpenCV DNN.
- **Key result:** 10 hardware trials from supine, seated, kneeling, crouched: upright recovery in 10/10 (100%). 3 of 10 had transient high-frequency joint oscillation. Hardware push size not given. Sim training impulses 50-300 N over 0.1-0.2 s (Sec. III-G). Random joint-command delay 10-40 ms in training only.
- **Read:** full text.
- **Open code?** Not checked.
- **Fit:** Only H1-2 with hardware success count, though the push magnitude is missing. Delay tested in sim only.

### 9. Booster Lab: A Data-Centric Pipeline for Learning Deployable Humanoid Locomotion Policies
- 2026. arXiv 2606.27813.
- URL: https://arxiv.org/abs/2606.27813 (full text: https://arxiv.org/html/2606.27813)
- **What was built:** Locomotion pipeline deployed on Booster T1, with external impact tests.
- **On what:** Real Booster T1 (primary); K1 only preliminary.
- **Loop speed:** Policy 50 Hz (decimation 4 at 0.005 s physics).
- **Key result:** 10 kg ball released from 1.3 m (Sec. IV-B, Fig. 5): impulse estimated up to about 50 N·s (my check: sqrt(2gh)=5.05 m/s, times 10 kg, about 50 N·s, consistent). Robot recovered without falling; no percentage or trial count. No force in N. No delay tests.
- **Read:** full text.
- **Open code?** Not checked.
- **Fit:** Largest hardware impulse I found with a number, on a T1 (not G1/H1). Recovery is binary and anecdotal.

### 10. ADAPT: Analytical Disturbance-Aware Policy Training for Humanoid Locomotion
- Lyu, Jia, Zuo, Lu, Han, Li, Ma, Li, Li, Yang (NTU MARS Lab). 2026. arXiv 2606.16542 (v1, 15 Jun 2026).
- URL: https://arxiv.org/abs/2606.16542 (full text: https://arxiv.org/html/2606.16542)
- **What was built:** Disturbance observer added during RL training.
- **On what:** Real Unitree G1 (sim and real, Sec. 4, Appx. B).
- **Loop speed:** Policy and observer 50 Hz on laptop; odometry 100 Hz on robot; motor PD onboard; sim 200 Hz.
- **Key result:** Real pushes are operator push/pull on torso and shoulder with no magnitude. Hand loads 1, 2, 4 kg at 0.8 and 1.1 m/s; 3 trials per condition. No success rates; continuous drift metrics only. Sim torso pulls 0-60 N (train max 40 N).
- **Read:** full text.
- **Open code?** Not checked.
- **Fit:** Real G1 disturbance estimation, which is closest to a reflex-style "observe then correct" loop. No delay measured; the paper notes observer delay on impulsive pushes (Sec. 6).

### 11. Multi-behavior distillation and reinforced fine-tuning (arXiv 2511.06371) and P-BFM (arXiv 2610.15833)
- Snippet-level only, not opened. Both report G1 push recovery on hardware, the first from supine/prone starts, the second with a depth camera for steps over obstacles.
- UNSURE: no numbers verified.

---

## What nobody seems to have done (as far as my searches show)
Searches run (neutral terms): humanoid push recovery stepping learned policy real hardware; Unitree G1 push recovery RL disturbance hardware; capture point humanoid push recovery ankle hip stepping; humanoid push impulse N·s success hip stepping sim-to-real 2025. Results: a G1 or H1 paper that reports a push in N·s or m/s, a hardware success rate over many trials, and a latency sweep together is not found. Sim papers (RecoverFormer) give force curves; hardware papers give binary or qualitative results. No hot/cold or neighbour-recruitment design found, and no reflex layer below a skill layer.

## Best three to copy first
1. RecoverFormer (https://arxiv.org/html/2604.22911): push-size curve and latency row to copy as a sim benchmark format. Sim only.
2. Poddar et al. H1-2 (https://arxiv.org/html/2603.08619): 10-trial hardware protocol with the 50 Hz policy and sim delay randomisation.
3. ADAPT on G1 (https://arxiv.org/html/2606.16542): disturbance observer as a fast reflex-like estimator, real G1 at 50 Hz.
