# 12 Promotion: practised skill moves from slow control into a fast automatic layer

## Summary
1. Policy distillation of several skill experts into one fast student is now routine in legged and humanoid locomotion, and real-hardware results exist (ANYmal D, Unitree G1). But the student usually loses performance (10.4% on average in one paper) and cannot handle unseen terrain without RL fine-tuning.
2. LLM-written code is executed directly in the papers found (Code as Policies). I found no paper that compiles or distils LLM code into a fixed fast policy on a robot; the closest is a simulation-only diffusion-policy paper.
3. Skill libraries that grow over time exist (LRLL, ViReSkill, ASPIRE). Admission is gated by simulation success or by replay of a successful run, not by a formal test of each new skill.
4. Verification gates exist as runtime shields and monitors (Aegis, FEARL). Both are fairly well-tested in simulation; FEARL has one small real-robot test (18 episodes). Nothing ties a shield to a promoted skill.
5. Human habit and automaticity evidence is real but thin for this purpose: a 2025 human study with 36 adults and a computational model. I could not open the classic animal review. No study measures a "promotion" of a skill into a faster layer.

Method: 5 neutral search queries, 13 pages opened (full HTML where possible). Europe PMC and arXiv HTML worked; PMC and Nature pages were blocked by a browser check or login redirect, so the two classic habit reviews are search-snippet only.

Who did which part (per source): locomotion distillation (X-Loco: Wang et al., Tsinghua/Shanghai AI Lab group; Parkour in the Wild: Rudin, He, Aurand, Hutter, ETH Zurich). LLM code and skills (Code as Policies: Liang et al., Google; LRLL: Tziafas and Kasaei, Groningen; ViReSkill: Kagaya et al.; code-to-action diffusion: Peschl et al., Qualcomm). Shields and verified safety (Aegis: Shi et al., 2025; FEARL: Corsi, Kim, Fox, UC Irvine). Habit and automaticity (Takeda et al. 2025 human study, Japan; Murray and Escola 2020, computational).

---

## Source blocks

### 1. X-Loco: Towards Generalist Humanoid Locomotion Control via Synergetic Policy Distillation
- Wang, Wang, Zhang, Shi, Zhao, Bai, Li et al., 2026, arXiv:2603.03733 (preprint). https://arxiv.org/abs/2603.03733 (full text: https://arxiv.org/html/2603.03733v1)
- **What was built:** Three privileged specialists (upright locomotion, fall recovery, whole-body coordination) distilled into one vision-based student with a mixture-of-experts network, specialist selection, annealed rollouts and random fall injection. Input is proprioception plus depth; output is joint targets from velocity commands.
- **On what:** Real Unitree G1 (23 actuated DoF per the paper), Jetson Orin NX onboard, RealSense D435i. Simulation training.
- **Loop speed:** Policy 50 Hz; PD tracking at 500 Hz; sim physics 200 Hz. End-to-end latency: UNSURE.
- **Key result:** Table I average success: X-Loco 0.939 upright locomotion vs MoRE 0.921 and PPO 0.799. Whole-body (no reference motion) 0.871 vs BeyondMimic 0.958, which has no locomotion or recovery. Table III ablation: 0.928 full vs 0.749 without MoE. Table IV: recovery under large disturbance 0.958 with fall injection vs 0.912 without.
- **Read:** full text (first 100,000 of 123,527 characters; the remainder not read).
- **Open code?** Project page only (x-loco-humanoid.github.io). No code release stated. Licence: UNSURE.
- **Fit:** Covers distillation of skill experts into one generalist and fall recovery on real G1 hardware. Does not cover promotion over time, runtime checks, or dance or kick. Fast motion is only described qualitatively.

### 2. Parkour in the Wild: Learning a General and Extensible Agile Locomotion Policy Using Multi-Expert Distillation and RL Fine-Tuning
- Rudin, He, Aurand, Hutter, 2025, arXiv:2505.11164 (preprint). https://arxiv.org/abs/2505.11164 (full text: https://arxiv.org/html/2505.11164v1)
- **What was built:** Nine terrain-specific RL experts distilled into one depth-image policy via DAgger, then RL fine-tuned on original plus 15 new terrains built from 3D scans of rubble. LSTM memory.
- **On what:** Real ANYmal D with four depth cameras; hardware deployment reported.
- **Loop speed:** Policy 50 Hz on onboard CPU; depth 15 Hz. Latency: UNSURE.
- **Key result:** Distillation drops success by 10.4% on average vs experts (Sec. 3.1). Fine-tuning gains 3.1% over experts. Table 4: on unseen scanned meshes, fine-tuned 94.9% vs distilled-only 14.9%. Climb down on stones: 54.4% fine-tuned, 92.4% after one more round.
- **Read:** full text (first 100,000 of 100,197 characters).
- **Open code?** None linked. Licence: UNSURE.
- **Fit:** Strongest evidence that distillation alone does not give a trustworthy fast layer: the distilled student fails on unseen terrain and needs RL to recover. This is the warning for promotion. Covers consolidation of several skills into one controller, on real hardware.

### 3. Code as Policies: Language Model Programs for Embodied Control
- Liang, Huang, Xia, Xu, Hausman, Ichter, Florence, Zeng (Google Robotics), 2022/2023, arXiv:2209.07753v4. https://arxiv.org/abs/2209.07753 (full text: https://arxiv.org/html/2209.07753)
- **What was built:** A code-writing LLM generates Python policy programs that call perception and control APIs; generated helper functions are created recursively. Code runs via Python exec.
- **On what:** Real UR5e arm, Everyday Robots mobile manipulator; simulated UR5e with gripper (tabletop); Gym CartPole for a reactive controller.
- **Loop speed:** Not reported.
- **Key result:** Table III simulated tabletop, long-horizon, unseen attributes and instructions: CaP 80.00 vs NL Planner 64.00 vs CLIPort 0.00. Table IV object selection: 96 (LMP) vs 68 (CoT) vs 39 (vanilla).
- **Read:** full text (first 100,000 of 108,036 characters).
- **Open code?** Code and videos linked at code-as-policies.github.io. Licence: UNSURE.
- **Fit:** Provides the "LLM writes code" half of the idea. It does not compile or distil the code into a faster policy, and it has no verification gate: generated code runs as written. Its latency is unmeasured, so it cannot be placed in a reflex budget.

### 4. ViReSkill: Vision-Grounded Replanning with Skill Memory for LLM-Based Planning in Lifelong Robot Learning
- Kagaya, Lakshmi, Ye, Yuan, Karlekar, Pranata, Murakami, Kinose, You, 2025, arXiv:2509.24219v1. https://arxiv.org/abs/2509.24219 (full text: https://arxiv.org/html/2509.24219v1)
- **What was built:** Replan on failure from the current scene; on success, store the executed plan as a skill and replay it without further LLM or VLM calls.
- **On what:** LIBERO and RLBench simulation; real UR5 with Robotiq gripper and RealSense camera.
- **Loop speed:** Not applicable (planning level). Model call counts: UNSURE.
- **Key result:** LIBERO average 0.78 vs Reflexion 0.71, REFLECT 0.66. RLBench 0.82 vs Reflexion 0.78. Real robot 15/20 (75%) across four tasks. Ablation without skill transfer 0.73 vs 0.78. Note: the paper states VoxPoser real-robot 30%, but its per-task counts sum to 7/20 (35%); I did not resolve this.
- **Read:** full text.
- **Open code?** None stated. Licence badge CC BY-NC-SA on the arXiv page, which applies to the paper.
- **Fit:** The skill memory grows with success and replays without a model call. This is the closest thing to "practised and proven" in the search, but the proof is only a success flag, with no variance reported and no check of the replayed skill beyond the success flag. Covers the library step, not any fast layer.

### 5. Lifelong Robot Library Learning: Bootstrapping Composable and Generalizable Skills for Embodied Control with Language Models (LRLL)
- Tziafas, Kasaei (University of Groningen), 2024, arXiv:2406.18746v2. https://arxiv.org/abs/2406.18746 (full text: https://arxiv.org/html/2406.18746)
- **What was built:** Wake-sleep lifelong agent. A frozen LLM writes policy code; an LLM explorer proposes tasks; a skill abstractor turns successful experience into new library functions. No gradient training.
- **On what:** PyBullet/Ravens tabletop simulation (41 templates); a dual UR5e real setup was tested after Gazebo training, with qualitative results only.
- **Loop speed:** Not reported.
- **Key result:** Table I average success on seen attributes / unseen attributes / unseen instructions: LRLL 96.9 / 97.1 / 86.6%; LLM-static 94.5 / 91.9 / 76.8%; CLIPort 84.5 / 25.5 / 2.2%. Table II forward / backward transfer: LRLL 88.1 / 93.5%, without sleep 80.6 / 89.6%. Sleep phase cuts experience-embedding RAM about 8x (Sec. IV-C).
- **Read:** full text.
- **Open code?** "Will become available" at gtziafas.github.io/LRLL_project; none yet. Licence: UNSURE.
- **Fit:** The library grows over time, and the "sleep" step is a form of consolidation. Verification is a success-condition program in simulation using privileged state. Whether abstracted skills are tested before being added: UNSURE, not described.

### 6. Synthesizing Efficient and Permissive Programmatic Runtime Shields for Neural Policies (Aegis)
- Shi, He, Yang, Žikelić, Lo, 2025, TOSEM; arXiv v3, arXiv:2410.05641. https://arxiv.org/abs/2410.05641 (full text: https://arxiv.org/html/2410.05641v3)
- **What was built:** Synthesis of a small programmatic runtime shield (linear policy plus switching threshold) that overrides unsafe actions from a neural policy. Counterexample-guided synthesis with Bayesian optimisation.
- **On what:** Simulation only: quadcopter, CartPole, pendulum, self-driving, 4-car platoon.
- **Loop speed:** Per-step overhead reduced 2.2x vs VRL; absolute values: UNSURE.
- **Key result:** 0 of 1000 violations with shield on all eight systems vs 79/1000 unshielded (Table 2, Sec 4.2). About 1.5x fewer interventions than VRL; synthesis time 3.0x faster than VRL (Sec 4.5).
- **Read:** full text, first 100,000 of 208,459 characters.
- **Open code?** Replication package mentioned (Sec 7); link not seen. Paper licence CC BY 4.0.
- **Fit:** Covers a runtime gate that can override a learned controller and is cheap to run. Simulation only, no hardware, no humanoid, no fast whole-body motion.

### 7. Verifiable Foundation Models for Robot Safety (FEARL)
- Corsi, Kim, Fox (UC Irvine), 2026, arXiv:2606.23754v1 (preprint). https://arxiv.org/abs/2606.23754 (full text: https://arxiv.org/html/2606.23754v1)
- **What was built:** Split policy: a large controller for perception and reasoning, and a tiny verified safety module (two-layer MLP, 32 units). ε-ProVe certifies a region offline; the shield passes the action through inside the certified region and replaces unsafe actions outside it.
- **On what:** Simulated Playground, Hello Robot Stretch 2 (indoor nav), Unitree GO2 (outdoor nav); one physical Stretch 2 sim-to-real test.
- **Loop speed:** Not reported.
- **Key result:** Table 2: zero violations shielded vs 1.3–2.7% unshielded across sim environments, with override rates 0.09–1.13%. Real Stretch 2, 18 episodes: 61.1% success for both shielded and unshielded, collisions 27.8% unshielded vs 0 shielded; shield active on 7.8% of steps (App G.3). Certified region sizes 78.9–99.4% (Table 3).
- **Read:** full text, first 100,000 characters.
- **Open code?** Not stated. Licence: UNSURE. Single preprint; not peer-reviewed as far as the text shows.
- **Fit:** The verification gate: prove the small fast module, let the big model stay outside it. This is the nearest match to "a skill is trusted only after a gate", and it did run on hardware once. Does not cover promotion of skills over time.

### 8. From Code to Action: Hierarchical Learning of Diffusion-VLM Policies
- Peschl, Mazzaglia, Dijkman (Qualcomm AI Research), 2025, arXiv:2509.24917v1. https://arxiv.org/abs/2509.24917 (full text: https://arxiv.org/html/2509.24917v1)
- **What was built:** A VLM writes API code for the subtask; a language-conditioned diffusion policy turns that code into low-level actions. This is the nearest to "compiling generated code into a learned fast policy".
- **On what:** Simulation only (ClevrSkills); the paper says so explicitly (App A).
- **Loop speed:** Not reported. 10 DDIM steps at inference, action chunk 8.
- **Key result:** Table 1: VLM+DP average 63.95% vs flat DP 28.19%; VLM+oracle 80.78% (L0+L1 levels).
- **Read:** full text (HTML).
- **Open code?** None linked. Licence: UNSURE.
- **Fit:** Shows generated plans can condition a fast learned low-level policy in simulation. No hardware, no verification gate, no latency number.

### 9. The basal ganglia mediate the inter-hemispheric transfer of complex tool-use skill
- Takeda, Takano, Nakamura, 2025, iScience 29(2):114523 (published 23 Dec 2025). Full text via Europe PMC (PMC12818111).
- **What was built:** Human study, not a robot. 36 right-handed adults analysed (38 recruited). Non-dominant left hand trained ~16 min on reverse-action pliers; control group held pliers. Resting fMRI before and after from premotor seeds.
- **On what:** Human participants, 3T fMRI.
- **Reaction time:** not applicable. Behaviour: transfer time improvement in the untrained right hand 12 s training vs 7 s control.
- **Key result:** Intervention x Group F(1,34)=7.48, ηp²=0.180, p<0.01. Between-hand correlation r=0.64, p=0.004 (training group only). Right PMd–right BG connectivity correlated with right-hand gain (Z=1.15, p<0.001); exact r UNSURE.
- **Read:** full text, first 100,000 of 145,369 characters.
- **Open code?** Not applicable.
- **Fit:** Human evidence that practice transfers motor control through premotor and basal-ganglia circuits, consistent with a "promote to a subcortical layer" picture. Small sample, short-term measures; the authors say so. Says nothing about a fixed fast reflex layer.

### 10. Remembrance of things practiced with fast and slow learning in cortical and subcortical pathways
- Murray, Escola, 2020, Nature Communications 11:6441. Full text via Europe PMC (PMC7758336).
- **What was built:** A computational model (one striatal perceptron with cortical and thalamic inputs). Not an animal or human experiment. It is motivated by earlier rat lever-press data, which it does not rerun.
- **On what:** Simulation.
- **Key result:** Repeated patterns keep near-zero error after about N_x + N_y later patterns (Fig. 3–4); exact error values UNSURE from the visible text. The cortex-to-striatum transfer claim from the search snippet was not confirmed in the text I read.
- **Read:** full text, first 100,000 of 170,567 characters.
- **Fit:** Theory of how a practised skill can move from a fast cortical learner to a slower subcortical store. Relevant to the promotion idea, but it is a model, not data.

### 11. Habit-formation reviews (Yin and Knowlton; Ashby, Turner and Horvitz)
- Search snippets only. Full text was blocked (PMC browser check; Nature login redirect). Not read.
- Snippet claims (not verified against the text): practice shifts control from associative to sensorimotor cortico-basal-ganglia circuits; habit is operationally reduced goal sensitivity; striatum also contributes to early learning.
- Read: abstract or snippet only. Treat as UNSURE.

---

## What nobody seems to have done
I ran five neutral searches: policy distillation into one controller; LLM code to fast policy; growing skill libraries; motor automaticity in humans; runtime monitors for learned policies. None of the papers opened takes a skill that a robot has proven in practice and moves it into a fixed, fast, separately verified layer, then measures the speed gain or the failure rate of the promoted version on hardware. The nearest pieces are: distillation (X-Loco, Parkour), a verified fast module behind a big controller (FEARL), and a library that grows on success (ViReSkill, LRLL). The promotion gate itself (a skill is trusted only after simulation test and runtime monitor, then moved down) was not found as one system. This is a small search; a wider one may find it.

## Best three to copy first
1. **FEARL (2606.23754)** for the gate: a small verified module plus a certified region, with the real-robot test. Its 18-episode test is small; treat as a proof of direction only.
2. **Parkour in the Wild (2505.11164)** for distillation on real hardware, and for the warning that a distilled-only student fails on unseen terrain (14.9%) until RL fine-tunes it (94.9%).
3. **X-Loco (2603.03733)** for specialist-to-generalist distillation on a G1 at 50 Hz, with fall recovery on the same robot.

Honest caveats: Aegis (simulation shield, 0/1000 violations) is the cleanest runtime-gate number; ViReSkill's real-robot count conflicts with its own stated VoxPoser number; the classic habit reviews were not read in full.
