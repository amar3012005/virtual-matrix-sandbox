# 07 Layered brains: slow reasoning, skill and fast whole-body layers

## Summary (plain words)
1. Every modern humanoid stack that I could verify splits control into a slow vision-language layer (about 1 to 10 Hz) and a fast action or whole-body layer (about 25 to 200 Hz). The slow layer decides what to do; the fast layer does the motion.
2. Helix (company blog) claims 7-9 Hz for the slow layer and 200 Hz for the fast layer. It has no paper and no success numbers, so treat it as a claim.
3. The most useful measured evidence is in GR00T N1 (10 Hz / 120 Hz), SONIC (50 Hz tracker under a 10 Hz planner) and LeVERB (10 Hz / 50 Hz, simulation benchmark). Where the fast layer runs alone, it can track or replay motion, but it does not pick goals (SONIC, LeVERB ablation).
4. Subsumption (Brooks 1986) is the origin of "lower layers keep running while higher layers add behaviour". Three-layer architectures (Gat, 1998) add a sequencer between a reactive layer and a deliberative planner. Neither paper, as far as I could check, gives a Hz rate; the 1986 full text was not readable here.
5. Not found: Boston Dynamics or 1X layered-control numbers. Gap reported below. No source in this note tests a reflex layer against push, slip or stumble under the hot/cold recruitment idea.

## Method note
- Searches used neutral technical words. Company and product names were kept out of the search queries. One company page (Helix blog) was fetched only because it appeared in a search result; no company name was put into a URL by me.
- Note on search results: several results came from third-party summaries (alphaxiv, a survey). Those are marked where they were used, and I did not rely on them for numbers.
- Brooks PDFs: DTIC returned HTTP 403; the UC Davis and UW copies returned binary or a login page. The Allen layer description below comes from a search summary and is UNSURE.

---

## Sources

### 1. Helix (Figure AI), company blog post, 2025
- **Title:** "Helix: A Vision-Language-Action Model for Generalist Humanoid Control"; authors: company team (no paper); year 2025; venue: company blog; URL: https://www.figure.ai/news/helix
- **What was built:** Upper-body VLA on a humanoid. System 2 (7B open-weight VLM) produces a latent vector; System 1 (80M-parameter transformer) turns it into continuous upper-body actions (wrists, fingers, torso and head targets, task-completion percentage). Dual embedded GPUs, one per system.
- **On what:** Real humanoid (model not named).
- **Loop speed:** S2 "operating at 7-9 Hz"; S1 "at 200 Hz". No millisecond latency given.
- **Key result:** No success rates or baselines. Qualitative claims: matches the speed of single-task behavioural cloning policies; zero-shot on "thousands of novel test objects"; about 500 hours of data; 35-DoF action space. COMPANY CLAIM throughout.
- **Read:** project/blog page only (no paper found).
- **Open code?** No.
- **Fit:** Slow-reasoning plus fast-visuomotor split, the closest match to the question. Does not cover legs or whole-body reflexes (upper body only). What S1 handles alone is not stated; S2 alone is not tested.

### 2. GR00T N1: An Open Foundation Model for Generalist Humanoid Robots (NVIDIA), 2025
- **Title:** "GR00T N1: An Open Foundation Model for Generalist Humanoid Robots"; authors: NVIDIA team (first author et al.); year 2025; venue: arXiv; URL: https://arxiv.org/html/2503.14734
- **What was built:** Dual-system VLA. System 2 = pretrained VLM; System 1 = Diffusion Transformer with flow matching, cross-attending to VLM tokens.
- **On what:** Fourier GR-1 humanoid (real-world evaluation); simulation not checked.
- **Loop speed:** System 2 VLM at 10 Hz on an NVIDIA L40. System 1 produces closed-loop actions at 120 Hz. Sampling a 16-action chunk: 63.9 ms on L40, bf16.
- **Key result:** Real-world numbers were in later sections (4.2) I did not read in full; not reported here. The paper itself is a company (NVIDIA) paper, so all its numbers are SELF-REPORTED.
- **Read:** full HTML, first 100k characters of 137k (intro, method, latency).
- **Open code?** Not checked (model release claimed by the paper; licence not checked; UNSURE).
- **Fit:** Clear rate split (10/120 Hz). What S1 handles alone (the action expert without the VLM) is not tested here. Does not cover falls, slips or push recovery.

### 3. Gemini Robotics (Google DeepMind), 2025
- **Title:** "Gemini Robotics" (title as on arXiv page; not re-verified); authors: DeepMind team; year 2025; venue: arXiv; URL: https://arxiv.org/html/2503.20020
- **What was built:** VLA: a cloud-hosted backbone (distilled from Gemini Robotics-ER) for reasoning plus a local action decoder on the robot computer.
- **On what:** ALOHA 2 bimanual robots (data); Franka; Apptronik Apollo humanoid (section 4.4).
- **Loop speed:** Backbone query-to-response "under 160 ms" (cloud); end to end about 250 ms from observation to action chunk; effective control rate 50 Hz via multi-action chunks.
- **Key result:** Over 20 out-of-box tasks, more than 80% success on about half; 85-task generalization suite reported as progress scores; specialist models average 79% across six long-horizon tasks; bi-arm Franka 63% in-distribution. SELF-REPORTED by DeepMind.
- **Read:** full HTML, first 100k of 196k characters.
- **Open code?** No.
- **Fit:** Shows the slow/fast split with a cloud slow layer and a local fast decoder. Does not measure what the fast decoder does alone; no reflex or disturbance tests.

### 4. pi0: A Vision-Language-Action Flow Model for General Robot Control (Physical Intelligence), 2024
- **Title:** "pi0: A Vision-Language-Action Flow Model for General Robot Control"; authors: Physical Intelligence team; year 2024; venue: arXiv; URL: https://arxiv.org/html/2410.24164
- **What was built:** Flow-matching VLA with action chunk H = 50.
- **On what:** Seven real robot configurations (UR5e, bimanual, Franka, Trossen, ARX, mobile).
- **Loop speed:** Up to 50 Hz for dexterous tasks; inference every 0.8 s on 20 Hz robots, every 0.5 s on 50 Hz robots; 73 ms on-board on RTX 4090 (86 ms off-board incl. 13 ms network).
- **Key result:** Near-perfect on shirt folding and easy bussing (Figure 7; exact values are in the figure only). Company paper: SELF-REPORTED.
- **Read:** full HTML, first 100k of 104k characters.
- **Open code?** Not checked.
- **Fit:** Single-layer chunked policy running at high rate; it is the flat baseline for Hi Robot and FiS-VLA, not a layered stack.

### 5. Hi Robot: Open-Ended Instruction Following with Hierarchical Vision-Language-Action Models (Physical Intelligence), 2025
- **Title:** "Hi Robot: Open-Ended Instruction Following with Hierarchical Vision-Language-Action Models"; authors: Physical Intelligence team; year 2025; venue: arXiv; URL: https://arxiv.org/html/2502.19417
- **What was built:** High level = PaliGemma-3B VLM outputs short language commands (and speech); low level = pi0 executes atomic commands.
- **On what:** UR5e, bimanual ARX, mobile ARX (Mobile ALOHA based). Tasks: table bussing, sandwich making, grocery shopping.
- **Loop speed:** High level reruns every 1 s or on user interaction. Low level about 10 Hz in the real-time feasibility check, 50 Hz with chunking; 73 ms per low-level step on RTX 4090; high-level step 47 ms prefill + 13.2 ms decode.
- **Key result:** "averages over 40% higher instruction accuracy than GPT-4o" (figure 5 caption, Section 5.3). Expert human high-level commands let the low level run "nearly flawlessly" (Section 5.3). SELF-REPORTED.
- **Read:** full HTML, main sections (text length not recorded).
- **Open code?** Not checked.
- **Fit:** Clean slow/fast split with a language interface. Low level alone (given expert commands) works nearly flawlessly on these tasks; the high level is the bottleneck. No disturbance or reflex tests.

### 6. SONIC: Supersizing Motion Tracking for Natural Humanoid Whole-Body Control (NVIDIA), 2025
- **Title:** "SONIC: Supersizing Motion Tracking for Natural Humanoid Whole-Body Control"; authors: NVIDIA team (first author et al.); year 2025; venue: arXiv; URL: https://arxiv.org/html/2511.07820v2
- **What was built:** Universal whole-body motion tracker (1.2M to 42M parameters, over 100M frames of motion) plus a generative kinematic planner that sends reference motion from velocity, direction, style commands. Tracker is called "System 1" paired with a VLA "System 2".
- **On what:** Unitree G1 (real and sim).
- **Loop speed:** Tracking policy 50 Hz; low-level joint targets 500 Hz (PD); user input 100 Hz; planner 10 Hz. Wrist teleop latency about 122 ms mean (95th-percentile position error 13.3 cm).
- **Key result:** Real world: 100% success over 50 diverse trajectories (Section 2.1). VLA-driven pick-and-place: 95% over 20 trials (Section 2.4.3). Sim: beats Any2Track, BeyondMimic, GMT (numbers only in Figure 2, not read). SELF-REPORTED (NVIDIA paper).
- **Read:** full HTML, first 100k of 108k characters.
- **Open code?** Not checked.
- **Fit:** Best measured example of a fast whole-body layer that works on its own only as a tracker. Alone it cannot generate interactive motion; navigation, boxing and 3-point teleop need the planner (Sections 2.2, 2.4.2, 3.3). It is a motion-following layer, not a reflex layer: no slip, push or fall response is described. Covers whole-body fast motion (relevant to football/salsa), though only tracking tests are reported.

### 7. LeVERB: Humanoid Whole-Body Control (authors not checked), 2025
- **Title:** "LeVERB: Humanoid Whole-Body Control"; authors: first author et al. (not checked); year 2025; venue: arXiv; URL: https://arxiv.org/html/2506.13751v3
- **What was built:** Hierarchical: LeVERB-VL (System 2 vision-language policy) gives latent commands to LeVERB-A (System 1 whole-body controller trained to track retargeted motions).
- **On what:** Unitree G1. Benchmark results are SIMULATION ONLY; real-world section is qualitative demos with latent commands recorded in sim and replayed open loop.
- **Loop speed:** VL about 10 Hz; low-level joint actions 50 Hz (Section 4.1, Appendix F).
- **Key result:** LeVERB overall 58.5% across 20 runs per task (Table 2). Naive hierarchical baseline 7.5%, basis of the reported 7.8x improvement (Abstract, Section 7). Text says average 58.9%; table says 58.5% (inconsistency noted). Ablation (NVL, no high level): low-level alone 100% on locomotion and 100% on sit-related language-only tasks; only about 10-15% on objective-based visual navigation.
- **Read:** full HTML v3, main sections.
- **Open code?** Not checked.
- **Fit:** Best evidence of what the fast whole-body layer handles alone: locomotion and posture tasks, not visual navigation. Simulation only. No disturbance tests.

### 8. DuoCore-FS / Asynchronous Fast-Slow VLA for Whole-Body Manipulation (Astribot), arXiv 2512.20188, 2025
- **Title:** "Asynchronous Fast-Slow Vision-Language-Action Policies for Whole-Body Robotic Manipulation"; authors: first author et al. (not checked); year 2025; venue: arXiv; URL: https://arxiv.org/html/2512.20188v1
- **What was built:** Asynchronous slow VLM (3B) plus fast diffusion-policy controller, with a geometry-aware residual VQ tokenizer. Chunk length 32.
- **On what:** Astribot S1 (mobile dual-arm, 4-DoF torso, 2-DoF head, omnidirectional base). Real robot.
- **Loop speed:** Slow VLM 1-3 Hz (measured 3.27 Hz alone); fast controller 25-30 Hz; measured whole system 32.3 Hz vs 12.5 Hz for pi0 on RTX 4090.
- **Key result:** In-distribution 18/20 (90%) vs pi0 17/20 (85%); slow system alone 11/20 (55%). Out-of-distribution: 5/10 (50%) vs pi0 1/10; slow alone 1/10. Small samples; indicative only. Authors' own paper.
- **Read:** full HTML v1, first part.
- **Open code?** Not checked.
- **Fit:** Real-robot evidence that the slow layer alone is much weaker (55%) than the combined system (90%). Upper and mobile body; not a legged or reflex controller.

### 9. DASH: Decoupled Asynchronous System for Humanoids, arXiv 2611.11854
- **Title:** "Decoupled Asynchronous System for Humanoids (DASH): Latency-Agnostic Scaling of Vision-Language-Action Models for Humanoid Manipulation"; authors: not checked; year 2026 (arXiv id 2611); venue: arXiv; URL: https://arxiv.org/html/2611.11854
- **What was built:** Frozen VLM (Qwen3-VL backbone) off the control loop publishes context features; flow-matching action head (12-layer DiT with ResNet-152 encoder) runs at control rate.
- **On what:** Humanoid with two dexterous hands (not named); sim RoboTwin for rates; real pick-and-place.
- **Loop speed:** Sim: synchronous system falls 9.7 Hz (0.8B) to 4.1 Hz (8B); DASH holds 20 Hz. Action path about 50 ms (Table II).
- **Key result:** Real pick-and-place: 23/24 (95.8%) vs synchronous 16/24 (66.7%) (Table III). Sim gains +1.0 to +5.9 points.
- **Read:** full HTML, main sections.
- **Open code?** Not checked.
- **Fit:** Shows the cost of running the slow model in the control loop. Only manipulation.

### 10. Fast-in-Slow (FiS-VLA), arXiv 2506.01953, 2025
- **Title:** "Fast-in-Slow: A Dual-System Foundation Model Unifying Fast Manipulation within Slow Reasoning"; authors: not checked; year 2025; venue: arXiv; URL: https://arxiv.org/html/2506.01953v1
- **What was built:** Fast action system embedded inside the slow VLM system; slow system feeds latent features to fast system at 1:4 frequency ratio.
- **On what:** Simulation: single-arm Franka Panda (RLBench). Real: Agilex and AlphaBot dual-arm.
- **Loop speed:** Fast system 117.7 Hz on RTX 4090 with chunk 8 (21.9 Hz in sim with chunk 1); slow rate not stated in Hz (1:4 ratio).
- **Key result:** Sim 69% mean over 10 tasks vs CogACT 61%, pi0 55%. Real: 68% (Agilex) vs pi0 59%; 74% (AlphaBot) vs pi0 61%. Removing the System 2 language loss: 69% to 62%.
- **Read:** full HTML, first 100k of 113k characters.
- **Open code?** Not checked.
- **Fit:** Only data point with an explicit fast-to-slow ratio and a fast rate measured on a GPU; slow alone not tested.

### 11. Brooks, "A Robust Layered Control System for a Mobile Robot", 1986
- **Title:** "A Robust Layered Control System for a Mobile Robot"; author: Rodney A. Brooks; year 1986; venue: IEEE Journal of Robotics and Automation 2(1), pp. 14-23; earlier MIT AI Memo AIM-864 (1985); URL: https://ieeexplore.ieee.org/document/1087032 (abstract page; full text not read)
- **What was built:** Subsumption architecture: layers of augmented finite state machines, each layer adding a competence; lower layers keep working; higher layers can suppress or inhibit lower-layer outputs.
- **On what:** Mobile robot (Allen, later). Search summary says the layers were demonstrated in detailed simulation of the robot in the paper (UNSURE).
- **Loop speed:** NOT FOUND. A search summary mentioned Allen wandering "every 10 seconds"; not a Hz rate. The "10 Hz sonar layer" in my brief is not confirmed.
- **Key result:** None numeric that I could verify.
- **Read:** abstract page and secondary search summaries only. DTIC returned HTTP 403; UC Davis and UW copies were not readable.
- **Open code?** No.
- **Fit:** The origin of the layered "hot/cold" idea in one sense: competence layers that keep running under the higher ones. No fast whole-body reflex; no legs. Timing claims UNSURE.

### 12. Gat, "On Three-Layer Architectures", 1998 (AI and Mobile Robots, pp. 195-210)
- **Title:** "On Three-Layer Architectures"; author: Erann Gat; year 1998; venue: book chapter, Artificial Intelligence and Mobile Robots; URL: https://u.cs.biu.ac.il/~galk/teach/current/intsys/readings/on-three-layer-arch-tla-1998.pdf (not read; secondary descriptions only)
- **What was built:** Three layers: a reactive controller (feedback), a sequencer (activates and deactivates reactive skills), and a slow deliberative planner.
- **On what:** Conceptual; ATLANTIS lineage (ALFA reactive layer, RAP sequencer) per secondary sources.
- **Loop speed:** NOT FOUND (not read).
- **Key result:** None numeric.
- **Read:** secondary summaries only.
- **Open code?** No.
- **Fit:** Same slow/fast idea with an explicit sequencing layer between the two; the sequencer role is the bit that the VLM-plus-controller stacks above leave implicit.

---

## Layer rates: table (every source with numbers)

| System | Slow / reasoning layer | Skill / middle layer | Fast / whole-body layer | Source type |
|---|---|---|---|---|
| Helix (Figure) | 7-9 Hz (S2, 7B VLM) | none (S1 is fast) | 200 Hz (S1, 80M) | COMPANY CLAIM, blog |
| GR00T N1 (NVIDIA) | 10 Hz (VLM, L40) | none | 120 Hz (DiT action) | Company paper |
| Gemini Robotics (DeepMind) | cloud backbone <160 ms | none | local decoder; 50 Hz effective; ~250 ms end to end | Company paper |
| pi0 (Physical Intelligence) | none | none | up to 50 Hz; 73 ms on-board | Company paper |
| Hi Robot (Physical Intelligence) | reruns every 1 s or on user input | low level 10-50 Hz | - | Company paper |
| SONIC (NVIDIA) | planner 10 Hz | - | tracker 50 Hz; joint targets 500 Hz | Company paper |
| LeVERB | VL ~10 Hz | - | 50 Hz | Academic arXiv, sim |
| DuoCore-FS (Astribot) | 1-3 Hz (3.27 Hz measured) | - | 25-30 Hz (32.3 Hz whole) | Academic arXiv, real |
| DASH | off the loop | - | 20 Hz (sim); ~50 ms action path | Academic arXiv |
| FiS-VLA | 1:4 ratio (Hz not stated) | - | 117.7 Hz (chunk 8) | Academic arXiv |
| Brooks 1986 | not found | not found | not found | Paper (abstract only) |
| Gat 1998 | not found | sequencer (no rate) | reactive (no rate) | Chapter (not read) |

## What each layer handles alone (measured)
- **Slow VLM alone:** DuoCore-FS 55% in-distribution, 10% out-of-distribution (Tables 1-2). Hi Robot: flat-policy comparison only.
- **Skill / middle layer alone:** Hi Robot's low level with expert commands "nearly flawless" (Section 5.3); SONIC tracker alone cannot generate interactive motion.
- **Fast whole-body layer alone:** LeVERB-A 100% on locomotion and 100% on sit tasks; about 10-15% on objective-based visual navigation (sim). SONIC tracker: 100% on 50 real trajectories (tracking only).
- **Not measured by anyone found:** a fast layer alone on push, slip, stumble or fall; the reflex layer idea itself.

## Company claims vs measured
- Company or company-paper numbers (self-reported): Helix (all), GR00T N1, Gemini Robotics, pi0, Hi Robot, SONIC.
- Academic papers: DuoCore-FS, DASH, FiS-VLA, LeVERB.
- Boston Dynamics / TRI: the one TRI paper I found, "A Careful Examination of Large Behavior Models for Multitask Dexterous Manipulation" (arXiv 2507.05331, Toyota Research Institute), reports 1,800 real trials but I did not read the full text; no layer rates were found in the sources I opened. It is not a layered stack as far as I could see (UNSURE; search summary only).

## Gaps (not found)
- **Boston Dynamics (with TRI):** no layer rates found. My neutral searches did not surface a Boston Dynamics paper. The TRI LBM paper above is the only one.
- **1X:** nothing found on its control hierarchy or rates.
- **Figure Helix later versions:** only the one blog page; no later version found.
- **Gemini Robotics later versions:** not searched.
- **Brooks timing:** could not read the full 1986 paper; the "10 Hz sonar layer" in the brief is not confirmed.

## What nobody seems to have done
Searched (neutral words): layered or dual-system humanoid control; fast-slow VLA whole-body; push recovery with hierarchical control; subsumption timing. Found no published stack where a learned fast reflex layer (slip, push, stumble, protective fall) runs below a skill layer and is measured on real hardware alone, nor any promotion or "hot and cold" recruitment of body parts. The closest is SONIC (fast whole-body tracker, real robot, no disturbance tests) and LeVERB (fast layer alone, simulation, no disturbance tests). HWC-Loco (arXiv 2503.00923) and hierarchical push-recovery MPC (arXiv 2409.14342) are related but model-based or locomotion-only; not read in full.

## Best three to copy first
1. **GR00T N1** (arXiv 2503.14734): clean 10 Hz / 120 Hz split with latency numbers; the easiest rate budget to copy.
2. **SONIC** (arXiv 2511.07820): 50 Hz whole-body tracker under a 10 Hz planner, real Unitree G1, with a shared token interface; the fast layer a reflex controller could sit beside.
3. **LeVERB** (arXiv 2506.13751): ablation that isolates the fast layer's own competence (locomotion, sitting), which is the test a reflex layer needs.

## Caveats
- All rates in company papers are from the companies' own setups (different GPUs, chunk sizes, robots). They are not directly comparable.
- Helix's rates are from a blog without a paper; I could not verify them.
- Sample sizes in DuoCore-FS (n=20, n=10) are small.
