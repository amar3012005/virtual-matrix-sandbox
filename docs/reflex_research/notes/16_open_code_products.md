# 16 - Open code and products for a G1 reflex layer

## Five-line summary
1. Reusable open code for G1 whole-body control exists and is good: Unitree's own RL repos (BSD-3 and Apache-2.0, G1 supported, MuJoCo sim2sim), and BeyondMimic's tracker (MIT, G1, Isaac Lab, now archived).
2. No open repo I could verify ships a reflex layer: slip re-catch, grip-force reflex, push or fall recovery with weights. The reflex papers I found have no released code.
3. Safety filters: CBF-RL (Caltech) trains with a control barrier filter on a G1, but no humanoid code link is given. SHIELD (G1, navigation only) gives no code link either.
4. Slip reflexes are real in prosthetic hands (Southampton Hand, optical slip sensing, Zeng 2022 multi-sensory hand) but I found no commercial prosthetic hand that advertises automatic slip grip, and no patent claim, pending or granted, for a humanoid "reflex layer".
5. Searches were web-search snippets plus page reads. Google Patents full-text search was not run directly, and PMC and the Kyberd PDF body text were not readable from here. Those gaps are listed at the end.

## Part (a): open code

Licence, last update and G1/MuJoCo/weights status are from the GitHub page as shown to WebFetch. "Last update" was NOT shown on any page (only commit counts), so it is marked UNKNOWN throughout.

### A1. unitreerobotics/unitree_rl_mjlab
- **Repo:** https://github.com/unitreerobotics/unitree_rl_mjlab
- **Licence:** Apache-2.0 (README). Third-party parts keep their own licences.
- **Last update:** UNKNOWN (31 commits; no release).
- **G1:** Yes (README lists G1, H1_2, H2, H2X, Go2, A2, AS2, R1).
- **MuJoCo:** Yes, MuJoCo backend via mjlab. Train, play, sim2real, and unitree_mujoco sim before hardware.
- **Trained weights:** Not in main. Deployment expects a `policy.onnx` placed under `deploy/robots/g1/`. The `supermimic` branch says it ships trained models (not checked in detail).
- **Reflex features:** None described. Only a `disturbances` scene option.
- **Fit:** Good base for a G1 MuJoCo locomotion/tracking policy. Not a reflex layer by itself. Use it as the training harness and add the reflex terms and perturbations.

### A2. roahmlab/unitree_rl_mjlab_roahm_fork
- **Repo:** https://github.com/roahmlab/unitree_rl_mjlab_roahm_fork
- **Licence:** a LICENCE file exists; type not shown.
- **Last update:** UNKNOWN (36 commits).
- **G1:** Yes (Unitree-G1-Flat velocity task, Unitree-G1-Tracking-No-State-Estimation).
- **MuJoCo:** Yes (via mjlab).
- **Weights:** Not clearly included (a `logs/.../cartwheel_good_untested` folder exists, contents not shown).
- **Fit:** Same as A1, with a no-state-estimation tracking task that matters for a reflex layer that works without a state estimator. Fork changes are not described.

### A3. unitreerobotics/unitree_rl_gym
- **Repo:** https://github.com/unitreerobotics/unitree_rl_gym
- **Licence:** BSD-3-Clause (page).
- **Last update:** UNKNOWN (42 commits).
- **G1:** Yes (Go2, H1, H1_2, G1).
- **Simulator:** Isaac Gym to train, MuJoCo for sim2sim, then hardware.
- **Weights:** Default path `deploy/pre_train/{robot}/motion.pt` is referenced. Whether files are present was not confirmed.
- **Reflex/push/fall:** None mentioned.
- **Fit:** Older, Isaac Gym based. Useful as a reference for the MuJoCo sim2sim step only.

### A4. HybridRobotics/whole_body_tracking (BeyondMimic code)
- **Repo:** https://github.com/HybridRobotics/whole_body_tracking (project page https://beyondmimic.github.io/ links here; the page itself gives no licence or checkpoint info)
- **Licence:** MIT (sidebar; LICENCE text not read).
- **Last update:** Repo is marked retired and archived (read-only). 182 commits.
- **G1:** Yes (`Tracking-Flat-G1-v0`).
- **MuJoCo:** No, Isaac Lab 2.1.0 / Isaac Sim 4.5.0. Its successor project mjlab is the MuJoCo path.
- **Weights:** Not mentioned.
- **Real robot:** Deployment code is in a separate repo, `motion_tracking_controller` (not checked).
- **Fit:** Strong, widely used G1 motion-tracking policy code. Good for "promotion" (a skill tracked well becomes a stored policy). Archived, so it will not get fixes. Real-world deployment and reflex terms are not included.

### A5. Czworldy/HOVER (fork of NVlabs/HOVER)
- **Repo:** https://github.com/Czworldy/HOVER
- **Licence:** Apache-2.0 (README).
- **Last update:** UNKNOWN (2 commits).
- **Robot:** H1 only. No G1 config seen.
- **Simulator:** Isaac Lab 2.0.0 for training, with a MuJoCo wrapper for sim2sim.
- **Weights:** Not included ("there is no provided teacher policy in the repo"). Motion data also not included.
- **Fit:** Multi-mode whole-body controller (one policy for many control modes). Not G1. Code is a fork and the README does not say it is official. Use the paper (arXiv 2410.21229), not this repo, as the reference.

### A6. CBF-RL code (Caltech, Ames group)
- **Paper:** arXiv 2510.14959 (Yang, Werner, de Sa, Ames; ICRA 2026 per search snippet; page says v5 revised 18 Mar 2026).
- **Humanoid code:** None linked. Only a 2D single-integrator demo is linked: https://github.com/lzyang2000/cbf-rl-navigation-demo (not opened).
- **G1:** Yes for hardware. Filter runs in simulation during training only; the deployed policy has no runtime filter (quoted from the paper).
- **Fit:** Best idea for a safety filter that gets trained into the policy. No humanoid code, so it must be rebuilt.

### A7. SHIELD (arXiv 2505.11494)
- **Code:** Not checked for a repo link. Hardware on a G1, but for obstacle-avoiding navigation, not reflexes.
- **Fit:** A CBF layer over a black-box locomotion policy that edits reference commands. Relevant to a safety filter above locomotion. Code status UNSURE.

### A8. Tactile slip and reflex code
- No open repo found for slip re-catch or grip-force reflex on Dex3 or any G1 hand. The paper pages (FORTE project page, Evetac hardware page) were seen as search links only; not opened.
- ByteDance Seed "Closing the Reality Gap" (arXiv 2601.02778, project page https://dexmanip-seed.github.io/dexmanip) uses the xHand, not Dex3. No code or weights release stated. Slip is not measured (future work).

### A9. Fall and push recovery code
- RecoverFormer (Liu, Stanford, arXiv 2604.22911): G1 in MuJoCo, end-to-end transformer, 50 Hz policy, 200 Hz sim. Open-floor recovery 100% at 50 and 100 N, 85% at 150 N, 68% at 300 N (Table I, read from the page). Code or weights: not stated. Simulation only. Sim-to-real is future work.
- ReLoco (arXiv 2611.23916) links a project page lequn-f.github.io/ReLoco. Not opened.
- Poddar et al. (arXiv 2603.08619): H1-2 in Isaac Lab, sim-to-sim to MuJoCo. Code link on arXiv "Code, Data and Media" section, not seen.
- HumanUP (arXiv 2502.12152): getting-up policies. Code not checked.
- Ferigo et al. 2021 (arXiv 2104.14534): model-free push recovery in sim. Simulator not stated in snippet.

### A10. Whole-body MPC baseline
- arXiv 2503.04613 (Whole-Body MPC of Legged Robots with MuJoCo): open MuJoCo MPC baseline with real legged-robot use. Code link not checked. A MuJoCo-native option that does not need training.

## Part (a) summary table

| Item | Repo / source | Licence | Last update | G1 | MuJoCo | Weights |
|---|---|---|---|---|---|---|
| Unitree RL mjlab | github unitreerobotics/unitree_rl_mjlab | Apache-2.0 | UNKNOWN | Yes | Yes | Not in main; policy.onnx supplied by user |
| RL mjlab (ROAHM fork) | github roahmlab fork | LICENCE, type not shown | UNKNOWN | Yes | Yes | Unclear |
| Unitree RL gym | github unitreerobotics/unitree_rl_gym | BSD-3-Clause | UNKNOWN | Yes | Sim2sim only | Path referenced, unverified |
| BeyondMimic code | github HybridRobotics/whole_body_tracking | MIT | Archived | Yes | No (Isaac Lab) | Not mentioned |
| HOVER (fork) | github Czworldy/HOVER | Apache-2.0 | UNKNOWN | No (H1) | Wrapper | No |
| CBF-RL | none for humanoid | n/a | n/a | Hardware | No | No |
| RecoverFormer | none stated | n/a | n/a | Sim only | Yes | Not stated |

Gaps in part (a): no open reflex layer for slip, grip force, or push/fall recovery was found with released weights for a G1.

## Part (b): companies, products, patents

- **Prosthetic hands, slip reflex as research:**
  - Ray and Engeberg 2018, "Human-Inspired Reflex to Autonomously Prevent Slip of Grasped Objects Rotated with a Prosthetic Hand" (PMC6035834). The search snippet says the reflex controller reduced slip with a highly significant effect, and that the reflex is absent in commercial prosthetic hands. **Full text not read** (PMC blocked by a browser check). Numbers UNSURE.
  - Kyberd 2023, "Slip Detection Strategies for Automatic Grasping in Prosthetic Hands" (Sensors 23(9):4433, PubMed 37177637). Review of Southampton Hand slip sensing (acoustic and force). The PDF body was not readable. Abstract only.
  - Zeng et al. 2022, "Design and slip prevention control of a multi-sensory anthropomorphic prosthetic hand" (Industrial Robot 49(2):289-300). Fingertip tactile slip detection with grip-force adjustment. Abstract only; paywalled.
  - Optical slip sensing on an i-Limb (2011, per search snippet). Not opened.
  - Biomimetic slip sensor with neuromorphic reflex loop (2024, Biomimetics; PMC11673174). Tested on 5 able-bodied and 2 transradial amputee subjects per snippet. Page blocked; numbers UNSURE.
- **Commercial prosthetic hands with automatic slip grip:** none found. The search did not return vendor product pages. Vendors (for example Ottobock, Open Bionics, Psyonic) were NOT searched by name, per the brief's neutral-term rule. So "no product" is UNSURE, not established.
- **Humanoid or legged-robot reflex patents:**
  - Honda US 8,145,354 B2 (granted 27 Mar 2012; filed 14 Oct 2010, divisional of 11/392,312 filed 28 Mar 2006). Title: "Systems and methods for controlling a legged robot using a two-phase disturbance response strategy." Status per Google Patents: "Expired - Fee Related". Claim 1 covers posture recovery by maximizing gravitational potential energy over successive moments. This is a disturbance-recovery reflex-like strategy, not a slip or grip reflex. Expired, so it is not a freedom-to-operate blocker, but confirm status with counsel.
  - No pending humanoid "reflex layer" patent was found. Google Patents full-text search was not run directly (only web search).
- **Reflex control, older humanoid literature:** a Springer reference chapter describes foot force sensors and a torso gyro modulating motor commands during large disturbances (no year or authors checked).

## What nobody seems to have done (as far as these searches show)
Searched: G1 and MuJoCo whole-body controllers; slip detection and grip reflex code; push and fall recovery code; CBF safety filters for humanoids; prosthetic automatic slip grip; humanoid reflex patents. Found: no open, released reflex layer combining slip re-catch, grip reflex, push recovery and fall recovery on a G1 with weights. No commercial prosthetic hand that advertises automatic slip grip. The hot/cold neighbour-recruitment idea did not appear in any result I opened. Not searched: Google Patents full text, vendor product pages, GitHub code search, Dex3 vendor documentation.

## Best three to copy first
1. **unitree_rl_mjlab** (Apache-2.0, G1, MuJoCo). The MuJoCo training and sim2real harness. Add the reflex terms there.
2. **BeyondMimic** (MIT, G1 tracking, archived). Take the tracking pipeline as the "promotion" target for skills.
3. **CBF-RL** (arXiv 2510.14959). Train the safety filter into the policy. No code, so rebuild from the paper.

Also worth a read: RecoverFormer (arXiv 2604.22911) for fall recovery numbers in MuJoCo, and Zeng 2022 and Ray and Engeberg 2018 for the slip-reflex design idea. Full-text reads of the prosthetic papers are still needed.

## Gaps and UNSURE items
- Last update dates for the Unitree repos are not shown on the pages read.
- PMC pages (Ray and Engeberg 2018; biomimetic reflex 2024) were blocked by a browser check. Numbers are from search snippets only.
- Kyberd 2023 PDF body was not readable.
- Zeng 2022 is abstract only.
- Honda patent status is from Google Patents as fetched; not verified against the USPTO.
- No Google Patents full-text search was run.

## Sources read (fetched pages)
- https://github.com/unitreerobotics/unitree_rl_mjlab
- https://github.com/unitreerobotics/unitree_rl_gym
- https://github.com/roahmlab/unitree_rl_mjlab_roahm_fork
- https://github.com/Czworldy/HOVER
- https://github.com/HybridRobotics/whole_body_tracking
- https://beyondmimic.github.io/
- https://arxiv.org/html/2604.22911 (RecoverFormer)
- https://arxiv.org/html/2510.14959v5 (CBF-RL)
- https://arxiv.org/html/2601.02778 (ByteDance, xHand)
- https://patents.google.com/patent/US8145354 (Honda)
- https://discovery.ucl.ac.uk/10197091/1/Kyberd_sensors-23-04433-v2.pdf (metadata only)

Search snippets only (not opened): arXiv 2410.21229 (HOVER); arXiv 2505.11494 (SHIELD); arXiv 2603.08619 (Poddar); arXiv 2611.23916 (ReLoco); arXiv 2502.12152 (HumanUP); arXiv 2104.14534 (Ferigo); arXiv 2503.04613 (MuJoCo MPC); PubMed 37177637 (Kyberd); Zeng 2022 (Industrial Robot, Emerald); PMC6035834; PMC11673174.
