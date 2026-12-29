# 02 Recatch: re-catching slipping or falling objects, regrasp in the air, catching thrown objects

## Summary
1. Catching thrown objects with arm and hand works in research, but the best humanoid/hand results are still modest on real hardware: a G1 catches thrown boxes at 15-65% (Reflex, 2026), and a mobile-hand catch-in-flight policy (Catch It!, 2024) reports ~80% only in simulation with no real-robot catch rate in the paper text I read.
2. Fast sensing for catching is mostly high-speed vision or event cameras (EV-Catcher 2023: 81% at up to 13 m/s, ~10 ms event frames; quadruped event catcher 2023: 83% at up to 15 m/s). Tactile-based slip reflexes exist (James & Lepora 2020, 60 fps tactile, response >5 ms), but none I found combines them with a flight-phase catch.
3. Dynamic regrasping by toss-and-catch (Furukawa/Ishikawa, ICRA 2006) is the origin of "regrasp in the air" with a high-speed hand and high-speed vision. I could only read the project page, so its numbers are not verified.
4. No source I read has a measured reflex-latency figure for a re-catch (sensor event to actuator command) on a humanoid hand. The closest measured numbers are camera-to-control latency of 69-94 ms on a G1 (Reflex) and event-to-action pipelines of tens of ms.
5. Nothing I found shows a reflex layer (non-learned or fixed-latency) doing slip-to-recatch in free flight on a humanoid. Current catching work is almost all learned policies with a planner.

## Sources

### 1. Catch It! Learning to Catch in Flight with Mobile Dexterous Hands
- Zhang, Liang, Chen, Ze, Xu et al. (first author Yuanhang Zhang), 2024, arXiv:2409.10319 (v1, 16 Sep 2024). Venue: arXiv preprint.
- URL: https://arxiv.org/html/2409.10319
- **What was built:** Learned two-stage catching of thrown objects by a mobile manipulator: Ranger Mini V2 omni base, 6-DoF XArm, 12-DoF LEAP hand. Real robot tested.
- **Loop speed / reaction time:** Policy at 25 Hz, proprioception 30 Hz, camera 50 Hz (Sec. V-D1). No reaction-time or end-to-end latency stated. Flight time about 2 s.
- **Key results:**
  - Abstract: "high success rate of about 80% in simulation."
  - Table I (Sec. V-B3), catching success, proposed method, unseen objects: Bowls 84±5, Bottles 78±6, Win-Cups 65±3, Cups 80±4, Breads 80±3.
  - Table II (Sec. V-D2), real robot, 40 trials per shape: Catching success 25 (cube), 25 (sphere), 15 (cylinder), 20 (irregular). Text: "did not exceed 25%." Tracking success ~65-75%.
- **Read:** full text (HTML). Table II confirmed from the HTML; pdf copy did not render.
- **Open code?** Not checked. The paper is on arXiv; project link not read. UNSURE.
- **Fit to the idea:** Covers catching in flight with arm and dexterous hand, mobile. Does NOT cover: fast sensing (camera only at 50 Hz, RGB-D), tactile, event sensing, reflex layer, regrasp after slip. It is a learned policy, not a reflex.

### 2. EV-Catcher: High-Speed Object Catching Using Low-latency Event-based Neural Networks
- Wang, Cladera Ojeda, Bisulco et al. (first author Ziyun Wang), 2023, arXiv:2304.07200. Venue: arXiv (cs.RO). Note: the page lists both 2022 manuscript date and 2023 posting date; treat year as UNSURE.
- URL: https://arxiv.org/html/2304.07200
- **What was built:** Event-camera ball catching on a linear rail (600 mm span, Festo actuator) with a learned event-based network. Ping-pong balls launched by a Robo-Pong 2055 trainer. Real hardware.
- **Loop speed / reaction time:** Inference on a batch of 12 event images "within 20 ms" (Sec. III-C). Event frames every 10 ms (Sec. IV-A4). GPIO latency "sub 1 ms" (Sec. IV-A2). Actuator moves 283 mm in 160 ms; ball flight at least 310 ms, leaving 150 ms for perception and action (Sec. IV-A3). Inference stops when time-to-contact is within 210 ms (Sec. IV-C).
- **Key results:** Success rate 81% average (lowest 73%) over 120 shots (Sec. V-C, Fig. 4). Random-motion baseline 28.5%. Catches up to 13 m/s (Abstract). Average impact error 1.9 cm (Sec. I); Table II gives 19.0 ± 14.9 mm for impact location (no background).
- **Sensor:** Inivation DVXplorer (Samsung DVS Gen3), resolution not stated on the page (Sec. IV-A4).
- **Read:** full text (HTML). Discrepancy noted: background-motion error is 6 cm in Sec. V-B text but 59.6 ± 53.2 mm in Table II. UNSURE which is correct.
- **Open code?** Not checked. UNSURE.
- **Fit to the idea:** Covers high-speed sensing (event camera) and fast catch decision, with measured ms-level pipeline numbers. Does NOT cover a dexterous hand (a single rail-mounted catcher; its exact end-effector was not confirmed), tactile, regrasp, or humanoid.

### 3. Event-based Agile Object Catching with a Quadrupedal Robot
- Forrai, Miki, Gehrig, Hutter, Scaramuzza, 2023, arXiv:2303.17479 (v2, 6 Apr 2023). ICRA 2023 (venue per the abstract; not re-verified).
- URL: https://arxiv.org/html/2303.17479
- **What was built:** ANYmal C quadruped carrying a ~0.3 m landing net, catching 10 cm rubber balls thrown by people. Event camera (IniVation DVXplorer, VGA, 90° FoV). Real hardware.
- **Loop speed / reaction time:** Detection runs at up to 100 Hz on Jetson Orin; catch policy on the onboard PC (Sec. V). Latency given only as analytical formulas (Eqs. 1-4, Fig. 2), no measured ms values. Event camera two-shot latency = 3·Δtc (Eq. 2).
- **Key results:** Overall catch success 83% (abstract, Fig. 1), objects up to 15 m/s thrown from 4 m. Table I by speed: <8 m/s 81%, <10 m/s 88%, <12 m/s 92%, <15 m/s 83%. Vision success (Table II): 93.33% (<0.4 m deviation, <9 m/s) and 88.88% (<0.4 m, <15 m/s). Data from 22 throws; speeds from 60 fps external footage.
- **Read:** full text (HTML).
- **Open code?** Not checked. UNSURE.
- **Fit to the idea:** Covers high-speed event sensing and whole-body (quadruped) catch of fast thrown objects. Does NOT cover hands, tactile, regrasp, or humanoids. Mobile-platform fit: the body moves to the object, so this is a "whole-body catch" data point, not a hand reflex.

### 4. Reflex: Visually Grounded Reactive Humanoid Control
- Jia, Huang, Song, Darlington, Zhao, Wang, Duan, Ren, Krishna, 2026, arXiv:2610.12772 (v1; listed submitted 08 Oct 2026).
- URL: https://arxiv.org/html/2610.12772
- **What was built:** Learned, visually grounded whole-body catching policy for a Unitree G1 (29-DoF) catching thrown boxes. Three-stage training: PPO catch policy from state, object-dynamics latent, latent predicted from RGB-D. Downstream carrying/handover via SONIC controller. Real hardware.
- **Loop speed / latency:** Control at 50 Hz (20 ms). On hardware, camera exposure to control tick latency 69.1 ms (p50), 90.2 ms (p95), 94.1 ms (p99). Measured control period 20.0 ms p50 (Table IV).
- **Key results:** Sim catch success 85.7% (3290/3840) vs privileged 87.9% (Sec. V-B). Real (Table II, 20 trials/condition): regular box 65% at 2.5 m, 40% at 5 m, 15% at 7 m; small box 20%, large 45%; payloads 0.5/1/2 kg: 45/60/30%. Human reference 85.0/68.3/28.3% at 2.5/5/7 m.
- **Read:** full text (HTML).
- **Open code?** Not checked. UNSURE.
- **Fit to the idea:** The only humanoid real-robot catch result I found, and it is the closest to a whole-body catching reflex on a G1. Sensing is conventional RGB-D, not high-speed, event, or tactile. It is a learned policy with a 70-95 ms sensing-to-action latency, not a fixed reflex layer. Caught objects are boxes, not hand-sized objects. Does NOT cover fingers, slip, or regrasp.

### 5. CushionCatch: A Compliant Catching Mechanism for Mobile Manipulators via Combined Optimization and Learning
- Chen, Fan, Yang, Cheng, Liu, Dong, Xia, Han, Liang, 2024 (v1 Sep 2024; v4 Sep 2025), arXiv:2409.14754. cs.RO.
- URL: https://arxiv.org/abs/2409.14754
- **What was built:** Compliant catching on a mobile manipulator for ball catching: capture planner, pre-catch planner, learned P-LSTM from human demonstrations, post-catch compliant tracker. Robot model not named in what I read.
- **Loop speed / reaction time:** Not reported in the abstract I read.
- **Key results:** Catch success 98.70% in simulation, 92.59% in real-world tests; 28.7% reduction in impact torque. Code released (per abstract).
- **Read:** abstract only. Sensing not stated in the abstract. UNSURE on real-robot protocol details.
- **Open code?** Says code is open source (abstract). Licence not checked.
- **Fit to the idea:** Covers the compliance side (absorbing impact so the object is held, which is part of a catch). Does NOT cover hand-level reflexes, sensing, or slip.

### 6. Slip detection for grasp stabilisation with a multi-fingered tactile robot hand
- James and Lepora, 2020, arXiv:2010.01928 (v1, Oct 2020). Venue: arXiv (Bristol Robotics Lab). Also reported as a conference/journal paper; venue not verified.
- URL: https://arxiv.org/html/2010.01928
- **What was built:** Tactile Model O hand (three tactile fingertips, one actuated DoF each) on a UR5 arm, with TacTip optical tactile sensors. SVM on pin velocities detects slip; the hand then tightens its grip. Real hardware.
- **Loop speed / reaction time:** Tactile sensors at 60 fps (340x280 px); classification under 1 ms; hand response time stated as greater than 5 ms; processing at 60 Hz (Sec. abstract/method, as reported by the fetch tool).
- **Key results:** Offline F1 (single finger) SVM 0.972 (mean 0.960). Offline F1 (whole hand) 0.833 local / 0.822 global. Online whole hand: 93.75% (global) and 83.75% (local) over 88 trials with a crisps can. Novel objects ~74% and ~73%. Single-finger online: one-frame trigger caught 74% with 20% false positives.
- **Read:** full text (HTML). The fetch tool truncated at 100,000 characters; the final ~3,000 characters were not read. Numbers above are from the first 100k characters.
- **Open code?** Not checked. UNSURE.
- **Fit to the idea:** This is the tactile slip reflex that the idea needs: fast local detection plus a local grip-tightening response on a dexterous hand. Does NOT cover free-flight (no object in the air), arm catching, or cross-body recruitment ("hot and cold"). Its numbers are for a static grasp on a UR5, not a thrown object.

### 7. Dynamic Regrasping Using a High-speed Multifingered Hand and a High-speed Vision System
- Furukawa, Namiki, Senoo, Ishikawa, 2006, ICRA (Orlando). Received the conference's Best Manipulation Paper Award (per the project page).
- URL: https://ieeexplore.ieee.org/abstract/document/1641181/ (IEEE abstract page); project page http://ishikawa-vision.org/fusion/DynamicRegrasping/index-e.html
- **What was built:** Dynamic regrasp by tossing the object up and catching it again, using a high-speed multifingered hand and high-speed vision (Ishikawa lab, Tokyo).
- **Loop speed / reaction time:** Not stated on the project page I read. Frame rate not given. UNSURE.
- **Key results:** Not stated on the project page. IEEE abstract not opened.
- **Read:** project page only (abstract only for IEEE, not opened).
- **Open code?** No.
- **Fit to the idea:** This is the origin of regrasp in the air (toss-and-catch). Covers regrasp with fast vision and a fast hand. Does NOT cover tactile sensing, slip detection, or arms/humanoids. Its numbers are NOT verified.

### 8. Dynamic In-Hand Regrasping Using a High-Speed Robot Hand and High-Speed Vision (IFAC 2020)
- Venue: IFAC 2020 (IFAC-PapersOnLine). Authors not verified.
- URL: https://ifatwww.et.uni-magdeburg.de/ifac2020/media/pdfs/0985.pdf
- **Status:** I could NOT open this paper (fetch timed out twice). Only a search snippet was seen: a planar in-hand regrasp with a high-speed hand and high-speed vision, reported as 100% success over 60 trials, each regrasp under 0.2 s, camera feedback at 1 kHz. These numbers come from the search snippet only and are NOT verified. Treat as UNSURE.
- **Fit to the idea:** If the snippet is right, this is the fastest measured in-hand regrasp found so far. Needs a read before use.

## Not read (seen only in search results)
- Namiki et al., two-ball juggling with a high-speed hand-arm and vision (ICRA 2012). Only the title seen in a search note. Not verified.
- Kendama ball-catching with high-speed vision and tactile sensing (2014). Only a search note. Not verified.
- Juggling planning paper arXiv:2607.15129 (human-robot partner juggling). Title only; not read.

## What nobody seems to have done (searched to conclude)
Searches run (neutral terms): robot catching thrown object dynamic regrasp high-speed vision arm hand; robot re-grasp object slip in the air tactile sensing reflex; dexterous robot hand catching flying objects event camera; humanoid robot catching thrown ball whole-body arm hand learning 2025 real robot success rate.

Findings from those searches, which I read or saw in results:
- No paper found that uses a dexterous hand plus an event camera for catching (the only event catchers are rail, quadruped, or net mechanisms).
- No paper found that does slip detection during free flight and re-catches on a humanoid. Slip work (James & Lepora 2020 and others) studies static or lifting grasps. The survey-type claim seen in search results is that tactile systems estimate stability of an ongoing grasp but cannot regrasp after a failure (not verified from the survey itself).
- No humanoid real-robot ball catch with a measured reflex latency found. The only humanoid real-robot catch found (Reflex, 2026) is a learned policy with 70-95 ms camera-to-action latency.
- Dynamic regrasping (toss and catch) exists from 2006 with high-speed vision but I could not verify its numbers. Its modern successor is not found.
- The search engine returned little from 2025-2026 on this combination; results may be incomplete (one search per angle, no paper-title tracing).

## Best three to copy first
1. **Dynamic regrasping, Furukawa/Ishikawa 2006** (IEEE ICRA): the toss-and-catch regrasp principle; then the IFAC 2020 in-hand version if its numbers are confirmed. https://ieeexplore.ieee.org/abstract/document/1641181/
2. **James & Lepora 2020, slip detection on a tactile hand**: the local slip-to-tighten reflex with measured rates. https://arxiv.org/html/2010.01928
3. **EV-Catcher 2023** for the sensing and timing budget (event camera, 10 ms frames, 20 ms inference, 210 ms time-to-contact cut-off, 81% success). https://arxiv.org/html/2304.07200

Also useful: Reflex 2026 (G1 catch, 50 Hz, measured camera-to-action latency) https://arxiv.org/html/2610.12772 and Catch It! 2024 (LEAP hand catch-in-flight) https://arxiv.org/html/2409.10319 as the honest baseline for what real hardware achieves today.
