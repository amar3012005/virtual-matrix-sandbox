# 06 Spinal robots: artificial spinal cords, reflex walking, CPGs with reflexes, neuromorphic reflexes, robot pain/withdrawal

## Summary
1. Reflex-driven locomotion has run on real legged robots: a 2017 dog-robot neural controller (CPG plus sensory reflexes, treadmill) and a 2021 quadruped that walked on reflex laws alone with no CPG.
2. Spinal/CPG learning controllers for legged robots (2024 EPFL) are simulation only; they report sensor-delay tolerance (IMU delay up to 330 ms for the spinal policy) but no reflex module.
3. Neuromorphic spinal reflexes exist on hardware (NeuroVLA, 2026: spinal inference 2.19 ms on an FPGA, withdrawal reported under 50 ms, on a bimanual arm platform). Clean reaction-time numbers for spiking reflexes are scarce.
4. Robot pain/withdrawal with artificial skin runs on real arms: UR10e + AIRSKIN (2026, real world, 25 Hz pressure sensing, but no latency measured) and UR10e pain-threshold work (2024/25, real and sim, sim reaction time up to 0.29 s).
5. Nobody I found has put a hot/cold, neighbour-recruiting reflex layer on a humanoid with reflexes that run below a skill layer. Closest: spinal-style layers on legged and arm robots, separate from each other.

## Sources

**Tanikawa, Masuda, Ishikawa**, 2021, Frontiers in Neurorobotics 15, "A Reciprocal Excitatory Reflex Between Extensors Reproduces the Prolongation of Stance Phase in Walking Cats: Analysis on a Robotic Platform"
URL: https://www.frontiersin.org/articles/10.3389/fnbot.2021.636864/full (also /epub)
- **What was built:** a quadruped (7.6 kg, 3 DOF per leg, BLDC motors with torque control) whose gait comes from a reflex circuit only. Four Hill-type virtual muscles per leg, after Geyer and Herr (2010). **Real robot.**
- **Loop speed or reaction time:** 8 kHz encoder sampling, 1 kHz inter-controller comms (Sec. 2). Model feedback delay 15 ms, motor-neuron time constant 10 ms, interneuron 5 ms (Sec. 5.1). Teensy loop rate not stated.
- **Key result:** pace gait stabilises after about 4 s (Sec. 5.2). Stimulating the extensor afferent for 1.5 s extended right-hind contact by 1.37 s (Sec. 5.4). Removing the reciprocal pathway made the gait unsteady (no number, Sec. 5.5).
- **Read:** full text.
- **Open code?** not checked.
- **Fit:** reflex-only gait generation on real hardware, which covers the "reflex walking without a CPG" part. Does not cover disturbance recovery, touch, or whole-body motion. No walking speed, step period, or stability metric reported.

**Hunt, Szczecinski, Quinn**, 2017, Frontiers in Neurorobotics 11, "Development and Training of a Neural Controller for Hind Leg Walking in a Dog Robot"
URL: https://www.frontiersin.org/articles/10.3389/fnbot.2017.00018/full
- **What was built:** "Puppy", 12 planar joints driven by Festo fluidic artificial muscles. Each joint has a CPG (two half-centres), plus Ib/Ia/II sensory feedback for stance/swing switching. Only hind legs walk, on a treadmill. Controller runs in Animatlab on a host PC. **Real robot.**
- **Loop speed or reaction time:** no overall loop rate. Communication delays between host, LabVIEW and robot are blamed for hip errors but not quantified (Sec. 4.1). Neuron time constant 5 ms.
- **Key result:** sustained alternating stepping with a period of 0.83 s and about 50/50 duty cycle at about 1 m/s (Sec. 3.2). Extensor activation peaks within 10% of target over 38 steps. Joint angles within 5–15° (Sec. 4.1).
- **Read:** full text (first 100k characters; remainder not read).
- **Open code?** not checked.
- **Fit:** CPG plus sensory reflex on a real legged robot, with the reflexes as state-transition feedback. Covers stance/swing reflexes. No disturbance tests reported. Off-board controller, so not a spinal reflex layer on the robot.

**Sun et al. (EPFL)**, 2024, arXiv 2404.17815, "Learning-based Hierarchical Control: Emulating the Central Nervous System for Bio-Inspired Legged Robot Locomotion"
URL: https://arxiv.org/html/2404.17815v1
- **What was built:** learned spinal policy adjusting CPG parameters, plus a descending policy adding foot offsets. Unitree A1 in Isaac Gym. **Simulation only**; hardware is stated as future work (Sec. V).
- **Loop speed or reaction time:** both policies at 100 Hz, torques at 1 kHz (Sec. III-C). Sensor delay sweep 10–330 ms (Sec. IV-C, Fig. 5). Descending policy falls at 30 ms IMU delay. Spinal policy tolerates IMU delay up to 330 ms.
- **Key result:** traversed uneven ground, stairs (18 cm steps), 30 cm obstacles and 25 cm gaps at 0.5–2 m/s, "without a single fall in 10 trials" (Sec. IV-B). No reflex module: reflex modulation is future work.
- **Read:** full text.
- **Open code?** not checked.
- **Fit:** a spinal-style learned CPG layer under a higher layer, the closest arXiv match to "artificial spinal cord". The sensor-delay sweep is useful for the reflex layer's latency budget. No reflexes, no real robot.

**NeuroVLA authors**, 2026, arXiv 2601.14628, "A Brain-inspired Embodied Intelligence for Fluid and Fast Reflexive Robotics Control"
URL: https://arxiv.org/html/2601.14628
- **What was built:** three-tier model with a spiking spinal module (FPGA-based neuromorphic processor), a cerebellar module, and a cortical module (GPU). Used for a bimanual lab platform. **Real robot** is stated, but the humanoid model is not named.
- **Loop speed or reaction time:** spinal inference 2.19 ms at 20 MHz, 0.87 mJ per inference, about 0.4 W (Sec. 2.5, Fig. 7d). Authors say this excludes sensing, communication and actuation. Withdrawal response reported below 50 ms (Sec. 2.6), method not described. Cortical loop above 200 ms (Sec. 2.6). Force stream above 200 Hz (Sec. 2.3). 200 Hz and 50 Hz rates are not reconciled.
- **Key result:** 54.8% recovery vs 0.0% for baselines in the collision test (Sec. 2.6, Fig. 8g), trial count not given. Authors state this "does not establish a general safety guarantee" (Sec. 3).
- **Read:** full text (html).
- **Open code?** Real-world data "available on request" (per text). Licence not checked.
- **Fit:** the only spiking spinal reflex with a hardware timing number on a real robot, and a local withdrawal path separate from the cortical loop. Covers contact withdrawal. Does not cover tactile skin (uses a 6-axis F/T sensor), locomotion, or the hot/cold recruitment idea.

**Rustler, Misar, Hoffmann**, 2024/25, arXiv 2409.06369, "Adaptive Electronic Skin Sensitivity for Safe Human-Robot Interaction"
URL: https://arxiv.org/html/2409.06369v1
- **What was built:** adaptive pain-onset thresholds for whole-body skin, by body region, link velocity and effective mass. Two reactions: STOP and AVOID (resolved-rate retreat). **Real UR10e with AIRSKIN** (11 pads, 30 Hz) and PyBullet simulation.
- **Loop speed or reaction time:** dynamic thresholds update at 25 Hz (Sec. III). Highest simulated mean reaction time 0.29 s (LINK VELOCITY). Real reaction times are higher but the values are only in Fig. 4, which was not extracted. Real-world reaction rate 70.1% vs 86.8% in simulation.
- **Key result:** EFFECTIVE MASS estimates were "slightly more precise"; ISO/TS 15066 "tends to overestimate the force" (Sec. V). The text states region-level sensitivity (hand and lower arm most sensitive), but the force-to-level mapping in Eq. 5 looks inverted against the text, so UNSURE.
- **Read:** full text (html; table values read from summarised extraction).
- **Open code?** the authors say code and data are public (not checked).
- **Fit:** body-region-dependent pain thresholds on real hardware, the closest to "hot body part" region sensitivity. No latency reflex layer, no neighbour recruitment.

**Kuehn and Haddadin**, 2016, ICRA, artificial robot nervous system (aRNS), KUKA LWR4+ with BioTac
Sources: IEEE Spectrum press piece, https://spectrum.ieee.org/researchers-teaching-robots-to-feel-and-react-to-pain ; paper PDF https://core.ac.uk/download/213246493.pdf (not fetched; search snippets only)
- Also in the search results: Liu et al. synaptic-transistor e-skin wired to a robot hand (press coverage only, UNSURE, not read).
- **What was built:** artificial robot nervous system mapping touch to light, moderate and severe pain, with spiking signals and reflex responses (retract, passive mode). Validated on a KUKA LWR4+ with BioTac in simulated and real collisions.
- **Loop speed or reaction time:** not extracted. Read: abstract and press summaries only, UNSURE on details.
- **Fit:** the earliest real-arm pain-category reflex I found. Need the PDF to confirm numbers.

**Note on PMC8060480:** a search result listed PMC8060480 as a reflex-only quadruped with real-robot walking. The PMC page was blocked by a verification screen, so I did not read it. It may be the same Tanikawa group work; UNSURE.

**Takahashi, Yabu, Ikemoto, Hosoda**, Osaka, McKibben artificial-muscle biped based on Geyer 2D walking model
URL: https://infoscience.epfl.ch/server/api/core/bitstreams/575aa110-295d-409b-9845-cbf88de08228/content (extended abstract; fetch redirected to a signed download, not followed)
- **What was built:** musculoskeletal biped with McKibben pneumatic muscles, based on the Geyer model. Real robot per search snippet.
- **Loop speed or reaction time:** not extracted.
- **Key result (snippet only):** joint angles matched the model except at the ankle. UNSURE, not read.
- **Read:** search snippet only.
- **Fit:** artificial muscles plus model-based reflex on a real biped. Need full text.

**Geyer and Herr**, 2010, IEEE TNSRE, "A muscle-reflex model that encodes principles of legged mechanics produces human walking dynamics and muscle activities"
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC4560581 (blocked by a verification page; abstract only via search)
- **What was built:** neuromuscular model of human walking, not a robot. Simulation only. Reported (snippet): stable gait, disturbance tolerance, slope adaptation without parameter changes.
- **Loop speed or reaction time:** the reflex delays are not extracted; UNSURE.
- **Fit:** the source of the reflex-walking control law. Background for the sources above.
- **Read:** search snippets only.

**Song and Geyer**, 2017, CMU dissertation / Batts et al. (IROS 2015), ATRIAS virtual neuromuscular control
URLs: https://www.ri.cmu.edu/app/uploads/2017/11/BattsEA15IROS.pdf ; https://www.ri.cmu.edu/app/uploads/gravity_forms/1-dde8a9d10abc9ebfedc8ed949731b925/2018/01/The-Development-Evaluation-and-Applications-of-a-Neuromechanical.pdf (snippets only)
- **What was built:** reflex-based neuromechanical model mapped to the ATRIAS biped. The IROS paper's main test is simulation. Snippet: ±7 cm terrain (IROS), ±20 cm rough terrain (thesis) in simulation.
- **Fit:** Geyer-model reflexes on a real biped are mostly not shown; hardware validation is UNSURE.

**Ferreira et al.**, 2014, sensory-driven reflex quadruped (conference). Snippet only, not read.

## What nobody seems to have done
Searches run: Geyer Herr reflex walking robot; spinal cord controller legged robot reflex; neuromorphic spiking reflex hardware reaction time; robot artificial skin pain withdrawal reflex; reflex quadruped CPG; ATRIAS neuromechanical hardware; Kuehn Haddadin pain reflex.
Gaps I did not find filled:
- No real humanoid (G1 class) runs a spinal reflex layer below a skill layer.
- No measured end-to-end reaction time for a reflex loop on a legged robot, with sensing to actuation timed.
- The spiking reflex (NeuroVLA) lacks a cleanly stated latency method.
- Pain/withdrawal (UR10e) and walking reflex work have not been combined, so the hot/cold recruitment idea has no tested version.
- Not found: a published test of reflex layers under fast whole-body motion (football, salsa).

## Best three to copy first
1. Tanikawa et al. 2021 (real quadruped, reflex-only gait, explicit delay and time constants): https://www.frontiersin.org/articles/10.3389/fnbot.2021.636864/full
2. NeuroVLA 2026 (spinal reflex with timed hardware inference, withdrawal below 50 ms): https://arxiv.org/html/2601.14628
3. Rustler et al. 2024/25 (region-dependent pain thresholds on a real UR10e with AIRSKIN): https://arxiv.org/html/2409.06369v1

## Status
- Read full text: 2404.17815, 2601.14628, 2607.22249, 2409.06369, Frontiers 2021 (Tanikawa), Frontiers 2017 (Hunt).
- Abstract or snippet only: Geyer and Herr 2010 (PMC blocked), Kuehn and Haddadin 2016, Takahashi et al. (extended abstract, not fetched), arXiv 2009.09081 iCub (fetch failed on size), Batts/Song CMU, Ferreira 2014, PMC8060480 (blocked).
- Not run: no simulations, no sub-agents, no downloads.
