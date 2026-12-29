# 15 - g1_hardware: what the Unitree G1 and Dex3-1 can sense and do for reflexes

## Five-line summary
1. Official body numbers: knee torque 90 N·m (G1) or 120 N·m (EDU), 23 or 23-43 DoF, arm payload about 2 or 3 kg, joint motor "maximum torque 120 N·m" (developer guide). No official joint speed limit, no official IMU rate.
2. Unitree's official examples and developer guide run the low-level loop at 500 Hz (command writer and control thread, 2 ms). Measured community rates: `/lowstate` about 1040-1050 Hz on real units. Two papers use 200 Hz and 1000 Hz loops of their own.
3. No source measures sensor-to-motor delay on the G1 or Dex3-1. The closest numbers: robot communication under 1 ms (M1), a 1.3 ms sensor-to-command processing time on a G1 (M7, processing only), 46 ms simulated tracking delay (M1), and 20.4 ms slip detection on a different hand (M6).
4. Dex3-1 tactile is optional, but official sources disagree on the layout: product page says 9 arrays / 33 sensors; developer guide says one 3x4 array per fingertip (6 locations). Hand motor torque (`tau_est`), temperature and a hand IMU are in every hand state. Motor current alone gives normal force to 10.09 g RMSE on Dex3 (M4).
5. Reported problems are overheating (shoulder with a third-party hand, ankle roll under a learned controller, wrist pitch on EDU) with no confirmed fix. Official docs warn that the built-in motion program sends speed-0 commands, so SDK control needs debug mode (L2+A).

## Source tiers
- **OFFICIAL** = Unitree product pages, developer guide (support.unitree.com, read in the browser), and Unitree GitHub code and IDL. The URDF limits are the simulation model Unitree ships, not a datasheet.
- **MEASURED** = arXiv papers and repository reports with numbers from hardware or a stated simulation.
- **FORUM** = GitHub issues and forum posts, as written by the reporter.

---

## Official sources

### O1. Unitree G1 product page
- **Title:** Unitree G1 (product page). **Authors:** Unitree Robotics. **Year:** undated (fetched 23 Dec 2026). **Venue:** vendor page.
- **URL:** https://www.unitree.com/g1
- **What was built:** the G1 humanoid. **On what:** real robot (spec sheet).
- **Key result (exact):**
  - "Maximum Torque of Knee Joint": **90 N·m** (G1), **120 N·m** (G1-EDU). Footnote: the figure is the largest joint motor's torque.
  - Total DoF **23** (G1) and **23-43** (EDU). Waist 1 (+2 optional). Arm 5 each. Leg 6 each.
  - "Arm Maximum Load": about **2 kg** (G1) and **3 kg** (EDU), posture-dependent.
  - Weight about 35 kg. Dual encoder per joint. Low-inertia internal-rotor PMSM.
  - Hand: "Dex3-1 can optionally be installed with tactile sensor arrays"; 7 DoF (optional).
  - Not on the page: joint speed limit, IMU rate, low-level command rate.
- **Read:** page text (curl, parsed).
- **Fit to the idea:** torque headroom for a reflex layer. Nothing on speed, sensor rate or delay.

### O2. Unitree developer guide, G1 section (browser-read)
- **Title:** G1 developer guide (about_G1, basic motion pages, dexterous hand page). **Authors:** Unitree Robotics. **Year:** undated. **Venue:** vendor docs (single-page app).
- **URL:** https://support.unitree.com/home/en/G1_developer (sub-pages: `/basic_motion_development`, `/basic_motion_routine`, `/dexterous_hand`, `/dds_services_interface`, `/arm_control_routine`)
- **Read:** rendered page text via browser. Sub-pages read for motion, DDS topics and dexterous hand. Not found in nav: a dedicated IMU-rate page and "Motor Status Error Information".
- **Key results (exact):**
  - **Joint motor:** "The maximum torque of the motor is 120N.m" (general section, separate from the 90/120 knee table on O1).
  - **Joint limits table** (position, rad) for all 29 body joints. No speed limits in the table.
  - **Basic Motion Routine:** "A low-level command sending thread ... calling G1Example::LowCommandWriter at a default frequency of **500Hz**" and "A user-defined control logic thread ... at a default frequency of **500Hz**". LowState callback reads motor `q`, `dq`, `motorstate` (error code) and IMU `gyroscope`, `rpy`.
  - **Basic Motion Development (warning):** "once the G1 is turned on, the built-in motion control program will automatically start ... periodically sends commands with a speed of 0 ... you may cause conflicting instructions and thus cause G1 to jitter." Use debug mode: "press L2+A"; if no match, "L2 + R2 several times".
  - **DDS topics:** `rt/lowcmd` and `rt/lowstate` (high-frequency). `rt/lf/lowstate`, `rt/lf/dex3/{left,right}/state`, `rt/lf/secondary_imu` are labelled "low-frequency mode" in the table. `rt/secondary_imu` is the body IMU (IMUState_). Note: the table labels `rt/dex3/left/state` as "low-frequency mode" too, which looks like a doc inconsistency.
  - **Dexterous hand:** "7 degrees of freedom"; "optionally equipped with tactile sensor arrays, with a **3x4 array sensor at each fingertip (6 locations in total)**". This conflicts with the product page (9 arrays, 33 sensors). Technical parameters table: Dex3-1, RS485, 7 DoF, **rated voltage 24 V**. Product page says 12-58 V.
  - **Hand control:** send `HandCmd_` to `rt/dex3/(left or right)/cmd`, read `HandState_` from `rt/dex3/(left or right)/state`.
  - **HandState_:** `motor_state`, `press_sensor_state`, **`imu_state` (IMU of the dexterous hand)**, power_v, power_a, system_v, device_v, error[2].
  - **PressSensorState_:** `data[12]` (12 tactile values), `id` (finger ID), `temp`. "Valid values: when data >= 100000 (10w). Invalid/No value: when data = 30000." Recommended scaling: divide by 10000 for display (text says "scale down 100000 to 10.0000").
  - **Hand motor order (developer guide):** thumb_0, thumb_1, thumb_2, middle_0, middle_1, index_0, index_1 (indices 0-6). **Conflicts** with the joint-index file on unitree_mujoco (index_0 = 3, index_1 = 4, middle_0 = 5, middle_1 = 6). Check on the robot.
  - **Hand demo rates:** the sample loops use `usleep(100)` and `usleep(1000000)`. These are demo sleeps, not specs.
- **Fit to the idea:** the official developer guide documents the 500 Hz interface, the built-in controller conflict, the hand IMU and tactile fields. It gives no hand loop rate and no torque-sensing rate.

### O3. Dex3-1 product page
- **Title:** Unitree Dex3-1 Power Control Dexterous Hand. **Authors:** Unitree Robotics. **Year:** undated. **Venue:** vendor page.
- **URL:** https://www.unitree.com/Dex3-1
- **Key result (exact):**
  - Weight **710 g**. Working voltage **12-58 V**, max current 10 A, max line current 4.76 A, working temperature -20 to 60 °C.
  - Tactile: "Number of Pressure Sensors **9 (Total of 33 Pressure Sensors)**". Palm **2x2 x 3**, finger pad **2x2 x 3**, fingertip **3x1 x 3**. Range **10 g - 2500 g**. "Maximum Acceptance (Unamaged) 20 kg".
  - "Software functions": **Communication rate 1000 Hz**. Full packet: sender 1234 bytes, receiver 1270 bytes. Perceptual feedback per joint: mode, position, velocity, torque, temperature, voltage, current, sensor pressure and temperature, **imu data**. Control feedback: mode, position, velocity, torque, stiffness, damping.
  - Per-motor block (F-1515-108 and F-1515-214, 45 g): reduction **1:108** and **1:214**; maximum torque (ideal) **0.76 N·m** and **1.498 N·m**; maximum torque (actual) 0.49 / 0.86 N·m (with motion), 1.37 / 3.1 N·m (against motion); maximum rotational speed **23 rad/s** and **11 rad/s**; "Communication Control Frequency **1000 Hz**"; "High Speed Unibus"; rotor absolute encoder.
  - Pairing: the table lists the two motor variants in one column order, so 1:108 goes with 0.76 N·m and 23 rad/s, and 1:214 with 1.498 N·m and 11 rad/s. This is inferred from the column order.
  - Joint range: thumb 0-100, -35-60, -60-60 deg (developer guide); index and middle 0-90 and 0-100 deg.
  - Load rating: 500 g with a 5 cm round hard object, palm down. Fingertip repeat accuracy ±2 mm.
- **Fit to the idea:** the hand gives torque, temperature, IMU and tactile at a stated 1000 Hz. Closing speed is not given directly; the 23 / 11 rad/s figure is the best official bound.

### O4. unitree_sdk2 (C++ SDK), G1 examples and hg IDL
- **Title:** unitree_sdk2. **Authors:** Unitree Robotics. **Year:** repository. **Venue:** GitHub.
- **URL:** https://github.com/unitreerobotics/unitree_sdk2 (`example/g1/low_level/g1_dual_arm_example.cpp`, `example/g1/low_level/g1_ankle_swing_example.cpp`, `example/g1/dex3/g1_dex3_example.cpp`, `include/unitree/idl/hg/*.hpp`)
- **What was built:** the official SDK and examples. **On what:** real G1.
- **Loop speed (exact, from code):** `control_dt_(0.002)` with comment `// [2ms]` in `g1_dual_arm_example.cpp` (line 153 declaration, line 172 constructor) and `g1_ankle_swing_example.cpp` (line 175). That is **500 Hz**. Matches O2.
- **Topics in code:** `rt/lowcmd` (LowCmd_), `rt/lowstate` (LowState_), `rt/secondary_imu` (ankle example). Dex3 example publishes `rt/dex3/{left,right}/cmd` and **subscribes to `rt/lf/dex3/{left,right}/state`** (the low-frequency topic per O2), not `rt/dex3/.../state`. So the Dex3 example does not read the 1000 Hz hand state. UNSURE which rate the user code receives.
- **IDL (exact):**
  - `LowState_`: `motor_state_` `std::array<MotorState_, 35>`; `imu_state`; 40-byte `wireless_remote`; `crc`.
  - `MotorState_`: `mode`, `q`, `dq`, `ddq`, **`tau_est`** (an estimate, not a sensor), `temperature[2]`, `vol`, `sensor[2]`, `motorstate`.
  - `MotorCmd_`: `mode`, `q`, `dq`, `tau`, `kp`, `kd`, `reserve`. This is per-motor impedance: position, velocity, feedforward torque and PD gains.
  - `IMUState_`: quaternion[4], gyroscope[3], accelerometer[3], rpy[3], temperature (int16).
  - `HandState_`: `motor_state_`, `press_sensor_state_` (vector of `PressSensorState_`, each with `pressure_` float[12] and `temperature_` float[12]), power and error fields. Official docs describe the layout as `data[12]` with id and temp; the IDL uses floats. UNSURE on the exact units.
- **Fit to the idea:** the interface an involuntary layer would sit on: 500 Hz command, per-motor impedance, estimated torque, body IMU and hand tactile and IMU.

### O5. unitree_mujoco: G1 joint index map (DDS order)
- **URL:** https://github.com/unitreerobotics/unitree_mujoco/blob/main/unitree_robots/g1/g1_joint_index_dds.md
- **Key result (exact):** the body tables cover 23, 29 and 14 DoF variants. `LowCmd_` and `LowState_` cover the **whole-body motors excluding the hands** ("包含 G1 全身电机（不含手）"). On the 29-DoF version the body indices run 0-28: legs 0-11 (ankle pitch and roll are coupled A/B on index 4-5 and 10-11), waist 12-14 (waist roll and pitch also coupled A/B on 13-14), arms 15-28. The 35-slot `motor_state` array therefore uses 29 slots on the 29-DoF version (slots 29-34 unused). The hand has its own table (`HandCmd_` / `HandState_`), with 7 motors per hand and index order that disagrees with O2 (see O2).
- **Fit to the idea:** the joint addressing for any reflex; ankle and waist coupling matters for compensation.

### O6. unitree_rl_gym: G1 URDF joint limits (simulation model)
- **URL:** https://github.com/unitreerobotics/unitree_rl_gym/tree/main/resources/robots/g1_description
- **Not a datasheet.** Values from `<limit>` tags.
- **Version diff (exact, checked by parsing both files):** `g1_29dof.urdf` and `g1_29dof_rev_1_0.urdf` (29 revolute joints each) differ only on **left and right hip roll**: v1 effort **88 N·m**, velocity **32 rad/s**; rev_1_0 effort **139 N·m**, velocity **20 rad/s**. The README table gives the hip roll reduction ratio as **14.5** (v1) and **22.5** (rev_1_0), so the rev_1_0 hip roll has a different motor and gearing.
- **Other limits (both versions):** hip pitch and yaw, waist yaw: 88 N·m, 32 rad/s. Knee: **139 N·m, 20 rad/s**. Ankle pitch and roll, waist roll and pitch: 50 N·m, 37 rad/s. Shoulder pitch, roll, yaw, elbow, wrist roll: 25 N·m, 37 rad/s. Wrist pitch and yaw: 5 N·m, 22 rad/s.
- **Hand joints in `g1_29dof_with_hand.urdf`:** thumb_0 2.45 N·m, 6.857 rad/s; all other hand joints 1.4 N·m, 12 rad/s.
- **Conflict:** the knee URDF value (139) is higher than the official 90 and 120 N·m. The hand velocity (12 rad/s) is about half the official Dex3-1 rating (23 rad/s). UNSURE which the robot matches.

### O7. unitree_rl_gym: real-robot deploy config and controller
- **URL:** https://github.com/unitreerobotics/unitree_rl_gym/blob/main/deploy/deploy_real/configs/g1.yaml ; https://github.com/unitreerobotics/unitree_rl_gym/blob/main/deploy/deploy_real/cpp_g1/Controller.cpp
- **Key result (exact):** `control_dt: 0.02` (**50 Hz** policy). Controller `CreateRecurrentThreadEx("low_cmd_write", ..., 2000, ...)` (**2000 us = 500 Hz** command writer). Leg gains kp `[100,100,100,150,40,40]`, kd `[2,2,2,4,2,2]`. Arm and waist kp `[300,300,300,100,100,50,50,20,20,20]`, kd `[3,3,3,2,2,2,2,1,1,1]`.
- **Fit to the idea:** the common production split is 50 Hz policy, 500 Hz writer. Anything faster than the policy must sit below it.

---

## Measured sources

### M1. ExtremControl: Low-Latency Humanoid Teleoperation with Scaled Velocity Feedforward
- **Authors:** Ziyan Xiong, Lixing Fang, Junyun Huang, Kashu Yamazaki, Hao Zhang, Chuang Gan. **Year:** 2026 (arXiv 2602.11321v4). **Venue:** arXiv.
- **URL:** https://arxiv.org/html/2602.11321
- **What was built:** teleoperation driving the G1 arms and extremities from MoCap or VR, with velocity feedforward. **On what:** real G1 (hardware) and simulation.
- **Loop speed and delay (exact):**
  - Low-level PD at **1000 Hz**, high-level policy at **50 Hz** (Sec. B.2, B.5). This is the paper's own loop, not the SDK example's 500 Hz.
  - End-to-end latency: **54 ms** (MoCap), **64 ms** (VR) (Sec. 4, Table 5).
  - Table 5 components: robot communication **under 1 ms**; inter-desktop 0.4 ms; direct extremity mapping 0.3 ms; policy inference 0.06 ms; wireless 8 ms (VR only); pose streaming (sample age) 4 ms MoCap, 8 ms VR.
  - Closed-loop tracking **46 ms** in simulation with eta = 0.9, including a 10 ms average wait for the 50 Hz update (Table 5). Abstract claims about **70 ms** reduction in tracking delay from velocity feedforward. The hardware tracking delay is shown only as a graph (Fig. 10, Sec. B.7).
  - Appendix B.8: "The ground-truth latency calculated directly from the tracked positions is **51 ms**" (motion-capture check).
- **Read:** full HTML (first 100 000 of 115 102 characters). The appendix tail (B.8 optical flow validation onward) was read only as summarized in the second fetch, which quoted the 51 ms figure.
- **Fit to the idea:** the only measured end-to-end timing budget for a G1 in this search. Covers arm tracking delay. No hand, no tactile, no contact reflex.

### M2. Energy-Efficient Arm Reaching for a Humanoid Robot via Deep RL with Identified Power Models
- **Authors:** Nestor N. Deniz, Simon Parsons, Fernando A. Auat Cheein. **Year:** 2026 (arXiv 2606.15918v1). **Venue:** arXiv.
- **URL:** https://arxiv.org/html/2606.15918
- **What was built:** RL reaching policy for the G1 7-DoF left arm and a fitted power model. **On what:** real G1 left arm (Tables VIII-IX) and MuJoCo.
- **Loop speed (exact):** joint angles, velocities and **motor currents broadcast via DDS at 500 Hz** (Sec. II-A). Mainboard power at **1 Hz**. Real-robot node reads joint state from ROS2 at **100 Hz** (Sec. V-C1). Policy forward pass under 1 ms. No sensor or communication latency measured.
- **Key result (exact):** paper design limit max joint velocity **2.5 rad/s** (Sec. II-A, Table I). MJCF torque limits ±25 N·m (shoulder, elbow, wrist roll) and ±5 N·m (wrist pitch and yaw) (Sec. IV-E). **Measured on hardware: peak joint speed 8.79 rad/s and peak torque 20.9 N·m** (Tables VIII-IX). The measured speed is 3.5 times the paper's own limit, which the paper does not discuss.
- **Read:** full HTML (first 100 000 of 102 820 characters; last 2 820 not read).
- **Fit to the idea:** real arm joint speed and torque beyond the sim and design limits. Confirms the 500 Hz current broadcast. No reflex loop.

### M3. Scaling Behavior Foundation Model for Humanoid Robots
- **Authors:** Weishuai Zeng, Kangning Yin, Xiaojie Niu, Shunlin Lu, Weixiang Zhong, Jiahe Chen, Feiyu Jia, Xiao Chen, Zirui Wang, Furui Xu, Ming Zhou, Kailin Li, Weinan Zhang, He Wang, Li Yi, Dahua Lin, Jiangmiao Pang, Jingbo Wang (18 authors). **Year:** 2026 (arXiv 2607.15163v1). **Venue:** arXiv.
- **URL:** https://arxiv.org/html/2607.15163
- **What was built:** a behaviour foundation model on the G1 (29 DoF, 1.3 m). **On what:** real G1 and simulation.
- **Loop speed (exact):** "The low-level controller is implemented upon Unitree SDK2 and operates at **200 Hz**" (Appendix B.1). High-level BFM inference 50 Hz, TensorRT. LCM for inter-process messages. The paper does not name `rt/lowcmd`.
- **Delay:** no measured latency. Wi-Fi/TCP streaming with timestamps; a stochastic future offset in [5, 32] frames to absorb delay (Sec. 3.4).
- **Read:** full HTML (first 100 000 of 109 645 characters).
- **Fit to the idea:** a 200 Hz low-level loop on the G1, which differs from the official 500 Hz. Whole-body policy, not a reflex.

### M4. Current as Touch: Proprioceptive Contact Feedback for Compliant Dexterous Manipulation
- **Authors:** Chenyang Ma, Yunchao Yao, Zhenyu Wei, Ruogu Li, Daniel Szafir, Mingyu Ding. **Year:** 2026 (arXiv 2607.03529v1). **Venue:** arXiv.
- **URL:** https://arxiv.org/html/2607.03529
- **What was built:** contact force regression from motor current and joint position, on Dex3 (G1) and LEAP Hand (Franka). **On what:** real robots.
- **Key result (exact):** normal-force RMSE **10.09 g** on Dex3 (R² 0.99) and 17.75 g on LEAP (R² 0.95), against a 6-axis F/T sensor (Fig. 3). Raw current with no filter to avoid phase delay (Sec. 3.4). Noise: PWM noise, communication spikes, actuator disturbance. Hands without abduction joints give weaker load signals (Limitations).
- **Loop speed:** data recording 28.6 Hz (Dex3 wiping) and 27.9 Hz (Dex3 card picking) (Table 5). Control and DDS rates not stated. No current sampling rate or latency given.
- **Read:** WebFetch summary of full HTML (structured answer; not read line by line). Does not state the Dex3 version; the reference list cites "Unitree dex3-1 power control dexterous hand" (inferred).
- **Fit to the idea:** the best measured evidence that Dex3 motor current gives contact without a tactile array. No latency number.

### M5. CoorDex: Coordinating Body and Hand Priors for Continuous Dexterous Humanoid Loco-Manipulation
- **Authors:** Sikai Li, Shuning Li, Zhenyu Wei, Yunchao Yao, Chenran Li, Mingyu Ding. **Year:** 2026 (arXiv 2606.23680v1). **Venue:** arXiv.
- **URL:** https://arxiv.org/html/2606.23680
- **What was built:** learned loco-manipulation; sim results on G1 with a 20-DoF WUJI hand; hardware replay on G1 + Dex3-1 (Appendix C).
- **Loop speed:** policy 60 Hz (Appendix B; text reads "6060 Hz"); physics 1/240 s, decimation 4. Real low-level rate not reported.
- **Key result:** no hardware latency, torque or speed numbers. Hardware results are "qualitative trajectory replay ... not the same configuration as the simulation." "Real-world success is therefore not established" (Appendix C).
- **Read:** WebFetch summary of full HTML.
- **Fit to the idea:** confirms Dex3-1 runs on a G1 in a research setup. Not a measurement.

### M6. Reactive Slip Control in Multifingered Grasping
- **Authors:** Théo Ayral, Saifeddine Aloui, Mathieu Grossard (CEA). **Year:** arXiv 2602.16127v3 (revised 21 Mar 2026). **Venue:** arXiv.
- **URL:** https://arxiv.org/html/2602.16127v3
- **What was built:** slip detection and internal-force control on a custom four-finger tendon gripper (NOT Dex3-1). **On what:** real prototype and bench slip rig.
- **Loop speed and delay (exact):** piezoelectric element at **10 kHz** (30 Hz - 2.5 kHz). Slip onset detection **20.4 ± 6 ms** in controlled trials (Abstract, Sec. V-A). "On the order of 30 ms" theoretical grasp response (Abstract, Sec. VI). Online end-to-end response **100-400 ms** (Sec. V-B): recording 350 ms, transmission 100 ms, detection 30 ms (Sec. IV-D). QP solve about 4 ms.
- **Read:** WebFetch summary of full HTML.
- **Fit to the idea:** a measured fingertip slip latency and the data-path budget. The gap between 20 ms detection and 100-400 ms response is the main problem. Different hand.

### M7. METATRON: A Promptable Whole-Body Execution Layer for Humanoids
- **URL:** https://arxiv.org/html/2610.38027 (Appendix A-H "Deployment on the G1")
- **Key result (exact, from the HTML fetch):** "The measured latency from sensor acquisition to joint-command transmission is **1.3 ms**", described as "the sensor-to-command processing time", not the control period. Covers sensing and processing up to command send. Does not say whether actuator response is included. Action update every **20 ms (50 Hz)** (Appendix A-H). G1 with 29 joint commands; three-finger hands mentioned (Sec. VI-D). Hand data use not stated.
- **Read:** WebFetch summary of the HTML (first 100 000 of 102 672 characters).
- **Fit to the idea:** the only G1 sensor-to-command measurement found. Processing time only.

---

## Developer forum and issue reports (FORUM, reporter's claims)
- **unitree_sdk2_python issue #129** (opened 6 Jan 2026, open): G1 "(ARM7)" with an Inspire FTP hand; ROS 2 Humble, high-level `/arm_sdk`, kp 40, kd 1.5. Shoulder-pitch motor overheats after "a short period" and the arm loses response. No temperatures or times given. Users report the same (Feb, Mar 2026). No maintainer reply. https://github.com/unitreerobotics/unitree_sdk2_python/issues/129
- **GR00T-WholeBodyControl issue #174** (opened 2 Jun 2026, open): ankle roll (both sides) reaches the 90 °C warning in about 5-10 min under SONIC, against 30-46 °C with Unitree's stock controller. Logs: "High temperature at Right Ankle Roll(91)". One report: left ankle roll 49 to 80 °C in 90 s while standing. Another: ankle pitch torque 19-21 N·m while hot. Maintainer: overheating mainly in an "awkward posture"; older G1 differs in hip-pitch motor (7520_14 vs 7520_22); no confirmed fix. Reporter workaround: short walk when ankle torque stays above 15 N·m. https://github.com/NVlabs/GR00T-WholeBodyControl/issues/174
- **mybotshop forum thread** (hhnoh, 14 May 2025): G1 EDU, 29 DoF. "winding overheated" on right wrist pitch; left wrist pitch gear "seems like to be broken". Staff reply: "A colleage will get back to you on this." No resolution. https://forum.mybotshop.de/t/unitree-g1-edu-g1s-hardware-malfunctioning-mostly-on-arms/1323
- **erdem_g1_ws (GitHub, author measurements):** with eth0 only, `/lowstate` about **1042 Hz** and `/dex3/left/state` about **831 Hz** (measured by the author). With eth0 and wlan0 together, `/lowstate` about 19 Hz with 2.4 s gaps and no `/dex3/left/state`. Dex3 lag 0.068-0.074 rad measured **in simulation**. The advice to use `gravity_model:=robot_description` on the real robot is an extrapolation from the sim finding that Dex3 URDF hand masses are missing (model torques 1.7-3x too large in sim). https://github.com/erdembahadir/erdem_g1_ws
- **WendyOS PR #2030 (commit 018f231):** `/lowstate` "about **1053 Hz**", 2092-byte messages, on unit "unitree-g1-nx-2", dated 2026-09-18, hardware, measurement method not stated. https://github.com/wendylabsinc/WendyOS/pull/2030

## Official vs measured vs forum

| Quantity | Official | Measured or paper | Forum |
|---|---|---|---|
| Knee torque | 90 N·m G1, 120 N·m EDU (O1); motor max 120 N·m (O2) | arm peak 20.9 N·m (M2) | ankle pitch 19-21 N·m, hot (#174) |
| Joint speed | body: none; hand 23 and 11 rad/s (O3) | arm peak 8.79 rad/s (M2) | none |
| Low-level command rate | 500 Hz, examples and guide (O2, O4, O7) | 200 Hz (M3); 1000 Hz PD (M1) | none |
| `/lowstate` rate | not stated | about 1042-1053 Hz (repo, PR) | 19 Hz when wifi mixed |
| Policy rate | 50 Hz (O7) | 50 Hz (M1, M2, M7); 60 Hz (M5 sim) | none |
| IMU rate | not stated | not found (UNSURE) | none |
| Tactile (Dex3) | 9 arrays, 33 sensors, 10-2500 g (O3) vs 6 fingertip 3x4 arrays (O2) | current-based 10.09 g RMSE (M4) | none |
| Hand state rate | 1000 Hz communication (O3) | about 831 Hz `/dex3/left/state` (repo) | none |
| Sensor-to-command | not stated | 1.3 ms processing (M7); robot comms under 1 ms (M1) | none |
| Finger speed | 23 / 11 rad/s (O3); URDF 12 rad/s (O6) | none | none |

## What nobody seems to have done
- Searched nine web queries (specs, Dex3 tactile, latency, slip, torque estimation, forum issues, real Dex3 experiments, actuator latency, IMU rate) and fetched about 25 pages, including the official developer guide in the browser. No source gives a measured G1 IMU sample rate, a measured command-to-torque delay over DDS, or a measured Dex3 finger closing speed.
- No paper found tests Dex3-1 slip or reflex behaviour on hardware. CoorDex only replays trajectories.
- The official Dex3 tactile layout is contradictory (9 arrays / 33 vs 6 fingertip arrays), and the hand index order is contradictory (O2 vs O5). Nobody found has resolved either on a robot.
- Overheating under dexterous-hand load has forum reports but no paper measuring motor temperature against duty cycle.
- The search was not exhaustive; it is a fast pass.

## Best three to copy first
1. **Official G1 SDK and basic-motion routine (O2, O4):** the 500 Hz loop, `MotorCmd_` impedance interface, `tau_est`, and the debug-mode (L2+A) rule that stops the built-in controller. Any reflex layer starts here.
2. **ExtremControl (M1):** the only measured timing budget on a G1: robot communication under 1 ms, 46 ms tracking in sim, 54 ms end-to-end. Copy its component table (Table 5) method.
3. **Current as Touch (M4):** Dex3 contact from motor current, 10.09 g RMSE, with the noise sources listed; the way to get contact from a hand with no tactile array.

## Uncertain items
- Knee torque: 90 (official G1), 120 (official EDU), 139 (URDF). Check on the robot before setting limits.
- Dex3 tactile: 9 arrays / 33 sensors (product page) vs 6 fingertip 3x4 arrays (developer guide). Check with a unit.
- Dex3 rated voltage: 12-58 V (product page) vs 24 V (developer guide).
- Hand index order: developer guide vs unitree_mujoco disagree on the position of middle and index motors.
- Hand state topic: the example subscribes to `rt/lf/dex3/...` (low-frequency per doc); the 1000 Hz rate may not reach the example.
- Dex3 speed pairing (gear 1:108 with 23 rad/s) is inferred from column order.
- IMU rate: no official or measured value. `/lowstate` at about 1 kHz is the closest measured figure.
- Loop rates 200, 500 and 1000 Hz come from three different controllers on the G1. The robot's built-in controller decides which rate the bus sees.
