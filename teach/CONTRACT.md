# teach/ : video -> skill -> any robot (contract shared by the builders)

Goal chain: video file -> human motion -> embodiment-agnostic skill -> per-robot adaptation (IK) -> physics rehearsal -> verified per-robot skill ->
a new robot is added and told "punch" -> it uses ITS OWN adapted+rehearsed skill. No webcam anywhere. Simulation only.

Project root: /Users/amar/Downloads/Heliostics/virtual-matrix-sandbox   Python: .venv/bin/python (3.12; numpy, scipy, mujoco, opencv, mediapipe, torch 2.5.1 installed;
install nothing else). Run python from the project root so `import teach.xxx` works. Each builder writes ONLY its own files (listed below). Do not edit any
existing file outside teach/. Read-only, may import: perception.py, g1_defense.py, skill_store.py. Never use the webcam. Never touch the user's personal videos.
Robot models (official MuJoCo Menagerie, already cloned): third_party/menagerie_extra/{unitree_g1,unitree_h1,apptronik_apollo,booster_t1}/ (each has its scene/xml).
Human reference motion (real mocap boxing, 4249 frames @120 Hz BVH): third_party/gmr_work/GMR/assets/xsens_bvh_test/251021_04_boxing_120Hz_cm_3DsMax.bvh

## File 1: human motion  (written by teach/video_to_motion.py)
npz at teach/data/motion_<name>.npz with keys:
  fps (float), t (N,) seconds, kpw (N,33,4) float32 = MediaPipe-style WORLD landmarks [x,y,z,visibility], hip-centred metres, axes as MediaPipe
  (x = image-right, y = DOWN, z = smaller is nearer the camera), source (str), windows (K,2) float seconds of detected strikes (may be empty), quality (json str).
Only indices 0,11,12,13,14,15,16,23,24 are required to be meaningful (nose, shoulders, elbows, wrists, hips); others may be zeros.

## File 2: embodiment-agnostic skill  (written by teach/skill.py)
json at teach/skills_db/human/<name>.json:
  {"name","label":"punch","fps":50,"duration_s","side":"right"|"left","human_arm_len_m",
   "elbow_rel":[[x,y,z]*T], "wrist_rel":[[x,y,z]*T], "peak_reach_ratio","peak_wrist_speed_armlens_per_s","source_motion","created"}
Frame: BODY frame of the person: x = forward (direction the person faces), y = left, z = up, origin at the acting shoulder, lengths divided by human_arm_len_m
(upper arm + forearm). Time resampled to 50 Hz and cropped to one strike window (incl. wind-up and recovery). side='auto' picks the arm with larger peak reach.

## File 3: per-robot adaptation  (written by teach/retarget.py)
  discover_arms(model) -> {"left": ArmChain, "right": ArmChain}  (ArmChain: shoulder_body, elbow_body, wrist_body, joint_names (in order), joint_ids, qpos_adr, dof_adr, lo, hi, arm_len_m)
  retarget(skill: dict, model, side: str, mjcf_name: str|None=None) -> dict
     {"robot","side","fps":50,"joint_names","q":(T,nj),"wrist_path_m":(T,3),"target_path_m":(T,3),"residual_m_mean","residual_m_p95","unreachable_frac",
      "limit_hits_frac","arm_len_m","scale","max_joint_speed_rad_s","ok":bool}   (ok = residual p95 < 0.04*arm_len... fixed rule documented in code)
  Robot-frame convention for the IK target: x forward, y left, z up in the robot's own base/torso frame (robot faces +x at its default pose).

## File 4: sandbox  (written by teach/sandbox.py)
  ROBOTS = {"g1","h1","apollo","t1"} -> load_robot(name) -> Robot(model, name, base_body, arms, pinned=True, home_qpos, notes)
  rehearse(robot, retargeted: dict, trials=20, seed=0, rule=...) -> {"pass":bool,"n","survive/fail counts","track_err_rad_med","wrist_err_m_p95","joint_limit_margin_rad_min",
        "self_contact_frac","torque_sat_frac","peak_wrist_speed_m_s","reach_m","negative_control":{...}, "evidence":{...}}
  Pinned base (weld to world), gravity ON, position/PD control with the model's own actuator limits, randomised payload (0-1 kg at the wrist), 0-1 control-step
  delay, start-pose jitter. Rule fixed in code BEFORE running; at least one negative control (e.g. 10x payload or zero control) must fail.

## Integration (done later by the lead): teach/agents.py, teach/run_pipeline.py -- do not create these.
