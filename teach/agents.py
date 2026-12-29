"""Multi-agent layer: each robot is an Agent with its OWN skill library. A shared, embodiment-agnostic HUMAN skill (from video/mocap)
is adapted per body: retarget by IK -> (crop the wind-up the body cannot fold into, slow down until the body can follow) -> physics
rehearsal with the fixed rule in sandbox.py -> verified own skill, or an honest refusal. Skills are never copied between bodies as raw joints.
"""
import hashlib, json, os, time
import numpy as np
from teach.retarget import retarget
from teach.sandbox import load_robot, rehearse

HERE = os.path.dirname(os.path.abspath(__file__))
CROPS = (0.0, 0.2, 0.35)             # fraction of the wind-up dropped when the body cannot fold its elbow that far
SLOWDOWNS = (1.0, 1.3, 1.7, 2.5, 3.5)  # time stretch tried, fastest first


def _crop(skill, frac):
    n = len(skill["wrist_rel"]); i = int(frac * n); s = dict(skill)
    s["wrist_rel"] = skill["wrist_rel"][i:]; s["elbow_rel"] = skill["elbow_rel"][i:]
    s["duration_s"] = len(s["wrist_rel"]) / float(skill.get("fps", 50)); return s


def _stretch(rt, f):
    q = np.asarray(rt["q"], float); T = len(q); Tn = max(2, int(round(T * f)))
    x, xn = np.linspace(0, 1, T), np.linspace(0, 1, Tn)
    out = dict(rt); out["q"] = np.stack([np.interp(xn, x, q[:, j]) for j in range(q.shape[1])], axis=1)
    w = np.asarray(rt["wrist_path_m"], float); out["wrist_path_m"] = np.stack([np.interp(xn, x, w[:, j]) for j in range(3)], axis=1)
    out["time_scale"] = f; return out


class Agent:
    def __init__(self, robot_name):
        self.name = robot_name; self.robot = load_robot(robot_name); self.skills = {}
        self.model_sha = hashlib.sha256(open(self.robot.xml_path, "rb").read()).hexdigest() if self.robot.xml_path else ""

    def learn(self, label, human_skill, trials=20, seed=0):
        side = human_skill["side"]; attempts = []; chosen = None
        for crop in CROPS:
            sk = _crop(human_skill, crop)
            rt = retarget(sk, self.robot.model, side, mjcf_name=self.name)
            attempts.append(dict(crop=crop, stage="retarget", ok=bool(rt["ok"]), resid_p95_m=float(rt["residual_m_p95"]), unmet=float(rt.get("unmet_frac", 0)), limit_hits=float(rt["limit_hits_frac"])))
            if not rt["ok"]: continue
            for f in SLOWDOWNS:
                rs = _stretch(rt, f); rep = rehearse(self.robot, rs, trials=trials, seed=seed)
                attempts.append(dict(crop=crop, time_scale=f, stage="rehearse", survive=f"{rep['survive']}/{rep['n']}", wrist_err_m_p95=float(rep["wrist_err_m_p95"]), peak_wrist_speed_m_s=float(rep["peak_wrist_speed_m_s"]), passed=bool(rep["pass"])))
                if rep["pass"]:
                    chosen = dict(rt=rs, rep=rep, crop=crop, time_scale=f); break
            if chosen: break
        rec = dict(label=label, robot=self.name, side=side, model_sha256=self.model_sha, attempts=attempts, created=time.strftime("%Y-%m-%d %H:%M:%S"))
        if chosen:
            rec.update(status="verified", joint_names=chosen["rt"]["joint_names"], q=np.asarray(chosen["rt"]["q"]).round(5).tolist(), fps=50,
                       crop=chosen["crop"], time_scale=chosen["time_scale"], duration_s=len(chosen["rt"]["q"]) / 50.0,
                       evidence={k: chosen["rep"][k] for k in ("n", "survive", "track_err_rad_med", "wrist_err_m_p95", "joint_limit_margin_rad_min", "torque_sat_frac", "peak_wrist_speed_m_s", "reach_m")},
                       negative_controls_failed=bool(chosen["rep"].get("negative_control", {}).get("all_failed_as_required", False)))
        else:
            rec.update(status="not_verified", reason="no (crop, speed) combination passed retarget + rehearsal")
        self.skills[label] = rec
        d = os.path.join(HERE, "skills_db", "robots", self.name); os.makedirs(d, exist_ok=True)
        json.dump(rec, open(os.path.join(d, f"{label}_v1.json"), "w"), indent=1, default=float)
        return rec

    def do(self, label):
        """Ask the agent to perform a skill: uses ONLY its own verified skill; replays it in physics and reports what happened."""
        s = self.skills.get(label)
        if s is None: return dict(agent=self.name, ok=False, reply=f"I have no '{label}' skill yet; I must learn it from a demonstration first.")
        if s["status"] != "verified": return dict(agent=self.name, ok=False, reply=f"I could not make a verified '{label}' on my body: {s['reason']}.")
        rt = dict(joint_names=s["joint_names"], q=np.array(s["q"]), side=s["side"], wrist_path_m=None)
        rep = rehearse(self.robot, dict(rt, wrist_path_m=_fk_path(self, s)), trials=5, seed=7, negative_controls=False)
        p = _fk_path(self, s); v = np.linalg.norm(np.diff(p, axis=0), axis=1) * 50
        return dict(agent=self.name, ok=bool(rep["pass"]), reply=f"performed '{label}' with my own skill ({s['time_scale']}x slower than the human)",
                    commanded_peak_speed_m_s=float(v.max()), commanded_reach_m=float(np.linalg.norm(p - p[0], axis=1).max()),
                    wrist_err_m_p95=float(rep["wrist_err_m_p95"]), duration_s=s["duration_s"])


def _fk_path(agent, s):
    import mujoco
    from teach.retarget import discover_arms
    m = agent.robot.model; c = discover_arms(m)[s["side"]]; d = agent.robot.make_data(); out = []
    for q in np.array(s["q"]):
        d.qpos[c.qpos_adr] = q; mujoco.mj_kinematics(m, d); out.append(d.xpos[c.wrist_body_id].copy() if hasattr(c, "wrist_body_id") else d.xpos[m.body(c.wrist_body).id].copy())
    return np.array(out)


class World:
    def __init__(self, human_skill): self.human = human_skill; self.agents = {}
    def add_agent(self, robot_name): self.agents[robot_name] = Agent(robot_name); return self.agents[robot_name]
    def ask(self, robot_name, label): return self.agents[robot_name].do(label)
