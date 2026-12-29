"""Extended limits (find the failure point) + achieved foot lift + push robustness. Run: .venv/bin/python -m teach.experiments.leg_refs.run_ext"""
import json, numpy as np
from . import lib as L
N = 8; ik = L.IK(); s, win, dur = L.envelope(); out = {}
def trial(name, mot, **kw):
    rs = [L.run(mot, dur, win, 900 + i, **kw) for i in range(N)]; S = L.summarize(name, rs)
    ok = [x for x in rs if not x["fell"]]; w = (rs[0]["ts"] >= win[0] + .5) & (rs[0]["ts"] <= win[1])
    if ok:
        S["left_foot_rise_cm"] = round(float(np.mean([100 * (x["lf"][w][:, 2].mean() - x["lf"][:20, 2].mean()) for x in ok])), 1)
        S["right_foot_rise_cm"] = round(float(np.mean([100 * (x["rf"][w][:, 2].mean() - x["rf"][:20, 2].mean()) for x in ok])), 1)
    S["fell_times"] = [x["fell"] for x in rs if x["fell"]]; out[name] = S; print(S, flush=True)
for dz in (.30, .35, .40): trial(f"X1 squat dz={dz*100:.0f}cm", L.build(ik, s, dz=dz))
for dy in (.20, .25, .30): trial(f"X3 shift dy={dy*100:.0f}cm", L.build(ik, s, dy=dy))
for h in (.05, .10, .15, .20, .25):
    trial(f"X4 lift {h*100:.0f}cm, pelvis -8cm", L.build(ik, s, lift=h, dy=-.08))
    trial(f"X4 lift {h*100:.0f}cm, pelvis -12cm", L.build(ik, s, lift=h, dy=-.12))
for P in (40, 80):
    trial(f"X5 squat 15cm + {P}N push", L.build(ik, s, dz=.15), push_n=float(P), push_t=3.5)
    trial(f"X5 lift 10cm(-8cm shift) + {P}N push", L.build(ik, s, lift=.10, dy=-.08), push_n=float(P), push_t=3.5)
trial("X6 control: waist yaw 30 + squat 15 + shift 8", L.build(ik, s, dz=.15, dy=.08, waist=(.52, 0, 0)))
json.dump(out, open(__file__.replace("run_ext.py", "results_ext.json"), "w"), indent=1, default=float)
