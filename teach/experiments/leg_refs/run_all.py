"""E1-E5 leg/torso/root reference probes for the pretrained TWIST tracker. Run: PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m teach.experiments.leg_refs.run_all"""
import json, sys, numpy as np
from . import lib as L
N = 8
ik = L.IK(); s, win, dur = L.envelope()
out = {}
def trial(name, mot, w=win, d=dur, n=N, **kw):
    rs = [L.run(mot, d, w, 500 + i, **kw) for i in range(n)]
    S = L.summarize(name, rs); out[name] = S; print(S, flush=True); return rs

print("== E1 squat, feet fixed (legs by IK, root z lowered consistently)")
for dz in (.05, .10, .15, .20, .25): trial(f"E1 squat dz={dz*100:.0f}cm", L.build(ik, s, dz=dz))
print("== E1b inconsistent: root z lowered, legs default / legs squat, root z default")
trial("E1b root z -10cm, legs default", L.build(ik, s, dz=.10, legs_follow=False))
trial("E1b legs squat 10cm, root z default", L.build(ik, s, dz=.10, root_follow=False))
print("== E2 waist lean (root rpy 0)")
for nm, wv in (("pitch", (0, 0, 1)), ("roll", (0, 1, 0)), ("yaw", (1, 0, 0))):
    for deg in (10, 20, 30): trial(f"E2 waist {nm} {deg}deg", L.build(ik, s, waist=np.radians(deg) * np.array(wv)))
print("== E3 weight shift (pelvis lateral, feet fixed)")
for dy in (.05, .08, .10, .15): trial(f"E3 shift dy={dy*100:.0f}cm", L.build(ik, s, dy=dy))
print("== E4 foot lift (left), pelvis not shifted / shifted over right foot")
for h in (.05, .075, .10):
    trial(f"E4 lift {h*100:.0f}cm, pelvis centred", L.build(ik, s, lift=h))
    trial(f"E4 lift {h*100:.0f}cm, pelvis -8cm over support", L.build(ik, s, lift=h, dy=-.08))
json.dump(out, open(__file__.replace("run_all.py", "results_e1_e4.json"), "w"), indent=1)
