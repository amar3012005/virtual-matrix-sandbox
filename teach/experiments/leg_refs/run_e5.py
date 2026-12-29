"""E5: forward root velocity with IK-generated walking legs. Run: .venv/bin/python -m teach.experiments.leg_refs.run_e5"""
import json, pickle, numpy as np
from . import lib as L
ik = L.IK(); FPSn = L.FPS; N = 8

def walk(v, P=0.8, sway=0.03, h=0.06, legs=True, root_moves=True, lead=1.0, ramp=1.5, steady=5.0, tail=1.0):
    n = int((lead + ramp + steady + tail) * FPSn); t = np.arange(n) / FPSn
    vt = v * np.concatenate([np.zeros(int(lead * FPSn)), L.ease(int(ramp * FPSn)), np.ones(int(steady * FPSn)), L.ease(int(tail * FPSn))[::-1] * 0 + np.linspace(1, 0, int(tail * FPSn))])[:n]
    px = np.cumsum(vt) / FPSn; rate = np.minimum(1.0, vt / 0.1) / P; ph = np.cumsum(rate) / FPSn
    dof = np.tile(L.BASE, (n, 1)); q = L.BASE[:12].copy()
    for i in range(n):
        S = vt[i] * P / 2; tg = {}
        for side, off in (("left", 0.0), ("right", 0.5)):
            u = (ph[i] + off) % 1.0
            if u < 0.5: rx, z = S / 2 - S * (u / 0.5), 0.0
            else: w = (u - 0.5) / 0.5; rx, z = -S / 2 + S * (0.5 - 0.5 * np.cos(np.pi * w)), h * np.sin(np.pi * w) * min(1, vt[i] / 0.1)
            tg[side] = ik.p0[side] + np.array([px[i] + rx, 0, z])
        uL = ph[i] % 1.0; y = sway * np.sin(2 * np.pi * uL) * min(1, vt[i] / 0.1)
        if legs: q = ik.solve(np.array([px[i], y, L.Z0]), tg, q); dof[i, :12] = q
    mot = L.mot_from(dof, np.full(n, L.Z0), rootxy=np.stack([px, np.zeros(n)], 1) if root_moves else None)
    return mot, (lead + ramp + 1.0, lead + ramp + steady), n / FPSn

out = {}
def go(name, mot, win, dur, v):
    rs = []
    for i in range(N):
        r = L.run(mot, dur, win, 700 + i); ts = r["ts"]; w = (ts >= win[0]) & (ts <= win[1])
        r["vx"] = float((r["pxy"][w][-1, 0] - r["pxy"][w][0, 0]) / (ts[w][-1] - ts[w][0])) if w.any() else 0.0
        zf = np.concatenate([r["lf"][w][:, 2], r["rf"][w][:, 2]]); r["maxlift_cm"] = float(100 * (zf.max() - zf.min())); rs.append(r)
    ok = [x for x in rs if not x["fell"]]; S = L.summarize(name, rs)
    S.update(v_cmd=v, vx_achieved=round(float(np.mean([x["vx"] for x in ok])), 2) if ok else None, foot_clearance_cm=round(float(np.mean([x["maxlift_cm"] for x in ok])), 1) if ok else None,
             fell_times=[x["fell"] for x in rs if x["fell"]])
    out[name] = S; print(S, flush=True)

for v in (0.2, 0.3, 0.4, 0.5):
    m, w, d = walk(v); go(f"E5a walking legs + root vel {v}", m, w, d, v)
    m, w, d = walk(v, legs=False); go(f"E5b root vel {v}, legs STAND (inconsistent)", m, w, d, v)
m, w, d = walk(0.3, root_moves=False); go("E5c walking legs, root vel 0 (marching in place)", m, w, d, 0.0)
m, w, d = walk(0.0, legs=False); go("E5d stand (control)", m, w, d, 0.0)
# repo's own boxing clip (only legged-motion sample shipped)
bx = pickle.load(open(L.os.path.join(L.ROOT, "third_party/twist_work/g1_boxing_twist.pkl"), "rb"))
go("E5e repo boxing clip", bx, (2.0, 9.0), 10.0, 0.0)
json.dump(out, open(__file__.replace("run_e5.py", "results_e5.json"), "w"), indent=1, default=float)
