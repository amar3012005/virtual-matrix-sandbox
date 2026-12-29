#!/usr/bin/env python
"""Run: PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m teach.experiments.run_boxing_experiments [--trials 10] [--only E1,E3]
E1 full-body clip vs arms+waist vs arm-only (same clip arms), no target.
E2 stance variants on the boxing clip (wider feet, lower pelvis, torso yaw coordinated with the punch) and on the verified left-punch skill.
E3 impact target at the punch point (static / 5 kg free box / 5 kg soft-weld bag): does the G1 stay up?
Metrics are per config over N randomised trials (push<=60 N, payload<=3 kg, friction .6-1.2, delay<=20 ms, joint jitter; identical to teach/whole_body)."""
import argparse, json, os, sys, time
import numpy as np, mujoco
from teach.experiments import boxing_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
SECONDS = 9.9


def summarize(rows):
    ok = [r for r in rows if not r["fell"]]
    g = lambda k, f=np.median: (round(float(f([r[k] for r in ok])), 3) if ok else None)
    return dict(n=len(rows), survive=f"{len(ok)}/{len(rows)}", err_mean_med=g("err_mean"), err_p95_med=g("err_p95"), err_vs_clip_p95_med=g("err_vs_clip_p95") if "err_vs_clip_p95" in rows[0] else None,
                fwd_peak_med=g("fwd_peak"), ref_fwd_peak=round(rows[0]["ref_fwd_peak"], 3), max_tilt_deg=round(max(r["tilt_deg"] for r in rows), 1),
                max_tilt_deg_survivors=round(max([r["tilt_deg"] for r in ok]), 1) if ok else None,
                max_drift_end_m=round(max(r["drift_end"] for r in rows), 3), med_drift_end_m=g("drift_end"),
                hit_force_peak_N_max=round(max(r["hit_force"] for r in rows), 1), hit_trials=sum(1 for r in rows if r["hit_steps"] > 0), tgt_disp_max_m=round(max(r["tgt_disp"] for r in rows), 3))


def run_cfg(mot, side, ref_w_fn, trials, target=None, clip_ref=None, seconds=SECONDS, nominal=True):
    m0 = mujoco.MjModel.from_xml_path(L.XML); rows = []
    ts_grid = (np.arange(int(seconds / 0.02)) + 1) * 0.02; ref_w = ref_w_fn(ts_grid)
    for i in range(trials):
        r = L.rollout(mot, side, seconds, target=target, **L.trial_kwargs(i, seconds)); n = len(r["ts"]); mt = L.metrics(r, ref_w[:n])
        if clip_ref is not None:
            w = L.punch_window(clip_ref[:n], r["ts"]); mt["err_vs_clip_p95"] = float(np.percentile(np.linalg.norm(r["wrist"][w] - clip_ref[:n][w], axis=1), 95))
        rows.append(mt)
    return rows


def nominal_peak(mot, side, seconds=SECONDS):
    """no-noise run, no target: world position of the wrist at its most forward (+x world) instant in the punch."""
    r = L.rollout(mot, side, seconds); i = int(np.argmax(r["wrist_w"][:, 0])); return r["wrist_w"][i], r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--trials", type=int, default=10); ap.add_argument("--only", default="E1,E2,E3"); ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    a = ap.parse_args(); only = set(a.only.split(",")); t0 = time.time(); m0 = mujoco.MjModel.from_xml_path(L.XML); md = L.load_clip(); out = {}
    side = "right"   # the clip's more extended wrist (0.36 m vs 0.35 m forward); both are tracked, right is the one we hit with
    ref_fn = lambda mot, sd: (lambda ts: L.ref_wrist(m0, mot, sd, ts))
    full = L.variant(md, "full"); clip_ref = L.ref_wrist(m0, full, side, (np.arange(int(SECONDS / 0.02)) + 1) * 0.02)
    if "E1" in only:
        out["E1"] = {}
        for kind in ("full", "arms_waist", "arms_only"):
            mot = L.variant(md, kind); rows = run_cfg(mot, side, ref_fn(mot, side), a.trials, clip_ref=clip_ref); out["E1"][kind] = summarize(rows); print("E1", kind, out["E1"][kind], flush=True)
        # null: how much of the clip is a punch? duration where right wrist is >50% of its forward range
        w = L.punch_window(clip_ref, np.arange(len(clip_ref))); out["E1"]["clip_punch_window_s"] = round(float(w.sum() * 0.02), 2)
    if "E2" in only:
        out["E2"] = {}
        # sign of torso yaw that increases the reference's forward wrist reach
        cands = {}
        for sg in (+1.0, -1.0):
            v, _ = L.stance_variant(md, side, yaw_deg=15, yaw_sign=sg); cands[sg] = float(L.ref_wrist(m0, v, side, (np.arange(int(SECONDS / 0.02)) + 1) * 0.02)[:, 0].max())
        sg = max(cands, key=cands.get); out["E2"]["yaw_sign_ref_fwd"] = {str(k): round(v, 3) for k, v in cands.items()}; out["E2"]["yaw_sign_used"] = sg; print("yaw sign test", cands, "-> use", sg)
        cfgs = {"base": dict(), "wide8": dict(widen=0.08), "low6": dict(drop=0.06), "low8": dict(drop=0.08), "yaw10": dict(yaw_deg=10), "yaw20": dict(yaw_deg=20),
                "wide8+low6+yaw15": dict(widen=0.08, drop=0.06, yaw_deg=15)}
        out["E2"]["clip_right"] = {}
        for name, kw in cfgs.items():
            mot, info = L.stance_variant(md, side, yaw_sign=sg, **kw); rows = run_cfg(mot, side, ref_fn(mot, side), a.trials, clip_ref=clip_ref)
            out["E2"]["clip_right"][name] = dict(summarize(rows), **{k: round(v, 3) for k, v in info.items()}); print("E2 clip", name, out["E2"]["clip_right"][name], flush=True)
        # verified left-punch skill (teach/skills_db/robots/g1/punch_v1.json) with the same stance edits
        from teach import whole_body as WB
        skill = json.load(open(os.path.join(os.path.dirname(HERE), "skills_db", "robots", "g1", "punch_v1.json"))); mot0, win, dur = WB.build_reference(skill)
        out["E2"]["skill_left"] = {}
        ys = {}
        for s2 in (+1.0, -1.0):
            ys[s2] = None
        for name, kw in cfgs.items():
            mot = dict(mot0, dof_pos=mot0["dof_pos"].copy(), root_pos=mot0["root_pos"].copy()); kw = dict(kw); yd = kw.pop("yaw_deg", 0.0)
            info = {}
            if kw: dlt, dz, dsep, info = L.solve_stance(kw.get("drop", 0.0), kw.get("widen", 0.0)); mot["dof_pos"][:, :12] += dlt[:12]; mot["root_pos"][:, 2] -= dz; info.update(pelvis_drop_m=dz, foot_sep_gain_m=dsep)
            if yd:
                ts = np.arange(len(mot["dof_pos"])) / 50.0; w = L.ref_wrist(m0, mot0, "left", ts); best = None
                for s2 in (+1.0, -1.0):
                    d2 = mot["dof_pos"].copy(); d2[:, 12] += s2 * np.radians(yd) * L.punch_extension(w); v = dict(mot, dof_pos=d2); fw = float(L.ref_wrist(m0, v, "left", ts)[:, 0].max())
                    if best is None or fw > best[0]: best = (fw, d2, s2)
                mot["dof_pos"] = best[1]; info["yaw_sign"] = best[2]
            sec = dur - 0.05; rows = run_cfg(mot, "left", lambda ts, mot=mot: L.ref_wrist(m0, mot, "left", ts), a.trials, seconds=sec)
            out["E2"]["skill_left"][name] = dict(summarize(rows), **{k: round(v, 3) for k, v in info.items()}); print("E2 skill", name, out["E2"]["skill_left"][name], flush=True)
    if "E3" in only:
        out["E3"] = {}
        for kind in ("full", "arms_only", "arms_waist"):
            mot = L.variant(md, kind); pk, nom = nominal_peak(mot, side); out["E3"][kind] = {"nominal_peak_world": pk.round(3).tolist()}
            for tk in ("static", "free_box", "weld_bag"):
                # target face placed 5 cm BEFORE the free-air peak, so the fist must push into it
                half = 0.12; c = pk + np.array([half - 0.05, 0.0, 0.0])
                tgt = dict(kind=tk, centre=c.tolist(), half=half, mass=5.0)
                try: rows = run_cfg(mot, side, ref_fn(mot, side), a.trials, target=tgt, clip_ref=clip_ref)
                except Exception as e: out["E3"][kind][tk] = dict(error=repr(e)); print("E3 error", kind, tk, e); continue
                out["E3"][kind][tk] = summarize(rows); print("E3", kind, tk, out["E3"][kind][tk], flush=True)
        # full-body variant of E3 with stance edits vs static & weld target
        sg = out.get("E2", {}).get("yaw_sign_used", +1.0)
        for name, kw in {"low6": dict(drop=0.06), "wide8+low6+yaw15": dict(widen=0.08, drop=0.06, yaw_deg=15)}.items():
            mot, info = L.stance_variant(md, side, yaw_sign=sg, **kw); pk, _ = nominal_peak(mot, side)
            for tk in ("static", "weld_bag"):
                tgt = dict(kind=tk, centre=(pk + np.array([0.07, 0, 0])).tolist(), half=0.12, mass=5.0); rows = run_cfg(mot, side, ref_fn(mot, side), a.trials, target=tgt, clip_ref=clip_ref)
                out["E3"][f"full+{name}"] = out["E3"].get(f"full+{name}", {}); out["E3"][f"full+{name}"][tk] = summarize(rows); print("E3 stance", name, tk, out["E3"][f"full+{name}"][tk], flush=True)
    json.dump(out, open(a.out, "w"), indent=1, default=float); print("saved", a.out, "%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    sys.exit(main())
