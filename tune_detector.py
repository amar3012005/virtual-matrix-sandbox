#!/usr/bin/env python3
"""Threshold tuner for perception.IntentDetector, driven by recordings made with record_labeled.py.

  .venv/bin/python tune_detector.py [--dir recordings] [--iters 400] [--seed 0] [--out tuned_thresholds.json]

Replays every recorded segment through a TunableDetector (a subclass of IntentDetector that exposes the
hard-coded constants 1.6 / 0.22 / 60 / 0.6 of perception.py as parameters; with default parameters it is
bit-identical to IntentDetector, which test_tuner.py checks). Thresholds are chosen on a training split of
SESSIONS and reported on a held-out test split that the search never sees.
Refuses to recommend thresholds with fewer than 3 sessions or fewer than 12 labelled jabs.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

import perception
from perception import IntentDetector

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_SESSIONS, MIN_JABS = 3, 12
STRIKE_CLASSES = ("JAB", "CROSS")
NON_STRIKE = ("STILL", "WAVE", "LEAN_IN", "ARMS_UP", "RANDOM_TALKING")

DEFAULTS = dict(strike_speed=1.6, strike_ext=0.12, approach_rate=0.35, wave_swings=2, guard_hold=0.35,
                fwd_speed=1.6, fwd_dist=0.22)
RANGES = dict(strike_speed=(0.8, 5.0), strike_ext=(0.05, 0.5), approach_rate=(0.15, 1.0), wave_swings=(1, 5),
              guard_hold=(0.1, 1.0), fwd_speed=(0.8, 6.0), fwd_dist=(0.08, 0.5))
# objective weights (train split only)
W_WAVE, W_LEAN, L_STRIKE_FT, L_OTHER_FT = 0.5, 0.25, 0.08, 0.03


class Refusal(Exception):
    pass


class TunableDetector(IntentDetector):
    """IntentDetector with the world-landmark cutoffs exposed: th['fwd_speed'] (1.6), th['fwd_dist'] (0.22).
    update() mirrors perception.IntentDetector.update line for line; only those two constants are parametrised.
    `feat` lets the replay pass precomputed features (they do not depend on thresholds)."""

    def __init__(self, fps=30.0, **params):
        super().__init__(fps)
        self.th.update(fwd_speed=1.6, fwd_dist=0.22)
        self.th.update(params)

    def update(self, t, kp, kpw=None, feat=None):
        L_SH, R_SH, L_WR, R_WR = perception.L_SH, perception.R_SH, perception.L_WR, perception.R_WR
        if kp is None or min(kp[L_SH, 3], kp[R_SH, 3]) < 0.5:
            self.hist.clear()
            return "NONE", {}
        f = feat if feat is not None else self.features(kp)
        if kpw is not None:
            f = dict(f)
            for side, sh, wr in (("L", L_SH, L_WR), ("R", R_SH, R_WR)):
                f[side + "_fwd"] = float(kpw[sh, 2] - kpw[wr, 2])
        self.hist.append((t, f))
        info = {"sw": round(f["sw"], 3)}
        if len(self.hist) < 4:
            return "IDLE", info
        t0, f0 = self.hist[-4]
        dt = max(t - t0, 1e-3)
        best = 0.0
        info["max_speed"] = 0.0
        info["max_ext"] = 0.0
        for s in ("L", "R"):
            if f[s + "_vis"] < 0.6 or f0[s + "_vis"] < 0.6:
                continue
            speed = (f[s + "_reach"] - f0[s + "_reach"]) / dt
            d_el = (f[s + "_elbow"] - f0[s + "_elbow"]) / dt
            ext = f[s + "_reach"] - f0[s + "_reach"]
            info["max_speed"] = round(max(info["max_speed"], speed), 2)
            info["max_ext"] = round(max(info["max_ext"], ext), 2)
            if speed > 15:
                continue
            if kpw is not None and (s + "_fwd") in f and (s + "_fwd") in f0:
                fs = (f[s + "_fwd"] - f0[s + "_fwd"]) / dt
                info["fwd_speed_" + s] = round(fs, 2)
                if fs > self.th["fwd_speed"] and f[s + "_fwd"] > self.th["fwd_dist"] and fs < 12:
                    best = max(best, fs); info["strike_side"] = s; info["strike_speed"] = round(fs, 2)
                    continue
            if speed > self.th["strike_speed"] and ext > self.th["strike_ext"] and d_el > 60:
                best = max(best, speed)
                info["strike_side"] = s
                info["strike_speed"] = round(speed, 2)
        if best and t >= self.hold_until:
            self.hold_until = t + 0.6
            return "STRIKE", info
        rate = (f["sw"] - f0["sw"]) / dt / max(f0["sw"], 1e-3)
        info["approach_rate"] = round(rate, 2)
        if rate > self.th["approach_rate"] and t >= self.hold_until:
            self.hold_until = t + 0.6
            return "APPROACH", info
        if len(self.hist) >= 10:
            for s in ("L", "R"):
                xs = np.array([h[1][s + "_x"] for h in self.hist])
                ups = np.array([h[1][s + "_up"] for h in self.hist])
                if ups.min() > 0.3:
                    dx = np.diff(xs)
                    flips = int(np.sum((np.sign(dx[1:]) * np.sign(dx[:-1]) < 0) & (np.abs(dx[1:]) > 0.02)))
                    if flips >= self.th["wave_swings"] and np.ptp(xs) > 0.25:
                        info["wave_side"] = s
                        return "WAVE", info
        if f["L_face"] < 0.9 and f["R_face"] < 0.9 and f["L_vis"] > 0.4 and f["R_vis"] > 0.4:
            self.guard_since = self.guard_since or t
            if t - self.guard_since > self.th["guard_hold"]:
                return "GUARD", info
        else:
            self.guard_since = None
        return "IDLE", info


# ---------------------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------------------
def expand(sub):
    """(7,4) subset -> (33,4) array with the subset at its MediaPipe indices (what the detector indexes)."""
    out = np.zeros((33, 4))
    out[[0, 11, 12, 13, 14, 15, 16]] = sub
    return out


class Segment:
    def __init__(self, z, name):
        self.name = name
        self.label = str(z["label"])
        self.session = str(z["session"])
        self.synthetic = bool(z["synthetic"]) if "synthetic" in z else False
        self.t = np.asarray(z["t"], float)
        self.valid = np.asarray(z["valid"], bool)
        self.duration = float(z["planned_s"]) if "planned_s" in z else float(self.t[-1] - self.t[0] if len(self.t) else 0)
        self.kp = [expand(k) if v else None for k, v in zip(z["kp"], self.valid)]
        self.kpw = [expand(k) if v else None for k, v in zip(z["kpw"], self.valid)]
        det = IntentDetector
        self.feat = [det.features(k) if k is not None else None for k in self.kp]
        raw = np.asarray(z["impacts"], float)
        self.events = self._events(raw) if self.label in STRIKE_CLASSES else []
        self.n_marked = len(raw)

    def _reach(self):
        r = np.full((len(self.t), 2), np.nan)
        for i, f in enumerate(self.feat):
            if f is not None:
                r[i] = (f["L_reach"], f["R_reach"])
        return r

    def _events(self, enters):
        """Turn each Enter press into (onset, impact): impact = frame of peak wrist reach in the 0.6 s before the
        press (humans press after the fist is out); onset = last frame where reach was still within 15% of the
        pre-punch minimum."""
        reach, ev = self._reach(), []
        for e in enters:
            m = (self.t >= e - 0.6) & (self.t <= e + 0.1) & ~np.isnan(reach[:, 0])
            if m.sum() < 3:
                continue
            idx = np.where(m)[0]
            sub = reach[idx]
            side = int(np.nanargmax(np.nanmax(sub, axis=0)))
            ip = idx[int(np.nanargmax(sub[:, side]))]
            lo_i = np.where((self.t >= self.t[ip] - 1.0) & (self.t <= self.t[ip]) & ~np.isnan(reach[:, side]))[0]
            lo = np.nanmin(reach[lo_i, side]); pk = reach[ip, side]
            thr = lo + 0.15 * (pk - lo)
            on = lo_i[0]
            for j in lo_i:
                if j <= ip and reach[j, side] <= thr:
                    on = j
            ev.append((float(self.t[on]), float(self.t[ip])))
        return ev


def load_recordings(directory, include_synthetic=False):
    segs, skipped = [], 0
    for p in sorted(glob.glob(os.path.join(directory, "*.npz"))):
        z = np.load(p, allow_pickle=False)
        s = Segment(z, os.path.basename(p))
        if s.synthetic and not include_synthetic:
            skipped += 1
            continue
        segs.append(s)
    return segs, skipped


# ---------------------------------------------------------------------------------------------------
# replay + metrics
# ---------------------------------------------------------------------------------------------------
def replay(seg, params):
    det = TunableDetector(**params)
    out = []
    for t, kp, kpw, f in zip(seg.t, seg.kp, seg.kpw, seg.feat):
        out.append(det.update(t, kp, kpw, feat=f)[0])
    return out


def _edges(labels, t, name):
    return [t[i] for i in range(len(labels)) if labels[i] == name and (i == 0 or labels[i - 1] != name)]


def evaluate(segs, params):
    """Per-class recall, false triggers per minute, lead times. Pure function of (segments, params)."""
    ev_total = ev_hit = 0
    onset_lat, impact_lead = [], []
    strike_seg_n = strike_seg_hit = 0
    extra_strike, strike_minutes = 0, 0.0
    ft = dict(STRIKE=0, WAVE=0, APPROACH=0, GUARD=0)
    minutes = dict(STRIKE=0.0, WAVE=0.0, APPROACH=0.0, GUARD=0.0)
    wave_n = wave_hit = lean_n = lean_hit = 0
    per_cls = {}
    for seg in segs:
        lab = replay(seg, params)
        mins = (seg.duration or 0) / 60.0
        trig = {n: _edges(lab, seg.t, n) for n in ("STRIKE", "WAVE", "APPROACH", "GUARD")}
        c = per_cls.setdefault(seg.label, dict(n=0, hit=0, ft=0, minutes=0.0))
        c["n"] += 1
        if seg.label in STRIKE_CLASSES:
            strike_minutes += mins
            hit_any = bool(trig["STRIKE"])
            strike_seg_n += 1; strike_seg_hit += hit_any
            used = set()
            for on, ip in seg.events:
                ev_total += 1
                cand = [x for x in trig["STRIKE"] if on - 0.1 <= x <= ip + 0.1 and x not in used]
                if cand:
                    ev_hit += 1; used.add(cand[0])
                    onset_lat.append(cand[0] - on); impact_lead.append(ip - cand[0])
            extra_strike += len(trig["STRIKE"]) - len(used)
            if seg.events:
                c["hit"] += len(used)
            else:
                c["hit"] += int(hit_any)
            c["ev"] = c.get("ev", 0) + len(seg.events)
            continue
        # non-strike segments: every STRIKE trigger is a false trigger
        ft["STRIKE"] += len(trig["STRIKE"]); minutes["STRIKE"] += mins
        c["ft"] += len(trig["STRIKE"]); c["minutes"] += mins
        if seg.label == "WAVE":
            wave_n += 1; hit = sum(1 for x in lab if x == "WAVE") >= 5; wave_hit += hit; c["hit"] += hit
        else:
            ft["WAVE"] += len(trig["WAVE"]); minutes["WAVE"] += mins
        if seg.label == "LEAN_IN":
            lean_n += 1; hit = bool(trig["APPROACH"]); lean_hit += hit; c["hit"] += hit
        else:
            ft["APPROACH"] += len(trig["APPROACH"]); minutes["APPROACH"] += mins
        if seg.label in ("STILL", "RANDOM_TALKING"):
            ft["GUARD"] += len(trig["GUARD"]); minutes["GUARD"] += mins
    rate = {k: (ft[k] / minutes[k] if minutes[k] > 0 else 0.0) for k in ft}
    strike_recall = ev_hit / ev_total if ev_total else (strike_seg_hit / strike_seg_n if strike_seg_n else 0.0)
    wave_recall = wave_hit / wave_n if wave_n else 0.0
    lean_recall = lean_hit / lean_n if lean_n else 0.0
    score = (strike_recall + W_WAVE * wave_recall + W_LEAN * lean_recall - L_STRIKE_FT * rate["STRIKE"]
             - L_OTHER_FT * (rate["WAVE"] + rate["APPROACH"] + rate["GUARD"]))
    return dict(score=float(score), strike_recall=strike_recall, strike_events=ev_total, strike_hits=ev_hit,
                wave_recall=wave_recall, lean_recall=lean_recall, ft_per_min=rate,
                extra_strike_per_min_in_strike_segs=(extra_strike / strike_minutes if strike_minutes else 0.0),
                onset_to_trigger_s=_med(onset_lat), trigger_to_impact_s=_med(impact_lead),
                n_lead=len(onset_lat), per_class=per_cls)


def _med(x):
    return float(np.median(x)) if len(x) else None


# ---------------------------------------------------------------------------------------------------
# search + split
# ---------------------------------------------------------------------------------------------------
def sample(rng):
    p = {}
    for k, (lo, hi) in RANGES.items():
        p[k] = int(rng.integers(lo, hi + 1)) if k == "wave_swings" else float(round(rng.uniform(lo, hi), 3))
    return p


def _dist(p):
    return sum(abs(p[k] - DEFAULTS[k]) / (RANGES[k][1] - RANGES[k][0]) for k in DEFAULTS)


def split_sessions(segs, test_frac=0.34, seed=0):
    sessions = sorted({s.session for s in segs})
    order = list(np.random.default_rng(seed).permutation(len(sessions)))
    n_test = max(1, int(round(test_frac * len(sessions))))
    test = {sessions[i] for i in order[:n_test]}
    return [s for s in segs if s.session not in test], [s for s in segs if s.session in test]


def count_jabs(segs):
    return sum(s.n_marked for s in segs if s.label == "JAB")


def tune(segs, iters=400, seed=0, test_frac=0.34):
    sessions = sorted({s.session for s in segs})
    jabs = count_jabs(segs)
    if len(sessions) < MIN_SESSIONS or jabs < MIN_JABS:
        raise Refusal("REFUSING to recommend thresholds: need >= %d sessions and >= %d labelled jabs, have %d sessions and %d labelled jabs."
                      % (MIN_SESSIONS, MIN_JABS, len(sessions), jabs))
    train, test = split_sessions(segs, test_frac, seed)
    if sum(len(s.events) for s in test) == 0 or sum(len(s.events) for s in train) == 0:
        raise Refusal("REFUSING to recommend thresholds: a split has no usable labelled strike events (Enter presses not matched to arm motion).")
    rng = np.random.default_rng(seed)
    cands = [dict(DEFAULTS)] + [sample(rng) for _ in range(iters)]
    scored = [(evaluate(train, c)["score"], -_dist(c), i) for i, c in enumerate(cands)]
    best_i = max(scored)[2]  # best train score; ties go to the candidate closest to the defaults
    best = cands[best_i]
    res = dict(best=best, train_sessions=sorted({s.session for s in train}), test_sessions=sorted({s.session for s in test}),
               default=dict(train=evaluate(train, DEFAULTS), test=evaluate(test, DEFAULTS)),
               tuned=dict(train=evaluate(train, best), test=evaluate(test, best)), n_candidates=len(cands), n_jabs=jabs)
    return res


def _row(name, e):
    f = e["ft_per_min"]
    fmt = lambda v: "  -  " if v is None else "%5.2f" % v
    return "%-14s %5.2f (%2d/%2d) %5.2f %5.2f | %6.1f %6.1f %6.1f %6.1f | %s %s | %7.3f" % (
        name, e["strike_recall"], e["strike_hits"], e["strike_events"], e["wave_recall"], e["lean_recall"],
        f["STRIKE"], f["WAVE"], f["APPROACH"], f["GUARD"], fmt(e["onset_to_trigger_s"]), fmt(e["trigger_to_impact_s"]), e["score"])


def print_report(res):
    print("sessions: train %s | test %s   (%d candidates, %d labelled jabs)" % (
        res["train_sessions"], res["test_sessions"], res["n_candidates"], res["n_jabs"]))
    print("%-14s %-15s %5s %5s | %6s %6s %6s %6s | %5s %5s | %7s" % (
        "", "strike recall", "wave", "lean", "FT/min", "", "", "", "onset", "lead", "score"))
    print("%-14s %-15s %5s %5s | %6s %6s %6s %6s | %5s %5s |" % (
        "", "(hit/events)", "rec", "rec", "STRIKE", "WAVE", "APPRCH", "GUARD", "->trg", "->imp"))
    for split in ("train", "test"):
        for name in ("default", "tuned"):
            print(_row("%s/%s" % (split, name), res[name][split]))
    print("FT/min = false triggers per minute on segments where that intent is NOT being performed (STRIKE: all non-strike segments).")
    print("onset->trg = seconds from estimated punch onset to STRIKE trigger; lead = seconds the trigger came BEFORE the labelled impact (negative = after).")
    for name in ("default", "tuned"):
        c = res[name]["test"]["per_class"]
        print("test per-class %-7s " % name + "  ".join(
            "%s:%s" % (k, ("%d/%d" % (v["hit"], v.get("ev") or v["n"])) if k in ("JAB", "CROSS", "WAVE", "LEAN_IN") else "ft=%d/%.2fmin" % (v["ft"], v["minutes"]))
            for k, v in sorted(c.items())))
    print("best thresholds:", json.dumps(res["best"]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(HERE, "recordings"))
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-frac", type=float, default=0.34)
    ap.add_argument("--out", default=os.path.join(HERE, "tuned_thresholds.json"))
    ap.add_argument("--include-synthetic", action="store_true", help="also use --dry-run recordings (testing only)")
    a = ap.parse_args(argv)
    segs, skipped = load_recordings(a.dir, a.include_synthetic)
    if skipped:
        print("ignored %d synthetic (dry-run) segments; pass --include-synthetic to use them" % skipped)
    print("loaded %d segments, %d sessions, %d labelled jabs" % (len(segs), len({s.session for s in segs}), count_jabs(segs)))
    try:
        res = tune(segs, a.iters, a.seed, a.test_frac)
    except Refusal as e:
        print(str(e))
        return 2
    print_report(res)
    d, t = res["default"]["test"], res["tuned"]["test"]
    better = t["score"] > d["score"] + 1e-9
    out = dict(thresholds=res["best"], recommended=bool(better), held_out_test_score=dict(default=d["score"], tuned=t["score"]),
               held_out_strike_recall=dict(default=d["strike_recall"], tuned=t["strike_recall"]),
               held_out_ft_per_min=dict(default=d["ft_per_min"], tuned=t["ft_per_min"]),
               train_sessions=res["train_sessions"], test_sessions=res["test_sessions"],
               note="th keys strike_speed/strike_ext/approach_rate/wave_swings/guard_hold map to IntentDetector.th; fwd_speed/fwd_dist replace the hard-coded 1.6/0.22 (see TunableDetector). Apply them only if recommended is true.")
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote %s (recommended=%s: tuned beats default on held-out test score %.3f vs %.3f)" % (a.out, better, t["score"], d["score"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
