"""Rewards and losses for every small step, judged from the true physics (never from what the skill says).
The skill only declares "this step is finished" with bot.finish(step, part).  It gets nothing back: during a job the robot must rely on its own senses.  After the run the coding agent reads the table and works on the biggest loss."""
import os, json, time, numpy as np
from teach.restack import room as R
FILE = os.path.join(R.OUT, "reward.json"); HOLD = {"filter": .066, "piston": .09, "gear": .105, "shock": .075, "bracket": .055}; TALL = {"filter": .110, "piston": .152, "gear": .165, "shock": .196, "bracket": .090}
STEPS = {"find": 1, "stand": 1, "bend": 1, "above": 1, "down": 1, "grip": 2, "lift": 2, "rise": 2, "chest": 3}      # points for doing it perfectly
SAY = dict(find="Find the fallen part", stand="Stand so that I can reach it", bend="Bend down safely", above="Hand above it", down="Hand down at it", grip="Close my hand around it", lift="Lift it off the floor", rise="Stand up with it", chest="Hold it at my chest")
FINE = dict(knocked=.5, dropped=1., fell=3.); fade = lambda err, good, bad: float(np.clip((bad - err) / (bad - good), 0, 1))


class Judge:
    def __init__(self, w): self.w = w; self.marks = []; self.fines = []; self.last = {}; self.had = False; self.t0 = w.steps

    def check(self, step, part, at=None):
        """score between 0 and 1 for this step, right now"""
        w, d = self.w, self.w.d; i = tuple(HOLD).index(part); b = w.pid[i]; p = d.xpos[b].copy(); M = d.xmat[b].reshape(3, 3); hold = p + M @ [0, 0, HOLD[part]]; mid = (p + M @ [0, 0, TALL[part] / 2])[:2]; h = w.hand("right", d)[0]; near = float(np.linalg.norm(hold - h)); flat = float(np.linalg.norm((hold - h)[:2]))
        touch = {("thumb" if "thumb" in n else "finger") for c in d.contact[:d.ncon] for g, o in ((c.geom1, c.geom2), (c.geom2, c.geom1)) if w.m.geom_bodyid[g] == b for n in [w.m.body(w.m.geom_bodyid[o]).name] if "right_hand" in n}; low = min((d.geom_xpos[g][2] for g in range(w.m.ngeom) if w.m.geom_bodyid[g] == b), default=p[2]); pel = d.xpos[w.pel]; held = near < .12 and len(touch) > 0 and hold[2] > .12
        if self.had and not held and step in ("rise", "chest"): self.fines.append(("dropped", step))
        elif step in ("above", "down") and part in self.last and np.linalg.norm(p - self.last[part]) > .02: self.fines.append(("knocked", step))
        self.last[part] = p; self.had = held
        if step == "find": s, why = (fade(np.linalg.norm(np.array(at)[:2] - mid), .02, .08), "%.0f mm off" % (1000 * np.linalg.norm(np.array(at)[:2] - mid))) if at is not None else (0., "no place named")
        elif step == "stand":
            _, _, y = w.place(); e = (hold - pel)[:2]; a, r = float(e @ [np.cos(y), np.sin(y)]), float(e @ [np.sin(y), -np.cos(y)]); out = np.hypot(max(.29 - a, 0, a - .48), max(.20 - r, 0, r - .35)); s, why = fade(out, .0, .12), "%.0f cm ahead, %.0f cm right" % (100 * a, 100 * r)
        elif step == "bend": s, why = float(.45 < pel[2] < .62), "hips at %.2f m" % pel[2]
        elif step == "above": s, why = fade(flat, .02, .08), "%.0f mm beside it" % (1000 * flat)
        elif step == "down": s, why = fade(near, .025, .08), "%.0f mm away" % (1000 * near)
        elif step == "grip": s, why = len(touch) / 2, " and ".join(sorted(touch)) + " on it" if touch else "nothing in my hand"
        elif step == "lift": s, why = (fade(-hold[2], -.12, -.05) if touch else 0.), "at %.0f cm" % (100 * hold[2])
        else: s, why = float(held and hold[2] > .5), "%s, %.0f cm high" % ("in my hand" if held else "not in my hand", 100 * hold[2])
        return s, why

    def mark(self, step, part, at=None):
        n = len(self.fines); s, why = self.check(step, part, at); self.marks.append((step, s, why)); return s * STEPS[step], (1 - s) * STEPS[step], why, [f[0] for f in self.fines[n:]]

    def total(self):
        """best try of each step counts, so trying again is never punished; fines are"""
        best = {k: max([s for a, s, _ in self.marks if a == k], default=0.) for k in STEPS}; fines = [f for f, _ in self.fines] + (["fell"] if self.w.fell else [])
        return dict(best=best, tries={k: [s for a, s, _ in self.marks if a == k] for k in STEPS}, why={k: [y for a, _, y in self.marks if a == k] for k in STEPS}, fines=fines, minutes=(self.w.steps - self.t0) / 3000)


def table(file, res):
    """res: {layout: total()}.  One table over all layouts, compared with the best run so far.  Returns (text, dict)"""
    n = len(res); full = float(sum(STEPS.values())); rows = []; won = 0.
    for k, p in STEPS.items():
        r = p * float(np.mean([t["best"][k] for t in res.values()])); T = [s for t in res.values() for s in t["tries"][k]]; won += r; rows.append(dict(step=SAY[k], key=k, points=p, reward=round(r, 2), loss=round(p - r, 2), tries=len(T), good=int(sum(s >= .8 for s in T)), rate=round(float(np.mean(T)), 2) if T else 0.))
    F = [f for t in res.values() for f in t["fines"]]; fine = sum(FINE[f] for f in F) / n; reward = won - fine
    seen = [r for r in rows if r["tries"]]; weak = max(seen, key=lambda r: r["points"] * (1 - r["rate"]) if r["tries"] >= 2 else 0) if seen else None        # where tries are lost, among the steps that were reached
    try: old = json.load(open(FILE))
    except (OSError, ValueError): old = dict(history=[])
    key = "%s/%d" % (os.path.basename(file), n); past = [h["reward"] for h in old["history"] if h["key"] == key]; top = max(past, default=None); H = old["history"] + [dict(t=round(time.time(), 1), key=key, reward=round(reward, 2), loss=round(full - reward, 2))]
    out = dict(t=time.time(), key=key, layouts=n, full=full, reward=round(reward, 2), loss=round(full - reward, 2), fine=round(fine, 2), fines={f: F.count(f) for f in FINE}, best=round(max(past + [reward]), 2), before=past[-1] if past else None, rows=rows, weak=weak and weak["step"], history=H[-60:]); json.dump(out, open(FILE + ".tmp", "w")); os.replace(FILE + ".tmp", FILE)
    text = "\nREWARD %.1f of %.0f, LOSS %.1f  (best so far %s, last time %s)\n" % (reward, full, full - reward, "none" if top is None else "%.1f" % top, "none" if not past else "%.1f" % past[-1]) + "\n".join("  %-30s reward %.1f of %d   loss %.1f   good tries %d of %d" % (r["step"], r["reward"], r["points"], r["loss"], r["good"], r["tries"]) for r in rows) + "\n  fines -%.1f: %s\n  work on this next: %s" % (fine, ", ".join("%s %d" % (f, F.count(f)) for f in FINE), out["weak"]); return text, out
