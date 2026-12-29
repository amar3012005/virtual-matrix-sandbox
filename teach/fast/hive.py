"""What one robot learns, every robot knows.  A plain append-only file is the shared board: one line per finished grab (who, which grip, how long it held).
Before each grab a robot reads the whole board, including grabs that ended a moment ago on other robots, and picks the grip that looks best or is still worth exploring.
share=False: the robot reads only its own lines (for a fair comparison)."""
import os, json, time, numpy as np
LO, HI = np.array([.60, .004]), np.array([1.0, .014])      # squeeze, hand height above the ball centre (m)


class Hive:
    def __init__(self, path, me, share, seed): self.p, self.me, self.share, self.r = path, me, share, np.random.default_rng([seed, me])
    def write(self, **k):
        with open(self.p, "a") as f: f.write(json.dumps(dict(t=time.time(), me=self.me, **k)) + "\n")
    def read(self):
        try: L = [json.loads(x) for x in open(self.p) if x.endswith("\n")]
        except OSError: return []
        return [x for x in L if self.share or x["me"] == self.me]
    def tell(self, close, dz, held, ok): self.write(kind="done", close=float(close), dz=float(dz), held_s=held / 50, score=1. if ok else .7 * min(1, held / 400), ok=ok)
    def choose(self):
        """Gaussian-process guess of how well each grip holds; grips other robots are trying right now count as 'expected result', so robots spread out"""
        L = self.read(); done = [x for x in L if x["kind"] == "done"]; busy = {x["me"]: x for x in L if x["kind"] == "try"}; [busy.pop(x["me"], None) for x in done if x["me"] in busy and busy[x["me"]]["t"] < x["t"]]; busy.pop(self.me, None)
        C = self.r.uniform(0, 1, (300, 2)); mean = lambda: np.mean([x["score"] for x in done]) if done else .5
        X = np.array([[x["close"], x["dz"]] for x in done + list(busy.values())]).reshape(-1, 2); X = (X - LO) / (HI - LO); y = np.array([x["score"] for x in done] + [mean()] * len(busy)) - mean()
        K = lambda a, b: np.exp(-.5 * (((a[:, None] - b[None]) / [.18, .5]) ** 2).sum(-1)) * .2
        if len(X): A = np.linalg.inv(K(X, X) + .08 * np.eye(len(X))); k = K(C, X); mu = k @ A @ y; sd = np.sqrt(np.clip(.2 - np.einsum("ij,jk,ik->i", k, A, k), 1e-9, None)); c = C[np.argmax(mu + .6 * sd)]
        else: c = C[0]
        c = LO + c * (HI - LO); self.write(kind="try", close=float(c[0]), dz=float(c[1])); return float(c[0]), float(c[1])
