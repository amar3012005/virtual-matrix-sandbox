"""Per-control-step cost of the predictor against the 20 ms budget (single process, this Mac's CPU, not the robot's computer)."""
import time, numpy as np
from teach.robust_sonic import RobustSonic
from teach.aoc_trace import reference
for lat in (2, 4, 8):
    t = RobustSonic("inekf", seed=1, latency=lat); T = {"pred": [], "sonic": []}
    def timed(f, key):
        def g(*a, **k): s = time.perf_counter(); r = f(*a, **k); T[key].append(1e3 * (time.perf_counter() - s)); return r
        return g
    P = t.pred; t.pred = type("W", (), dict(__call__=lambda self, *a: timed(P, "pred")(*a), sent=lambda self, *a: P.sent(*a), reset=lambda self: P.reset()))(); t._sonic_act = timed(t._sonic_act, "sonic"); t.episode(reference("exact"), secs=8)
    print("delay %d ms: predictor median %.2f / p99 %.2f ms; SONIC network median %.2f / p99 %.2f ms" % (lat * 5, *np.percentile(T["pred"], [50, 99]), *np.percentile(T["sonic"], [50, 99])))
