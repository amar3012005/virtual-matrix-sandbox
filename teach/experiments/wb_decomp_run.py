import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from teach.experiments.wb_lib import *
mot, win, dur = base_reference(); ra = ref_arrays(mot, win, dur)
t0 = time.time(); r = rollout(mot, dur, win); print("time", time.time() - t0, "dur", dur)
print(metrics(r, ra)); print(decompose(r, ra))
