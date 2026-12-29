"""End-to-end check of the multi-agent claim (boxing mocap -> shared skill -> per-robot own skill). Plain asserts."""
import numpy as np
from teach.run_pipeline import main
res = main()
assert set(res) == {"g1", "h1", "apollo", "t1"}
ok = [n for n, (rec, r) in res.items() if rec["status"] == "verified"]
assert "g1" in ok and "h1" in ok, ok
for n in ok:
    assert res[n][1]["ok"], n
qs = {n: np.array(res[n][0]["q"]) for n in ok}
for a in ok:
    for b in ok:
        if a < b: assert qs[a].shape != qs[b].shape or not np.allclose(qs[a], qs[b]), (a, b)
for n, (rec, r) in res.items():
    if rec["status"] != "verified": assert not r["ok"] and "could not" in r["reply"], n  # refuses honestly, never fakes a skill
print("TEST_AGENTS OK; verified on:", ok, "| refused on:", [n for n in res if n not in ok])
