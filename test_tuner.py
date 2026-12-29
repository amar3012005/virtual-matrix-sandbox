#!/usr/bin/env python3
"""Offline tests for record_labeled.py and tune_detector.py using synthetic keypoints (no camera).
  .venv/bin/python test_tuner.py
"""
import os
import sys
import tempfile
import unittest

import numpy as np

import record_labeled as rl
import tune_detector as td
from perception import IntentDetector


def make_session(out_dir, name, seed, rounds=2):
    rng = np.random.default_rng(seed)
    for rnd in range(rounds):
        for si, (label, secs, ncues, _t) in enumerate(rl.PLAN):
            seg = rl.synth_segment(label, secs, rng, n_cues=ncues)
            if label not in rl.IMPACT_LABELS:
                seg["impacts"] = np.array([])
            rl.save_segment(out_dir, name, si, rnd, label, secs, seg, True)


def make_dir(n_sessions, rounds=2, base_seed=100):
    d = tempfile.mkdtemp(prefix="tuner_test_")
    for i in range(n_sessions):
        make_session(d, "sess%d" % i, base_seed + i, rounds)
    return d


class TestRecorder(unittest.TestCase):
    def test_dry_run_writes_expected_format(self):
        d = tempfile.mkdtemp(prefix="rec_test_")
        self.assertEqual(rl.main(["--dry-run", "--rounds", "1", "--out-dir", d, "--session", "dry_t"]), 0)
        files = sorted(os.listdir(d))
        self.assertEqual(len(files), len(rl.PLAN))
        z = np.load(os.path.join(d, [f for f in files if f.endswith("_JAB.npz")][0]))
        n = len(z["t"])
        self.assertEqual(z["kp"].shape, (n, 7, 4)); self.assertEqual(z["kpw"].shape, (n, 7, 4))
        self.assertEqual(list(z["kp_idx"]), [0, 11, 12, 13, 14, 15, 16])
        self.assertEqual(str(z["label"]), "JAB"); self.assertEqual(len(z["impacts"]), 6)
        self.assertTrue(bool(z["synthetic"]))
        self.assertFalse(any("frame" in k or "image" in k for k in z.files))  # no video/pixels stored
        self.assertAlmostEqual(n / 30.0, 10.0, delta=0.1)


class TestDetector(unittest.TestCase):
    def test_tunable_matches_original_with_default_params(self):
        rng = np.random.default_rng(5)
        mism = frames = 0
        for label, secs, ncues in (("JAB", 10, 6), ("WAVE", 6, 0), ("LEAN_IN", 6, 2), ("RANDOM_TALKING", 10, 0), ("ARMS_UP", 6, 0)):
            seg = rl.synth_segment(label, secs, rng, n_cues=ncues)
            a, b = IntentDetector(), td.TunableDetector()
            for t, k, w, v in zip(seg["t"], seg["kp"], seg["kpw"], seg["valid"]):
                kp, kpw = (td.expand(k), td.expand(w)) if v else (None, None)
                ra, rb = a.update(t, kp, kpw), b.update(t, kp, kpw)
                frames += 1; mism += (ra[0] != rb[0])
        print("parity: %d frames, %d mismatches" % (frames, mism))
        self.assertEqual(mism, 0)


class TestTuner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = make_dir(6)
        cls.segs, _ = td.load_recordings(cls.dir, include_synthetic=True)

    def test_synthetic_ignored_by_default(self):
        segs, skipped = td.load_recordings(self.dir, include_synthetic=False)
        self.assertEqual(len(segs), 0); self.assertGreater(skipped, 0)

    def test_events_are_snapped_and_ordered(self):
        jabs = [s for s in self.segs if s.label == "JAB"]
        self.assertEqual(sum(len(s.events) for s in jabs), sum(s.n_marked for s in jabs))
        for s in jabs:
            for on, ip in s.events:
                self.assertLess(on, ip)

    def test_tuner_improves_on_held_out(self):
        res = td.tune(self.segs, iters=300, seed=1)
        self.assertFalse(set(res["train_sessions"]) & set(res["test_sessions"]))
        d, t = res["default"]["test"], res["tuned"]["test"]
        td.print_report(res)
        print("held-out score default %.3f -> tuned %.3f" % (d["score"], t["score"]))
        self.assertGreater(t["score"], d["score"])
        self.assertGreater(res["tuned"]["train"]["score"], res["default"]["train"]["score"] - 1e-9)

    def test_refuses_too_few_sessions(self):
        d = make_dir(2, rounds=3)
        segs, _ = td.load_recordings(d, include_synthetic=True)
        self.assertGreaterEqual(td.count_jabs(segs), 12)
        with self.assertRaises(td.Refusal) as cm:
            td.tune(segs, iters=5)
        self.assertIn("sessions", str(cm.exception))
        out = os.path.join(d, "t.json")
        self.assertEqual(td.main(["--dir", d, "--include-synthetic", "--out", out]), 2)
        self.assertFalse(os.path.exists(out))

    def test_refuses_too_few_jabs(self):
        d = make_dir(3, rounds=1, base_seed=300)  # 3 sessions x 6 jabs = 18
        segs, _ = td.load_recordings(d, include_synthetic=True)
        segs = [s for s in segs if not (s.label == "JAB" and s.session != "sess0")]  # leave only 6 jabs
        self.assertLess(td.count_jabs(segs), 12)
        with self.assertRaises(td.Refusal) as cm:
            td.tune(segs, iters=5)
        self.assertIn("labelled jabs", str(cm.exception))

    def test_cli_writes_json(self):
        import json
        out = os.path.join(self.dir, "tuned.json")
        self.assertEqual(td.main(["--dir", self.dir, "--include-synthetic", "--iters", "60", "--out", out]), 0)
        with open(out) as fh:
            j = json.load(fh)
        self.assertIn("fwd_speed", j["thresholds"]); self.assertIn("recommended", j)


if __name__ == "__main__":
    unittest.main(verbosity=2)
