#!/usr/bin/env python3
"""Plain-assert tests for skill_store. Run: .venv/bin/python test_skill_store.py"""
import copy, json, os, shutil, tempfile, time
import skill_store as S

H1, H2 = "a" * 64, "b" * 64
PAYLOAD = {"type": "keyframes", "keyframes": [{"t": 0.8, "joints": {"left_arm": [0.1] * 7}}]}


def mk(sid="demo", h=H1, intent="STRIKE"):
    return S.new_skill(sid, "demo skill", intent, "unitree_g1", h, "unitree_leg_policy+arm_servos",
                       copy.deepcopy(PAYLOAD), ["block"], {"pelvis_height_range": [0.5, 0.9], "tilt_max_deg": 10})


def ok_cb(skill): return [{"passed": True, "margin": 0.1 * (i + 1), "tilt_deg": 1.0 + i} for i in range(3)]
def one_fail_cb(skill): return [{"passed": True, "margin": 0.2}, {"passed": False, "margin": -0.1}, {"passed": True, "margin": 0.3}]
def boom_cb(skill): raise RuntimeError("sim crashed")


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return
    raise AssertionError("expected %s" % exc.__name__)


def fresh():
    return S.SkillStore(tempfile.mkdtemp(prefix="skilldb_"))


def test_round_trip():
    st = fresh()
    sk = st.replay_check(mk(), ok_cb, persist=False)
    assert sk["status"] == "verified"
    st.save(sk)
    back = st.load("demo")
    assert back["payload"] == sk["payload"] and back["evidence"]["n_pass"] == 3
    assert back["evidence"]["worst_margin"] == 0.1 and back["evidence"]["tilt_max_deg"] == 3.0
    assert [s["id"] for s in st.list()] == ["demo"]
    assert [s["id"] for s in st.find_for_intent("strike")] == ["demo"]
    assert st.find_for_intent("WAVE") == []
    assert st.applies(back, H1, {"pelvis_height": 0.7, "tilt_deg": 2})[0]
    assert not st.applies(back, H1, {"pelvis_height": 0.3})[0]
    assert not st.applies(back, H1, {"tilt_deg": 20})[0]
    assert not st.applies(back, H2)[0]


def test_schema_validation():
    st = fresh()
    bad = mk(); del bad["trigger"]
    raises(S.SkillValidationError, st.save, bad)
    bad = mk(); bad["id"] = "../evil"
    raises(S.SkillValidationError, st.save, bad)
    bad = mk(); bad["payload"]["keyframes"][0]["joints"]["left_arm"] = [float("nan")]
    raises(S.SkillValidationError, st.save, bad)
    bad = mk(); bad["robot"]["model_sha256"] = "xyz"
    raises(S.SkillValidationError, st.save, bad)
    bad = mk(); bad["status"] = "verified"  # no evidence -> must be refused
    raises(S.SkillValidationError, st.save, bad)
    assert st.list() == []


def test_stale_on_model_hash_change():
    st = fresh()
    st.save(st.replay_check(mk("a", H1), ok_cb, persist=False))
    st.save(st.replay_check(mk("b", H2), ok_cb, persist=False))
    assert st.mark_stale_if_robot_changed(H1) == ["b"]
    assert st.load("a")["status"] == "verified"
    b = st.load("b")
    assert b["status"] == "stale" and "hash" in b["stale_reason"]
    assert [s["id"] for s in st.find_for_intent("STRIKE")] == ["a"]  # stale skills not offered
    assert st.mark_stale_if_robot_changed(H1) == []  # idempotent


def test_refuse_verify_on_failed_trial():
    st = fresh()
    r = st.replay_check(mk(), one_fail_cb, persist=False)
    assert r["status"] == "rejected" and r["evidence"]["n_pass"] == 2 and r["evidence"]["n_trials"] == 3
    assert r["evidence"]["worst_margin"] == -0.1
    r = st.replay_check(mk(), lambda s: [], persist=False)
    assert r["status"] == "rejected" and r["evidence"]["n_trials"] == 0
    r = st.replay_check(mk(), boom_cb, persist=False)
    assert r["status"] == "rejected" and "sim crashed" in r["evidence"]["error"]
    r = st.replay_check(mk(), lambda s: [{"passed": "yes"}], persist=False)  # truthy-but-not-True
    assert r["status"] == "rejected"
    # a verified skill that fails a later recheck is downgraded and persisted
    st.save(st.replay_check(mk(), ok_cb, persist=False))
    assert st.load("demo")["status"] == "verified"
    st.replay_check("demo", one_fail_cb)
    assert st.load("demo")["status"] == "rejected"
    # hand-forged 'verified' with a failed trial is refused at save
    forged = mk(); forged["status"] = "verified"
    forged["evidence"].update(n_trials=3, n_pass=2)
    raises(S.SkillValidationError, fresh().save, forged)


def test_version_bump_no_silent_overwrite():
    st = fresh()
    v1 = st.save(st.replay_check(mk(), ok_cb, persist=False))
    raises(S.VersionConflict, st.save, mk())  # same id+version
    v2 = mk(); v2["payload"]["keyframes"][0]["joints"]["left_arm"] = [0.5] * 7
    out = st.save(v2, bump=True)
    assert out["version"] == 2 and st.versions("demo") == [1, 2]
    assert st.load("demo")["version"] == 2
    assert st.load("demo", 1)["payload"] == v1["payload"]  # old version intact
    assert [s["version"] for s in st.list(include_old_versions=True)] == [1, 2]
    raises(S.SkillNotFound, st.load, "demo", 9)
    raises(S.SkillNotFound, st.load, "nope")


def test_corrupted_file_handling():
    st = fresh()
    st.save(st.replay_check(mk("good"), ok_cb, persist=False))
    st.save(st.replay_check(mk("trunc"), ok_cb, persist=False))
    st.save(st.replay_check(mk("tamper"), ok_cb, persist=False))
    st.save(st.replay_check(mk("junk"), ok_cb, persist=False))
    p = st._path("trunc", 1); raw = open(p).read(); open(p, "w").write(raw[: len(raw) // 2])
    p = st._path("tamper", 1); d = json.load(open(p)); d["payload"]["keyframes"][0]["joints"]["left_arm"][0] = 9.9
    json.dump(d, open(p, "w"))  # valid JSON, checksum now wrong
    open(st._path("junk", 1), "wb").write(b"\x00\xff not json")
    raises(S.SkillCorrupted, st.load, "trunc")
    raises(S.SkillCorrupted, st.load, "tamper")
    raises(S.SkillCorrupted, st.load, "junk")
    assert [s["id"] for s in st.list()] == ["good"]  # corrupt ones skipped, not fatal
    assert len(st.corrupt) == 3
    assert st.mark_stale_if_robot_changed(H1) == []  # does not crash on corrupt files
    leftovers = [n for sid in os.listdir(st.root) for n in os.listdir(os.path.join(st.root, sid)) if n.startswith(".tmp_")]
    assert leftovers == []  # atomic writes leave no temp files


def test_atomic_write_failure_keeps_old_file():
    st = fresh()
    st.save(st.replay_check(mk(), ok_cb, persist=False))
    before = open(st._path("demo", 1)).read()
    orig = S.os.replace
    S.os.replace = lambda *a: (_ for _ in ()).throw(OSError("disk full"))
    try:
        raises(OSError, st.replay_check, "demo", one_fail_cb)
    finally:
        S.os.replace = orig
    assert open(st._path("demo", 1)).read() == before
    assert not [n for n in os.listdir(os.path.dirname(st._path("demo", 1))) if n.startswith(".tmp_")]


def test_buffer_expiry_and_queries():
    now = [100.0]
    buf = S.RecentObservations(maxlen=5, ttl=2.0, clock=lambda: now[0])
    buf.add("IDLE"); now[0] += 0.5
    buf.add("STRIKE"); now[0] += 0.5
    buf.add("STRIKE"); now[0] += 0.5
    assert len(buf) == 3 and buf.count("STRIKE") == 2
    assert buf.count("STRIKE", window=0.6) == 1  # only the last ~1.5 s... 0.6 s keeps newest
    assert buf.count("STRIKE", window=1.5) == 2
    assert abs(buf.fraction("STRIKE") - 2 / 3) < 1e-9
    now[0] += 1.0  # t=102.5: IDLE (t=100) expired, STRIKEs at 100.5 and 101 alive
    assert len(buf) == 2 and buf.count("IDLE") == 0
    now[0] += 0.6  # t=103.1: 101.0 is 2.1 s old -> expired; 100.5 expired
    assert len(buf) == 0 and buf.latest() is None and buf.count("STRIKE") == 0 and buf.fraction("STRIKE") == 0.0
    for i in range(8):
        buf.add("APPROACH")
    assert len(buf) == 5  # maxlen
    buf.add("STRIKE", t=now[0] - 10)  # stale on arrival
    assert buf.count("STRIKE") == 0


def test_seed_defaults_real_files():
    """Runs the real (sub-second) MuJoCo rehearsals into a temp store."""
    st = fresh()
    t0 = time.time()
    out = S.seed_defaults(st)
    dt = time.time() - t0
    assert dt < 60, dt
    ids = sorted(s["id"] for s in out)
    assert ids == ["block_left_arm", "block_two_arm", "wave_right"], ids
    for s in out:
        e = s["evidence"]
        assert s["status"] == "verified" and e["n_trials"] > 0 and e["n_pass"] == e["n_trials"], s["id"]
        assert e["mujoco_version"] and len(s["robot"]["model_sha256"]) == 64
    again = S.seed_defaults(st)  # idempotent, no version churn
    assert all(s["version"] == 1 for s in again) and st.versions("block_two_arm") == [1]
    assert st.mark_stale_if_robot_changed("c" * 64) == ["block_left_arm", "block_two_arm", "wave_right"]
    print("   seeded in %.2fs" % dt)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f(); print("PASS", n)
        except Exception as e:  # noqa: BLE001
            failed += 1; print("FAIL", n, "->", type(e).__name__, e)
    print("%d/%d passed" % (len(tests) - failed, len(tests)))
    raise SystemExit(1 if failed else 0)
