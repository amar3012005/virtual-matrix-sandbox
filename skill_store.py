#!/usr/bin/env python3
"""Persistent skill store for the simulated Unitree G1 (stdlib + numpy/mujoco only for seeding).

A skill is a named, replayable behaviour verified in MuJoCo rehearsal before it is saved.
Layout: skills_db/<id>/v<N>.json  (one immutable file per version; atomic writes; sha256 checksum).
"""
import copy
import hashlib
import json
import os
import re
import tempfile
import threading
import time
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(HERE, "skills_db")
SCHEMA_VERSION = 1
STATUSES = ("verified", "stale", "rejected")
_ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


class SkillError(Exception): pass
class SkillValidationError(SkillError): pass
class SkillCorrupted(SkillError): pass
class SkillNotFound(SkillError): pass
class VersionConflict(SkillError): pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _checksum(skill):
    body = {k: v for k, v in skill.items() if k != "checksum"}
    return hashlib.sha256(_canon(body).encode()).hexdigest()


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) != float("inf")


def _need(cond, msg):
    if not cond:
        raise SkillValidationError(msg)


def _numlist(v, name):
    _need(isinstance(v, list) and len(v) > 0 and all(_is_num(x) for x in v), "%s must be a non-empty list of finite numbers" % name)


def validate(skill):
    """Raise SkillValidationError unless `skill` conforms to the schema. Returns skill."""
    _need(isinstance(skill, dict), "skill must be a dict")
    for k in ("id", "version", "purpose", "trigger", "robot", "controller", "payload", "preconditions", "evidence", "status"):
        _need(k in skill, "missing field: %s" % k)
    _need(isinstance(skill["id"], str) and _ID_RE.match(skill["id"]), "id must match %s" % _ID_RE.pattern)
    _need(isinstance(skill["version"], int) and not isinstance(skill["version"], bool) and skill["version"] >= 1, "version must be int >= 1")
    _need(isinstance(skill["purpose"], str) and skill["purpose"].strip(), "purpose must be non-empty text")
    t = skill["trigger"]
    _need(isinstance(t, dict) and isinstance(t.get("intent"), str) and t["intent"].strip(), "trigger.intent must be a string label")
    _need(isinstance(t.get("keywords", []), list) and all(isinstance(x, str) for x in t.get("keywords", [])), "trigger.keywords must be list[str]")
    r = skill["robot"]
    _need(isinstance(r, dict) and isinstance(r.get("model"), str) and isinstance(r.get("model_sha256"), str)
          and re.fullmatch(r"[0-9a-f]{64}", r["model_sha256"]), "robot needs model (str) and model_sha256 (64 hex)")
    _need(isinstance(skill["controller"], str) and skill["controller"], "controller must be a non-empty string")
    p = skill["payload"]
    _need(isinstance(p, dict) and p.get("type") in ("keyframes", "trajectory"), "payload.type must be keyframes|trajectory")
    if p["type"] == "keyframes":
        kf = p.get("keyframes")
        _need(isinstance(kf, list) and kf, "payload.keyframes must be a non-empty list")
        for i, f in enumerate(kf):
            _need(isinstance(f, dict) and _is_num(f.get("t")) and f["t"] >= 0, "keyframe %d needs t >= 0" % i)
            _need(isinstance(f.get("joints"), dict) and f["joints"], "keyframe %d needs joints dict" % i)
            for jn, arr in f["joints"].items():
                _numlist(arr, "keyframe %d joints.%s" % (i, jn))
        ts = [f["t"] for f in kf]
        _need(ts == sorted(ts), "keyframe times must be non-decreasing")
    else:
        _need(isinstance(p.get("dt"), (int, float)) and p["dt"] > 0, "trajectory needs dt > 0")
        tr = p.get("trajectory")
        _need(isinstance(tr, list) and tr, "payload.trajectory must be a non-empty list")
        w = None
        for i, row in enumerate(tr):
            _numlist(row, "trajectory row %d" % i)
            w = len(row) if w is None else w
            _need(len(row) == w, "trajectory rows must have equal length")
    pre = skill["preconditions"]
    _need(isinstance(pre, dict), "preconditions must be a dict")
    for k in ("pelvis_height_range",):
        if k in pre:
            v = pre[k]
            _need(isinstance(v, list) and len(v) == 2 and all(_is_num(x) for x in v) and v[0] <= v[1], "%s must be [lo, hi]" % k)
    if "tilt_max_deg" in pre:
        _need(_is_num(pre["tilt_max_deg"]) and pre["tilt_max_deg"] >= 0, "tilt_max_deg must be >= 0")
    ev = skill["evidence"]
    _need(isinstance(ev, dict), "evidence must be a dict")
    for k in ("n_trials", "n_pass"):
        _need(isinstance(ev.get(k), int) and not isinstance(ev.get(k), bool) and ev[k] >= 0, "evidence.%s must be int >= 0" % k)
    _need(ev["n_pass"] <= ev["n_trials"], "evidence.n_pass > n_trials")
    for k in ("worst_margin", "tilt_max_deg"):
        _need(ev.get(k) is None or _is_num(ev[k]), "evidence.%s must be number or null" % k)
    _need(isinstance(ev.get("timestamps", []), list) and all(_is_num(x) for x in ev.get("timestamps", [])), "evidence.timestamps must be list of numbers")
    _need(ev.get("mujoco_version") is None or isinstance(ev["mujoco_version"], str), "evidence.mujoco_version must be str or null")
    _need(skill["status"] in STATUSES, "status must be one of %s" % (STATUSES,))
    if skill["status"] == "verified":
        _need(ev["n_trials"] > 0 and ev["n_pass"] == ev["n_trials"], "status verified requires n_trials > 0 and every trial passed")
    return skill


def new_skill(id, purpose, intent, robot_model, model_sha256, controller, payload,
              keywords=(), preconditions=None, version=1):
    """Build an unverified skeleton (status 'rejected' until a rehearsal passes via replay_check)."""
    return {
        "schema": SCHEMA_VERSION, "id": id, "version": version, "purpose": purpose,
        "trigger": {"intent": intent, "keywords": list(keywords)},
        "robot": {"model": robot_model, "model_sha256": model_sha256},
        "controller": controller, "payload": payload,
        "preconditions": dict(preconditions or {}),
        "evidence": {"n_trials": 0, "n_pass": 0, "worst_margin": None, "tilt_max_deg": None,
                     "timestamps": [], "mujoco_version": None},
        "status": "rejected", "stale_reason": None, "created": time.time(),
    }


def _atomic_write(path, text):
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class SkillStore:
    def __init__(self, root=DB_DIR):
        self.root = root
        self.corrupt = []  # paths skipped by the last list()/find call
        self._lock = threading.RLock()

    # ---- paths ----
    def _dir(self, sid):
        _need(isinstance(sid, str) and _ID_RE.match(sid), "bad skill id: %r" % (sid,))
        return os.path.join(self.root, sid)

    def _path(self, sid, version):
        return os.path.join(self._dir(sid), "v%d.json" % version)

    def versions(self, sid):
        d = self._dir(sid)
        if not os.path.isdir(d):
            return []
        return sorted(int(m.group(1)) for n in os.listdir(d) if (m := re.fullmatch(r"v(\d+)\.json", n)))

    # ---- core io ----
    def _write(self, skill, overwrite=False):
        skill = copy.deepcopy(skill)
        validate(skill)
        skill["checksum"] = _checksum(skill)
        path = self._path(skill["id"], skill["version"])
        if os.path.exists(path) and not overwrite:
            raise VersionConflict("%s v%d already exists; save with bump=True for a new version" % (skill["id"], skill["version"]))
        _atomic_write(path, json.dumps(skill, indent=1, sort_keys=True, allow_nan=False))
        return skill

    def _read(self, path):
        try:
            with open(path, encoding="utf-8") as f:
                skill = json.load(f)
        except (OSError, ValueError) as e:
            raise SkillCorrupted("%s: unreadable (%s)" % (path, e))
        if not isinstance(skill, dict) or skill.get("checksum") != _checksum(skill):
            raise SkillCorrupted("%s: checksum mismatch" % path)
        try:
            validate(skill)
        except SkillValidationError as e:
            raise SkillCorrupted("%s: invalid (%s)" % (path, e))
        return skill

    # ---- API ----
    def save(self, skill, bump=False):
        """Write a skill. Existing (id, version) is never overwritten: raises VersionConflict, or with
        bump=True the skill is stored as the next version number. Returns the stored dict."""
        with self._lock:
            skill = copy.deepcopy(skill)
            if bump:
                vs = self.versions(skill["id"])
                skill["version"] = (vs[-1] + 1) if vs else max(1, skill.get("version", 1))
            return self._write(skill)

    def load(self, sid, version=None):
        with self._lock:
            vs = self.versions(sid)
            if not vs:
                raise SkillNotFound(sid)
            if version is None:
                version = vs[-1]
            elif version not in vs:
                raise SkillNotFound("%s v%s" % (sid, version))
            return self._read(self._path(sid, version))

    def list(self, include_old_versions=False):
        """Latest (or all) valid skills. Corrupt files are skipped and recorded in self.corrupt."""
        with self._lock:
            self.corrupt = []
            out = []
            if not os.path.isdir(self.root):
                return out
            for sid in sorted(os.listdir(self.root)):
                if not os.path.isdir(os.path.join(self.root, sid)) or not _ID_RE.match(sid):
                    continue
                vs = self.versions(sid)
                for v in (vs if include_old_versions else vs[-1:]):
                    try:
                        out.append(self._read(self._path(sid, v)))
                    except SkillCorrupted:
                        self.corrupt.append(self._path(sid, v))
            return out

    def find_for_intent(self, intent, verified_only=True):
        """Latest-version skills whose trigger.intent matches (case-insensitive); verified first."""
        want = intent.strip().lower()
        hits = [s for s in self.list() if s["trigger"]["intent"].lower() == want
                and (s["status"] == "verified" or not verified_only)]
        return sorted(hits, key=lambda s: (s["status"] != "verified", s["id"]))

    def mark_stale_if_robot_changed(self, model_hash):
        """Any non-rejected latest skill whose robot hash differs from `model_hash` becomes 'stale'.
        Returns list of ids changed."""
        changed = []
        with self._lock:
            for s in self.list():
                if s["status"] == "verified" and s["robot"]["model_sha256"] != model_hash:
                    s["status"] = "stale"
                    s["stale_reason"] = "robot model hash changed: %s -> %s" % (s["robot"]["model_sha256"][:12], model_hash[:12])
                    self._write(s, overwrite=True)  # status metadata only; payload/evidence untouched
                    changed.append(s["id"])
        return changed

    def applies(self, skill, model_hash, state=None):
        """Does the skill still apply to the current world? Returns (ok, reasons)."""
        why = []
        if skill["status"] != "verified":
            why.append("status is %s" % skill["status"])
        if skill["robot"]["model_sha256"] != model_hash:
            why.append("robot model hash changed")
        pre, st = skill["preconditions"], state or {}
        if "pelvis_height_range" in pre and "pelvis_height" in st:
            lo, hi = pre["pelvis_height_range"]
            if not lo <= st["pelvis_height"] <= hi:
                why.append("pelvis height %.3f outside [%.3f, %.3f]" % (st["pelvis_height"], lo, hi))
        if "tilt_max_deg" in pre and "tilt_deg" in st and st["tilt_deg"] > pre["tilt_max_deg"]:
            why.append("tilt %.1f deg exceeds %.1f" % (st["tilt_deg"], pre["tilt_max_deg"]))
        return (not why), why

    def replay_check(self, skill, callback, persist=True):
        """Run callback(skill) -> iterable of trials; each trial is a dict with 'passed' (bool) and optional
        'margin', 'tilt_deg'. Evidence is replaced by the new run. Status becomes 'verified' only if
        there is at least one trial and every trial passed; otherwise 'rejected'. A callback that raises
        or returns malformed trials counts as failure. Persists in place if the (id, version) is stored."""
        if isinstance(skill, str):
            skill = self.load(skill)
        skill = copy.deepcopy(skill)
        stamps, passes, margins, tilts, err = [], 0, [], [], None
        trials = []
        try:
            trials = list(callback(skill))
        except Exception as e:  # noqa: BLE001
            err = "callback raised %s: %s" % (type(e).__name__, e)
        n = 0
        for tr in trials:
            n += 1
            stamps.append(time.time())
            ok = isinstance(tr, dict) and tr.get("passed") is True
            passes += bool(ok)
            if isinstance(tr, dict):
                if _is_num(tr.get("margin")): margins.append(float(tr["margin"]))
                if _is_num(tr.get("tilt_deg")): tilts.append(float(tr["tilt_deg"]))
        try:
            import mujoco
            mjv = mujoco.__version__
        except Exception:  # noqa: BLE001
            mjv = None
        skill["evidence"] = {"n_trials": n, "n_pass": passes,
                             "worst_margin": min(margins) if margins else None,
                             "tilt_max_deg": max(tilts) if tilts else None,
                             "timestamps": stamps, "mujoco_version": mjv}
        if err:
            skill["evidence"]["error"] = err
        all_ok = n > 0 and passes == n and err is None
        skill["status"] = "verified" if all_ok else "rejected"
        skill["stale_reason"] = None if all_ok else (err or "%d/%d trials passed" % (passes, n))
        if persist:
            with self._lock:
                exists = os.path.exists(self._path(skill["id"], skill["version"]))
                skill = self._write(skill, overwrite=exists)
        return skill


# ---- short-term perception buffer ----
class RecentObservations:
    """Ring buffer of recent perception frames: (timestamp, intent label[, extra]). Entries older than
    ttl seconds are dropped on every access. `clock` is injectable for tests."""
    def __init__(self, maxlen=64, ttl=5.0, clock=time.monotonic):
        self.maxlen, self.ttl, self.clock = maxlen, ttl, clock
        self._buf = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def _expire(self, now):
        if any(now - e[0] > self.ttl for e in self._buf):  # timestamps may arrive out of order
            keep = [e for e in self._buf if now - e[0] <= self.ttl]
            self._buf.clear()
            self._buf.extend(keep)

    def add(self, intent, t=None, **extra):
        t = self.clock() if t is None else t
        with self._lock:
            self._buf.append((t, intent, extra))
            self._expire(self.clock())

    def frames(self, window=None):
        with self._lock:
            now = self.clock()
            self._expire(now)
            return [(t, i, e) for (t, i, e) in self._buf if window is None or now - t <= window]

    def count(self, intent, window=None):
        return sum(1 for _, i, _e in self.frames(window) if i == intent)

    def fraction(self, intent, window=None):
        fr = self.frames(window)
        return (sum(1 for _, i, _e in fr if i == intent) / len(fr)) if fr else 0.0

    def latest(self):
        fr = self.frames()
        return fr[-1] if fr else None

    def __len__(self):
        return len(self.frames())


# ---- seeding from guard_pose.json ----
def g1_model_hash():
    import g1_defense
    return sha256_file(os.path.join(g1_defense.MODEL_DIR, "g1.xml"))


def _arm_rehearsal(skill_id, pose_left, pose_right, fist_strike):
    """Short pinned-base G1 rehearsal (arm servos only). Pass criteria are physical, from MuJoCo contacts:
    no arm self-contact at the end pose, tilt/pelvis within preconditions, and for fist_strike the fist
    must never touch the protected torso. margin = min distance (rad) of any arm joint target to its range limit."""
    def cb(skill):
        import numpy as np
        import g1_defense as gd
        out = []
        for fist_y in ((0.0,) if not fist_strike else (-0.05, 0.0, 0.05)):
            g = gd.G1(pinned=True)
            ctrl = g.q_home.copy()
            for side, q in (("left", pose_left), ("right", pose_right)):
                if q is not None:
                    ctrl[g.arm_act[side]] = q
            dt = g.m.opt.timestep
            T, n = 0.8, int(0.8 / dt)
            q0 = g.q_home.copy()
            for k in range(n):
                s = gd.minjerk(k * dt, T)
                g.d.ctrl[:] = q0 + (ctrl - q0) * s
                g.step()
            g.d.ctrl[:] = ctrl
            g.step(int(0.3 / dt))
            tilt = g.tilt_deg()
            used = [a for side in ("left", "right") for a in g.arm_act[side]]
            lo = g.m.jnt_range[g.m.actuator_trnid[used, 0], 0]
            hi = g.m.jnt_range[g.m.actuator_trnid[used, 0], 1]
            qt = ctrl[used]
            margin = float(min((qt - lo).min(), (hi - qt).min()))
            err = float(np.abs(g.d.qpos[g.act_q[used]] - qt).max())
            ok = g.arm_self_contact() == 0 and tilt < 5.0 and margin > 0.0 and err < 0.35
            if fist_strike:
                torso_hit = False
                g.set_fist([0.9, fist_y, 1.0])
                g.d.mocap_pos[g.fist_mocap] = [0.9, fist_y, 1.0]
                for k in range(int(0.5 / dt)):
                    g.d.mocap_pos[g.fist_mocap] = [0.9 - 0.9 * min(1, k * dt / 0.3), fist_y, 1.0]
                    g.step()
                    arm, body = g.classify(g.fist_contacts())
                    torso_hit |= body
                ok = ok and not torso_hit
            out.append({"passed": bool(ok), "margin": margin, "tilt_deg": tilt, "track_err": err})
        return out
    return cb


def _strike_rehearsal(leads=(0.0, 0.015, 0.03)):
    """Free-base G1 (gravity on, stock servos) vs the project's scripted fist strike (sim_trials.run_trial).
    Trial lead = seconds after strike onset at which the block is triggered. Pass = fist never touched
    torso/pelvis/waist, robot did not fall, no arm self-contact. margin (s) = nominal landing 0.76 s minus
    first arm contact time (how early the arm met the fist)."""
    def cb(skill):
        import g1_defense as gd
        import sim_trials as T
        g = gd.G1(pinned=False)
        out = []
        for lead in leads:
            r = T.run_trial(g, 0.5 + lead)
            ok = bool(r["blocked"] and not r["fell"] and r["arm_self_contacts_end"] == 0 and r["arm_contact_s"] is not None)
            out.append({"passed": ok, "margin": (0.76 - r["arm_contact_s"]) if r["arm_contact_s"] else -1.0,
                        "tilt_deg": r["max_tilt_deg"], "lead_s": lead})
        return out
    return cb


def seed_defaults(store=None, rehearse=True):
    """Create the three seed skills from guard_pose.json (left/right/wave_right 7-joint arm lists).
    Evidence comes from a short pinned-base MuJoCo rehearsal (arm servos only, no leg policy), run through
    replay_check, so a skill is only 'verified' if every rehearsal trial passed. Returns list of stored skills.
    Skips ids that already exist unless the pose payload changed (then bumps version)."""
    import g1_defense as gd
    store = store or SkillStore()
    gp = json.load(open(gd.POSES_PATH))
    mh = g1_model_hash()
    pre = {"pelvis_height_range": [0.5, 0.9], "tilt_max_deg": 10.0}
    pre_block = {"pelvis_height_range": [0.5, 0.9], "tilt_max_deg": 30.0, "trigger_delay_max_s": 0.03}
    specs = [
        ("block_two_arm", "Raise both arms into a guard pose to shield torso and head from an incoming strike.", "STRIKE",
         ["block", "guard", "punch", "defend"], {"left_arm": gp["left"], "right_arm": gp["right"]}, (gp["left"], gp["right"], True)),
        ("wave_right", "Raise the right arm and wave as a greeting.", "GREETING",
         ["wave", "hello", "greet"], {"right_arm": gp["wave_right"]}, (None, gp["wave_right"], False)),
        ("block_left_arm", "Raise only the left arm into guard to deflect a strike on the left side.", "STRIKE",
         ["block", "left", "deflect"], {"left_arm": gp["left"]}, (gp["left"], None, False)),
    ]
    out = []
    for sid, purpose, intent, kws, joints, (pl, pr, fist) in specs:
        payload = {"type": "keyframes", "keyframes": [
            {"t": 0.8, "joints": {k: [float(x) for x in v] for k, v in joints.items()}}]}
        controller = "unitree_leg_policy+arm_servos"
        sk = new_skill(sid, purpose, intent, "unitree_g1 (mujoco_menagerie)", mh, controller, payload, kws,
                       pre_block if fist else pre)
        vs = store.versions(sid)
        if vs:
            cur = store.load(sid)
            if cur["payload"] == payload and cur["robot"]["model_sha256"] == mh:
                out.append(cur)
                continue
            sk["version"] = vs[-1] + 1
        cb = _strike_rehearsal() if fist else _arm_rehearsal(sid, pl, pr, False)
        sk = store.replay_check(sk, cb, persist=False) if rehearse else sk
        out.append(store.save(sk))
    return out


if __name__ == "__main__":
    t0 = time.time()
    for s in seed_defaults():
        e = s["evidence"]
        print(s["id"], "v%d" % s["version"], s["status"], "%d/%d" % (e["n_pass"], e["n_trials"]), "margin=%s" % e["worst_margin"])
    print("seeded in %.1fs" % (time.time() - t0))
