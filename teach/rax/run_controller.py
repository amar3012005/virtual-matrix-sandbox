"""Rehearsal gate: run a compiled controller `main(ctx)` unattended on a fresh environment and grade it with the task's hidden check (RAX: 'compile, then rehearse').
    python -m teach.rax.run_controller <task> <controller.py> [--sensed oracle|est|inekf] [--seed N]   -> one JSON line"""
import sys, json, time, signal, importlib.util, argparse, traceback


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("task"); ap.add_argument("path"); ap.add_argument("--sensed", default="oracle"); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    from teach.rax.world import RaxEnv
    from teach.rax.tasks import TASKS
    T = TASKS[a.task]; t0 = time.time(); out = dict(task=a.task, sensed=a.sensed, seed=a.seed)

    def onalarm(*_): raise TimeoutError("wall limit")
    signal.signal(signal.SIGALRM, onalarm); signal.alarm(600)
    try:
        env = RaxEnv(a.sensed, seed=a.seed); spec = importlib.util.spec_from_file_location("controller", a.path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        mod.main(env); ok, detail = T["check"](env); out.update(success=bool(ok), detail=detail, sim_s=round(env.t, 1))
        if env.t > T["limit_s"]: out.update(success=False, error="exceeded sim time limit %.0f s" % T["limit_s"])
    except Exception as e:
        out.update(success=False, error="%s: %s" % (type(e).__name__, e), tb=traceback.format_exc()[-600:])
    out["wall_s"] = round(time.time() - t0, 1); print(json.dumps(out))


if __name__ == "__main__":
    main()
