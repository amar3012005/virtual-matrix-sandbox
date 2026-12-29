"""Notes for the live window: say("text", ok=True/False/None) adds one line to the list of steps."""
import os, sys, json, time
STEPS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "restack", "steps.jsonl")


def say(text, ok=None, kind=None, img=None):
    os.makedirs(os.path.dirname(STEPS), exist_ok=True); open(STEPS, "a").write(json.dumps(dict(t=time.time(), text=text, ok=None if ok is None else bool(ok), kind=kind, img=img)) + "\n")


if __name__ == "__main__": a = sys.argv[2] if len(sys.argv) > 2 else None; say(sys.argv[1], {"ok": True, "bad": False}.get(a), a if a in ("see", "decide", "cause", "learn") else None, sys.argv[3] if len(sys.argv) > 3 else None)
