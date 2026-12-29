"""Reads the coding agent's event stream and shows it in plain lines, in the terminal and in the live window."""
import sys, json, os
from teach.restack.show import say
RAW = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "restack", "agent_session.jsonl"), "a")
for l in sys.stdin:
    RAW.write(l); RAW.flush()
    try: e = json.loads(l)
    except ValueError: print(l.rstrip(), flush=True); continue
    if e.get("type") == "assistant":
        for b in e["message"]["content"]:
            if b["type"] == "text" and b["text"].strip(): print("\n" + b["text"].strip(), flush=True); say("Agent: " + b["text"].strip().split("\n")[0][:220])
            elif b["type"] == "tool_use": i = b["input"]; w = i.get("command") or i.get("file_path") or i.get("pattern") or ""; print("  > %s %s" % (b["name"], os.path.basename(w) if b["name"] != "Bash" else w), flush=True)
    elif e.get("type") == "user":
        c = e["message"]["content"]
        for b in c if isinstance(c, list) else []:
            if b.get("type") == "tool_result": t = b.get("content"); t = t if isinstance(t, str) else " ".join(x.get("text", "") for x in t or [] if isinstance(x, dict)); print("    " + "\n    ".join(t.strip().split("\n")[:6])[:700], flush=True)
    elif e.get("type") == "result": print("\nFINISHED after %.0f min, %s turns, %.2f USD" % (e.get("duration_ms", 0) / 6e4, e.get("num_turns"), e.get("total_cost_usd") or 0), flush=True); say("The agent has finished its session")
