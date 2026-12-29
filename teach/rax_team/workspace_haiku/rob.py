"""Call one robot tool from the shell:  /Users/amar/Downloads/Heliostics/virtual-matrix-sandbox/.venv/bin/python rob.py g1_observe      or      /Users/amar/Downloads/Heliostics/virtual-matrix-sandbox/.venv/bin/python rob.py g1_ik '{"side": "right", "position": [0.3, -0.2, 0.0]}'"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["RAX_MCP_SOCKET"] = "/private/tmp/claude-501/s/181924356694/scratchpad/teamh" + os.environ.get("ROBOT", "1") + ".sock"
from api.runtime import Context
if __name__ == "__main__":
    with Context() as ctx: print(ctx.call(sys.argv[1], **(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}))["content"][0]["text"])
