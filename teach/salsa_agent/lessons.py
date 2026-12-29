"""What the coding agent learned, kept in ICARUS (the project's own fenced store).  python -m teach.salsa_agent.lessons save "<title>" "<lesson>" | recall "<words>" """
import sys, json
from teach.rax_mem.memory_test import client
ORG = "heliostics-dance"
if __name__ == "__main__":
    c = client()
    if sys.argv[1] == "save": print(c.call("save_memory", dict(title=sys.argv[2], content=sys.argv[3], tags=["dance", "lesson"], org=ORG, scope="repo", source_type="text")))
    else:
        h = c.call("recall", dict(query=sys.argv[2], org=ORG, topK=5, usePq=False, scope="repo", tags=[])); [print("-", x["text"]) for x in (h if isinstance(h, list) else [])]
    getattr(c, "close", lambda: None)()
