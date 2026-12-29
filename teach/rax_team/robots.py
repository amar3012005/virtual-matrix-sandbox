"""Three robots side by side for a team of coding agents.  The single agent had one robot with 30 practice episodes and 30 rehearsals; the team gets the SAME 30 + 30 layouts, 10 + 10 per robot.
    python -m teach.rax_team.robots <socket prefix> <workspace>      one process per robot, sockets <prefix>1.sock .. 3.sock"""
import os, sys, socket
from multiprocessing import Process


def robot(k, pre, ws):
    from teach.rax_pick.tools import Tools, serve
    T = Tools(os.path.join(ws, "frames", "robot%d" % k), episodes=10, rehearsals=10, seed0=1000 + 10 * (k - 1)); p = "%s%d.sock" % (pre, k)
    if os.path.exists(p): os.unlink(p)
    s = socket.socket(socket.AF_UNIX); s.bind(p); s.listen(4); print("ready", p, flush=True)
    while True:
        c, _ = s.accept()
        try: serve(T, c.makefile("r"), c.makefile("w"))
        except OSError: pass
        finally: c.close()


if __name__ == "__main__":
    P = [Process(target=robot, args=(k, sys.argv[1], os.path.abspath(sys.argv[2]))) for k in (1, 2, 3)]
    [p.start() for p in P]; [p.join() for p in P]
