"""Run code/pick_ball/controller.py on the CURRENT live episode (start one first)."""
import os, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R, os.path.join(R, "code", "pick_ball")]
import rob
from api.runtime import Context
from controller import main
with Context() as ctx: print(main(ctx))
