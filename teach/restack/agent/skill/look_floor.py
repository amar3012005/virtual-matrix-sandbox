"""Practice: I let the part go in the middle of the room, step back and look at the floor, then bend and look again."""
import math, numpy as np, see


def main(bot):
    n = bot.memory["held"]["name"]; bot.turn(0, hold=True); r = bot.walk(.3, .3, 0, hold=True); bot.grip(0, .8); bot.wait(1.); a = bot.capture("down", "floor_down_" + n); b = bot.capture("front", "floor_front_" + n); bot.bookmark("dropped_" + n)
    z = bot.bend(); c = bot.capture("front", "bent_front_" + n); w = bot.where(); c2 = math.cos(w["heading"]); s2 = math.sin(w["heading"]); P = [w["x"] + .32 * c2 + .15 * s2, w["y"] + .32 * s2 - .15 * c2, .05]; e = bot.reach_low(P, w["heading"], 1.5); d = bot.capture("front", "bent_reach_" + n); u = bot.rise(); return r["lost"], z, e, u, bot.sense()["lean_deg"]
