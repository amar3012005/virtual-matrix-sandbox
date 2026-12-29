import math, grasp


def trace(bot):
    """the real way: one turn, one walk to the other rack"""
    o = ["start %.1f" % grasp.held(bot)]; bot.turn(-math.pi / 2); o.append("turned %.1f" % grasp.held(bot)); w = bot.where()
    for y in (.3, -.5, -1.1): bot.walk(w["x"], y, -math.pi / 2); o.append("y %.1f: %.1f" % (y, grasp.held(bot)))
    bot.wait(3); return ", ".join(o + ["after 3 s more %.1f" % grasp.held(bot)])
