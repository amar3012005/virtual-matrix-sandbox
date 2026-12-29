import numpy as np, see, grasp
LEFT = grasp.LEFT


def red(bot, tag):
    o = []
    for cam in ("down", "front"):
        s = bot.capture(cam, tag + "_" + cam); P, C = see.cloud(bot, s, (0, 480), (0, 640), 2); r, g, b = C.T; Q = P[(r > .35) & (r > 2 * g) & (r > 2 * b)]
        if len(Q) > 60: o.append("%s x %.3f y %.3f" % (cam, .5 * sum(np.percentile(Q[:, 0], [3, 97])), np.percentile(Q[:, 1], 4) + .037))
    return o


def main(bot):
    f = np.array(bot.memory["foot"]); d = bot.memory["parts"]["filter"]; out = ["before", red(bot, "b0"), "I aim at", np.round(f, 3).tolist(), "second look", np.round(grasp.look_again(bot, "filter", d, f) or [0], 3).tolist()]
    g = f + [0, 0, .066]; bot.reach(g + [.075, 0, .005], LEFT, .6, tol=.015, extra=.6); out += ["near", red(bot, "b1")]
    bot.reach(g, LEFT, 1., tol=.008); out += ["at it", red(bot, "b2"), "hand", bot.sense()["hand"]]; bot.grip(1.1); out += ["closed", red(bot, "b3")]; return out
