import numpy as np, see


def main(bot):
    """filter only (red is easy to see): where is it now, where did I think it was, where is my hand"""
    d = bot.memory["parts"]["filter"]; out = []
    for cam in ("down", "front"):
        s = bot.capture(cam, "eye_" + cam); h = bot.sense(); P, C = see.cloud(bot, s, (0, 480), (0, 640), 3); r, g, b = C.T; k = (r > .4) & (r > 2 * g) & (r > 2 * b)
        if k.sum() < 15: out.append((cam, "not seen")); continue
        Q = P[k]; out.append((cam, "part x %.3f..%.3f front y %.3f z %.3f..%.3f" % (*np.percentile(Q[:, 0], [3, 97]), np.percentile(Q[:, 1], 5), *np.percentile(Q[:, 2], [3, 97])), "hand", np.round(h["hand"], 3).tolist(), "heading %.2f" % h["heading"]))
    return "thought", np.round(bot.memory["foot"], 3).tolist() if "foot" in bot.memory else None, "survey", np.round(d["foot"], 3).tolist(), out
