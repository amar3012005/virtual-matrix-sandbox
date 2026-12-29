import numpy as np, see


def main(bot):
    out = []
    for cam in ("down", "front"):
        s = bot.capture(cam, "g_" + cam); P, C = see.cloud(bot, s, (0, 480), (0, 640), 2); r, g, b = C.T; k = (r > .35) & (r > 2 * g) & (r > 2 * b); Q = P[k]
        if len(Q) > 20: out.append((cam, "red x %.3f..%.3f y from %.3f" % (*np.percentile(Q[:, 0], [3, 97]), np.percentile(Q[:, 1], 5))))
    z = bot.sense(); return "hand", np.round(z["hand"], 3).tolist(), "foot", np.round(bot.memory["foot"], 3).tolist(), "loads", z["finger_loads"], "angles", z["finger_angles"], "tilt", round(z["palm_tilt_deg"]), out
