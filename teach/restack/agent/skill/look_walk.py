import grasp, putdown, see


def main(bot):
    slot = bot.memory["goal"]["piston"]; h = slot // 3; a = [see.COLS[slot % 3], putdown.DEEP[h], 0]; off, w = grasp.walk_up(bot, a, h, putdown.RIGHT, -1); x, y = a[0] + grasp.ASIDE[h], a[1] + grasp.AHEAD[h]
    return "slot %d: sideways %.0f mm, short of the rack %.0f mm, heading off %.2f" % (slot + 1, 1000 * (w["x"] - x), 1000 * (w["y"] - y), w["heading"] - putdown.RIGHT)
