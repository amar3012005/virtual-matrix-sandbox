import numpy as np


def main(bot):
    bot.capture("down", "slip_down"); bot.capture("front", "slip_front"); z = bot.sense(); return "foot", np.round(bot.memory["foot"], 3).tolist(), "hand", np.round(z["hand"], 3).tolist(), "heading", round(z["fingers_heading"], 2), z["finger_angles"]
