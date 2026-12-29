import see, numpy as np, cv2


def main(bot):
    s = bot.capture("front", "plates"); P, sh = see.pictures(bot, s); return [sh, [np.nan_to_num(p, nan=-1).round(2).tolist() for p in P]]
