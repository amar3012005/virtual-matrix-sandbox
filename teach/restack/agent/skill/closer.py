import math, numpy as np, cv2


def main(bot):
    bot.note("I step closer to the parts and look"); bot.tuck(); bot.turn(math.pi / 2); bot.walk(0, .45, math.pi / 2); a = bot.capture("front", "near_left"); bot.bookmark("near_left")
    bot.note("Now the numbers"); bot.turn(-math.pi / 2); bot.walk(0, -.35, -math.pi / 2); b = bot.capture("front", "near_right"); bot.bookmark("near_right"); return bot.where()
