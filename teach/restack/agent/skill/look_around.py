import math


def main(bot):
    bot.note("I am at the start. Hand to my chest, then I look at both walls"); w0 = bot.where(); bot.tuck()
    bot.turn(math.pi / 2); a = bot.capture("front", "left_wall"); bot.bookmark("saw_left")
    bot.turn(-math.pi / 2); b = bot.capture("front", "right_wall"); bot.bookmark("saw_both"); return w0, bot.where(), a["file"], b["file"]
