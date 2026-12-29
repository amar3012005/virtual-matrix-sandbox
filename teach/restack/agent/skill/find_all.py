import math, see
from plate_pictures import PICTURES


def survey(bot):
    """from the middle: look left, look right; what is where and what goes where"""
    bot.go(0, .45, math.pi / 2); parts, facts = see.parts(bot, bot.capture("front", "survey_left")); bot.note("parts: " + ", ".join("%s %s" % (n, "low" if d["shelf"] == 0 else "high") + " %d" % (d["column"] + 1) for n, d in parts.items()))
    bot.go(0, -.35, -math.pi / 2); margin = 0
    for again in range(4):
        P, shift = see.pictures(bot, bot.capture("front", "survey_right")); goal, margin = see.read(P, PICTURES)
        if margin > .04: break
        bot.note("I am not sure about the numbers (clear by %.2f, shift %s), I look again" % (margin, shift)); bot.turn(-math.pi / 2)
    bot.note("numbers: " + ", ".join("%d %s" % (i + 1, n) for n, i in sorted(goal.items(), key=lambda x: x[1])) + " (clear by %.2f)" % margin)
    bot.memory.update(parts=parts, goal=goal); return parts, goal, margin, facts


def main(bot):
    bot.tuck(); parts, goal, margin, facts = survey(bot); bot.bookmark("surveyed"); return {n: (d["column"] + 3 * d["shelf"], [round(v, 3) for v in d["foot"][:2]]) for n, d in parts.items()}, goal, round(margin, 2), len(facts)
