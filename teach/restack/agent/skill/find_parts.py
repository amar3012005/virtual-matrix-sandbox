import math, see


def main(bot):
    s = bot.capture("front", "find"); got, facts = see.parts(bot, s)
    for n, i, f in facts: bot.note("section %d: %s at %s, %s" % (i, n, [round(v, 3) for v in got[n]["foot"][:2]], f))
    bot.memory["parts"] = got; bot.bookmark("parts_known"); return len(facts), sorted(got)
