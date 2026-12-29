import grasp, putdown


def main(bot):
    ok, how, *_ = grasp.pick(bot, "filter"); return putdown.put(bot, "filter", bot.memory["goal"]["filter"]) if ok else ("not picked", how)
