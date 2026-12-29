import grasp, putdown


def main(bot):
    ok, how, *_ = grasp.pick(bot, "bracket"); return putdown.put(bot, "bracket", bot.memory["goal"]["bracket"]) if ok else ("not picked", how)
