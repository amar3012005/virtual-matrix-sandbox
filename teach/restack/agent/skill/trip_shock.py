import grasp, putdown


def main(bot):
    ok, how, *_ = grasp.pick(bot, "shock"); return putdown.put(bot, "shock", bot.memory["goal"]["shock"]) if ok else ("not picked", how)
