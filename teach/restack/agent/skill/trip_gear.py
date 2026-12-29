import grasp, putdown


def main(bot):
    ok, how, *_ = grasp.pick(bot, "gear"); return putdown.put(bot, "gear", bot.memory["goal"]["gear"]) if ok else ("not picked", how)
