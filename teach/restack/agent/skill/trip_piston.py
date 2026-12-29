import grasp, putdown


def main(bot):
    ok, how, *_ = grasp.pick(bot, "piston"); return putdown.put(bot, "piston", bot.memory["goal"]["piston"]) if ok else ("not picked", how)
