"""My set-down skill.  The part is in my hand and I stand at the rack."""
import putdown, upper


def main(bot): return (upper if bot.memory["slot"] >= 3 else putdown).put(bot, bot.memory["part"], bot.memory["slot"])
