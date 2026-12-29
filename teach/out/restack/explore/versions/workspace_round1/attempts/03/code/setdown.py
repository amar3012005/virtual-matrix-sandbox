"""My set-down skill.  The part is in my hand and I stand at the rack."""
import putdown


def main(bot): return putdown.put(bot, bot.memory["part"], bot.memory["slot"])
