import see


def main(bot): return {k: tuple(round(x, 3) if isinstance(x, float) else x for x in v) for k, v in see.trays(bot, bot.capture("front", "trays")).items()}
