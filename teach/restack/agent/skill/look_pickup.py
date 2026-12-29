"""Practice: I let my part fall in the middle of the room, and then have to get it back."""
import floor


def main(bot):
    n = bot.memory["held"]["name"] if "held" in bot.memory else None
    if n is None: return "old bookmark"
    bot.turn(0); bot.walk(.3, .1, 0); bot.tuck(.8, roll=0.); bot.grip(0, .8); bot.wait(1.5); return floor.pick_up(bot, n)
