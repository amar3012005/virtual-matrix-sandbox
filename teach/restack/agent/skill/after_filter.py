def main(bot):
    a = bot.capture("down", "grip_down_filter"); b = bot.capture("front", "grip_front_filter"); return bot.memory["foot"], bot.sense()["hand"], bot.sense()["fingers_heading"], bot.sense()["palm_tilt_deg"]
