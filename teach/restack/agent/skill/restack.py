"""The whole job.  I look at both racks, then carry every part from the left rack to its number on the right rack.
A part that does not work out never stops me: I note why, go on with the next one and come back to it later."""
import math, traceback, numpy as np, see, grasp, putdown, find_all, floor
END = 585                                                                # seconds I have for the job
TRIP = 75                                                                # one part takes me about this long


def clock(bot): return bot.sense()["time"]


def order(bot, names):
    """what worked best before comes first"""
    def rate(n): L = [r["worked"] for r in bot.recall("job " + n)][-12:]; return -(sum(L) + 1) / (len(L) + 2)
    return sorted(names, key=rate)


def standing(bot, slot, name):
    """do I see it standing upright, in the middle of this frame?"""
    h = slot // 3; aim = [see.COLS[slot % 3], putdown.DEEP[h]]
    for cam in ("front", "down"):
        P, C = see.cloud(bot, bot.capture(cam, "check_%d" % (slot + 1)), (0, 480), (0, 640), 4)
        if not len(P): continue
        k = (np.hypot(P[:, 0] - aim[0], P[:, 1] - aim[1]) < .12) & (P[:, 2] > see.TOP[h] + .03) & (P[:, 2] < see.TOP[h] + .24)
        if k.sum() < 25: continue
        q = P[k]; tall = float(np.percentile(q[:, 2], 97)) - see.TOP[h]; side = float(.5 * (np.percentile(q[:, 0], 5) + np.percentile(q[:, 0], 95))) - aim[0] - (.022 if name == "bracket" else 0.)      # the bracket is lopsided
        bot.note("At number %d I see it %.0f cm tall, %.0f mm beside the middle" % (slot + 1, 100 * tall, 1000 * side)); return tall > .8 * floor.TALL[name] and abs(side) < .035
    return False


def one(bot, name):
    """one part, from the left rack to its number.  Returns (done, why)"""
    slot = bot.memory["goal"][name]; ok, how, *_ = grasp.pick(bot, name, tries=4)
    if not ok: return False, "gone from the shelf" if any("gone" in s or "not seen" in s for s in how) else "no hold: " + str(how[-1] if how else "")
    ok, how = putdown.put(bot, name, slot); grasp.pull_out(bot, -1); bot.grip(0, .3); bot.tuck()
    if not ok: return False, str(how[-1])
    return (True, "it stands at number %d" % (slot + 1)) if standing(bot, slot, name) else (False, "I let go, but it does not stand at number %d" % (slot + 1))


def main(bot):
    bot.tuck(); find_all.survey(bot); bot.bookmark("surveyed"); left = order(bot, [n for n in bot.memory["parts"] if n in bot.memory["goal"]]); bot.note("My order: " + ", ".join(left)); done, last = [], {}; lost = []
    for turn in range(3):
        for name in list(left):
            if clock(bot) > END - TRIP: bot.note("No time for another part"); break
            try: ok, why = one(bot, name)
            except RuntimeError: raise                                   # I fell, or the time is over
            except Exception as x:                                       # a mistake in my own code: note it, get into a safe pose, go on
                ok, why = False, "error in my own code: %r" % x; bot.remember("error", traceback.format_exc()[-300:], part=name); bot.grip(0, .3); bot.tuck()
            last[name] = why; bot.remember("job " + name, "The %s: %s." % (name, why), worked=ok); bot.note("%s: %s" % (name, why))
            if ok: done.append(name); left.remove(name)
            elif "gone" in why or "lost" in why or "does not stand" in why: lost.append(name); left.remove(name)      # it lies somewhere else now
        if not left: break
    for name in lost:                                                    # last of all: what fell down
        if clock(bot) > END - 150: break
        bot.note("Now I look on the floor for the %s" % name); ok, _ = floor.pick_up(bot, name, 2)
        if ok and putdown.put(bot, name, bot.memory["goal"][name])[0]: done.append(name)
    return "standing, as far as I can see: %s" % (", ".join(done) or "none"), {n: w for n, w in last.items() if n not in done}
