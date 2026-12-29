"""Practice: drop, find, bend and one grip only, to keep the moment above the part."""
import look_pickup, floor


def main(bot):
    first = floor.grab
    def once(*a): first(*a); raise RuntimeError("enough")
    floor.grab = once
    try: return look_pickup.main(bot)
    finally: floor.grab = first
