"""Thin wrapper round the RAX agent's unmodified pick-up code (pick.py, motion.py, perception.py; hashes in SNAPSHOT.txt).
It only sets the starting grip.  grip.json in the run folder holds constants for sweeps."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2; cv2.setNumThreads(1)      # many trials run side by side
import pick


def main(ctx):
    if os.path.exists("grip.json"):
        for k, v in json.load(open("grip.json")).items(): setattr(pick, k, v)
    return pick.main(ctx)
