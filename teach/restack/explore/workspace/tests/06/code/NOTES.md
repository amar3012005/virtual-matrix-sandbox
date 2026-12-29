# Which step loses attempts

| step | lost | of | state |
|---|---|---|---|
| walk to correct my stand | 1 | 1 | skill now walks only when more than 9 cm wrong |
| hand from chest to above the upper shelf | 2 | 3 | new ladder with depth limit; worked once with a part (piston) |
| see part and frame, correct | 0 | 1 | circle fit, 1 mm residual (piston only) |
| lower and feel the shelf | 0 | 1 | shelf NOT felt 3 of 3 presses; part fell about 6 cm and stood by luck |
| let go, hand away | 0 | 1 | fine |

Never tried with a part: gear, shock, bracket. Filter never got above the shelf in my hand.
The final putdown.py has NOT been run as a whole: its pieces were tried by hand in attempt 4, the edits after it are only re-read.

# Attempts

1. Filter, number 5, by hand. Expected: old walk_up brings me to the place. I already stood 2 cm from it. The walk moved me from y -1.41 to -1.03 and the filter was gone (load 4.5 -> 0.1). Why it slipped during the walk I did not see. Change: no walk for small errors.
2. Same start, no walk. The old swing up from the chest lost it: load 4.5 -> 0.7, hand 15 cm from its aim, planned error 79 mm. At the start my hand is at y -1.68, z 0.89, fingers below the upper shelf; probably they hit it (not seen directly).
3. Same start. Grip 1.3, straight back to y -1.55, up to z 1.04: held (4.6). A second swing with 88 mm planned error flipped my arm (fingers heading -2.5): lost. Then empty-handed: posture() plans without moving. 15-30 cm ahead of my pelvis there is a zone at z 1.05-1.3 I cannot pass with the fingers forward (up to 127 mm error); with fingers turned in 1.1 it is free. 40 cm ahead everything is free, but the frame is then too far. Walking in with a raised arm: 126 s and still 15 cm off.
4. Piston, number 6. First ladder at y -1.71 caught under the shelf (z 1.04) and pushed me from y -1.45 to -1.33, load stayed 3.2. Second ladder not deeper than -1.60: hand at 1.33, load 3.1. Upright over the frame. Fit: part x 0.4405, old rule said 0.433. After correction part 0.503 -1.805, frame 0.501 -1.808. Three presses of 75 mm ended at hand z 1.24-1.25, contact would be near 1.23: no touch. Old rule raised my hand to 1.29 and opened. RIGHT, piston at 0.504 -1.785 by my own measurement.

# Changed after attempt 4, untested
press stroke 120 mm; if still no touch, lower first and then open; only sideways error decides about a new try; ladder repeats nearer to me when the hand stays low; after letting go I stop 10 cm beside the part.

# Next
Run the skill alone (first: does it run at all), read the touch lines, then filter and bracket.
