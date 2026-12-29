# Score of every test (right of 4 rooms each)

| test | low: filter piston gear shock bracket | top: filter piston gear shock bracket | sum |
|---|---|---|---|
| 1 old version | 1 3 3 3 4 | 4 4 4 2 4 | 32/40 |
| 2 first rewrite (low only) | 2 3 2 1 1 | - | 9/20 |
| 3 | 3 3 4 4 4 | 4 4 3 4 3 | 36/40 |
| 4 typing mistake, crashed at the touch in every room | 0 | 0 | 0/40 |
| 5 | 3 3 4 2 3 | 4 4 3 4 3 | 33/40 |
| 6 | 2 3 4 4 3 | 4 4 4 3 3 | 34/40 |
| **7 = the code in skill/** | 3 3 4 3 4 | 4 4 4 4 3 | **36/40** |
| 8 | 3 3 4 3 4 | 4 4 4 4 3 | 36/40 |
| 9 | 4 3 4 2 4 | 4 4 4 4 3 | 36/40 |

Tests 3, 7, 8, 9 are a tie. The practice rooms are the same in every test, and my table REL was measured in them, so strange rooms may score lower.

# Causes and changes
1. Test 1: too many looks above the frame (up to 8 s upright): gear slid from 121 to 159 mm under my hand, and I pressed a part that already stood. While opening, my hand moved up to 5 cm and pushed (shock over, 38 mm).
2. Test 2 (nudge and close_at instead of reach and grip): nudge ended 3 to 5 cm off on average. Lower shelf, hand aimed deeper than y -1.76: it climbs about 10 cm, 13 times. The black inside of the rim (z .79) was taken for the foot. Back to reach/grip, limit y -1.745, only pixels 22 mm above the shelf.
3. Test 3: table REL (hand minus part, per part and shelf) as a start value; opening in 0.7 s instead of 1.8 s.
4. Test 5: force 4 N instead of 6 N: parts stood on one edge and fell (low filter, 2 shocks, bracket). Aim 7 mm deeper: helps, kept.
5. Test 6: second press with a looser grip: parts end up to 27 mm off. Dropped. 6 N again.
6. Test 7: my eyes count 80 % (before 60 %, at most 12 mm); a look at the touch, once more up and down if the part is over 19 mm off (8 rooms used it, 7 ended right).
7. Test 8: opening in one go (0.45 s): filter still held with load 1.0 when I left, fell off the shelf. Not kept.
8. Test 9: wait until each finger reads under 0.3 before leaving (filter 4/4). But the added rule "fingers still touch: go deeper" fired on the sum of four noisy readings (0.02 to 0.07 each) and my thumb dragged two shocks away. Not kept.

# Still failing
- low_piston_1, every test: the rod is threaded between index and middle finger, foot 60 deg to the side. It does not fall out of my open hand (attempts 3, 4). The pick-up has to prevent this.
- top_bracket_1, right only in test 1: held low (hand 58 mm above the foot, others about 70). During opening the index finger presses with load 1.0 and it tips. Slow, quick, and hand up first (test 8) did not help.
- low filter / low shock: about one of four tips or is dragged when the hand opens or leaves; my hand sinks up to 3 cm then.

# Next, NOT tested
Test 7 code + only the "wait until every finger reads under 0.3" from test 9 + keep a part whose foot is not seen in the first two looks (tests 8, 9: fired only for the threaded piston).
