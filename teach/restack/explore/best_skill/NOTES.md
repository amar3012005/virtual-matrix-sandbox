# Score of every test (right of 4 rooms each)

| test | low: filter piston gear shock bracket | top: filter piston gear shock bracket | sum |
|---|---|---|---|
| 1 old version | 1 3 3 3 4 | 4 4 4 2 4 | 32/40 |
| 2 first rewrite (low only) | 2 3 2 1 1 | - | 9/20 |
| 3 | 3 3 4 4 4 | 4 4 3 4 3 | 36/40 |
| 4 typing mistake, crashed at the touch in every room | 0 | 0 | 0/40 |
| 5 | 3 3 4 2 3 | 4 4 3 4 3 | 33/40 |
| 6 | 2 3 4 4 3 | 4 4 4 3 3 | 34/40 |
| 7 | 3 3 4 3 4 | 4 4 4 4 3 | 36/40 |
| 8 | 3 3 4 3 4 | 4 4 4 4 3 | 36/40 |
| 9 | 4 3 4 2 4 | 4 4 4 4 3 | 36/40 |
| **10 = the code in skill/** (body repairs: upright, let_go, nudge) | 4 3 4 3 4 | 4 4 4 4 3 | **37/40** |
| 11 touch rule, new stand, lean from 2.5 deg, closing again | 4 2 3 2 4 | 2 4 3 1 2 | 27/40 |
| 12 lean only from 8 deg, no closing again | 4 3 3 4 4 | 3 4 4 2 2 | 33/40 |
| 13 last upright back, lean only on the lower shelf | 4 2 3 4 4 | 2 4 4 3 3 | 33/40 |

Tests 3, 7, 8, 9, 10 lie within one room of each other, that is no real difference. The same room can also end differently in two tests, because my walk differs. The practice rooms are the same in every test, and my table REL was measured in them, so strange rooms may score lower.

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

# Second round (tests 10 to 13, code of each in tests/NN/code)
The code in skill/ (test 10) still opens after the second press, whatever it felt. The rule "never open without a real touch" is only in tests/11 to 13. In test 10 every press did report a touch.
1. Measuring the lean works: one axis through rings of constant radius (round parts), flat faces (bracket), miss about 1 mm. By hand it worked twice: shock 6 deg and bracket 9 deg, both RIGHT (attempts 6, 7).
2. In the tests, lower shelf, more than 8 deg: 10 of 10 filters and shocks where I leaned against it stood right (tests 12, 13). One gear and one piston did not. Upper shelf, test 12: filter and piston right, shock fell.
3. Closing the hand again on a part that leans after opening tips it (test 11: two shocks, bracket; filters survived). Dropped.
4. In tests 11 and 12 I skipped the last upright before opening when the lean was small: my mistake, back in test 13, score the same.
5. New stand: test 12 dropped the bracket on the way back (hand still stretched out). Test 13: hand back first, then tuck, then walk: right, 90 s. A fresh posture did not stop the drift above the frame (13 cm).
6. Out along the fingers when the part comes along: fired 3 times in test 13 and once in 12: two right, two stood 32 and 37 mm off.

# Still failing
- low_piston_1: rod threaded between two fingers, 60 deg. Turning the hand moved it from 63 to about 42 deg, pushing its foot on the shelf made it worse (75 deg), open it stays on the finger (attempt 8). The pick-up must prevent it. Tests 11 to 13 keep it in the hand instead of throwing it.
- top_bracket_1: right only in test 1. Its lean cannot be measured at the touch (too few flat points).
- Test 13: top filters are 3 to 18 mm off at the touch, and opening moves them another 20 to 25 mm (+x, -y). The opening does it, not the press.
- low_gear_3 in tests 11 to 13: the hand leans 12 deg after the press; turning it upright drags the gear to 30 mm off.

# Next, NOT tested
Test 10 code + touch rule + leaning only for filter and shock on the lower shelf (lean.py and straighten from tests/13/code). No other change.

# After round two (checked by the trainer)
- Rule added: without a touch I do not open; up to four presses.
- Rule added, lower shelf: I step up again when I stand more than 45 mm too far back. Cause: with a stretched arm the press dragged the bracket 4 cm onto the rim (2 of 5 rooms, both right afterwards).
- Exam, 60 rooms never used before: 52 right (low 25/30, top 27/30); the version before it 48 in the same rooms.

# Filter grip (checked by the trainer)
- My hand swung 3-4 cm past the filter, pushed it away, came back and closed beside it. I move in calmly now (`nudge(calm=True)`, `squeeze`), and I do not close when my hand is more than 2 cm off.
- A high finger load does not mean a good hold: held by the fingertips it reads as much. Good means both fingers and the thumb loaded and the thumb bent (`feels`).
- I see a round part best by fitting a circle of its known size. While I carry the filter I tilt it 4 degrees, then it does not creep.
- 30 unused rooms, grip to set-down: 24 right (old grip 21), picked up 30 (old 27).
