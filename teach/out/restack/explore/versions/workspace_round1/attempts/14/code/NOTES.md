# Which step loses attempts (8 attempts, 1 RIGHT)

| step | lost | state |
|---|---|---|
| walking with the part | 1 (no. 1); no. 7 out of reach because of it | never walk: 3 cm took 80 s and ended 7 cm worse |
| hand from chest to above the shelf | 2 (no. 2, 3) | held in all 4 tries since (piston, gear twice, shock) |
| body pushed back during the climb | contributed to no. 5, 6 | climb 13 cm ahead instead of 24: body ended at y -1.39 instead of -1.35 (no. 8) |
| seeing how low the foot is | 2 (no. 5, 8) | hanging depth measured for 3 parts; rim pixels excluded, UNTESTED |
| placing within 3 cm | 1 (no. 6) | correct once more after touching down, UNTESTED with success |
| feeling the shelf | 1 (no. 8) | hand must lag AND be steady AND be at the right height, UNTESTED |

Never tried: bracket. Filter never got above the shelf. Their hanging depth is a guess.
upper.py does the upper shelf. It ran through once as a whole (no. 8, NOT RIGHT); the three corrections after that have not been run.

# Hanging depth of the foot under my hand (remembered -> measured)
piston 90 -> 106 mm, gear 105 -> 127, shock 75 -> 123. Upright the gear slid from 127 to 173 mm in 10 s; the shock did not slide.

# Attempts
1. Filter. Walk to correct 2 cm took me 38 cm back, filter gone.
2. Same start. Swing up lost it, load 4.5 -> 0.7.
3. Same start. Pull back held, second swing (planned error 88 mm) flipped my arm. Mapped with posture(): near my chest I can only rise with the fingers turned far inwards.
4. Piston, RIGHT, partly luck: fell about 6 cm because three presses never touched.
5. Gear, run alone. Climb fine. Gear hung lower than I thought, probably brushed the shelf, slid, lost.
6. Gear, same start, by hand. press() once pushed my hand 38 mm UP. Contact found by lag: commands 55 mm down, hand height steady within 6 mm. Stood 38 mm too near me by circle fit; judge: not right. The fit can be trusted. My body stood at -1.35, too far to correct.
7. Shock, by hand. Two walks (81 s, 125 s) left me further away. Close climb tested with the shock in my hand.
8. Shock, run alone, same start. Climb and stand good. Rim pixels (z 1.134) taken for the foot, real foot at 1.21; an upswing of my hand taken for contact; opened with the foot about 9 cm above the shelf.

# Next
Run alone and read "hangs" and "stands" in the story; then filter and bracket. Then calm the hand: hanging free it swings 3 to 4 cm.
