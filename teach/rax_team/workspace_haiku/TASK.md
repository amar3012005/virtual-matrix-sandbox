# Task: pick up the ball

A Unitree G1 humanoid with two three-finger Dex3 hands stands in front of a table. One ball lies on the table.
Pick the ball up with either hand and hold it.

**Success:** the bottom of the ball is at least 10 cm above the table top, and the ball touches only the robot's hand, for 2 seconds without a break, while the robot stays standing.
The episode lasts at most 60 s of robot time (3000 control ticks). A fall ends it.

**What changes between layouts:** table height, table distance, ball position (left or right of the robot, nearer or farther) and ball colour. The ball is a rigid ball about the size of a tennis ball.
You are not told where the ball or the table is: find them with the head camera.

**Deliverable:** `code/pick_ball/controller.py` with `main(ctx)`. It is judged alone, unattended, on layouts you have never seen; the score is the share of layouts where it succeeds.
