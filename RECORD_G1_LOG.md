# Recording a G1 sensor log (recipe)

Goal: replace the sensor numbers I assumed (gyro 0.003, bias 0.02, encoder 0.002 rad, latency 10 ms) with
measured ones, then re-run `robust_bench.py` / `robust_handoff.py` with them.

Two tools: `teach/g1_log.py` (records, subscribe-only) and `teach/fit_sensors.py` (analyses).
The analyzer is tested on synthetic data only. The recorder is untested on hardware.

## Setup (10 min)
1. Laptop on the robot's wired network, static IP `192.168.123.99/24`. Find the interface name (`ifconfig`).
2. `pip install unitree_sdk2py` (github.com/unitreerobotics/unitree_sdk2_python); check you can run its
   `example/g1/` low-state example first. If that works, `g1_log.py` will.
3. Keep the e-stop in hand. The robot stays in its normal Unitree mode for logs A and B.

## Log A: noise and bias (passive, zero risk)
Robot hung on the gantry, or lying supported, motors in damping, nothing touching it. 60 s.
```bash
python teach/g1_log.py --iface <iface> --secs 60 --tag A_still
python teach/fit_sensors.py teach/out/g1_logs/A_still.npz
```
Gives: rate and jitter, dropped packets, gyro bias and noise, accelerometer noise and scale
(`acc_norm_mean` should be about 9.81), encoder position and velocity noise.
Do it twice, once cold at power-on and once after 20 min of use. The difference is the bias drift.

## Log B: standing with the built-in controller (passive)
Robot standing on its own in Unitree's default balance mode, nobody touching it. 60 s, tag `B_stand`.
Then 60 s of walking with the remote, tag `B_walk`. This shows the real noise during contact impacts.
Check that the accelerometer spikes at foot strike look like the sim (about 3 to 5 g).

## Log C: command-to-state latency (the number that matters most)
This is the only step that sends commands, so do it **on the gantry with feet off the ground**, using Unitree's
low-level example (`example/g1/low_level/g1_low_level_example.py`) with low gains.
Move ONE joint (left ankle pitch is safest) in a 1 Hz, 0.2 rad sine. Record the command in a `cmd_q`
array (same length as `q`) alongside the state, using a copy of `g1_log.py` that also stores what you publish.
```bash
python teach/fit_sensors.py A_still.npz --cmd-lag C_excite.npz
```
The result is command to encoder lag, which includes the PD and the motor, so it is an upper bound on pure sensing delay.
If it is well above 25 ms, the specialist as it stands will not work on the real robot.

## What I do with it
1. Put the measured numbers into `Sensors` in `teach/robust.py` (noise, bias, latency in 5 ms samples).
2. Re-run `robust_bench.py` and `robust_handoff.py` with those numbers.
3. Report which settings still hold, and whether the specialist's delay margin is enough.

## Known gaps
- The G1 has no foot force sensors. My sim contact flag comes from force, so on hardware contact must be
  inferred from ankle torque (`tau_est`). Log B shows how well that works.
- Pelvis IMU only. Some units also publish a torso IMU on `rt/secondary_imu`. Say if yours does.
- Joint velocity `dq` on the G1 is a motor-driver estimate. Its noise and its lag are both measured by A and C.
