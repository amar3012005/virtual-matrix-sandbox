"""Passive G1 log recorder. SUBSCRIBES ONLY: it never publishes a command, so it cannot move the robot.

    pip install unitree_sdk2py        # github.com/unitreerobotics/unitree_sdk2_python
    python teach/g1_log.py --iface eth0 --secs 60 --tag stand_still

Run on a laptop on the robot's wired network (192.168.123.x), or on the robot's PC2.
Writes teach/out/g1_logs/<tag>.npz.  NOT TESTED against hardware (no robot here); the field names
follow unitree_hg LowState_ (G1): imu_state.{quaternion wxyz, gyroscope, accelerometer},
motor_state[i].{q, dq, tau_est}, tick (ms).
"""
import argparse, os, time, threading
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--secs", type=float, default=60)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--topic", default="rt/lowstate")
    a = ap.parse_args()

    from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelFactoryInitialize
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    rows, lock = [], threading.Lock()

    def cb(m):
        t = time.perf_counter_ns()
        ms = m.motor_state
        n = min(len(ms), 29)
        with lock:
            rows.append((t, m.tick, list(m.imu_state.quaternion), list(m.imu_state.gyroscope),
                         list(m.imu_state.accelerometer), [ms[i].q for i in range(n)],
                         [ms[i].dq for i in range(n)], [ms[i].tau_est for i in range(n)]))

    ChannelFactoryInitialize(0, a.iface)
    sub = ChannelSubscriber(a.topic, LowState_)
    sub.Init(cb, 10)
    print(f"recording {a.secs}s from {a.topic} on {a.iface} ...")
    time.sleep(a.secs)
    with lock:
        r = list(rows)
    os.makedirs("teach/out/g1_logs", exist_ok=True)
    out = f"teach/out/g1_logs/{a.tag}.npz"
    np.savez(out, t_host=np.array([x[0] for x in r]) * 1e-9, tick=np.array([x[1] for x in r]),
             quat=np.array([x[2] for x in r]), gyro=np.array([x[3] for x in r]),
             acc=np.array([x[4] for x in r]), q=np.array([x[5] for x in r]),
             dq=np.array([x[6] for x in r]), tau=np.array([x[7] for x in r]))
    print(f"{len(r)} samples -> {out}")


if __name__ == "__main__":
    main()
