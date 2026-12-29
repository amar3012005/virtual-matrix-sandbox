"""Turn a G1 log (teach/g1_log.py) into the sensor numbers robust.Sensors uses.

    python teach/fit_sensors.py teach/out/g1_logs/stand_still.npz [--cmd-lag excite.npz]

Use a recording where the robot is held still (gantry or standing, no walking) for noise/bias.
Reports: rate and jitter, dropped packets, gyro noise and bias, accelerometer noise and scale error,
encoder position/velocity noise.  Latency needs a commanded excitation log (see RECORD_G1_LOG.md).
"""
import sys, json
import numpy as np


def fit(path, fs_target=200.0):
    d = np.load(path)
    tick, th = d["tick"].astype(float), d["t_host"]
    dt_tick = np.diff(tick) * 1e-3  # tick is ms
    dt_host = np.diff(th)
    fs = 1.0 / np.median(dt_host)
    out = dict(n=int(len(tick)), rate_hz=round(fs, 1),
               host_jitter_ms=round(float(np.std(dt_host) * 1e3), 3),
               host_gap_max_ms=round(float(dt_host.max() * 1e3), 2),
               dropped=int(np.sum(dt_tick > 1.5 * np.median(dt_tick))))
    # decimate to the sim's 200 Hz grid so noise is in the same units robust.Sensors uses
    k = max(1, int(round(fs / fs_target)))
    g, a, q, dq = (d[x][::k] for x in ("gyro", "acc", "q", "dq"))
    out["gyro_bias_rad_s"] = np.round(g.mean(0), 5).tolist()
    # white-noise std from first differences (immune to slow bias drift)
    wn = lambda x: np.std(np.diff(x, axis=0), axis=0) / np.sqrt(2)
    out["gyro_noise_rad_s"] = round(float(np.mean(wn(g))), 5)
    out["acc_noise_m_s2"] = round(float(np.mean(wn(a))), 5)
    out["acc_norm_mean"] = round(float(np.linalg.norm(a, axis=1).mean()), 4)  # 9.81 if scale is right
    # bias walk: std of 1 s block means of gyro, minus the white-noise share
    nb = int(fs_target)
    m = g[: len(g) // nb * nb].reshape(-1, nb, 3).mean(1)
    out["gyro_bias_wander_rad_s"] = round(float(np.mean(np.std(m, axis=0))), 5)
    # encoders: second difference kills the (slow) true motion of a held robot
    out["enc_pos_noise_rad"] = round(float(np.median(np.std(np.diff(q, 2, axis=0), axis=0) / np.sqrt(6))), 5)
    out["enc_vel_noise_rad_s"] = round(float(np.median(wn(dq))), 5)
    out["robust_Sensors_hint"] = dict(gyro_bias=float(np.abs(g.mean(0)).mean()),
                                      enc_q=out["enc_pos_noise_rad"], enc_dq=out["enc_vel_noise_rad_s"])
    return out


def lag_ms(path, joint, fs_target=200.0):
    """Command->state lag for one joint from an excitation log that also holds cmd_q (same length as q)."""
    d = np.load(path)
    c, y = d["cmd_q"][:, joint], d["q"][:, joint]
    c, y = c - c.mean(), y - y.mean()
    fs = 1.0 / np.median(np.diff(d["t_host"]))
    n = len(c)
    xc = np.correlate(y, c, "full")
    k = int(np.argmax(xc)) - (n - 1)
    return 1e3 * k / fs  # includes PD/plant delay, an upper bound on pure sensing delay


if __name__ == "__main__":
    r = fit(sys.argv[1])
    if "--cmd-lag" in sys.argv:
        r["cmd_to_state_lag_ms_joint"] = lag_ms(sys.argv[sys.argv.index("--cmd-lag") + 1], 0)
    print(json.dumps(r, indent=1))
