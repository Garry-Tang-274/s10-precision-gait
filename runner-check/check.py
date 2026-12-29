"""Offline SDK check using real ONNX and paired Windows C++ runners."""

import sys

sys.dont_write_bytecode = True
import argparse
import ctypes as ct
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
from build_check import BUILD, HERE, LIB, DLL, ROOT, POLICY, build, inputs, sha

if sys.platform != "win32":
    raise SystemExit("Use the Windows environment for this check.")
ENTRY = Path(os.environ.get("S10_ENTRY", ROOT / "entry")).resolve()
sys.path.insert(0, str(ENTRY))
import bench as b
import numpy as np


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def load_library():
    manifest_path = BUILD / "sources.json"
    meta = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if not LIB.exists() or meta.get("inputs") != inputs() or meta.get("library") != sha(LIB):
        build()
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    dll = ct.WinDLL(str(DLL))
    dll.OrtGetApiBase.argtypes = []
    dll.OrtGetApiBase.restype = ct.c_void_p
    lib = ct.CDLL(str(LIB))
    ptr = ct.c_void_p
    arr = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
    for name, rv, args in (
        ("runner_error", ct.c_char_p, []),
        ("runner_api_version", ct.c_int, []),
        ("bind_runtime", ct.c_char_p, [ptr]),
        ("open_runner", ptr, [ct.c_int, ct.c_char_p]),
        ("close_runner", None, [ptr]),
        ("reset_runner", None, [ptr]),
        ("runner_decimation", ct.c_int, [ptr]),
        ("step_runner", ct.c_int, [ptr, arr, arr]),
    ):
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = rv
    lib._runtime = dll
    ver = lib.bind_runtime(dll.OrtGetApiBase())
    require(ver, "ONNX Runtime DLL does not provide the SDK's C ABI")
    meta["ort_dll_version"] = ver.decode()
    meta["ort_c_api"] = lib.runner_api_version()
    return lib, meta


class Runner:
    def __init__(self, lib, candidate):
        self.lib = lib
        self.ptr = lib.open_runner(int(candidate), str(POLICY).encode("utf-8"))
        if not self.ptr:
            raise RuntimeError(lib.runner_error().decode(errors="replace"))
        self.count = 0
        require(lib.runner_decimation(self.ptr) == 4, "unexpected decimation")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.lib.close_runner(self.ptr)
        self.ptr = None

    def reset(self):
        self.lib.reset_runner(self.ptr)
        self.count = 0

    def step(self, x):
        require(x.shape == (41,) and np.isfinite(x).all(), "bad observation")
        out = np.empty(80, np.float32)
        n = self.lib.step_runner(self.ptr, x, out)
        if n < 0:
            raise RuntimeError(self.lib.runner_error().decode(errors="replace"))
        self.count += 1
        require(n == self.count, "runner count mismatch")
        return out.reshape(5, 16)


AXES = ("x", "y", "yaw")
SCALE = np.array([1.5, 0.5, 0.6])
COMMANDS = {k: np.eye(3)[i] * 0.05 for i, k in enumerate(AXES)}


def spot_check(stock, candidate):
    # Deterministic nonzero angles, joint offsets and rates. The original
    # policy is replayed independently with a direct 57-float ONNX input.
    model = b.session(POLICY)
    high = np.array([0.55, 0, 0])
    cases = {**COMMANDS, "forward_high": high, "idle": np.zeros(3)}
    report = {}
    for key, cmd in cases.items():
        stock.reset()
        candidate.reset()
        x = np.zeros(41, dtype=np.float32)
        x[:6] = [0.012, -0.024, 0.31, 0.06, -0.03, 0.011]
        x[6:22] = b.Q0 + np.linspace(-0.018, 0.023, 16)
        x[22:38] = np.linspace(-0.1, 0.17, 16)
        x[38:] = cmd / SCALE
        roll, pitch = map(float, x[:2])
        obs = np.empty(57, dtype=np.float32)
        obs[:3] = x[3:6] * 0.25
        obs[3:6] = [
            math.sin(pitch),
            -math.sin(roll) * math.cos(pitch),
            -math.cos(roll) * math.cos(pitch),
        ]
        obs[6:9] = cmd
        obs[9:25] = (x[6:22] - np.float32(b.Q0))[b.P]
        obs[21:25] = 0.0
        obs[25:41] = x[22:38][b.P] * 0.05
        obs[41:57] = 0.0
        max_diff = np.zeros(4)
        changed = 0
        for frame in range(181):
            a = stock.step(x)
            c = candidate.step(x)
            require(np.array_equal(a[:2], c[:2]), "candidate modified PD gains")
            require(not a[4].any() and not c[4].any(), "nonzero feed-forward")
            equal = np.array_equal(a, c)
            if frame < 150 or key not in AXES:
                require(equal, f"unexpected active candidate at {key} frame {frame}")
            changed += int(not equal)
            action = model.run(["actions"], {"obs": obs[None]})[0][0]
            obs[41:] = action
            ref = np.array(b.target(action, frame))
            max_diff = np.maximum(max_diff, np.abs(a[:4] - ref).max(axis=1))
        require(
            np.all(max_diff < [2.0e-5, 1.0e-6, 2.0e-4, 3.0e-3]), f"{key} stock/ONNX mismatch {max_diff}"
        )
        if key in AXES:
            require(changed > 0, f"candidate did not activate at {key}")
        report[key] = {
            "frames": 181,
            "changed_frames": changed,
            "user_command": x[38:].tolist(),
            "command_si": cmd.tolist(),
            "max_abs_diff_stock_vs_python_kp_kd_q_dq": max_diff.tolist(),
        }
    return report


def rpy(q):
    w, x, y, z = q
    return np.array(
        [
            math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
            math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
        ]
    )


# Mirror the two published/received joint transforms, including ROS float32
# payload rounding. Only position and speed are needed by the SDK runner.
DIR = np.array([1, 1, -1, 1, 1, -1, 1, -1, -1, 1, -1, 1, -1, -1, 1, -1], np.float32)
DEG = np.array([-35, -145, 156, 0, 35, -145, 156, 0, -35, 145, -156, 0, 35, 145, -156, 0], np.float32)
SIM_OFFSET = DEG / 180.0 * np.pi
CPP_IN = DEG.astype(np.float64) / 180.0 * math.pi
CPP_OUT = (np.float32(DEG / 180).astype(np.float64) * math.pi).astype(np.float32)


def trajectory(runner, cmd, heading="normal"):
    # Use the complete original flat MJCF, including its visual meshes.
    m = b.mj.MjModel.from_xml_path(str(b.XML))
    m.opt.timestep = 0.001
    d = b.mj.MjData(m)
    b.prepare(m, d, b.World())
    runner.reset()
    x = np.zeros(41, np.float32)
    pose = np.empty((701, 6))
    pose[0, :3] = d.qpos[:3]
    pose[0, 3:] = rpy(d.qpos[3:7])
    effort = np.empty(700)
    peak = np.empty(700)
    start_time = d.time
    for frame in range(700):
        x[:3] = rpy(d.sensordata[:4])
        if heading == "frozen":
            x[2] = 0.0
        elif heading == "drift":
            x[2] += 0.01 * frame * 0.02
        x[3:6] = d.sensordata[7:10]
        x[6:22] = np.float32((d.qpos[7:23] - SIM_OFFSET) * DIR) * DIR + CPP_IN
        x[22:38] = np.float32(d.qvel[6:22] * DIR) * DIR
        x[38:41] = cmd / SCALE if 200 <= frame < 600 else 0.0
        kp, kd, pos, vel, ff = runner.step(x)
        require(not ff.any() and not kp[3::4].any(), "invalid torque or wheel mode")
        pos = ((pos - CPP_OUT) * DIR) * DIR + SIM_OFFSET
        vel = (vel * DIR) * DIR
        forces = np.empty((20, 16))
        for i in range(20):
            d.ctrl[:] = kp * (pos - d.qpos[7:23]) + kd * (vel - d.qvel[6:22])
            b.mj.mj_step(m, d)
            forces[i] = d.actuator_force
        pose[frame + 1, :3] = d.qpos[:3]
        pose[frame + 1, 3:] = rpy(d.qpos[3:7])
        effort[frame] = (forces**2).sum(axis=1).mean()
        peak[frame] = np.abs(forces).max()
    require(np.isfinite(pose).all() and abs(d.time - start_time - 14.0) < 1e-6, "diverged simulation")
    pose[:, 5] = np.unwrap(pose[:, 5])
    # Seconds 4-12 command, 6-12 steady, evaluated from true base pose.
    delta = np.diff(pose[300:601, :2], axis=0)
    yaw = (pose[300:600, 5] + pose[301:601, 5]) * 0.5
    vx = (delta[:, 0] * np.cos(yaw) + delta[:, 1] * np.sin(yaw)).sum() / 6
    vy = (delta[:, 1] * np.cos(yaw) - delta[:, 0] * np.sin(yaw)).sum() / 6
    wz = (pose[600, 5] - pose[300, 5]) / 6
    travel = pose[600, :2] - pose[200, :2]
    c, s = math.cos(pose[200, 5]), math.sin(pose[200, 5])
    turn = pose[600, 5] - pose[200, 5]
    return {
        "mean_x": vx,
        "mean_y": vy,
        "mean_yaw": wz,
        "x_m": c * travel[0] + s * travel[1],
        "y_m": c * travel[1] - s * travel[0],
        "turn_rad": turn,
        "yaw_error_deg": math.degrees(turn - 8 * cmd[2]),
        "max_abs_roll_pitch_deg": np.rad2deg(np.abs(pose[200:601, 3:5]).max(axis=0)).tolist(),
        "min_height_m": pose[200:601, 2].min(),
        "torque2": effort[200:600].mean(),
        "peak_torque": peak[200:600].max(),
    }


def closed_loop(stock, candidate, faults):
    report = {}
    for name, cmd in COMMANDS.items():
        report[name] = {}
        for label, runner in (("stock", stock), ("candidate", candidate)):
            row = trajectory(runner, cmd)
            report[name][label] = row
            print(
                f"{name:3s} {label:10s} vx {row['mean_x']:+.6f} vy {row['mean_y']:+.6f} "
                f"yaw {row['mean_yaw']:+.6f} yaw error {row['yaw_error_deg']:+.3f} deg",
                flush=True,
            )
        if faults and name in ("y", "yaw"):
            for fault in ("frozen", "drift"):
                row = trajectory(candidate, cmd, fault)
                report[name]["candidate_heading_" + fault] = row
                print(
                    f"{name:3s} {fault:10s} yaw {row['mean_yaw']:+.6f} "
                    f"yaw error {row['yaw_error_deg']:+.3f} deg",
                    flush=True,
                )
    return report


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Set S10_SDK, S10_PATCHED and S10_ENTRY to override source directories.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--smoke-only", action="store_true", help="Only run the five paired observation replays"
    )
    mode.add_argument(
        "--heading-faults", action="store_true", help="Also inject a frozen or drifting yaw angle"
    )
    opts = parser.parse_args()
    require(b.ORIGINAL.resolve() == POLICY.resolve(), "bench and C++ must use the same model")
    lib, meta = load_library()
    entry_gait = ENTRY / "s10_precision_gait.hpp"
    meta.update(
        {
            "platform": platform.system() + " " + platform.machine(),
            "python": platform.python_version(),
            "check_sha256": sha(HERE / "check.py"),
            "versions": {k: version(k) for k in ("ziglang", "onnxruntime", "numpy", "mujoco")},
            "bench_sha256": sha(ENTRY / "bench.py"),
            "robot_xml_sha256": sha(b.XML),
            "entry_gait_sha256": sha(entry_gait) if entry_gait.exists() else None,
            "entry_gait_matches_patched": sha(entry_gait) == meta["inputs"]["s10_precision_gait.hpp"]
            if entry_gait.exists()
            else None,
        }
    )
    print(
        "ONNX Runtime",
        meta["ort_dll_version"],
        "ABI",
        meta["ort_c_api"],
        "entry gait matches patched",
        meta["entry_gait_matches_patched"],
        flush=True,
    )
    with Runner(lib, False) as stock, Runner(lib, True) as candidate:
        meta["spot_checks"] = spot_check(stock, candidate)
        print("Paired 181-frame replay passed for", list(meta["spot_checks"]), flush=True)
        if not opts.smoke_only:
            meta["simulation"] = {
                "mode": "Offline C++ runners, original flat S10.xml, ideal synchronous timing, no ROS or hardware",
                "policy_hz": 50,
                "physics_hz": 1000,
                "warmup_s": 4,
                "command_s": 8,
                "settle_s": 2,
                "steady_interval_s": [6, 12],
                "linear_unit": "m/s",
                "angular_unit": "rad/s",
                "effort": "sum of per-joint mean squared actuator torque, not temperature",
                "heading_faults": "yaw angle fixed at 0 or +0.01 rad/s additive drift; measured gyro unchanged"
                if opts.heading_faults
                else None,
            }
            meta["closed_loop"] = closed_loop(stock, candidate, opts.heading_faults)
    require(
        inputs() == meta["inputs"]
        and sha(ENTRY / "bench.py") == meta["bench_sha256"]
        and sha(b.XML) == meta["robot_xml_sha256"]
        and sha(HERE / "check.py") == meta["check_sha256"],
        "Source changed, rerun",
    )
    out = HERE / (
        "smoke.json" if opts.smoke_only else "faults.json" if opts.heading_faults else "results.json"
    )
    out.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Wrote", out.name, flush=True)


if __name__ == "__main__":
    main()
