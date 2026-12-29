"""Paired deterministic tests. Run python native.py first. Never uses ROS or hardware."""

from bench import run, case, World, DEFAULT, ORIGINAL, XML, BASE
from native import Native, SO, check_build
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import json, csv, time, hashlib, argparse, platform
import mujoco as mj
import onnxruntime as ort


def commands():
    return {"x": (0.05, 0, 0), "y": (0, 0.05, 0), "yaw": (0, 0, 0.05)}


def plans(group):
    standard = commands()
    if group == "main":
        for name, c in standard.items():
            yield name, World(), case(c, 8, 4, 2), True
        for name, c in standard.items():
            yield "reverse_" + name, World(), case(tuple(-v for v in c), 8, 4, 2), True
        yield "idle", World(), case(DEFAULT, 8, 4, 2), False
    if group == "stress":
        variations = [
            ("drag_020", World(wheel_drag=0.20)),
            ("drag_040", World(wheel_drag=0.40)),
            ("load_1kg", World(payload=1.0)),
            ("load_2kg", World(payload=2.0)),
            ("com_minus", World(offset_y=-0.02)),
            ("com_plus", World(offset_y=0.02)),
            ("delay_10ms", World(delay=10)),
            ("friction_05", World(friction=0.5)),
            ("friction_14", World(friction=1.4)),
            ("drive_090", World(motor_scale=0.9)),
            ("drive_110", World(motor_scale=1.1)),
            ("gyro_noise", World(gyro_noise=0.02, gyro_offset=0.01)),
            ("sim_slope", World(slope=1.5)),
            ("slow_22ms", World(ctrl_ms=22)),
            ("fast_18ms", World(ctrl_ms=18)),
            ("mix", World(payload=0.5, wheel_drag=0.1, friction=0.65, delay=6, gyro_noise=0.01)),
        ]
        for cond, w in variations:
            for name, c in standard.items():
                yield cond + "_" + name, w, case(c, 7, 4, 1.2), False
    if group == "speed":
        for v in (0.015, 0.025, 0.04, 0.06, 0.075):
            for name, c in standard.items():
                yield (
                    "v%03d_" % (v * 1000) + name,
                    World(),
                    case(tuple(round(a * v / 0.05, 6) for a in c), 6, 4, 1.2),
                    False,
                )
        for name, c in [
            ("diagonal", (0.05, 0.05, 0)),
            ("curve", (0.05, 0.035, 0.05)),
            ("raw05_x", (0.075, 0, 0)),
            ("raw05_y", (0, 0.025, 0)),
            ("raw05_yaw", (0, 0, 0.03)),
        ]:
            yield name, World(), case(c, 7, 4, 1.2), False
    if group == "obstacles":
        for h in (0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12):
            yield "curb_%03d" % round(h * 1000), World(step=h), case((0.55, 0, 0), 4.8, 4, 1.0), False
        for h in (0.02, 0.04, 0.06, 0.08):
            yield (
                "exit_curb_%03d" % round(h * 1000),
                World(step=h, step_x=0.90),
                [(4, DEFAULT), (2, (0.05, 0, 0)), (5, (0.55, 0, 0)), (1, DEFAULT)],
                False,
            )
        for h in (0.01, 0.02, 0.04):
            yield (
                "crawl_curb_%03d" % round(h * 1000),
                World(step=h, step_x=0.43),
                case((0.05, 0, 0), 12, 4, 1.0),
                False,
            )
    if group == "switch":
        for k, c in standard.items():
            neg = tuple(-q for q in c)
            yield (
                "switch_" + k,
                World(),
                [(4, DEFAULT), (4, c), (4, neg), (2, DEFAULT), (3, c), (2, DEFAULT)],
                False,
            )
        yield (
            "switch_axes",
            World(),
            [
                (4, DEFAULT),
                (4, (0.05, 0, 0)),
                (4, (0, 0.05, 0)),
                (4, (0, 0, 0.05)),
                (2, DEFAULT),
                (4, (0.55, 0, 0)),
                (2, DEFAULT),
            ],
            False,
        )
        yield (
            "switch_fast",
            World(),
            [
                (4, DEFAULT),
                (3, (0.55, 0, 0)),
                (4, (0.05, 0, 0)),
                (4, (0, 0.05, 0)),
                (3, (0.55, 0, 0)),
                (2, DEFAULT),
            ],
            False,
        )
        yield "switch_early", World(), [(1, DEFAULT), (6, (0, 0.05, 0)), (1, DEFAULT)], False
    if group == "long":
        for name, c in standard.items():
            yield "hold_" + name, World(), case(c, 65, 4, 2), False
    if group == "faults":
        for defect in ("frozen", "drift", "jump", "lag", "outage"):
            for name in ("y", "yaw"):
                yield defect + "_" + name, World(yaw_sensor=defect), case(standard[name], 8, 4, 2), False
    if group == "pulses":
        for length in (0.12, 0.32, 0.5, 0.72, 0.94, 1.4):
            for tag, cmd in (("stop", DEFAULT), ("quick", (0.55, 0, 0))):
                yield (
                    tag + "_%03d" % round(length * 100),
                    World(),
                    [(4, DEFAULT), (length, standard["y"]), (3, cmd), (1, DEFAULT)],
                    False,
                )
        for dt in (0.0, 0.02, 0.06, 0.10, 0.14, 0.18, 0.22, 0.26, 0.30):
            yield (
                "phase_%03d" % round(1000 * dt),
                World(),
                [(4, DEFAULT), (3.2 + dt, standard["y"]), (3, (0.55, 0, 0)), (1, DEFAULT)],
                False,
            )
    if group == "extended":
        for h in (0.02, 0.04, 0.06, 0.08):
            yield (
                "lateral_curb_%03d" % round(h * 1000),
                World(step=h, step_x=1.35),
                [(4, DEFAULT), (3.2, standard["y"]), (6, (0.55, 0, 0)), (1, DEFAULT)],
                False,
            )
        for name, c in [
            ("strafe", (0, 0.25, 0)),
            ("spin", (0, 0, 0.36)),
            ("back", (-0.35, 0, 0)),
            ("run", (1.0, 0, 0)),
        ]:
            yield "stock_" + name, World(), case(c, 5, 4, 1), False
        for v in (0.1, 0.13, 0.14, 0.18):
            yield (
                "cross_%03d" % round(v * 1000),
                World(),
                [(4, DEFAULT), (3, standard["y"]), (4, (v, 0, 0)), (1, DEFAULT)],
                False,
            )
        for name, c in standard.items():
            yield "later_" + name, World(), case(c, 10, 10, 2), True
    if group == "track":
        for name, c in standard.items():
            yield "scene_" + name, World(track=True), case(c, 8, 4, 2), False
    if group == "mesh":
        for name, c in standard.items():
            yield "visual_" + name, World(), case(c, 8, 4, 2), False


def measure(z, begin, finish, cmd, tag):
    a = np.searchsorted(z["t"], begin + 1e-6)
    b = np.searchsorted(z["t"], finish + 1e-6)
    duration = z["t"][b - 1] - z["t"][a - 1]
    warm = 2.0 if duration >= 4 - 1.0e-8 else min(0.5, 0.25 * duration)
    c = np.searchsorted(z["t"], begin + warm + 1e-6)
    sl = slice(c, b)
    allcmd = slice(a, b)
    yaw0 = z["rpy"][a - 1, 2]
    ca, sa = np.cos(yaw0), np.sin(yaw0)
    delta = z["p"][b - 1, :2] - z["p"][a - 1, :2]
    x, y = delta
    total = z["rpy"][b - 1, 2] - yaw0
    heading_error = (z["rpy"][allcmd, 2] - yaw0) - (z["t"][allcmd] - z["t"][a - 1]) * cmd[2]
    # Integrate displacement in the instantaneous heading frame, rather than
    # sampling an oscillatory velocity at just one phase of the actuator cycle.
    dp = np.diff(z["p"][c - 1 : b, :2], axis=0)
    headings = 0.5 * (z["rpy"][c - 1 : b - 1, 2] + z["rpy"][c:b, 2])
    ts = z["t"][b - 1] - z["t"][c - 1]
    steady_x = np.sum(dp[:, 0] * np.cos(headings) + dp[:, 1] * np.sin(headings)) / ts
    steady_y = np.sum(dp[:, 1] * np.cos(headings) - dp[:, 0] * np.sin(headings)) / ts
    steady_yaw = (z["rpy"][b - 1, 2] - z["rpy"][c - 1, 2]) / ts
    tilt = np.rad2deg(abs(z["rpy"][allcmd, :2]))
    entered = z.get("blend", np.zeros_like(z["t"]))
    loads = z["tau2"][allcmd]
    r = dict(
        segment=tag,
        seconds=duration,
        cmd_x=cmd[0],
        cmd_y=cmd[1],
        cmd_yaw=cmd[2],
        x_m=x * ca + y * sa,
        y_m=y * ca - x * sa,
        turn_rad=total,
        mean_x=steady_x,
        mean_y=steady_y,
        mean_yaw=steady_yaw,
        yaw_error_deg=np.rad2deg(heading_error[-1]),
        yaw_peak_error_deg=np.rad2deg(abs(heading_error).max()),
        roll_peak_deg=tilt[:, 0].max(),
        pitch_peak_deg=tilt[:, 1].max(),
        roll_sd_deg=np.rad2deg(np.std(z["rpy"][sl, 0])),
        pitch_sd_deg=np.rad2deg(np.std(z["rpy"][sl, 1])),
        z_sd_mm=z["p"][sl, 2].std() * 1000.0,
        z_min=z["p"][allcmd, 2].min(),
        vy_sd=z["v"][sl, 1].std(),
        omega_sd=z["v"][sl, 2].std(),
        torque2=loads.sum(1).mean(),
        worst_joint2=loads.mean(0).max(),
        peak_torque=z["peak"][allcmd].max(),
        late_torque2=z["tau2"][sl].sum(1).mean(),
        min_feet=z["touch"][sl].sum(1).min(),
        max_stance=z["touch"][sl].mean(0).max(),
        min_wheel_lift_mm=1000 * z["minz"][sl].max(0).min(),
        assist_fraction=entered[allcmd].mean(),
        max_gyro_z=np.max(np.abs(z["gyro"][allcmd, 2])),
        max_gyro_roll=np.max(np.abs(z["gyro"][allcmd, 0])),
        max_vy=np.max(np.abs(z["v"][allcmd, 1])),
        slip_all_mm_s=None,
        upright=int((tilt.max() < 30) and (z["p"][allcmd, 2].min() > 0.24)),
        slip_mm_s=None,
    )
    if "normal_force" in z:
        f = z["normal_force"][sl].sum()
        if f > 0:
            r["slip_mm_s"] = 1000 * z["slip_weighted"][sl].sum() / f
        f = z["normal_force"][allcmd].sum()
        if f > 0:
            r["slip_all_mm_s"] = 1000 * z["slip_weighted"][allcmd].sum() / f
    return {k: (float(v) if isinstance(v, (np.integer, np.floating)) else v) for k, v in r.items()}


def compare(arg):
    group, name, w, seq, slip, dest = arg
    rows = []
    pair = {}
    for which in ["stock", "candidate"]:
        ctrl = Native() if which == "candidate" else None
        z = run(
            seq, world=w, wrapper=ctrl, slip=slip, visualize=(group == "mesh"), save=(group == "main")
        )
        samples = sum(round(d * 1000 / w.ctrl_ms) for d, c in seq)
        assert len(z["t"]) == samples
        assert all(np.isfinite(v).all() for v in z.values())
        pair[which] = z
        if dest:
            np.savez_compressed(Path(dest) / (name + "_" + which + ".npz"), **z)
        start = 0.0
        for i, (length, cmd) in enumerate(seq):
            end = start + round(length * 1000 / w.ctrl_ms) * w.ctrl_ms / 1000.0
            if i:
                r = measure(z, start, end, cmd, i)
                if w.step or w.track:
                    r["min_wheel_lift_mm"] = None
                r["scene"] = name
                r["version"] = which
                r["group"] = group
                rows.append(r)
            start = end
    for r in rows:
        r["same_actions"] = int(np.array_equal(pair["stock"]["action"], pair["candidate"]["action"]))
        r["same_state"] = int(
            np.array_equal(pair["stock"]["p"], pair["candidate"]["p"])
            and np.array_equal(pair["stock"]["rpy"], pair["candidate"]["rpy"])
        )
    return rows


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def execute(groups, results, workers, binary):
    check_build()
    results.mkdir(exist_ok=True, parents=True)
    raw = results / "traces"
    if binary:
        raw.mkdir(exist_ok=True)
    meta = dict(
        python=platform.python_version(),
        system=platform.system(),
        mujoco=mj.__version__,
        numpy=np.__version__,
        onnxruntime=ort.__version__,
        hashes={
            p.name: digest(p)
            for p in (
                ORIGINAL,
                XML,
                XML.with_name("S10_track.xml"),
                BASE / "s10_precision_gait.hpp",
                BASE / "bridge.cpp",
                BASE / "native.py",
                BASE / "bench.py",
                BASE / "validate.py",
                SO,
            )
        },
    )
    (results / "environment.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    for group in groups:
        jobs = [
            (group, name, w, seq, slip, str(raw) if binary else "")
            for name, w, seq, slip in plans(group)
        ]
        if not jobs:
            raise ValueError(group)
        (results / (group + ".json")).write_text(
            json.dumps(
                {
                    name: {"world": asdict(w), "profile": seq, "slip": slip}
                    for _, name, w, seq, slip, _ in jobs
                },
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf8",
        )
        ts = time.monotonic()
        output = results / (group + ".csv")
        tmp = output.with_suffix(".csv.tmp")
        with (
            ProcessPoolExecutor(max_workers=(1 if group == "track" else workers)) as pool,
            tmp.open("w", encoding="utf8", newline="") as fp,
        ):
            writer = None
            for batch in pool.map(compare, jobs):
                if writer is None:
                    writer = csv.DictWriter(fp, fieldnames=list(batch[0]))
                    writer.writeheader()
                writer.writerows(batch)
                fp.flush()
                print(group, batch[0]["scene"], end=" ", flush=True)
        tmp.replace(output)
        print(f"({len(jobs)} pairs in {time.monotonic() - ts:.1f}s)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "groups",
        nargs="*",
        default=[
            "main",
            "speed",
            "stress",
            "obstacles",
            "switch",
            "long",
            "mesh",
            "track",
            "faults",
            "pulses",
            "extended",
        ],
    )
    p.add_argument("--out", type=Path, default=BASE / "results")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--traces", action="store_true")
    a = p.parse_args()
    execute(a.groups, a.out, a.workers, a.traces)
