"""Read back all paired traces. The checks are local regressions, not the sponsor's verdict."""

import argparse, csv, json
from pathlib import Path
from bench import mj, np, make, LEGS, ORDER, BASE, ORIGINAL, XML
from validate import plans, digest

GROUPS = "main speed stress obstacles switch long mesh track faults pulses extended".split()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def save(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def quat(r, p, y):
    cr, cp, cy = np.cos(0.5 * np.array([r, p, y]))
    sr, sp, sy = np.sin(0.5 * np.array([r, p, y]))
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def crossing(m, d, w, seq, z):
    # Reconstruct wheel hub positions from the recorded pose, joint configuration and SDK kinematics.
    # Require all four hub projections plus a conservative cylinder bounding radius to be on the shelf.
    ids = [m.body(leg + "_wheel").id for leg in LEGS]
    h = w.step_x
    dt = w.ctrl_ms * 0.001
    best = streak = 0
    end = sum(t for t, _ in seq[:-1])
    for i in np.where((z["t"] > seq[0][0]) & (z["t"] <= end + 1.0e-9) & (z["p"][:, 0] > h - 0.15))[0]:
        d.qpos[:3] = z["p"][i]
        d.qpos[3:7] = quat(*z["rpy"][i])
        d.qpos[7:23] = z["q"][i]
        mj.mj_kinematics(m, d)
        centers = d.xpos[ids]
        on = bool(
            (centers[:, 0] >= h + 0.084).all()
            and (centers[:, 0] <= h + 1.2 - 0.084).all()
            and (np.abs(centers[:, 1] + 2.5) < 2.0 - 0.084).all()
        )
        streak = streak + 1 if on else 0
        best = max(best, streak)
    return dict(
        height_m=w.step,
        edge_x_m=h,
        max_base_x_m=z["p"][(z["t"] <= end), 0].max(),
        best_all_inside_s=round(best * dt, 6),
        crossed=int(best * dt >= 0.2),
    )


def audit(path):
    raw = path / "traces"
    env = json.loads((path / "environment.json").read_text(encoding="utf8"))
    for p in [
        ORIGINAL,
        XML,
        XML.with_name("S10_track.xml"),
        *[
            BASE / f
            for f in ("bench.py", "validate.py", "native.py", "bridge.cpp", "s10_precision_gait.hpp")
        ],
    ]:
        require(digest(p) == env["hashes"][p.name], p.name)
    m, d = make()
    motors = []
    contacts = []
    curbs = []
    totals = {}
    same = 0
    upright = 0
    for group in GROUPS:
        cases = list(plans(group))
        totals[group] = len(cases)
        with (path / (group + ".csv")).open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        expected = {
            (s, label, i)
            for s, _, seq, _ in cases
            for label in ("stock", "candidate")
            for i in range(1, len(seq))
        }
        read = {(r["scene"], r["version"], int(r["segment"])): r for r in rows}
        require(set(read) == expected and len(read) == len(rows), group)
        for s, w, seq, _ in cases:
            same += int(read[s, "candidate", 1]["same_actions"])
            upright += int(all(read[s, "candidate", i]["upright"] == "1" for i in range(1, len(seq))))
            saved = {}
            for label in ("stock", "candidate"):
                p = raw / f"{s}_{label}.npz"
                with np.load(p, allow_pickle=False) as file:
                    z = {k: file[k] for k in ("p", "t", "rpy", "action", "q", "cmd")}
                    saved[label] = z
                    check = np.concatenate(
                        [np.tile(c, (round(seconds * 1000 / w.ctrl_ms), 1)) for seconds, c in seq]
                    )
                    require(np.array_equal(check, z["cmd"]), p.name)
                    require(all(np.isfinite(x).all() for x in z.values()), p.name)
                    if w.step:
                        curbs.append(dict(case=s, version=label, **crossing(m, d, w, seq, z)))
                    if s in ("x", "y", "yaw"):
                        a = 200
                        b = 600
                        c = 300
                        z.update({k: file[k] for k in ["minz", "normal_force", "tau2", "peak"]})
                        r = read[s, label, 1]
                        require(abs(float(r["torque2"]) - z["tau2"][a:b].sum(1).mean()) < 1.0e-7, s)
                        for j, name in enumerate(ORDER):
                            motors.append(
                                dict(
                                    case=s,
                                    version=label,
                                    joint=name,
                                    mean_square_Nm2=z["tau2"][a:b, j].mean(),
                                    peak_abs_Nm=z["peak"][a:b, j].max(),
                                )
                            )
                        for j, leg in enumerate(LEGS):
                            rim = z["minz"][c:b, j] * 1000.0
                            unloaded = z["normal_force"][c:b, j] < 1.0
                            # Each excursion must start with visible separation and negligible sampled load.
                            air = (rim > 3.0) & unloaded
                            contacts.append(
                                dict(
                                    case=s,
                                    version=label,
                                    leg=leg,
                                    peak_rim_mm=rim.max(),
                                    air_fraction=air.mean(),
                                    air_onsets=int(np.count_nonzero(np.diff(air.astype(int)) == 1)),
                                )
                            )
            stock = saved["stock"]
            candidate = saved["candidate"]
            before = round(seq[0][0] * 1000 / w.ctrl_ms)
            require(
                np.array_equal(stock["p"][:before], candidate["p"][:before]), s + " initial conditions"
            )
            unaffected = s.startswith(("curb_", "stock_")) or s == "idle"
            if unaffected:
                for k in stock:
                    require(np.array_equal(stock[k], candidate[k]), s + " " + k)
            if s in ("x", "y", "yaw"):
                r = read[s, "candidate", 1]
                require(abs(float(r["mean_" + s]) - 0.05) < 0.003, s + " steady request")
                require(
                    abs(float(r[{"x": "x_m", "y": "y_m", "yaw": "turn_rad"}[s]]) - 0.4) < 0.025,
                    s + " full travel",
                )
        print("Checked", group, len(cases), flush=True)
    save(path / "motor-load.csv", motors)
    save(path / "wheel-air.csv", contacts)
    save(path / "curb-audit.csv", curbs)
    pairs = {
        item["case"]: {row["version"]: row["crossed"] for row in curbs if row["case"] == item["case"]}
        for item in curbs
    }
    outcome = dict(
        groups=totals,
        paired_scenarios=sum(totals.values()),
        candidate_upright_scenarios=upright,
        identical_action_pairs=same,
        curb_pairs=len(pairs),
        cleared_by_both=[k for k, v in pairs.items() if min(v.values())],
        stock_only=[k for k, v in pairs.items() if v["stock"] > v["candidate"]],
        candidate_only=[k for k, v in pairs.items() if v["stock"] < v["candidate"]],
        neither=[k for k, v in pairs.items() if not max(v.values())],
    )
    report = json.dumps(outcome, indent=2)
    print(report)
    (path / "audit.json").write_text(report + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    audit(p.parse_args().results)
