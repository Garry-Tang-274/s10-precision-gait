"""Longer, supplementary low-speed approach. Does each rear wheel reach the shelf?"""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
from bench import World, case, make, np
from validate import compare
from audit import crossing, save


def trial(args):
    height, raw = args
    w = World(step=height, step_x=0.43)
    seq = case((0.05, 0.0, 0.0), 26.0, 4.0, 1.0)
    name = f"slow26_{round(height * 1000):03d}"
    rows = compare(("slow26", name, w, seq, False, str(raw)))
    m, d = make()
    both = []
    for version in ("stock", "candidate"):
        with np.load(raw / (name + "_" + version + ".npz"), allow_pickle=False) as f:
            z = {k: f[k] for k in ("q", "p", "rpy", "t")}
        r = next(q for q in rows if q["version"] == version and q["segment"] == 1)
        both.append(
            dict(
                case=name,
                version=version,
                **crossing(m, d, w, seq, z),
                torque2=r["torque2"],
                roll_peak_deg=r["roll_peak_deg"],
                pitch_peak_deg=r["pitch_peak_deg"],
                yaw_peak_error_deg=r["yaw_peak_error_deg"],
                upright=r["upright"],
            )
        )
    return both


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("results", type=Path)
    dest = p.parse_args().results
    raw = dest / "traces"
    raw.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        rows = [
            row for pair in pool.map(trial, [(v, raw) for v in (0.01, 0.02, 0.04, 0.06)]) for row in pair
        ]
    save(dest / "slow26.csv", rows)
