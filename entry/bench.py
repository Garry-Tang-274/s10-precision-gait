"""Headless S10 closed loop. No ROS publisher, hardware interface or network."""

import os

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass
from math import atan2, sin, cos, acos
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
import onnxruntime as ort

BASE = Path(__file__).resolve().parent
SDK = Path(os.getenv("S10_SDK", BASE.parent / "upstream/src/S10_sdk_deploy")).resolve()
XML = SDK / "S10_description/s10_mjcf/mjcf/S10.xml"
ORIGINAL = SDK / "policy/policy.onnx"
LEGS = ("fl", "fr", "hl", "hr")
ORDER = [f"{leg}_{kind}_joint" for leg in LEGS for kind in ("hipx", "hipy", "knee", "wheel")]
W = np.arange(3, 16, 4)
J = np.array([i for i in range(16) if i % 4 != 3])
P = np.r_[J, W]  # select from robot order to obtain policy order
R = P.argsort()
Q0 = np.array([0.05, -0.35, 0.65, 0, -0.05, -0.35, 0.65, 0, 0.05, 0.35, -0.65, 0, -0.05, 0.35, -0.65, 0])
QS = np.tile([0.125, 0.25, 0.25, 5.0], 4)
KP = np.tile([80.0, 80.0, 80.0, 0.0], 4)
KD = np.tile([2.0, 2.0, 2.0, 0.8], 4)
DT = 0.001
DEFAULT = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class World:
    friction: float = 1.0
    payload: float = 0.0
    offset_y: float = 0.0  # extra COM offset of base (m)
    wheel_drag: float = 0.0
    slope: float = 0.0
    step: float = 0.0
    step_x: float = 0.70
    delay: int = 0  # command delay in 1 ms steps
    motor_scale: float = 1.0
    gyro_noise: float = 0.0
    gyro_offset: float = 0.0
    gyro_seed: int = 1
    yaw_sensor: str = "normal"
    start: str = "fold"
    track: bool = False
    ctrl_ms: int = 20
    sensor: bool = True


@lru_cache(maxsize=2)
def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    s = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    assert s.get_inputs()[0].name == "obs" and s.get_outputs()[0].name == "actions"
    return s


def make(w=World(), visuals=False):
    if w.track:
        m = mj.MjModel.from_xml_path(str(XML.with_name("S10_track.xml")))
    else:
        root = ET.parse(XML)
        if not visuals:
            # Every body has explicit inertia. Retain all collision geometries.
            for el in root.iter():
                for sub in list(el):
                    if sub.tag == "mesh" or sub.get("class") == "visual" and sub.tag == "geom":
                        el.remove(sub)
        else:
            root.find("compiler").set("meshdir", str(XML.parent.parent / "meshes") + os.sep)
        if w.step:
            ET.SubElement(
                root.find("worldbody"),
                "geom",
                name="curb",
                type="box",
                size=f"0.6 2 {w.step / 2}",
                pos=f"{w.step_x + 0.6} -2.5 {w.step / 2}",
                friction=f"{w.friction} 0.01 0.01",
            )
        m = mj.MjModel.from_xml_string(ET.tostring(root.getroot(), encoding="unicode"))
    m.opt.timestep = DT
    assert m.nq >= 23 and m.nu == 16
    assert [m.joint(i + 1).name for i in range(16)] == ORDER
    assert np.array_equal(m.actuator_trnid[:, 0], np.arange(1, 17))
    m.geom_friction[:, 0] = w.friction
    m.dof_frictionloss[6 + W] = w.wheel_drag
    idb = m.body("base_link").id
    m.body_mass[idb] += w.payload
    m.body_ipos[idb, 1] += w.offset_y
    if w.slope:
        a = np.deg2rad(w.slope)
        m.opt.gravity[:] = [-9.81 * sin(a), 0, -9.81 * cos(a)]
    d = mj.MjData(m)
    mj.mj_setConst(m, d)
    mj.mj_resetData(m, d)
    return m, d


def observation(d, cmd, last, sensor=True):
    obs = np.empty(57, dtype=np.float32)
    # Upstream uses sensordata for IMU, current qpos/qvel for joints.
    obs[:3] = (d.sensordata[7:10] if sensor else d.qvel[3:6]) * 0.25
    a, b, c, e = d.sensordata[:4] if sensor else d.qpos[3:7]
    obs[3:6] = [2 * (a * c - b * e), -2 * (a * b + c * e), 2 * (b * b + c * c) - 1]
    # SI command -> normalized input -> SDK command.
    obs[6:9] = np.asarray(np.asarray(cmd) / [1.5, 0.5, 0.6], dtype=np.float32) * [1.5, 0.5, 0.6]
    obs[9:25] = (d.qpos[7:23] - Q0)[P]
    obs[21:25] = 0
    obs[25:41] = d.qvel[6:22][P] * 0.05
    obs[41:57] = last
    return obs


def target(action, frame):
    ratio = min(1.0, frame / 150.0)
    z = Q0 + action[R] * QS * ratio
    pos = z.copy()
    pos[W] = 0
    vel = np.zeros(16)
    vel[W] = z[W]
    return KP * (0.2 + 0.8 * ratio), KD * (1.5 if frame < 150 else 1.0), pos, vel


def stand_pose(height):
    b = acos(height / 0.36)
    return np.array([0.0, -b, 2 * b, 0.0, 0.0, -b, 2 * b, 0.0, 0.0, b, -2 * b, 0.0, 0.0, b, -2 * b, 0.0])


def advance(m, d, drive, ticks, record=False, scale=1.0):
    kp, kd, pos, vel = drive
    q = d.qpos[7:23]
    v = d.qvel[6:22]
    ctl = d.ctrl
    # Algebraically identical to upstream torque drive. Limits are in the MJCF.
    feed = kp * pos + kd * vel
    ts = np.empty((ticks, 16)) if record else None
    for k in range(ticks):
        ctl[:] = (feed - kp * q - kd * v) * scale
        mj.mj_step(m, d)
        if record:
            ts[k] = d.actuator_force
    return ts


def prepare(m, d, w):
    d.qpos[1] = -2.5
    if w.start == "fold":
        q = np.array(
            [
                -0.438,
                -1.16,
                2.76,
                0,
                0.438,
                -1.16,
                2.76,
                0,
                -0.438,
                1.16,
                -2.76,
                0,
                0.438,
                1.16,
                -2.76,
                0,
            ],
            dtype=np.float32,
        ).astype(float)
        d.qpos[7:23] = q
        d.qpos[2] = 0.20
        mj.mj_forward(m, d)
        a = stand_pose(0.08)
        for j in range(800):
            t = (j if j <= 400 else j - 400) / 400
            u = t * t * (3 - 2 * t)
            if j <= 400:
                pos = q + u * (a - q)
                vel = (a - q) * (3 * t * (1 - t))
            else:
                t1 = t + 1 / 400
                pos = stand_pose(0.08 + 0.20 * u)
                vel = (stand_pose(0.08 + 0.20 * t1 * t1 * (3 - 2 * t1)) - pos) / 0.005
            # StandUpState brakes the wheels only after the initial two seconds.
            wheel_kd = float(j > 400)
            advance(
                m, d, (1.5 * KP, np.tile([2.0, 2.0, 2.0, wheel_kd], 4), pos, vel), 5, scale=w.motor_scale
            )
    else:
        d.qpos[7:23] = stand_pose(0.28)
        d.qpos[2] = 0.362
        mj.mj_forward(m, d)
    hold = stand_pose(0.28)
    drive = 1.5 * KP, np.tile([2.0, 2.0, 2.0, 1.0], 4), hold, np.zeros(16)
    advance(m, d, drive, 600, scale=w.motor_scale)
    return drive


def case(cmd, duration=6.0, wait=4.0, after=1.0):
    return [(wait, DEFAULT), (duration, cmd), (after, DEFAULT)]


def wheel_slip(m, d, wheels):
    """Normal-force-weighted lateral contact speed, in m/s.
    Project each wheel material point velocity relative to the contacted
    body onto the wheel axle projected into the contact tangent plane.
    mj_step leaves cvel and contact geometry from the same forward pass.
    """
    force = np.zeros(6)
    weighted = np.zeros(4)
    load = np.zeros(4)
    for j, cnt in enumerate(d.contact):
        g, h = cnt.geom
        a, b = m.geom_bodyid[g], m.geom_bodyid[h]
        if b in wheels:
            g, h, a, b = h, g, b, a
        if a not in wheels:
            continue
        mj.mj_contactForce(m, d, j, force)
        if force[0] < 1:
            continue
        n = cnt.frame[:3]
        axis = d.geom_xmat[g, 2::3]
        axis = axis - n * np.dot(n, axis)
        norm = np.linalg.norm(axis)
        if norm < 1e-6:
            continue

        def at_point(body):
            v = d.cvel[body]
            delta = cnt.pos - d.subtree_com[m.body_rootid[body]]
            return v[3:] + np.cross(v[:3], delta)

        vel = at_point(a) - at_point(b)
        i = wheels.index(a)
        weighted[i] += force[0] * abs(np.dot(vel, axis)) / norm
        load[i] += force[0]
    return weighted, load


def run(profile, policy=ORIGINAL, world=World(), wrapper=None, visualize=False, save=False, slip=False):
    """Durations in seconds. Commands in SI units after SDK input scaling."""
    m, d = make(world, visualize)
    prev = prepare(m, d, world)
    ws = [m.body(s + "_wheel").id for s in LEGS]
    wg = [
        next(
            g
            for g in range(m.ngeom)
            if m.geom_bodyid[g] == bi
            and m.geom_type[g] == mj.mjtGeom.mjGEOM_CYLINDER
            and m.geom_contype[g]
        )
        for bi in ws
    ]
    net = session(policy)
    ms = world.ctrl_ms
    assert 0 <= world.delay < ms
    rng = np.random.default_rng(world.gyro_seed)
    last = np.zeros(16, np.float32)
    out = {
        k: []
        for k in (
            "t",
            "cmd",
            "p",
            "v",
            "rpy",
            "gyro",
            "q",
            "dq",
            "action",
            "tau2",
            "peak",
            "touch",
            "minz",
        )
    }
    if save:
        out.update(states=[], obs=[], wheel_pos=[])
    if slip:
        out.update(slip_weighted=[], normal_force=[])
    f = 0
    held = 0.0
    for seconds, cmd in profile:
        for _ in range(round(seconds * 1000 / ms)):
            obs = observation(d, cmd, last, world.sensor)
            if world.gyro_noise:
                obs[:3] += rng.normal(0, world.gyro_noise * 0.25, 3)
            obs[2] += world.gyro_offset * 0.25
            if wrapper is None:
                last = net.run(["actions"], {"obs": obs[None]})[0][0]
            else:
                if hasattr(wrapper, "heading"):
                    a0, b0, c0, d0 = d.sensordata[:4] if world.sensor else d.qpos[3:7]
                    angle = atan2(2 * (a0 * d0 + b0 * c0), 1 - 2 * (c0 * c0 + d0 * d0))
                    elapsed = f * ms * 0.001
                    if world.yaw_sensor == "frozen":
                        angle = 0.0
                    elif world.yaw_sensor == "drift":
                        angle += 0.01 * elapsed
                    elif world.yaw_sensor == "jump" and elapsed >= 6.1:
                        angle += 1.2
                    elif world.yaw_sensor == "lag" and f % 5:
                        angle = held
                    elif world.yaw_sensor == "outage" and 4.6 <= elapsed < 7.8:
                        angle = held
                    held = angle
                    wrapper.heading = angle
                last = wrapper(net, obs)
            assert np.isfinite(last).all()
            drive = target(last, f)
            if world.delay:
                early = advance(m, d, prev, world.delay, True, world.motor_scale)
            t = advance(m, d, drive, ms - world.delay, True, world.motor_scale)
            if world.delay:
                t = np.vstack((early, t))
            prev = drive
            f += 1
            a, b, c, e = d.qpos[3:7]
            yaw = atan2(2 * (a * e + b * c), 1 - 2 * (c * c + e * e))
            roll = atan2(2 * (a * b + c * e), 1 - 2 * (b * b + c * c))
            pitch = np.arcsin(np.clip(2 * (a * c - e * b), -1, 1))
            vx, vy = d.qvel[:2]
            active = set(m.geom_bodyid[d.contact.geom].ravel())
            # Oriented cylinder support relative to the flat plane, not wheel-centre height.
            vertical = np.clip(abs(d.geom_xmat[wg, 8]), 0, 1)
            clearance = (
                d.geom_xpos[wg, 2]
                - m.geom_size[wg, 0] * np.sqrt(1 - vertical**2)
                - m.geom_size[wg, 1] * vertical
            )
            if slip:
                wslip, normal = wheel_slip(m, d, ws)
                out["slip_weighted"].append(wslip)
                out["normal_force"].append(normal)
            for k, value in (
                ("t", f * ms / 1000),
                ("cmd", cmd),
                ("p", d.qpos[:3].copy()),
                ("v", [vx * cos(yaw) + vy * sin(yaw), vy * cos(yaw) - vx * sin(yaw), d.qvel[5]]),
                ("rpy", (roll, pitch, yaw)),
                ("gyro", d.qvel[3:6].copy()),
                ("q", d.qpos[7:23].copy()),
                ("dq", d.qvel[6:22].copy()),
                ("action", last.copy()),
                ("tau2", np.mean(t * t, axis=0)),
                ("peak", np.max(abs(t), axis=0)),
                ("touch", [int(bi in active) for bi in ws]),
                ("minz", clearance),
            ):
                out[k].append(value)
            if save:
                out["states"].append(d.qpos.copy())
                out["obs"].append(obs.copy())
                out["wheel_pos"].append(d.xpos[ws].copy())
    z = {k: np.asarray(v) for k, v in out.items()}
    z["rpy"][:, 2] = np.unwrap(z["rpy"][:, 2])
    if not np.isfinite(z["p"]).all() or d.time + 1.0e-6 < f * ms * 0.001:
        raise RuntimeError("Invalid or reset simulation")
    if wrapper is not None and hasattr(wrapper, "weights"):
        z["blend"] = np.array(wrapper.weights)
    return z
