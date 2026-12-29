"""Optional silent, fixed-camera comparison from saved MuJoCo poses. No live control."""

from pathlib import Path
import argparse, subprocess, os, shutil
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
from bench import mj, np, XML

# Each panel replays the measured state at 25 fps. Only visual geometry is drawn.
W, H = 1344, 672
CW, CH = 624, 360
DX = (36, 684)
PAPER = "#f5f6f5"
INK = "#142939"
MUTED = "#4e6674"
ACCENT = "#006e68"
FONT_DIR = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"


@lru_cache(maxsize=None)
def font(n, b=False):
    path = os.environ.get("S10_FONT")
    if not path:
        options = [
            FONT_DIR / ("msyhbd.ttc" if b else "msyh.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/System/Library/Fonts/PingFang.ttc"),
        ]
        path = next((str(f) for f in options if f.exists()), None)
    if not path:
        raise FileNotFoundError("Set S10_FONT to a local CJK TrueType file")
    return ImageFont.truetype(path, n)


def label(draw, xy, text, n, fill=INK, b=False, anchor="lm"):
    draw.text(xy, text, font=font(n, b), fill=fill, anchor=anchor)


def metric(key, z, i):
    a = z["rpy"][199, 2]
    dx, dy = z["p"][i, :2] - z["p"][199, :2]
    if key == "x":
        return dx * np.cos(a) + dy * np.sin(a)
    if key == "y":
        return dy * np.cos(a) - dx * np.sin(a)
    return z["rpy"][i, 2] - a


def frame(m, d, render, opt, pair, key, name, idx, f):
    i = 199 + 2 * f
    t = f / 25.0
    unit = "rad" if key == "yaw" else "m"
    img = Image.new("RGB", (W, H), PAPER)
    dr = ImageDraw.Draw(img)
    label(dr, (36, 39), f"S10   /   {idx:02}     {name}", 31, INK, True)
    label(dr, (1308, 41), "MuJoCo 仿真   ·   固定机位   ·   正常速度", 21, MUTED, anchor="rm")
    cam = mj.MjvCamera()
    origin = pair[0]["p"][199, :3].copy()
    delta, az, elev, dist = {
        "x": ((0.16, 0, -0.15), 85, -27, 1.26),
        "y": ((0, 0.16, -0.15), 165, -26, 1.30),
        "yaw": ((0, 0, -0.16), 90, -68, 1.27),
    }[key]
    cam.lookat[:] = origin + delta
    cam.azimuth = az
    cam.elevation = elev
    cam.distance = dist
    for j, z in enumerate(pair):
        d.qpos[:] = z["states"][i]
        mj.mj_forward(m, d)
        render.update_scene(d, cam, scene_option=opt)
        img.paste(Image.fromarray(render.render()), (DX[j], 119))
        col = ACCENT if j else MUTED
        label(dr, (DX[j], 90), ["原厂策略", "低速控制补丁"][j], 22, col, True)
        label(dr, (DX[j] + CW, 90), ["基线", "同一份原厂权重"][j], 17, MUTED, anchor="rm")
        val = metric(key, z, i)
        if abs(val) < 0.0005:
            val = 0.0
        label(dr, (DX[j], 518), ("偏航角变化" if key == "yaw" else "指令方向位移"), 20, MUTED)
        label(dr, (DX[j] + CW, 516), f"{val:+.3f} {unit}", 33, col, True, "rm")
    dr.line((36, 557, 1308, 557), fill="#c3cfd0", width=2)
    dr.line((36, 557, 36 + 1272 * f / 220, 557), fill=ACCENT, width=4)
    dr.ellipse((36 + 1272 * f / 220 - 5, 552, 36 + 1272 * f / 220 + 5, 562), fill=ACCENT)
    target = min(t, 8) * 0.05
    status = "单轴指令  0.05 " + unit + "/s" if t < 8 else "指令已归零"
    label(dr, (36, 597), status, 22, INK, True)
    label(dr, (480, 597), f"理想累计值  {target:.3f} {unit}", 22, MUTED)
    label(dr, (1308, 597), f"{t:.2f} s    /    8.80 s", 22, INK, anchor="rm")
    label(dr, (36, 642), "每项单独起立，等待 4 秒后开始计时。保持指令 8 秒，再观察 0.8 秒。", 17, MUTED)
    label(dr, (1308, 642), "SDK 6032068   /   S10.xml   /   未经实机验证", 17, MUTED, anchor="rm")
    return img


def export(folder, out, still):
    m = mj.MjModel.from_xml_path(str(XML))
    d = mj.MjData(m)
    opt = mj.MjvOption()
    opt.geomgroup[1] = 0
    ff = shutil.which("ffmpeg")
    if not still and not ff:
        raise FileNotFoundError("ffmpeg with libx264 required")
    if not still:
        out.parent.mkdir(exist_ok=True, parents=True)
        pipe = subprocess.Popen(
            [
                ff,
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{W}x{H}",
                "-framerate",
                "25",
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-threads",
                "3",
                "-crf",
                "17",
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-y",
                str(out),
            ],
            stdin=subprocess.PIPE,
        )
    try:
        with mj.Renderer(m, height=CH, width=CW) as render:
            for idx, (key, name) in enumerate(
                [("x", "向前移动"), ("y", "向左横移"), ("yaw", "原地转向")], 1
            ):
                pair = []
                for label0 in ["stock", "candidate"]:
                    with np.load(folder / (key + "_" + label0 + ".npz")) as z:
                        pair.append({k: z[k] for k in ["p", "rpy", "states", "t", "cmd"]})
                for z in pair:
                    assert np.allclose(z["t"][199:640], np.arange(200, 641) / 50.0)
                    assert np.allclose(z["cmd"][200:600], np.eye(3)[idx - 1] * 0.05)
                    assert not np.any(z["cmd"][600:])
                assert np.allclose(pair[0]["states"][199], pair[1]["states"][199])
                for f in [190] if still else range(221):
                    im = frame(m, d, render, opt, pair, key, name, idx, f)
                    if still:
                        im.save(out.with_name(key + "-preview.png"))
                    else:
                        pipe.stdin.write(im.tobytes())
                print("Rendered", key, flush=True)
    finally:
        if not still:
            pipe.stdin.close()
            if pipe.wait() != 0:
                raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("traces", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--still", action="store_true")
    args = p.parse_args()
    export(args.traces, args.out, args.still)
