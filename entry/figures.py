"""Plot the actual per-command traces and wheel clearance diagnostics."""

from pathlib import Path
import argparse, os
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm, lines as ml

ink = "#142939"
teal = "#00776f"
slate = "#586e80"
gold = "#d07a23"
grid = "#dae3e6"


def fonts():
    path = os.environ.get("S10_FONT")
    if path:
        fm.fontManager.addfont(path)
        name = fm.FontProperties(fname=path).get_name()
    else:
        available = {v.name for v in fm.fontManager.ttflist}
        name = next(
            (
                v
                for v in [
                    "Microsoft YaHei",
                    "Noto Sans CJK SC",
                    "Noto Sans CJK JP",
                    "PingFang SC",
                    "SimHei",
                ]
                if v in available
            ),
            None,
        )
    if not name:
        raise ValueError("Set S10_FONT to a local Chinese font file")
    plt.rcParams.update(
        {
            "font.family": name,
            "font.size": 11,
            "axes.unicode_minus": False,
            "text.color": ink,
            "xtick.color": slate,
            "ytick.color": slate,
            "axes.labelcolor": slate,
            "axes.edgecolor": grid,
        }
    )


def axes(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.grid(axis="y", c=grid, lw=0.75)
    ax.set_axisbelow(True)


def read(path, k, v):
    with np.load(path / "traces" / f"{k}_{v}.npz", allow_pickle=False) as f:
        return {s: f[s] for s in ["t", "p", "rpy", "minz", "normal_force"]}


def comparison(path):
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 5.2))
    fig.subplots_adjust(left=0.065, right=0.975, top=0.73, bottom=0.23, wspace=0.29)
    fig.text(0.033, 0.89, "山猫 S10   /   单轴低速响应", size=23, weight="bold")
    fig.text(
        0.034,
        0.805,
        "原厂权重不变    ·    每次仅下发一个指令    ·    从指令生效时刻起累计 8 秒",
        color=slate,
        size=12,
    )
    handles = [
        ml.Line2D([], [], color=slate, lw=2, label="原厂"),
        ml.Line2D([], [], color=teal, lw=3, label="补丁"),
        ml.Line2D([], [], color=gold, lw=1.5, ls=(0, (4, 3)), label="理想轨迹"),
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.975, 0.962),
        frameon=False,
        ncol=3,
        fontsize=12,
    )
    for ax, (k, title, unit) in zip(
        axs, [("x", "前进", "m"), ("y", "横移", "m"), ("yaw", "转向", "rad")]
    ):
        axes(ax)
        values = []
        for ver, col in [("stock", slate), ("candidate", teal)]:
            z = read(path, k, ver)
            a = z["rpy"][199, 2]
            dx, dy = (z["p"][199:600, :2] - z["p"][199, :2]).T
            value = {
                "x": dx * np.cos(a) + dy * np.sin(a),
                "y": dy * np.cos(a) - dx * np.sin(a),
                "yaw": z["rpy"][199:600, 2] - a,
            }[k]
            t = z["t"][199:600] - 4.0
            ax.plot(t, value, color=col, lw=3 if ver == "candidate" else 2.2)
            ax.scatter(8, value[-1], s=26, color=col, zorder=8)
            values.append(value[-1])
        ax.plot([0, 8], [0, 0.4], ls=(0, (4, 3)), lw=1.5, color=gold)
        ax.set(
            xlim=(0, 8.25), ylim=(-0.075, 0.49), xticks=[0, 2, 4, 6, 8], yticks=[0, 0.1, 0.2, 0.3, 0.4]
        )
        ax.set_title(title + "  /  " + unit, loc="left", fontsize=14, color=ink, weight="bold", pad=3)
        ax.text(7.94, 0.423, f"{values[1]:.4f}", color=teal, ha="right", weight="bold", fontsize=12)
        ax.text(7.85, values[0] + 0.023, f"{values[0]:.4f}", color=slate, ha="right", fontsize=11)
        ax.set_xlabel("时间（秒）", labelpad=6)
    fig.text(
        0.034,
        0.037,
        "MuJoCo 平地仿真    /    平移按起始机身朝向投影，转向按连续偏航角计算。目标分别为 0.05 m/s、0.05 m/s、0.05 rad/s。",
        size=11,
        color=slate,
    )
    fig.savefig(path / "response.png", dpi=135)
    plt.close(fig)


def contacts(path):
    z = read(path, "y", "candidate")
    t = z["t"] - 4
    fig = plt.figure(figsize=(13, 6.45))
    fig.text(0.045, 0.91, "横移时的航向与轮缘离地高度", size=21, weight="bold")
    ax = fig.add_axes([0.10, 0.592, 0.85, 0.23])
    axes(ax)
    sl = (t >= 0) & (t <= 8)
    err = np.rad2deg(z["rpy"][:, 2] - z["rpy"][199, 2])
    ax.axvspan(2, 3.28, color="#d9f2ec", lw=0)
    ax.axhline(0, c=slate, lw=0.65)
    ax.plot(t[sl], err[sl], color=teal, lw=1.55)
    ax.set(xlim=(0, 8), ylim=(-1.52, 1.72), yticks=[-1, 0, 1], ylabel="偏航变化（°）")
    ax.set_xlabel("下发指令后的时间（秒）", labelpad=4)
    ax.text(
        0.99,
        0.88,
        f"最大绝对偏航 {abs(err[sl]).max():.2f}°     8 秒末 {err[sl][-1]:+.2f}°",
        ha="right",
        va="center",
        transform=ax.transAxes,
        fontsize=12,
    )
    fig.text(0.045, 0.414, "浅色时段放大    /    轮缘到地面的距离（毫米）", weight="bold", size=13)
    for gx, (start, ids) in enumerate([(0.268, [0, 3]), (0.126, [1, 2])]):
        ax = fig.add_axes([0.10, start, 0.77, 0.122])
        axes(ax)
        for j, leg in enumerate(ids):
            col = [teal, gold][j]
            ax.plot(
                t,
                z["minz"][:, leg] * 1000,
                lw=1.6,
                ls="-" if not j else (0, (3, 2)),
                marker="o" if not j else "none",
                ms=2.5,
                label=["左前", "右前", "左后", "右后"][leg],
                color=col,
            )
        ax.set(xlim=(2, 3.28), ylim=(-1.4, 16), yticks=[0, 6, 12], xticks=np.linspace(2, 3.28, 9))
        if gx == 0:
            ax.set_xticklabels([])
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            framealpha=0.95,
            ncol=1,
            fontsize=10,
            edgecolor="none",
            borderpad=0.15,
        )
    fig.text(
        0.047,
        0.027,
        "MuJoCo 仿真    /    两组对角轮交替卸载。原始数据每 20 毫秒采样一次，零线附近的微小负值来自接触模型。",
        size=10.8,
        color=slate,
    )
    fig.savefig(path / "wheel-contact.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    a = p.parse_args()
    fonts()
    comparison(a.results)
    contacts(a.results)
