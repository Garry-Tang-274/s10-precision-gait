# 从干净目录复算

## 1. 固定输入

在空目录运行以下命令。要求 Git、64 位 Python 3.12、约 2 GB 以上的剩余空间。完整赛道模型载入较慢，脚本会单独以一个进程运行该组。已测环境为 Windows x64 和 Python 3.12.10。以下主实验不依赖 ROS、机器人、GPU 或控制网络。

```sh
git clone https://github.com/Garry-Tang-274/s10-precision-gait.git
cd s10-precision-gait
git clone --no-checkout https://github.com/DeepRoboticsLab/sdk_deploy.git upstream
git -C upstream checkout --detach 603206852b92bdc9c7214ce55c9b5b28efe434b5
python -m venv .venv
```

在 Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1` 激活环境。在 Linux 用 `source .venv/bin/activate`。也可直接调用虚拟环境中的 Python。下文从本仓库根目录运行。

```sh
python -m pip install -r requirements.txt
python entry/check_patch.py
python entry/native.py
python entry/test_guards.py
python entry/validate.py main --traces --workers 2 --out reproduced
```

核对 `reproduced/main.csv` 中 `scene` 为 `x`、`y`、`yaw` 且 `segment=1` 的六行。`stock` 和 `candidate` 共用同一环境。应比较数值和变化方向，计算平台、运行库、编译器与浮点舍入可能导致细小偏差。

- 已有上游副本时，环境变量 `S10_SDK` 指向其 `src/S10_sdk_deploy` 子目录。保持原厂基线干净。检查器在临时库应用补丁，逐字节比对控制头文件并在 `tmp-build/patched` 留下三个文件供检查。若旧文件冲突，使用新的 `--out` 路径。
- 官方 `policy/policy.onnx` 的 SHA-256 为 `92db62c118c4ebad3da8bfedb89691f8caae8803966b472b4ce541e1a32f2d0d`。其余输入见 [environment.json](results/environment.json)。若模型摘要不符，先核对版本和文件是否完整。
- 测试桥优先使用 `CXX` 指定的兼容 GCC 参数的编译器，之后查找 `c++`，否则使用固定版本的 Zig。编译完如变更头文件、测试桥或编译脚本，应重跑 `native.py`。不要混用旧动态库。
- 六个单元测试检查静止和高速旁路、前 150 帧、复位、无效输入回退、退出流程、受阻与偏航跨界。测试中的固定输入只用于检查控制逻辑。

## 2. 完整实验、图与视频

```sh
python entry/validate.py --traces --workers 4 --out reproduced
python entry/audit.py reproduced
python entry/crawl.py reproduced
python entry/figures.py reproduced
python entry/replay_video.py reproduced/traces reproduced/compare.mp4
```

前三行完成所有数值实验。`audit.py` 检查 150 个场景的命令序列、初始姿态、数值有限性、正常速度旁路、扭矩与位移，再输出各轮离地、逐关节负荷、台阶判定三个表。`crawl.py` 独立生成延长的 4 组低速对照。每个场景组有同名 CSV 和 JSON，后者保留指令与环境。除六份主试验轨迹外，其他轨迹可用 `--traces` 重算。

出图需要中文字体，可用 `S10_FONT` 指向本地字体文件。视频还需要可用的 OpenGL 环境及带 libx264 的 FFmpeg。固定机位、25 帧/秒、无音频，无须连接设备。直接使用仓库中附带的主轨迹时，可跳过仿真，使用 `python entry/replay_video.py results/traces reproduced/compare.mp4`，需要保留官方模型路径。

## 3. 直接复核 C++ 与补丁

```sh
python entry/check_patch.py --cross
```

额外生成 Linux AArch64 和 x86-64 的目标文件，并检查 ELF 机器类型。[编译记录](results/patch-check.json)只说明能形成目标文件。没有完成 Linux ROS 链接、运行或机载验证。SDK 原头文件有三处覆盖虚函数未标 `override` 的编译警告。

在 Windows x64 上，完成第 1 步后可运行以下独立核验。

```powershell
python runner-check/check.py --heading-faults
```

同时加载原厂和打补丁的 `S10PolicyRunner`，用原厂 ONNX 做五组固定输入各 181 帧回放，再用完整平地模型闭环。检查输出中的 `entry_gait_matches_patched` 为 `true`。详见 [Windows 兼容改动](runner-check/README.md) 与[参考输出](results/windows-runner.json)。这里未运行 ROS 通信或真实设备。

## 4. 可选的上游 SDK 集成

以下采用[上游 x86 仿真说明](https://github.com/DeepRoboticsLab/sdk_deploy/blob/603206852b92bdc9c7214ce55c9b5b28efe434b5/src/S10_sdk_deploy/README.md)的 Ubuntu 22.04 和 ROS 2 Humble 环境，与前述离线 Python 环境分开。按上游要求准备 ROS 依赖和仿真用 NumPy 版本。只在独立测试副本执行，保留原厂目录用于对照。

```bash
git -C upstream worktree add --detach ../sdk-eval 603206852b92bdc9c7214ce55c9b5b28efe434b5
git -C sdk-eval apply --check ../entry/s10-precision.patch
git -C sdk-eval apply ../entry/s10-precision.patch
cd sdk-eval
source /opt/ros/humble/setup.bash
colcon build --packages-up-to s10_sdk_deploy --cmake-args -DBUILD_PLATFORM=x86 -DS10_PRECISION_GAIT=ON
```

如需恢复原控制路径，可将同一构建命令的开关改成 `-DS10_PRECISION_GAIT=OFF`。在隔离的仿真网络，参考上述上游说明分别启动模拟器和 `rl_deploy`。默认键盘步幅无法直接产生三个目标值。精确测试使用本仓库离线入口，或在主办方测试夹具中按下表分别设置 `UserCommand` 三个字段。

| 期望物理指令 | forward_vel_scale | side_vel_scale | turnning_vel_scale |
| --- | ---: | ---: | ---: |
| 前进 0.05 m/s | 1/30 | 0 | 0 |
| 横移 0.05 m/s | 0 | 1/10 | 0 |
| 偏航 0.05 rad/s | 0 | 0 | 1/12 |

表中为实数比例，C++ 写法用 `1.0f/30.0f` 等。SDK 分别乘 1.5、0.5、0.6。三个原始比例若都写 0.05，换算后的物理量不同。`speed.csv` 的 `raw05_*` 三次单轴试验单独记录了这种输入。
