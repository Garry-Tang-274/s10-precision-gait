# Windows 离线复核 S10PolicyRunner

本工具在同一进程内运行原厂和补丁版的 C++ `S10PolicyRunner::getRobotAction`。两者都加载原厂 `policy.onnx`，并通过 Windows 的 `onnxruntime.dll` 推理。全程不启动 ROS，不发布话题，不连接设备。

## 准备

已验证的环境为 Windows x64、Python 3.12、`ziglang 0.13.0`、`onnxruntime 1.24.4`、`mujoco 3.4.0`、`numpy 2.3.5`，原厂 SDK 版本为 `603206852b92bdc9c7214ce55c9b5b28efe434b5`。可在已有虚拟环境中安装这些依赖。上游 SDK、权重、Windows 动态库和已编译文件均须由本地环境提供。

从 `runner-check` 的父目录运行。默认脚本查找以下三个目录。

| 环境变量 | 默认相对位置 | 需要的内容 |
| --- | --- | --- |
| `S10_SDK` | `upstream/src/S10_sdk_deploy` | 原厂完整 SDK，包括 `third_party`、`policy`、`S10_description` |
| `S10_PATCHED` | `tmp-build/patched/src/S10_sdk_deploy` | 打过补丁的 SDK，需有 `run_policy/s10_policy_runner.hpp` 和 `run_policy/s10_precision_gait.hpp` |
| `S10_ENTRY` | `entry` | 仓库的 `bench.py` 所在目录，可与 `validate.py` 同目录 |

不同布局可在 PowerShell 当前会话指定路径，指向包含对应文件的目录。下例展示两个独立 SDK 副本和一份测试目录。使用默认布局可跳过此段。

```powershell
$env:S10_SDK = (Resolve-Path -LiteralPath '.\sdk-stock\src\S10_sdk_deploy').Path
$env:S10_PATCHED = (Resolve-Path -LiteralPath '.\sdk-patched\src\S10_sdk_deploy').Path
$env:S10_ENTRY = (Resolve-Path -LiteralPath '.\tests').Path
```

## 运行

```powershell
& '.\.venv\Scripts\python.exe' -B -X utf8 '.\runner-check\check.py' --heading-faults
```

首次运行会自动编译。编译输入或本地测试库摘要变化后会重新编译。Zig 缓存、适配后的头文件和输出库仅存入 `runner-check/build`，不改原厂仓库和补丁目录。若更换编译器或其他依赖，可单独运行 `build_check.py` 强制重编。

| 选项 | 输出文件 | 内容 |
| --- | --- | --- |
| `--smoke-only` | `smoke.json` | 三个低速单轴、较快前进和静止各 181 帧固定观测回放 |
| 无选项 | `results.json` | 回放加三组原厂、补丁配对的平地闭环 |
| `--heading-faults` | `faults.json` | 另在补丁版横移与转向中模拟航向角固定为零和每秒正漂移 0.01 rad，保持陀螺仪测量正常 |

结果均写在工具目录内。若 `entry_gait_matches_patched` 为 `false`，测试使用了与测试目录中的头文件不同的补丁，不能把数值归给另一版。若测试目录没有该文件，此字段为 `null`。复核时请比对 `inputs` 中的模型和两份补丁头文件摘要。

## 测量和边界

三个单轴指令按 `UserCommand` 原始比例分别输入 1/30、1/10、1/12，其余轴清零。原厂控制器乘 1.5、0.5、0.6 后，对应 0.05 m/s、0.05 m/s、0.05 rad/s。回放与 Python 直接运行 ONNX 的输出比较，检查关节映射、增益、前馈、前 150 帧过渡以及补丁激活。切换到高速前进与静止回放前都重置控制器。

闭环加载完整平地 `S10.xml`，沿用 `bench.prepare` 的模拟起立过程。控制周期 20 ms，物理步长 1 ms。每次等待 4 秒、单轴持续 8 秒、归零 2 秒。稳态均值取指令最后 6 秒，机体平移按瞬时航向积分。角误差和总位移覆盖指令全部 8 秒。关节力矩平方和是负载参考，不能代替温度记录。进程成功仅表示回放检查通过、仿真运行完成，闭环指标需另行判读。

为跨平台编译，工具删除副本中未用的 Linux 头引用，对模型文件检查和加载使用 Windows 宽字符路径，补充未被控制循环调用的单调时钟接口。Zig 采用 GNU C++17，关闭 Eigen 向量化，使用 SDK 的 ONNX Runtime C API 22 头和本地 Windows 运行库。通过类名重命名让两套控制器共存，只有候选版本启用 `S10_PRECISION_GAIT`。原厂的观测构造、推理、历史动作、控制器计算和输出增益均保留。

闭环手动复现关节方向、偏置和 float32 消息舍入，按理想同步时序运行。它没有复现 ROS 调度、丢包、实物传感器及固件，也没有测试整条赛道或越障。航向角异常试验仅适用于仿真。
