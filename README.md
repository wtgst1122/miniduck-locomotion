# MiniDuck 双足机器人 · PPO 训练、仿真评测与实机测试

**香港中文大学 ROSE5720 实验机器人学 · 2026.10 – 2026.12 · 个人项目**

记录一台 10 自由度双足机器人的两次实验。实机录像展示短时移动和失衡过程，仿真评测用另一份 PPO 策略检验六个方向的指令跟踪能力。

## 实机测试 · 14.2 秒

[![实机测试四帧：起始姿态、移动中、失衡前、倾倒后](assets/figures/hardware-test.jpg)](assets/videos/hardware-test.mp4)

[查看完整录像](assets/videos/hardware-test.mp4) · [实机 ONNX](policy/hardware/miniduck_policy.onnx) · [配套 JSON](policy/hardware/miniduck_policy.json) · [测试记录](reports/RESULTS.md#hardware)

在室内瓷砖地面上，机器人交替移动双脚，机身左右摆动。约 13.3 秒时仍保持站立，约 13.9 秒时倾倒。录像记录了这次短时移动和一次摔倒，实机策略 `000042823680` 仍处于诊断阶段。

## 仿真评测 · 72 个场景

下表和六方向演示对应仿真策略 `000131072000`。两份策略的权重不同，仿真统计仅适用于该版本。

<p align="center">
  <img src="assets/figures/fwd4_grid.png" width="820" alt="前进指令下的 12 帧序列，可见双腿交替支撑">
</p>

| 项 | 内容 |
|---|---|
| 机器人 | 10 自由度双足（单腿：髋 yaw/roll/pitch + 膝 + 踝） |
| 仿真 | MuJoCo 3.6.0 / MJX（GPU 并行物理） |
| 算法 | Brax PPO 0.14.2，JAX 0.9.2 + CUDA 13 |
| 规模 | 512 并行环境，131,072,000 样本，单卡 4090 约 **92 分钟** |
| 观测 | actor 75 维 / critic 175 维（非对称特权信息） |
| 部署 | ONNX Runtime 1.24.4，50 Hz，导出 parity 误差 **2.35e-06** |
| 评测 | 6 方向 × 12 场景 = **72 case**，**0 次摔倒**，**47/72** 的速度跟踪落入验收区间 |

**六方向仿真演示**（各 12 秒，点击下载查看）：

| 前进 | 后退 | 左移 | 右移 | 左转 | 右转 |
|---|---|---|---|---|---|
| [forward.mp4](assets/videos/forward.mp4) | [backward.mp4](assets/videos/backward.mp4) | [left.mp4](assets/videos/left.mp4) | [right.mp4](assets/videos/right.mp4) | [turn_left.mp4](assets/videos/turn_left.mp4) | [turn_right.mp4](assets/videos/turn_right.mp4) |

> ⚠️ 视频只能证明"没摔"，**不能证明"走对了"**——相机跟随目标，画面里永远是"在动"。
> 判断是否真的走了，请看 `progress_ratio`。原因见 [05 · 为什么不能用视频判断](docs/05-evaluation.md#1-为什么不能用视频判断)。

---

## 这个仓库是什么

**是**：一份可复现的工程文档，记录了一个真实的失败与修复过程——策略最初收敛到"站着不动"，
不是因为训练不够，而是**奖励函数存在结构性缺陷**（每步总奖励被截断到非负，导致静止成为数学最优解）。
定位根因、重构奖励、量化验证的完整过程都写在文档里。

**不是**：

- ❌ 不是完整训练框架的源码分发。训练主体属于课程/第三方工程（Brax、MuJoCo Playground、Open Duck），本仓库不重新分发。
- ❌ 不包含原始机器人模型、课程讲义和他人代码。
- 另附实机测试录像及对应的 ONNX 与 JSON，见 [实机测试记录](reports/RESULTS.md#hardware)。

---

## 文档地图

| 文档 | 读它解决什么问题 | 建议阅读顺序 |
|---|---|---|
| [00 · 这份文档是怎么写的](docs/00-how-this-repo-is-built.md) | 写作与验证方法：每句话如何被命令或数据支撑 | ★ 先看这个 |
| [01 · 快速开始](docs/01-quickstart.md) | 30 分钟内把环境跑通，每一步都有预期输出 | 1 |
| [02 · 环境搭建](docs/02-environment.md) | CUDA 版本怎么选、cuDNN 冲突怎么查、容器有哪些坑 | 2 |
| [03 · 训练流程](docs/03-training.md) | 训练预算、真实耗时、监控与断点 | 3 |
| [04 · 奖励设计](docs/04-reward-design.md) | **核心**：为什么策略会站着不动，怎么修 | 4 |
| [05 · 评测协议](docs/05-evaluation.md) | 指标定义、判读阈值、怎么避免"看着像会走" | 5 |
| [06 · 故障排查](docs/06-troubleshooting.md) | 20 条真实报错的「症状 → 根因 → 修法」 | 随手查 |
| [07 · 真机配置与零位标定](docs/07-hardware.md) | `duck_config.json` 每个字段的含义，零位错了会怎样 | 6 |
| [结果报告](reports/RESULTS.md) | 逐方向数据、未达标项与归因 | 最后看 |
| [开发日志](notes/DEVLOG.md) | 按时间线的踩坑记录，含失败尝试 | 参考 |

---

## 快速开始

```bash
# 1. 自检：GPU 可见、维度正确、数值有限
python miniduck.py doctor --require-gpu
python miniduck.py preflight --envs 8 --steps 4 --output outputs/preflight.json

# 2. 训练（脱离终端，可断线）
setsid nohup python -u miniduck.py train --output outputs/run01 > outputs/run01.log 2>&1 &

# 3. 导出 + 一致性校验
python miniduck.py export outputs/run01/checkpoints/000131072000 policy/miniduck_policy.onnx

# 4. 评测
python miniduck.py evaluate --policy policy/miniduck_policy.onnx \
  --suite geometry72 --output outputs/eval/geometry72.json
```

完整步骤与预期输出见 [docs/01-quickstart.md](docs/01-quickstart.md)。

---

## 仿真结果摘要

评测套件 `geometry72`（6 个指令方向 × 12 个场景，含初相位与地形扰动）：

| 指令 | progress_ratio | 航向误差 | 横漂 | 抬脚峰值 | 摔倒 | 跟踪比达标 |
|---|---|---|---|---|---|---|
| 前进 +0.04 m/s | **+0.60** | 3.0° | 1.72 cm | 1.32 mm | 0 | **11/12** |
| 后退 −0.04 m/s | +0.13 | 2.1° | 0.43 cm | 0.00 mm | 0 | 0/12 |
| 左移 +0.06 m/s | +0.03 | 1.2° | 0.88 cm | −0.01 mm | 0 | 0/12 |
| 右移 −0.06 m/s | **+1.11** | 2.8° | 1.83 cm | 0.14 mm | 0 | **12/12** |
| 左转 +0.25 rad/s | +0.44 | — | 0.00 cm | 0.08 mm | 0 | **12/12** |
| 右转 −0.25 rad/s | +0.34 | — | 0.00 cm | −0.02 mm | 0 | **12/12** |

- **总计**：72 case，**0 次摔倒**，**47/72** 的速度跟踪落入 `0.25–1.75` 验收区间
- 最大抬脚高度 **2.2 mm**，未达到 **6 mm** 的步态判据下限

### 已知短板（不掩饰）

1. **后退与左移基本无效**（progress ≈ 0.03–0.13）。这两个方向的训练信号被其他方向稀释。
2. **抬脚高度不达标**：2.2 mm < 6 mm。策略学会了"贴地推进"而不是"抬脚迈步"。
3. 因此 `gait_acceptance_passed` 与 `motion_passed` 在全部 case 中均为 `False`。

修复方向与验证方法见 [reports/RESULTS.md#未达标项与归因](reports/RESULTS.md)。

> 把不达标写在显眼处，是这份文档的一部分。文档的价值在于让读的人**准确知道现在能做什么、不能做什么**。

---

## 目录结构

```
.
├── README.md
├── docs/                     # 全部技术文档
│   ├── 00-how-this-repo-is-built.md
│   ├── 01-quickstart.md
│   ├── 02-environment.md
│   ├── 03-training.md
│   ├── 04-reward-design.md
│   ├── 05-evaluation.md
│   ├── 06-troubleshooting.md
│   └── 07-hardware.md        # 真机零位标定
├── config/
│   ├── README.md
│   └── duck_config.json      # 本机标定结果（不可跨机器复制）
├── reports/
│   ├── RESULTS.md            # 结果汇总与归因
│   └── geometry72.json       # 原始评测数据（72 case 全字段）
├── policy/
│   ├── miniduck_policy.onnx  # 训练策略（parity 2.35e-06）
│   ├── miniduck_policy.json  # 仿真策略契约
│   └── hardware/             # 实机测试用 ONNX 和配套 JSON
├── assets/
│   ├── videos/               # 实机原片和六方向仿真演示
│   └── figures/              # 序列帧图
└── notes/
    └── DEVLOG.md             # 按时间线的踩坑日志
```

---

## 环境与版本

| 组件 | 版本 | 说明 |
|---|---|---|
| Ubuntu | 22.04 | 容器环境，无 systemd |
| NVIDIA 驱动 | ≥ 580 | **决定能否用 CUDA 13 的唯一门槛** |
| Python | 3.13.11 | conda 环境 |
| JAX / jaxlib | 0.9.2 | `jax-cuda13-plugin` |
| MuJoCo / MJX | 3.6.0 | |
| Brax | 0.14.2 | PPO |
| ONNX Runtime | 1.24.4 | 部署侧 |

> 版本必须锁死。CUDA wheel 与驱动不匹配时不会报"版本错"，而是报 `dnn_support != nullptr` 这种底层错误。
> 详见 [docs/02-environment.md](docs/02-environment.md)。

---

## 致谢与边界

- 仿真模型与训练框架来自课程工程与 Open Duck / MuJoCo Playground 等开源项目，**不在本仓库重新分发**。
- 本仓库内容为个人工程记录与技术文档，用于展示文档能力与问题定位过程。

## 许可

文档采用 [CC BY 4.0](LICENSE)。策略文件与评测数据仅作技术演示，不构成产品交付。
