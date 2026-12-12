# 01 · 快速开始

> 目标：**30 分钟内**，从一台空服务器走到"看到机器人在仿真里走起来"。
> 每一步都给出**预期输出**和**失败分支**。卡住了直接跳到 [06-troubleshooting](06-troubleshooting.md)。

---

## 0. 前置条件

| 项 | 要求 | 检查命令 |
|---|---|---|
| GPU | NVIDIA，显存 ≥ 12 GB | `nvidia-smi` |
| 驱动 | **≥ 580**（走 CUDA 13 路线） | `nvidia-smi` 顶部 `Driver Version` |
| 系统 | Ubuntu 22.04 / 24.04，x86_64 | `lsb_release -a` |
| 磁盘 | ≥ 40 GB 可用（建议 80） | `df -h` |
| 内存 | ≥ 32 GB | `free -g` |

> ⚠️ **驱动是唯一的硬门槛**，不是 CUDA 版本。判断逻辑见 [02-environment.md](02-environment.md#1-先看驱动再看-cuda)。

---

## 1. 环境自检（5 分钟）

```bash
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_DEFAULT_MATMUL_PRECISION=highest

JAX_PLATFORMS=cuda,cpu python miniduck.py doctor --require-gpu
```

**预期输出**（关键字段）：

```
{
  "devices": ["cuda:0"],
  "actor": 75,
  "critic": 175,
  "model_actions": 10,
  "versions": { "jax": "0.9.2", "mujoco": "3.6.0", "brax": "0.14.2" }
}
```

**通过标准**：`devices` 含 `cuda:0`、`actor=75`、`critic=175`、`model_actions=10`。

**失败分支**

| 现象 | 去这里 |
|---|---|
| `JAX is not using a GPU` | [02 · cuDNN 冲突](02-environment.md#2-cudnn-被系统库抢占) |
| `dnn_support != nullptr` | 同上 |
| 版本号与上表不符 | [02 · 版本锁](02-environment.md#3-版本矩阵) |

---

## 2. 开训前预检（3 分钟）

```bash
python miniduck.py preflight --envs 8 --steps 4 --output outputs/preflight.json
```

**预期输出**：

```
{
  "complete": true,
  "devices": ["cuda:0"],
  "envs": 8,
  "transitions": 32,
  "actor_size": 75,
  "critic_size": 175
}
```

**为什么要这一步**：它会真的跑 32 步物理 + 网络前向。
维度错、数值 NaN、模型资源缺失都会在这里暴露，**而不是在编译 10 分钟之后**。

> 日志里出现 `RuntimeWarning: overflow encountered in cast` 属于参考动作数据的正常提示，不影响结果（`complete` 仍为 `true`）。

---

## 3. 冒烟测试（3 分钟）

```bash
python -u miniduck.py train --smoke --output outputs/smoke 2>&1 | tail -20
```

**预期**：日志出现 `MINIDUCK_PPO 1280`，`outputs/smoke/checkpoints/` 下生成一个目录。

**意义**：验证"能更新、能存档、能重载"这条流水线。
冒烟跑通**不等于**会走路（1280 样本连一个步态周期都不够），只代表管道没坏。

---

## 4. 正式训练（约 92 分钟）

```bash
mkdir -p outputs                                   # 只建父目录
python miniduck.py train --output outputs/run01 --plan   # 只看计划，不启动
```

**预期**：打印 `num_timesteps: 131072000`、`num_envs: 512`。

确认无误后启动：

```bash
setsid nohup python -u miniduck.py train --output outputs/run01 > outputs/run01.log 2>&1 &
```

**时间预期**

| 阶段 | 时长 | 说明 |
|---|---|---|
| JAX 首次编译 | **9–10 分钟** | 静默无输出，**不是卡死** |
| 训练 | ~75 分钟 | 4090 实测 ≈ 32,000 样本/秒 |
| 11 次评测 + 存档 | ~15 分钟 | 单次评测约 4 分钟 |

**监控**

```bash
tail -f outputs/run01.log
# 正常时每 5 秒左右输出一行：
# MINIDUCK_PPO 163840 elapsed_s 601
```

**失败分支**

| 现象 | 原因 | 修法 |
|---|---|---|
| `Use a new output directory` | 目录已存在 | **不要预建**目录，换新路径名 |
| 10 分钟后仍无任何输出 | 还在编译 | 再等 5 分钟 |
| 样本数长时间不增长 | 进程死了 / 抢 GPU | `pgrep -af miniduck` |

---

## 5. 导出与一致性校验（1 分钟）

```bash
python miniduck.py export outputs/run01/checkpoints/000131072000 policy/miniduck_policy.onnx
```

**预期输出**：

```json
{
  "sha256": "c54e3e5c...",
  "parity": { "samples": 514, "max_abs_error": 2.35e-06 },
  "hardware_accepted": false
}
```

**通过标准**：`max_abs_error < 1e-5`。
`hardware_accepted: false` 是正常的——表示尚未经过真机验收，不是失败。

**产出是两个文件**，必须成对保留：

```
policy/miniduck_policy.onnx    # 计算图 + 权重
policy/miniduck_policy.json    # 策略契约：输入输出维度、频率、归一化方式
```

> 少一个，部署时会加载失败。

---

## 6. 跑一遍评测（2 分钟）

```bash
python miniduck.py evaluate \
  --policy policy/miniduck_policy.onnx \
  --suite geometry72 \
  --output outputs/eval/geometry72.json
```

**预期**：逐 case 打印 `HEADING75_EXTENDED_CASE n / 72 ...`，最后生成 JSON。

**怎么读结果** → [05-evaluation.md](05-evaluation.md)

**失败分支**

| 现象 | 修法 |
|---|---|
| `Fresh output required` | 输出文件已存在，换路径 |
| `combined144 needs its exact geometry72 control` | 先跑 `geometry72`，再跑 `combined144` |

---

## 7. 看一眼它到底走不走

```bash
MUJOCO_GL=egl python miniduck.py record \
  --policy policy/miniduck_policy.onnx \
  --seconds 12 --command 0.04 0 0 \
  --video outputs/videos/forward.mp4
```

**预期**：生成 12 秒 mp4。

**失败分支**：`EGL` 相关报错 → 改用 `MUJOCO_GL=osmesa`。

---

## 完成检查

- [ ] `preflight.json` 里 `complete: true`
- [ ] 训练日志最后一行样本数为 `131072000`
- [ ] `checkpoints/` 下有 11 个目录
- [ ] 导出输出 `max_abs_error < 1e-5`
- [ ] `policy/` 下 onnx 与 json 成对存在
- [ ] 能录出一个非空 mp4

全部打勾，说明你已经复现了整条链路。
接下来读 [04 · 奖励设计](04-reward-design.md)——那里的问题才是让机器人"真正会走"的关键。
