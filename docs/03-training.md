# 03 · 训练流程

> 训练本身只有一条命令。真正需要写清楚的是：**跑多久、怎么知道它在正常跑、卡住时看什么。**

---

## 1. 训练预算

| 参数 | 值 | 说明 |
|---|---|---|
| `num_timesteps` | 131,072,000 | 全局环境样本数 |
| `num_envs` | 512 | 并行环境数 |
| `num_evals` | 11 | 初始 1 次 + 每 10% 一次 |
| `episode_length` | 1000 | 步（× dt 0.02 s = 20 s） |
| `unroll_length` | 40 | 每次 rollout 的步数 |
| `batch_size` | 128 | |
| `discounting` | 0.99 | |
| `learning_rate` | 3e-4，ADAPTIVE_KL | 目标 KL 0.01 |
| 网络 | actor 75→10 / critic 175→1 | MLP，[512, 256, 128] |

> **不要为了提高速度改 `num_envs`。**
> 课程学习的时间刻度定义为 `age = 累计样本数 / 环境数`，
> 改了环境数，每个课程阶段的切换点会全部错位。
> 详见 [04 · 附：课程学习](04-reward-design.md#12-附课程学习)。

---

## 2. 真实耗时（RTX 4090 实测）

| 阶段 | 耗时 | 占比 |
|---|---|---|
| JAX 首次编译 | **9–10 分钟** | 11% |
| 训练 1.31 亿样本 | ~75 分钟 | 72% |
| 11 次评测 + 存档 | ~15 分钟 | 16% |
| **合计** | **~92 分钟** | |

**吞吐**：约 **32,000 样本/秒**（512 环境，实测稳定）。

### 为什么估时容易估错

早期版本我估的是 50 分钟，实际 92 分钟。差在**评测**：
每次评测要跑完整 episode，约 4 分钟，11 次就是 15 分钟。
单看训练日志的样本增速会漏掉这部分。

> 估时公式：`总时长 ≈ 编译 10 min + 样本数 / 吞吐 + 评测次数 × 4 min`

---

## 3. 编译期：9 分钟没有任何输出

这是最容易误判为"卡死"的阶段。日志会停在这里：

```
[Poly ref data] Done processing
RuntimeWarning: overflow encountered in cast
[Compiling module jit_generate_eval_unroll for GPU] Very slow compile?
```

**全是正常的。**

- `Very slow compile?` 是 XLA 一旦超过阈值就自动打印的提示，不是报错
- `MINIDUCK_PPO 0 elapsed_s 330` 表示"330 秒了，样本数还是 0"——**还在编译**

**判断标准**：看到**非零**样本数（如 `MINIDUCK_PPO 163840`）才算真正开训。

---

## 4. 启动方式：必须与终端解耦

### 三种方式对比

| 方式 | 断线后 | 风险 |
|---|---|---|
| 直接前台跑 | ❌ 进程被杀 | 误按 `Ctrl-C` 直接损失全部进度 |
| `tmux` | ✅ | 容易搞混"我在不在 tmux 里" |
| **`setsid nohup`** | ✅ | **推荐**，不依赖任何交互 |

```bash
setsid nohup python -u miniduck.py train --output outputs/run01 \
  > outputs/run01.log 2>&1 < /dev/null &
```

- `setsid`：创建新会话，脱离控制终端
- `nohup`：忽略 SIGHUP
- `< /dev/null`：断开标准输入，避免后台进程被挂起

### 踩过的坑

| 坑 | 现象 | 结论 |
|---|---|---|
| tmux 里再 `tmux new` | `sessions should be nested with care` | 已在 tmux 内，直接用当前会话 |
| 非 tmux 窗口按 `Ctrl-B` | 终端里出现 `^B^B^B` | 说明不在 tmux 里，`Ctrl-B` 只是普通字符 |
| 编译期误按 `Ctrl-C` | 训练被杀，损失 7 分钟 | **编译期不要按任何键** |

---

## 5. 监控

### 看进度

```bash
tail -n 3 outputs/run01.log
```

正常输出形如：

```
MINIDUCK_PPO 130908160 elapsed_s 5483
MINIDUCK_PPO 131072000 elapsed_s 5489
MINIDUCK_PPO 131072000 elapsed_s 5499    ← 最后一行样本数不再增长，说明进入评测
```

### 看训练质量

```bash
python - <<'PY'
import json
rows = [json.loads(l) for l in open("outputs/run01/metrics.jsonl") if l.strip()]
ev = [r for r in rows if "eval/episode_swing_peak" in r]
for r in ev:
    print(f"swing {r['eval/episode_swing_peak']:.3f} | "
          f"reward {r['eval/episode_reward']:.1f} | "
          f"len {r['eval/avg_episode_length']:.0f}")
PY
```

**关键指标**：`eval/episode_swing_peak`（抬脚峰值）。
它从基线值 2.6 跃升到 4.8 的那一次评测，就是步态开始形成的信号。

### 判断进程是否还活着

```bash
pgrep -af miniduck
```

无输出 = 进程已结束（正常结束或崩溃，看日志末尾）。

---

## 6. Checkpoint

```
outputs/run01/checkpoints/
├── 000013107200     # 10%
├── 000026214400     # 20%
├── ...
└── 000131072000     # 100%
```

共 11 个。**导出时必须用最后完成的那个**——如果某次存档还没写完就中断，
目录存在但文件不全，导出会失败。

**确认方法**：

```bash
python tools/status.py outputs/run01
```

---

## 7. 常见异常

| 现象 | 原因 | 处理 |
|---|---|---|
| `Use a new output directory with at least 1.5GB free` | 输出目录已存在 | **不要预建目录**，换新路径 |
| 10 分钟无输出 | 还在编译 | 再等 5 分钟 |
| 样本数停了但进程还在 | 正在评测 | 等 4 分钟 |
| `CUDA out of memory` | 同卡有其他任务 / `num_envs` 过大 | `nvidia-smi` 查占用 |
| 训练完 loss 正常但不会走 | **奖励设计问题** | 见 [04](04-reward-design.md) |

---

## 8. 什么时候该停

不要等到 92 分钟跑完才发现不对。**在 10%（约 20 分钟）时看一次**：

| 观察 | 判断 | 动作 |
|---|---|---|
| `swing_peak` 明显高于基线 | 奖励改对了 | 让它跑完 |
| `swing_peak` 与基线持平 | 奖励不足以驱动迈步 | **立刻停**，改奖励重跑 |

一次错误的 92 分钟 = 两次正确的 45 分钟。
先把"能不能学"确认了，再谈"学得好不好"。
