# 06 · 故障排查

> 按"你看到什么"组织，不按"它属于哪个模块"组织。
> 因为报错的人只知道症状，不知道根因在哪一层。

---

## 速查表

### 环境

| 症状 | 第一步检查 | 根因 | 修法 |
|---|---|---|---|
| `JAX is not using a GPU` | `python -c "import jax;print(jax.devices())"` | 环境变量缺 `JAX_PLATFORMS` | `export JAX_PLATFORMS=cuda,cpu` |
| `dnn_support != nullptr` | `ldconfig -p \| grep cudnn` | 系统 cuDNN 抢占了 pip 的 | 见 [§1](#1-dnn_support--nullptr) |
| `Loaded runtime CuDNN 9.8.0 but compiled with 9.12.0` | `pip list \| grep cudnn` | 同上 | 同上 |
| `UnavailableInvalidChannel ... pkgs/pro` | `conda config --show channels` | 镜像站下架旧频道 | `--override-channels` |
| `PackagesNotFoundError: python=3.13.11` | `conda search python` | 频道里没有该小版本 | 降到 `python=3.13` |
| `No module named 'mujoco_playground'` | `echo $PYTHONPATH` | 缺 vendor 路径 | 加 `vendor/` 到 `PYTHONPATH` |
| `SyntaxError: invalid non-printable character U+FEFF` | `hexdump -C file \| head -3` | 文件带 BOM | 读写时 `replace('\ufeff','')` |

### 训练

| 症状 | 第一步检查 | 根因 | 修法 |
|---|---|---|---|
| `Use a new output directory with at least 1.5GB free` | `ls outputs/` | 目录已存在 | **不要预建**，换新路径 |
| `sessions should be nested with care` | `echo $TMUX` | 已在 tmux 内 | 直接用当前会话 |
| 终端出现 `^B^B^B` | 提示符 | 不在 tmux 里 | 用 `setsid nohup` |
| 10 分钟无任何输出 | 看有无 `Compiling module` | 还在编译 | 再等 5 分钟 |
| 样本数不增长、进程还在 | `nvidia-smi` | 正在评测 | 等 4 分钟 |
| `CUDA out of memory` | `nvidia-smi` | 同卡有别的任务 | kill 或减 `num_envs` |
| 训练完成但不会走 | 看 `peak_sole_clearance` | **奖励结构问题** | 见 [04](04-reward-design.md) |
| `--seed` 改了不生效 | `grep -rn "20261028" --include=*.py .` | 种子是代码默认值 | 用 CLI 显式传参 |

### 导出与评测

| 症状 | 第一步检查 | 根因 | 修法 |
|---|---|---|---|
| `Fresh output required` | `ls 目标目录` | 输出文件已存在 | 换新路径 |
| `combined144 needs its exact geometry72 control` | 有无 geometry72 报告 | 前置套件未跑 | 先跑 `geometry72` |
| ONNX 加载失败 | `cat policy/*.json` | json 与 onnx 不配对 | 两个文件必须同批导出 |
| parity 误差 > 1e-5 | 看导出日志 | 精度丢失 / dtype 不一致 | 检查 float32 |
| `EGL` 相关报错 | — | 无显示器渲染后端 | 改 `MUJOCO_GL=osmesa` |

### 终端与传输

| 症状 | 根因 | 修法 |
|---|---|---|
| 中文路径变成 `__________` | 终端编码非 UTF-8 | `chcp 65001`（Windows） |
| scp 连不上 | 端口不是 22 | `-P <端口>`（大写） |
| `Permission denied` 写入本地 | 目录权限 / 沙箱 | 换可写目录 |
| 断线后训练没了 | 前台运行 | `setsid nohup` |

---

## 详解：五个最耗时的坑

### 1. cuDNN 动态库冲突（dnn_support 报错）

**完整报错**

```
E cuda_dnn.cc:454] Loaded runtime CuDNN library: 9.8.0
                   but source was compiled with: 9.12.0
jax.errors.JaxRuntimeError: INTERNAL: RET_CHECK failure
  (external/xla/xla/service/gpu/gpu_compiler.cc:2641) dnn_support != nullptr
```

**为什么难查**：报错本身不提"版本冲突"，只说 `dnn_support` 为空。
真正的原因在上一行的 `Loaded runtime CuDNN ... 9.8.0`。

**三步定位**

```bash
pip list | grep -i cudnn          # pip 里是 9.20
ldconfig -p | grep -i cudnn       # 系统里是 9.8  ← 嫌犯
python -c "import nvidia.cudnn as c; print(list(c.__path__)[0])"
```

**修复**

```bash
export LD_LIBRARY_PATH=$(
  ls -d $CONDA_PREFIX/lib/python3.13/site-packages/nvidia/*/lib | tr '\n' ':'
)$LD_LIBRARY_PATH
```

**为什么反复复发**：这个变量只作用于当前 shell。
新开终端就丢，表现为"昨天能跑今天不能"。必须写进 `~/env.sh` 并在每个新 shell `source`。

---

### 2. 训练完成但机器人不动

**症状**：损失收敛、样本跑满、不报错，但 `progress_ratio ≈ 0`、`peak_sole_clearance = 1e-07`。

**四步定位（按成本递增）**

```bash
# ① 看奖励构成，alive 是不是占了一半以上
python - <<'PY'
import json
r = [json.loads(l) for l in open("outputs/run01/metrics.jsonl")][-1]
print({k: v for k, v in r.items() if k.startswith("eval/episode_reward")})
PY

# ② 剥掉仿真，单独测网络输出幅度
python -c "
import onnxruntime as ort, numpy as np
s = ort.InferenceSession('policy/miniduck_policy.onnx')
n = s.get_inputs()[0].name
f = lambda o: s.run(None, {n: o.reshape(1,-1).astype(np.float32)})[0][0]
b = np.zeros(75)
print('max|a| =', abs(f(b)).max())
"

# ③ 查配置是否被污染
cat outputs/run01/run_config.json | grep -E "from_random|restore|num_envs"

# ④ 读 step() 里的奖励计算
grep -n "clip" <环境实现>.py | grep reward
```

**根因**：`reward = clip(sum, 0, 10000)` 把负项抹平，静止成了最优解。
详见 [04 · 奖励设计](04-reward-design.md)。

**判断"是不是这个病"的一句话**：
> 如果 `alive` 奖励拿到满分，而 `progress` 接近 0——它没在学走路，它在学"别摔倒"。

---

### 3. 输出目录必须全新

**症状**

```
ValueError: Use a new output directory with at least 1.5GB free
```

**根因**：脚本要求目录**不存在**，由它自己创建。
`mkdir -p outputs/run01` 反而制造了冲突。

**规则**：

| 做法 | 结果 |
|---|---|
| `mkdir -p outputs/run01` 再训练 | ❌ 报错 |
| 直接 `--output outputs/run02` | ✅ 自动创建 |

**同类问题**：评测工具的 `Fresh output required` 是同一个逻辑。

---

### 4. 会话与长任务

**三种失败模式**

| 场景 | 表现 | 结论 |
|---|---|---|
| tmux 里再 `tmux new` | `sessions should be nested` | 已在 tmux，直接用当前会话 |
| 非 tmux 里按 `Ctrl-B` | 终端显示 `^B^B^B` | 不在 tmux，快捷键无效 |
| 编译期误按 `Ctrl-C` | 进程被杀 | **编译期不要按任何键** |

**唯一可靠方案**

```bash
setsid nohup python -u miniduck.py train --output outputs/run01 \
  > outputs/run01.log 2>&1 < /dev/null &
```

三个参数缺一不可：

- `setsid` → 新会话，脱离控制终端
- `nohup` → 忽略挂断信号
- `< /dev/null` → 断开标准输入，防止被挂起

---

### 5. 种子改了不生效

**症状**：把配置文件里的 `seed` 从 20261028 改成 20261029，`run_config.json` 仍记录 20261028。

**根因**：种子是代码里的 argparse 默认值，不在配置文件里：

```python
parser.add_argument('--seed', type=int, default=20261028)
```

**为什么 `--help` 查不到**：`miniduck.py` 是分发器，子命令的参数不会出现在顶层 help 里。

**定位方法**

```bash
grep -rn "20261028" --include=*.py .
```

**修法**：显式传参，并在启动 30 秒后复核：

```bash
python -u miniduck.py train --output outputs/run02 --seed 20261029 > log 2>&1 &
grep -i seed outputs/run02/run_config.json   # 必须是新值
```

> **通用经验**：任何"配置改了但没生效"，先 grep 硬编码默认值。
> 配置文件的优先级永远低于代码默认值——除非代码明确读它。

---

## 排查原则

1. **先保留原始报错，再动手。** 第一条 traceback 最有价值，后续报错往往是它的连锁反应。
2. **一次只改一个变量。** 同时改三处，成功也不知道是哪处的功劳。
3. **能复现的错误才有价值。** 修完立刻跑一遍同样的命令确认。
4. **记录修法，不只是记住。** 这个文件本身就是产物。
