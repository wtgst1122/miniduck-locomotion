# 02 · 环境搭建

> 这一篇解决一个具体问题：**为什么"照文档装"仍然跑不起来。**
> 答案通常不是版本选错了，而是**动态库加载顺序**或**容器运行时限制**。

---

## 1. 先看驱动，再看 CUDA

### 最常见的误解

> "我的机器是 CUDA 12，是不是装不了 CUDA 13 的 JAX？"

**不是。** `pip install jax[cuda13]` 会把 CUDA 运行时（`nvidia-*` 系列 wheel）
**一起装进 Python 环境**。系统里装没装 CUDA Toolkit，几乎不影响。

真正决定成败的只有一项：**NVIDIA 驱动版本**。

| 驱动版本 | 可选路线 | 说明 |
|---|---|---|
| **≥ 580** | CUDA 13 | 首选，与 JAX 0.9.2 + `jax-cuda13-plugin` 匹配 |
| 550 左右 | CUDA 12 | 能跑，但需要换轮子并**重跑 preflight** |
| < 525 | — | 升级驱动，没有别的办法 |

### 判定流程

```
nvidia-smi
  └─ 看顶部 "Driver Version: xxx.xx"
       ├─ ≥ 580  → 装 cuda13 轮子
       └─ < 580  → 装 cuda12 轮子，并重新验证
```

**不要看 `nvcc --version`**：那反映的是系统 CUDA Toolkit，与运行时无关。

---

## 2. cuDNN 被系统库抢占

### 症状

```
E cuda_dnn.cc:454] Loaded runtime CuDNN library: 9.8.0
                   but source was compiled with: 9.12.0
jax.errors.JaxRuntimeError: INTERNAL: RET_CHECK failure
  (external/xla/xla/service/gpu/gpu_compiler.cc) dnn_support != nullptr
```

### 根因

容器自带的 `/lib/x86_64-linux-gnu/libcudnn.so.9` 版本为 **9.8**，
而 XLA 需要 **≥ 9.12**。动态链接器的默认搜索顺序是系统路径优先，
所以即使 pip 里装了 9.20，实际加载的仍是旧版。

### 三步定位

```bash
# ① pip 里装的是哪个版本
pip list | grep -i cudnn

# ② 系统里是不是也有一份
ldconfig -p | grep -i cudnn

# ③ pip 那份在哪个目录
python -c "import nvidia.cudnn as c; print(list(c.__path__)[0])"
```

> ⚠️ 注意：`nvidia.cudnn.__file__` 是 `None`，因为它是**命名空间包**。
> 用它判断"是否安装"会得到错误结论，必须用 `__path__`。

### 修复

让 pip 的库排在系统库之前：

```bash
export LD_LIBRARY_PATH=$(
  ls -d $CONDA_PREFIX/lib/python3.13/site-packages/nvidia/*/lib | tr '\n' ':'
)$LD_LIBRARY_PATH
```

验证：

```bash
python -c "import jax; print(jax.devices())"
# 期望： [CudaDevice(id=0)]
```

### 为什么必须写进环境脚本

这个变量只在当前 shell 生效。新开终端、重启容器、`tmux new` 都会丢失，
表现为"昨天能跑，今天又报同样的错"。

见本文末尾的 [可复用环境脚本](#6-一个可复用的环境脚本)。

> **经验规则**：凡是"能 import 但一跑就 `INTERNAL`"的报错，
> 先怀疑动态库加载顺序，而不是代码逻辑。

---

## 3. 版本矩阵

训练框架对版本极其敏感。下表是本仓库验证过的组合，**不要单独升级其中任何一项**。

| 组件 | 版本 | 备注 |
|---|---|---|
| Python | 3.13.11 | conda 环境 |
| jax | 0.9.2 | |
| jaxlib | 0.9.2 | |
| jax-cuda13-pjrt | 0.9.2 | CUDA 13 运行时 |
| jax-cuda13-plugin | 0.9.2 | |
| mujoco | 3.6.0 | |
| mujoco-mjx | 3.6.0 | GPU 并行物理 |
| brax | 0.14.2 | PPO 实现 |
| numpy | 2.4.0 | |
| onnxruntime | 1.24.4 | 部署侧推理 |

**为什么强调锁版本**：CUDA wheel 与驱动不匹配时，
报出的往往不是"版本不兼容"，而是 `dnn_support != nullptr` 这类底层错误。
等到那时再排查，成本已经是重装的两倍。

---

## 4. conda 频道失效

### 症状

```
UnavailableInvalidChannel: HTTP 404 Not Found for channel anaconda/pkgs/pro
```

### 根因

镜像站已下架 `pkgs/pro` 与 `pkgs/free`，但容器 `.condarc` 里仍写着这两个频道，
导致**连元数据都拉不到**，任何 `conda create` 都会失败。

### 修复（不改配置文件，直接绕过）

```bash
conda create -n miniduck-training python=3.13.11 pip -y \
  --override-channels \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
```

`--override-channels` 的含义：**忽略配置文件里的频道，只用本条命令指定的**。

### 如果仍然失败

```bash
conda config --remove-key channels
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
conda config --set channel_priority strict
conda config --show channels     # 应只剩一条
```

---

## 5. 容器环境的三个限制

| 限制 | 表现 | 应对 |
|---|---|---|
| **无 systemd** | `systemctl enable ssh` 报错 | 跳过；用平台提供的 SSH |
| **系统盘会随实例释放清空** | 重装后 conda 环境和 checkpoint 全丢 | 环境与输出全部放数据盘 |
| **用户名不是 `student`** | 照抄示例命令失败 | 先 `whoami` 确认真实用户名 |

### 环境落盘（最重要的一条）

```bash
mkdir -p ~/data/envs
conda config --prepend envs_dirs ~/data/envs
conda config --show envs_dirs
# 期望第一行是 /root/data/envs
```

之后 `conda create -n xxx` 会自动建在数据盘。
**不做这一步，一次容器重装就要多花 30–60 分钟重装环境。**

### 路径选择原则

```
数据盘（持久）  → conda 环境、outputs/、checkpoints/、policy/
系统盘（易失）  → 临时脚本、日志
```

---

## 6. 一个可复用的环境脚本

把以下内容保存为 `~/env.sh`，每次新开 shell 只需 `source ~/env.sh`：

```bash
#!/bin/bash
# ① 让 pip 的 CUDA 库优先于系统库（修 dnn_support 报错）
export LD_LIBRARY_PATH=$(
  ls -d /root/data/envs/miniduck-training/lib/python3.13/site-packages/nvidia/*/lib \
    2>/dev/null | tr '\n' ':'
)$LD_LIBRARY_PATH

# ② JAX 运行时开关
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_DEFAULT_MATMUL_PRECISION=highest
export OPENBLAS_NUM_THREADS=1
export JAX_PLATFORMS=cuda,cpu

# ③ 激活环境并进入工程目录
source /opt/conda/etc/profile.d/conda.sh
conda activate miniduck-training
cd /root/data/miniducktraining_classroom
```

**验证脚本生效**：

```bash
source ~/env.sh
python -c "import jax; print(jax.devices())"
# 期望：[CudaDevice(id=0)]
```

---

## 7. 安装顺序（照此执行）

```bash
# 1. 系统依赖（容器常缺，缺了后面渲染会失败）
apt-get update && apt-get install -y \
  tmux ffmpeg libgl1 libegl1 libglfw3 libosmesa6

# 2. 环境
conda create -n miniduck-training python=3.13.11 pip -y \
  --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
conda activate miniduck-training

# 3. 依赖（分两步，锁文件不同）
python -m pip install --upgrade pip
python -m pip install -r environment/server.lock.txt
python -m pip install -r environment/cuda13.txt

# 4. 一致性检查
python -m pip check
# 期望：No broken requirements found.
```

**`pip check` 不是可选项。** 它能在你花 10 分钟编译之前，
发现"两个包互相要求不同版本的 numpy"这类问题。

---

## 8. 环境搭好后的确认清单

- [ ] `nvidia-smi` 驱动 ≥ 580
- [ ] `python -c "import jax; print(jax.devices())"` → `[CudaDevice(id=0)]`
- [ ] `pip check` → `No broken requirements found.`
- [ ] `conda config --show envs_dirs` 第一行是数据盘
- [ ] `python miniduck.py doctor --require-gpu` 通过
- [ ] `df -h` 数据盘可用 ≥ 40 GB

全部通过再进 [03 · 训练流程](03-training.md)。
