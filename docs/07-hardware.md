# 07 · 真机配置与零位标定

本次[实机测试录像与观察记录](../reports/RESULTS.md#hardware)对应 [hardware 目录](../policy/hardware/)中的策略和配置。两份策略文件与仿真版本同名，请按目录配对使用。

> 仿真里机器人永远从"完美零位"开始；真机上每个舵机装上去的角度都是随机的。
> `duck_config.json` 就是用来消除这个差距的文件。
>
> 本文分两部分：**上半部分解释这个文件**，**下半部分是完整的标定操作流程**。
> 示例数值来自本机实测（2026-12-03）。

---

## 第一部分 · 这个文件是什么

### 1. 四个作用

`duck_config.json` 放在运行时目录（`~/Open_Duck_Mini_Runtime-2/`），启动时读取：

| 作用 | 字段 |
|---|---|
| 每个舵机的**零位在哪** | `joints_offsets` |
| IMU 是**正装还是倒装** | `imu_upside_down` |
| 上电瞬间的**重力沉降补偿** | `startup_settle_offsets_rad` |
| 头部**外设开关** | `expression_features` |

**它不是策略文件，不是模型参数，也不影响仿真。** 只影响真机。

### 2. 字段总览

```json
{
  "imu_upside_down": true,
  "joints_offsets": { "left_hip_yaw": 2.4850, "...": 0 },
  "startup_settle_offsets_rad": {},
  "expression_features": { "eyes": false, "...": false }
}
```

| 字段 | 类型 | 缺失/配错的后果 |
|---|---|---|
| `imu_upside_down` | bool | **姿态全反，上电即倒** |
| `joints_offsets` | 10 关节 → 弧度 | 姿态整体偏移，走起来往一边歪 |
| `startup_settle_offsets_rad` | 关节 → 弧度 | 上电瞬间腿部因重力下垂 |
| `expression_features` | 6 个 bool | 外设不响应（不影响行走） |

### 3. `joints_offsets` 怎么读（最容易误解的一项）

**不是"偏了多少度"。**

错误理解：`left_hip_yaw: 2.485` = "这个关节偏了 142 度"。

**正确理解**：它是该关节在**机械零位**时，舵机编码器读到的**绝对角度**。

舵机装到机构上时，内部编码器朝向是任意的——可能朝上、朝下、朝侧面。
所以读数落在 **±180° 内是正常的**，数值大小本身不代表误差大小。

**判断标对没标对，不看数值，看结果**：站得直不直、双腿对不对称、足底是否同时着地。

### 4. 本机实测配置

> 来源：本机标定结果，2026-12-03。**仅对这一台有效。**

| 关节 | 弧度 | 角度 |
|---|---|---|
| `left_hip_yaw` | +2.4850 | +142.4° |
| `left_hip_roll` | +0.0997 | +5.7° |
| `left_hip_pitch` | +0.8314 | +47.6° |
| `left_knee` | −0.1427 | −8.2° |
| `left_ankle` | +0.1795 | +10.3° |
| `right_hip_yaw` | −0.0061 | −0.3° |
| `right_hip_roll` | −0.6780 | −38.8° |
| `right_hip_pitch` | −2.0049 | −114.9° |
| `right_knee` | +0.6964 | +39.9° |
| `right_ankle` | −2.1752 | −124.6° |

**左右差异很大，这是正常的：**

| 关节 | 左 | 右 | 差异 |
|---|---|---|---|
| hip_yaw | +142.4° | −0.3° | 142.7° |
| hip_pitch | +47.6° | −114.9° | 162.5° |

左右腿舵机镜像安装，主轴朝向相反，即使机械姿态完全对称，编码器读数也差近 180°。
**不要靠比较左右数值判断标定是否正确。**

### 5. `imu_upside_down`：最容易出事的一项

| 配置值 | 实物安装 | 标定命令 |
|---|---|---|
| `true` | IMU 芯片**朝下** | `calibrate-imu --upside-down` |
| `false` | IMU 芯片**朝上** | `calibrate-imu`（不加参数） |

**配错了不会报错，不会崩溃。** 表现为：上电后机器人朝反方向倒。
因为程序把重力方向算反了，"保持直立"的输出变成了"加速倾倒"。

---

## 第二部分 · 标准标定流程

> 六步，**顺序不能换**。前三步是采集与验证，后三步是生成配置并验收。
> 每一步都有"预期结果"，不通过就停，不要往下走。

### 前置：环境与接线

**接线（必须断电操作）**

```bash
# 上电前检查
# ① 舵机总线：左腿 ID 20–24，右腿 ID 10–14
# ② 舵机驱动板固定牢，不压线
# ③ IMU 安装方向记下来（正装还是倒装）
# ④ 电池、舵机总线、控制器供电、数据线四路都接好
```

**环境**

```bash
conda activate duck313
cd ~/miniduck_runtime

# 补充 I2C 与 GPIO 支持
python -m pip install "adafruit-extended-bus>=1.0.2,<2" "gpiod>=2.3,<3"
python -m pip check
```

**预期**：`No broken requirements found.`

```bash
python hardware_setup.py api
python -c "import numpy, onnxruntime; print('Core imports OK')"
```

**预期**：输出 `rustypot.feetech` 相关 API 存在，且 `Core imports OK`。

> 这两步只检查导入，**不会驱动舵机**。检查不过先解决，别通电。

**串口延迟（容易漏）**

USB 转串口的默认延迟是 16 ms，对 50 Hz 控制回路来说太大。加一条 udev 规则把它降到 1 ms：

```
SUBSYSTEM=="usb-serial", DRIVER=="ftdi_sio", ATTR{latency_timer}="1"
```

---

### 第一步：足底微动开关四态测试

```bash
cd ~/miniduck_runtime
python hardware_setup.py contacts --seconds 20
```

**动作**：20 秒内依次按下、松开左右脚的开关。

**预期输出**（顺序固定：左、右）：

| 操作 | 期望读数 |
|---|---|
| 两个都松开 | `[False, False]` |
| 只按左 | `[True, False]` |
| 只按右 | `[False, True]` |
| 两个都按 | `[True, True]` |

**失败分支**

| 现象 | 原因 |
|---|---|
| 左右反了 | 开关接线接到另一侧 |
| 某个一直 `True` | 开关常闭 / 线短接 |
| 某个一直 `False` | 开关未接 / GPIO 未使能 |
| 全都没反应 | `gpiod` 未装，或 DT overlay 未启用 |

> 这一步**必须在标定之前**做。触地信号错了，后面所有标定都是在错误信号上做的。

---

### 第二步：IMU 标定

**先确认 I2C 总线**

```bash
i2cdetect -l
```

> ⚠️ 总线编号因镜像而异，**不要照抄别人的 `bus-1`**。
> Orange Pi 上要先启用物理引脚 3/5 的 I2C。

**再标定**

```bash
cd ~/miniduck_runtime

# IMU 倒装（芯片朝下）用这条
python hardware_setup.py calibrate-imu --upside-down

# IMU 正装（芯片朝上）去掉参数
# python hardware_setup.py calibrate-imu
```

**动作**：按提示改变传感器朝向，在几个稳定姿态上**各停留一会儿**。
必须包含一段**完全静止**的时间，用于陀螺仪零偏估计。

**预期**：标定状态输出 `[3, 3, 3, 3]`。

**确认文件已保存**

```bash
ls -l ~/.config/miniduck/imu_calib_data.pkl
```

**失败分支**

| 现象 | 原因 |
|---|---|
| 状态不是 `[3,3,3,3]` | 某个轴向数据不足，回到该姿态重做 |
| 文件不存在 | 标定未完成就退出了 |
| 上电后往反方向倒 | **`imu_upside_down` 与实物不符** ← 最常见 |

> 标定完成后，`duck_config.json` 里的 `imu_upside_down` 必须和**本次标定用的参数一致**。
> 标定用 `--upside-down`，配置就必须是 `true`，不能一个对一个错。

---

### 第三步：站立姿态对齐

**这一步不用工具，用眼睛。**

| 检查项 | 标准 |
|---|---|
| 侧视对齐 | 从侧面看，左右腿、左右脚齐平 |
| 足底板平行 | 两个足底板与地面平行 |
| 开关同时触发 | 两个足底板都贴地，前后微动开关都能被压到 |

**为什么先做这一步**：逐关节调 offset 之前，机器人得先有一个"大致正确"的站姿。
否则每个关节都在补别人的误差，越调越乱。

---

### 第四步：逐关节 soft offset

```bash
cd ~/Open_Duck_Mini_Runtime-2/scripts
python find_soft_offsets.py
```

**流程**（脚本会逐关节提示）：

1. 脚本报出一个关节名
2. 通过工具**释放**该关节（卸力）
3. **用手**把它对齐到标准姿态
4. 确认，脚本记录该关节的 offset
5. 下一个关节

**要点**

- 一次只调一个关节，其余关节保持锁定
- 对齐标准是**机械外观**（腿直、脚平），不是数值
- 脚本输出的 offset 就是 `joints_offsets` 里那个数

**失败分支**

| 现象 | 原因 |
|---|---|
| 关节没卸力，掰不动 | 释放命令未执行 |
| 调完保存后姿态又歪了 | 调 next 关节时碰到了已调好的 |
| 某个关节怎么调都不对 | 该舵机可能装反（> 180°），需要重装 |

---

### 第五步：保存并验收 homing

保存后**必须重新上电**，让运行时用新配置做一次 homing。

**预期**：上电后自动摆正到站立姿态，姿态误差 **≤ 0.10 rad**。

**失败分支**

| 现象 | 原因 | 处理 |
|---|---|---|
| 姿态误差 > 0.10 rad | 某个关节 offset 不对 | 回滚备份，重做第四步 |
| 上电直接倒 | `imu_upside_down` 错 | 改这一个字段，不要动 offsets |
| 站得住但明显歪 | 左右不对称 | 重做第三步的对齐 |

**回滚**

```bash
cp duck_config.json.bak.$(date +%F) duck_config.json
```

---

### 第六步：键盘六方向测试

homing 过了不代表能走。用键盘发六方向指令，**每个方向至少走 5 秒**。

| 观察 | 判断 |
|---|---|
| 直行不持续偏向一侧 | 零位正确 |
| 前进/后退都能动 | 关节方向没反 |
| 转向时身体不画大圈 | 髋 yaw 标定正确 |
| 走 30 秒不发热异常 | 舵机负载正常 |

**这一步是最终验收。** 前三步都是"静态正确"，只有实际走一段才能发现动态问题。

---

### 标定完成检查表

- [ ] 微动开关四态全部正确
- [ ] IMU 标定状态 `[3,3,3,3]`，`imu_calib_data.pkl` 已生成
- [ ] `imu_upside_down` 与实物安装一致
- [ ] 侧视双腿齐平、足底板平行
- [ ] 10 个关节 offset 全部记录并写入 `duck_config.json`
- [ ] homing 姿态误差 ≤ 0.10 rad
- [ ] 六方向各走 5 秒，不偏航、不异响

七项全过，这份配置才算可用。

---

## 第三部分 · 使用与维护

### 6. `startup_settle_offsets_rad` 为空意味着什么

```json
"startup_settle_offsets_rad": {}
```

空对象 = **未配置上电沉降补偿**。

上电瞬间舵机通电，腿部在重力作用下会先"软一下"（下沉几度），然后才被拉回目标。
策略看到的第一帧姿态已经偏离预期。

| 情况 | 是否需要配 |
|---|---|
| 上电后能自己站稳 | 不需要，保持空 |
| 上电瞬间明显下沉、抖动 | 需要，对下沉明显的关节补初始补偿 |

> 本机保持为空——实测上电沉降不影响启动。

### 7. `expression_features`

```json
{ "eyes": false, "projector": false, "antennas": false,
  "speaker": false, "microphone": false, "camera": false }
```

头部外设开关。全 `false` = **无头配置**，只测行走。

与仿真模型 `scene_flat_terrain_no_head.xml`（no_head 版 MJCF）一致：
仿真和真机都不带头部，避免头部质量与线缆干扰行走数据。

### 8. 应用一份新配置

```bash
cd ~/Open_Duck_Mini_Runtime-2

# ① 备份（-n 不覆盖已有备份）
cp -n duck_config.json duck_config.json.bak.$(date +%F)

# ② 先对比，别直接覆盖
python3 - <<'PY'
import json
a = json.load(open("duck_config.json"))["joints_offsets"]
b = json.load(open("duck_config.proposed.json"))["joints_offsets"]
for k in a:
    d = b.get(k, 0.0) - a[k]
    print(f"{k:16s} {a[k]:+8.4f} -> {b.get(k,0.0):+8.4f}  Δ{d:+.4f}"
          + ("   <-- 变了" if abs(d) > 0.01 else ""))
PY

# ③ 确认差异可接受后再替换
cp duck_config.proposed.json duck_config.json

# ④ 上电跑 homing，检查姿态误差 ≤ 0.10 rad
```

| 差异 | 含义 | 动作 |
|---|---|---|
| 全部 Δ ≈ 0 | 只是备份副本 | 无需替换 |
| 个别 Δ 0.01–0.05 rad | 微调过 | 可替换，之后验 homing |
| 某关节 Δ > 0.1 rad | 该关节重新装配过 | **先检查实物**，不要盲刷 |
| `imu_upside_down` 不同 | 两份对 IMU 朝向判断相反 | 最高优先级，先确认实物 |

### 9. 什么时候必须重标

**这个文件不可跨机器复制。**

| 情况 | 原因 |
|---|---|
| 换一台机器人 | 装配误差不同 |
| 拆装过任何一个舵机 | 该关节编码器朝向变了 |
| 更换舵机 | 新舵机绝对零位不同 |
| 更换 IMU 或改变安装方向 | `imu_upside_down` 需同步改 |

> 抄别人的配置 = 把别人的装配误差当成自己的零位。
> 表现是"能站但站歪"，不会报任何错。

### 10. 与本文档其他部分的关系

```
docs/07-hardware.md      ← 你在读：真机零位
        │
        ├── 影响：策略输出的每个关节目标（home + 0.25 × action）
        │        都会叠加 joints_offsets，零位错则整体偏移
        │
        └── 不影响：仿真训练与评测（仿真里没有装配误差）
```

**这解释了一个常见困惑**：仿真里走得很好，上真机却往一边歪——
八成不是策略问题，是 `joints_offsets` 错了。

排查顺序：

1. 先看 `imu_upside_down` 对不对
2. 再看 homing 姿态误差是否 ≤ 0.10 rad
3. 最后才怀疑策略
