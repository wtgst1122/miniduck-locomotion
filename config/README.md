# config/

真机运行配置。

| 文件 | 说明 |
|---|---|
| `duck_config.json` | 一台实际机器标定后的配置（2026-12-03） |

## 使用前必读

**这个文件只对某一台机器有效。**

`joints_offsets` 记录的是每个舵机在机械零位时的**绝对编码读数**，
它取决于舵机怎么装上去的——换机器、拆装舵机、换舵机都必须重新标定。

直接复制到另一台机器，表现为"能站起来但站歪、走起来往一边偏"，
**而且不会报任何错**。

## 字段说明

完整说明见 [docs/07-hardware.md](../docs/07-hardware.md)：

- [字段总览](../docs/07-hardware.md#2-字段总览)
- [`joints_offsets` 怎么读](../docs/07-hardware.md#3-joints_offsets-怎么读最容易误解的一项)
- [`imu_upside_down` 配错的后果](../docs/07-hardware.md#5-imu_upside_down最容易出事的一项)
- [应用流程与回滚](../docs/07-hardware.md#8-应用一份新配置的流程)

## 快速检查

```bash
# IMU 朝向必须和实物一致
python3 -c "import json;print(json.load(open('config/duck_config.json'))['imu_upside_down'])"

# 应用到机器上之前先备份
cp ~/Open_Duck_Mini_Runtime-2/duck_config.json \
   ~/Open_Duck_Mini_Runtime-2/duck_config.json.bak.$(date +%F)
```
