# Q1 五点 PICO B 架构（防拔网线・板端 500 Hz 推理・可切换多权重）操作规程

本目录（Git 主分支：`agibot-X2-A3-Q1-model` 仓库 `Q1` 分支 `script/q1_deploy_yq52_onboard/`）是 Q1 板端 Split-B 部署的**唯一权威代码源**，统一承载 **5 点式 PICO**、**PC 串口 FGP 动捕服**、**笔记本 5 GHz `pico` 自动热点** 与 **Q1 RK3576 板端 500 Hz C++ HAL 推理**。

## 1. B 架构分工与防断线保护

| 端 | 职责与线程隔离 | 默认地址 / 性能实测 |
|---|---|---|
| **上位机 PC** (`pc/pc_pico_frontend_sender.py`) | 通过 `ctypes` 直连 `/opt/apps/roboticsservice/SDK/x64/libPXREARobotSDK.so` 收 90 Hz 五点 PICO 数据 -> 运行 SMPL-24 + Gauss-Newton Q1 可行性 IK 与 1.2s 直立标定 -> 50 Hz 发送 **864 字节 CRC32 二进制 UDP 帧**到 Q1 | PICO 路由器 IP `192.168.31.50/24` (`enxc84d4429331f`)；Q1 网口 `10.1.1.99 -> 10.1.1.100:19878`；IK + 发送约 5.7–7.9 ms，链路往返 RTT ~0.41 ms |
| **Q1 RK3576 板端** (`onboard/code/libyq52_hal_cpp.so` + `libyq52_fast_math.so` + `q1_onboard_yq52_bridge.py`) | C++17 `rclcpp` 500 Hz HAL (`cpu5`, `SCHED_RR 70`) + FastDDS 订阅 (`cpu6`, `SCHED_RR 65`) + 50 Hz `1T` FP32 ONNX (`cpu7`, `SCHED_RR 60`)；C++ 异步日志与 Python `Q1RuntimeRecorder` 隔离在空闲 A53 `cpu3` | 历史 Gate 5 INT8 实传感只读：`50 Hz` total **P50=3.799 ms / P99=7.059 ms / max=10.790 ms (0 次超 12/20 ms)**；ORT `P50=1.880 ms`；`500 Hz` HAL `dt P50=2.001 ms / max=6.438 ms` |

**防拔网线与真机安全红线**：
1. **拔网线/PICO 断流不趴机**：PC 端 UDP 或 PICO 数据中断超过 **220 ms**（实测 **228.50 ms**）自动平滑切回板端 `stand_hold` 站稳，直到手动按右 **A** 或键盘 `v` 重新进入跟踪。
2. **掉 SSH 不杀控制**：`launch_onboard_tmux.sh` 强制在 Q1 的 `screen` (`q1_onboard`) / `tmux` 中启动；主动模式下 `SIGHUP` 被忽略，网线拔掉 SSH 断开后控制器继续稳站在 Q1 上，插回网线 `screen -r q1_onboard` 即可接回控制台。
3. **传感器看门狗 & 无定时退出**：IMU 或关节反馈中断 > **80 ms** 由 C++ HAL 在 500 Hz 层立即连发 **5 帧零刚度阻尼 (`kp=0, kd=5`)**；主动模式禁止 `--duration` 与 `--exit-passive`。

---

## 2. 10 个可切换权重 (`models/registry.json`)

已预装 5 套模型，每套提供 FP32 和 INT8 两种精度。默认使用 FP32，在稳定的 50 Hz 发布周期内按 500 Hz 连续插值 10 步。迟到时自动缩短插值，`--max-ramp-steps` 可限制步数。

| 别名 (`--model <alias>`) | 精度 | 大小 | Schema | 迭代 | 特点与参考指标 |
|---|---|---|---|---|---|
| **`yq52_s2_ema`** *(默认)* | FP32 | 14.35 MB | `yq52_loco_track_xl_v1` | 100 | YQ-52 Stage-2 EMA，减少腰部和手臂微动 |
| `yq52_s2_ema_int8` | QUInt8 | 3.66 MB | `yq52_loco_track_xl_v1` | 100 | YQ-52 Stage-2 EMA 量化版 |
| `yq52_s1_ema_int8` | QUInt8 | 3.66 MB | `yq52_loco_track_xl_v1` | 6000 | YQ-52 Stage-1 EMA（`norm_clip=8`, 0.25s/4s blackout `hold12=100%`, `slip=20.3mm/s`；INT8 `real_rad_mean=0.0034`） |
| `yq50_3090_s2_int8` | QUInt8 | 2.97 MB | `yq50_q1_feasible_v7` | 300 | PICO 走路最佳 Stage-2 PPO（最快 ORT，`pico_w1=1.10x`, `OptB03=10.6mm`；`real_rad_mean=0.0029`） |
| `yq50_a100_s2_int8` | QUInt8 | 2.97 MB | `yq50_q1_feasible_v7` | 2300 | Dev-136 最高 Stage-2 PPO（`Dev=124.892`, `100% surv`；`real_rad_mean=0.0023`） |
| `yq51_a100_s1_int8` | QUInt8 | 3.66 MB | `yq51_loco_track_xl_v1` | 6000 | 上肢最锐利 Stage-1（`OptB03=10.68mm`, `FGP=17.8mm`；`real_rad_mean=0.0035`） |
| `yq52_s1_ema` | FP32 | 14.35 MB | `yq52_loco_track_xl_v1` | 6000 | `yq52_s1_ema_int8` 原版 FP32 备份 |
| `yq50_3090_s2` | FP32 | 11.75 MB | `yq50_q1_feasible_v7` | 300 | `yq50_3090_s2_int8` 原版 FP32 备份 |
| `yq50_a100_s2` | FP32 | 11.75 MB | `yq50_q1_feasible_v7` | 2300 | `yq50_a100_s2_int8` 原版 FP32 备份 |
| `yq51_a100_s1` | FP32 | 14.35 MB | `yq51_loco_track_xl_v1` | 6000 | `yq51_a100_s1_int8` 原版 FP32 备份 |

### 切换权重 / 装入后续 YQ-52 Stage-2 胜出权重
- 查看当前列表与默认权重：
  ```bash
  bash /home/run/q1_deploy_yq52_onboard/onboard/switch_model.sh --list
  ```
- 临时指定某次启动的权重（不改默认值）：
  ```bash
  bash launch_onboard_tmux.sh --stand-start --model yq50_3090_s2_int8
  ```
- 永久切换默认权重：
  ```bash
  bash /home/run/q1_deploy_yq52_onboard/onboard/switch_model.sh yq50_3090_s2_int8
  ```
- 安装新权重时会校验张量契约，生成 `_int8` 并启用 FP32。需要启用量化版时追加 `--default-int8`，跳过量化时追加 `--no-int8`。
  ```bash
  cd /home/yu/projects/Q1_deploy/q1_deploy_yq52_onboard
  CUDA_VISIBLE_DEVICES="" bash install_model.sh yq52_s2_winner /绝对路径/winner.onnx "YQ-52 Stage-2 PPO winner"
  bash preflight_onboard.sh
  bash sync_to_q1.sh
  ```

---

## 3. 上保护架两终端启动流程（真机实操）

> **每次发令前务必确认**：Q1 已进 `low_level_dev`（`/aima/hal/joint/command` 发布者为 0）、保护架已经承重、急停按钮在手、双脚平放地面净空。

### 终端 A — 上位机 PC (`yu@PC`)：启动 90 Hz PXREA 前端发包
确保 PICO 已连接小米路由器 (`192.168.31.1`) 并在 XRoboToolkit 中开启 Body Tracking：
```bash
cd /home/yu/projects/Q1_deploy/q1_deploy_yq52_onboard
bash pc/launch_pc_sender.sh --q1-ip 10.1.1.100
```
默认挂脖模式 `--pico-neck-hmd always`。正常头戴使用 `--pico-neck-hmd never`，自动识别使用 `--pico-neck-hmd auto`。按 Y 重新标定时保留该设置。

*(如使用模拟器离线复核，加 `--source mock --mock-jsonl <路径>`，真机发力前务必关闭一切 mock 进程。)*

### 终端 B — Q1 板端 (`ssh run@10.1.1.100`)：
1. **（可选）先只读空转 10 秒确认传感器与网络**：
   ```bash
   cd /home/run/q1_deploy_yq52_onboard/onboard
   bash launch_onboard_yq52.sh --readonly --duration 10
   ```
   确认终端显示 `PICO neutral ready`，且 `logs/.../command_500hz.jsonl` 字节数为 0。
2. **正式上保护架接管控制**（默认开启 `--stand-start`，自动在 `screen` 会话 `q1_onboard` 中运行）：
   ```bash
   cd /home/run/q1_deploy_yq52_onboard/onboard
   bash launch_onboard_tmux.sh --stand-start
   ```
   或指定模型：`bash launch_onboard_tmux.sh --stand-start --model yq50_3090_s2_int8`

### 运行按键与安全关机

| 操作 | PC / Q1 控制台键盘 | PICO 手柄 |
|---|---|---|
| 回站稳 `stand_hold`（保持主动站立） | `p` | 左手 **X** |
| 进入五点跟踪 `pico_tracker` | `v` | 右手 **A** |
| 进入串口衣服遥操 `human_smpl` | `t` | 右手 **B** |
| 站稳并重新 1.2s 直立标定 | `c` | 左手 **Y** |
| 准备退出力矩控制 | 仅 Q1 控制台 `q` | 无 |
| 确认退出力矩控制（发出 5 帧 `kp=0, kd=5` 阻尼后退出） | 仅 Q1 控制台 `q` 后 5 秒内按 `x` | 无 |

- **测试拔网线场景**：站稳或跟踪中直接拔掉以太网线，Q1 在 ~228 ms 内自动切换并维持 `stand_hold` 站稳；插回网线后在 PC 终端重新 `ssh run@10.1.1.100` 并执行 `screen -r q1_onboard` 即可恢复交互（脱离 `screen` 但保持后台运行：`Ctrl-a` 然后 `d`）。
- **正常关机**：先按左 **X** 或 `p` 站稳 -> 确认保护架/保护员接稳机器人重量 -> 键盘按 `q`，5 秒内按 `x` -> 等待 5 帧阻尼写盘完毕后断电。

---

## 4. Gate 1–5 离线与实机验证汇总

- **Gate 1（契约与红线）**：10/10 模型 SHA256 + ORT 张量契约通过；864B 二进制协议 + CRC32 通过；`--exit-passive`、主动 `--duration`、裸 TTY 启动均被硬件级拦截。
- **Gate 2（C++ Fast-Math 数值对齐）**：`yq52_s2_ema` 400 帧实录动作 x86_64 最大偏差 `obs=1.43e-06, goal=7.45e-06, fb=1.79e-06, target=7.15e-07`。
- **Gate 3（500 Hz 硬地面 MuJoCo + 拔网线仿真）**：检查当前默认模型和所有 INT8 模型，按别名去重。当前 FP32 默认模型尚未完成本轮 Gate 3。
以下为历史 INT8 实测数据。

- **Gate 4（Q1 RK3576 实网线 UDP + 拔线测试）**：`1T INT8` 550 tick `total P50=4.907 ms, P99=10.016 ms, max=11.049 ms, 0 misses`，`failover=240.0 ms`。
- **Gate 5（Q1 真 HAL 只读 13 秒全生命周期 `stand_hold -> pico_tracker -> stand_hold`）**：
  - 零发令：`command_500hz.jsonl = 0 bytes`, `command_500hz_cpp = 0`, `pd_oob_cpp = 0`, `dropped = {}`, `queue_unfinished_tasks = 0`
  - 50 Hz 策略耗时：**`P50 = 3.799 ms`, `P95 = 5.971 ms`, `P99 = 7.059 ms`, `max = 10.790 ms`, `over_12ms = 0`, `over_20ms = 0`**
  - 500 Hz C++ HAL 周期：5310 ticks (`487.55 Hz` 有效段), `dt P50 = 2.001 ms, P99 = 3.985 ms, max = 6.438 ms (>8 ms = 0)`
  - 断流故障转移：`PICO neutral ready (1.04s) -> Engaged pico_tracker (2.82s) -> PC link / PICO timeout (>220 ms) -> stand_hold` 实测切换延迟 **228.50 ms**
