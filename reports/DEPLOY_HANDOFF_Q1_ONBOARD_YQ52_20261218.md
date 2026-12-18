# Q1 板端 Split-B（5 点 PICO + 串口 FGP 衣服 + 便携笔记本热点）黄金基线交接手册（2026-12-18）

- **唯一权威 Git 分支**：`git@github.com:z2964141870-debug/agibot-X2-A3-Q1-model.git`（分支 `Q1`）
- **唯一权威代码目录**：`script/q1_deploy_yq52_onboard/`
- **唯一实时可调参数表（YAML）**：`script/q1_deploy_yq52_onboard/onboard/config/teleop_limits.yaml`
- **模型与实机日志清单**：`data/manifests/q1_onboard_yq52_baseline_20261218.json`

---

## 一、黄金基线锁死项（Gate 1 自动化强校验）

`scripts/preflight_onboard.py` 已在每次预检中强制锁死以下参数，任何漂移直接报错拒绝通过：

1. **板端默认策略权重**：`models/registry.json` -> `"default": "yq52_s2_ema"`
   - 文件：`yq52_s2_ema.onnx`（FP32，`14.35 MB`，`sha256: 0050c8f28704484e8b959f0f555aa3d9cb3c23b0223f20bc18e9a70248924a16`）
   - 板端桥接默认参数：`vel_ema_alpha = 0.80`、`target_ema_alpha = 0.80`、`max_ramp_steps = 10`
   - 对应 2026-12-18 实机验证日志：`real_yq52_onboard_20261218_203409`（连续运行 `320.5 s`、`16,021 ticks`、RK3576 `ORT P50 = 4.77 ms`、单拍总耗时 `P50 = 7.20 ms / P99 = 11.79 ms`、真机俯仰跟踪达 `+29.0°`、膝屈曲达 `+113.7°`）。
2. **上位机唯一前端**：纯净原版 `v5.2` 二连杆脚踝 3D 位置解析 IK（`MorphMimicTeleopPipelineNP` + `PureNumpyQ1IK` + 2 帧微缓冲 `_PacedPoseEmitter`）
   - PICO（`PicoV52Input`）与 PC 串口 FGP 衣服（`FGPV52Input` / `FGPSMPLStreamV7`）默认全部锁死为：
     `upright_pitch_guard = False`、`fgp_auto_debias = False`、`fgp_foot_lift_boost = False`
   - Gate 1 自动注入 45° 真人直腿弯腰测试，强制断言 PICO 与 FGP 两路解出的 Q1 骨盆前倾角均 `>= 15.0°`（实测 `+17.9°`，彻底杜绝 `eng6` 锁腰退化）。
3. **启动横幅强回显**：
   - PC 发送端启动第一行打印 `[PC-FE VERSION] git=Q1@<commit> | frontend=v52_pure | pitch_guard=False | fgp_auto_debias=False | paced_2tick=True`。
   - Q1 板端启动打印 `Q1 ONBOARD (yq52_s2_ema | yq52_loco_track_xl_v1 | sha=0050c8f28704 | vel_ema=0.80 tgt_ema=0.80 ramp=10)`。

---

## 二、三端目录映射（消除多目录拷贝漂移）

| 节点 | Git 检出路径（`Q1` 分支） | 兼容快捷软链 | 职责 |
| :--- | :--- | :--- | :--- |
| **训练/开发工作站 (`yu-3090`)** | `/home/yu/projects/agibot-X2-A3-Q1-model` | `/home/yu/projects/Q1_deploy/q1_deploy_yq52_onboard` -> `.../script/q1_deploy_yq52_onboard` | 代码开发、`preflight_onboard.sh` 三门禁、推送到 `origin/Q1` |
| **便携外带笔记本 (`humanplus`)** | `/home/humanplus/projects/agibot-X2-A3-Q1-model` | `~/q1_deploy_yq52_onboard` -> `.../script/q1_deploy_yq52_onboard` | 开 5 GHz `pico` 热点、跑串口 `FGP_mocap`（CUDA `8.95 ms`）与 `pc_pico_frontend_sender.py`、网线直连 Q1 |
| **Q1 板端 (`RK3576`)** | 由工作站或笔记本执行 `bash sync_to_q1.sh run@10.1.1.100` 同步 | `/home/run/q1_deploy_yq52_onboard` | `500 Hz` C++17 HAL + `50 Hz` 板端 ONNX 推理 + `220 ms` 拔网线自动回稳站 |

> 注：`.onnx` 模型文件按仓库规范保存在各机本地 `models/` 目录（由 `models/registry.json` 与 `models/*.meta.json` 严格校验 SHA-256，不塞入 Git 历史）。

---

## 三、外带笔记本现场一键启动流程

### 1. （穿动捕服时）终端 1：启动 CH340 串口 FGP 服务
插好 CH340 串口接收器（衣服上电）：
```bash
cd ~/q1_deploy_yq52_onboard
bash pc/launch_fgp_serial.sh
```
浏览器打开 `http://127.0.0.1:8090/viewer` 完成衣服 T-pose 标定。

### 2. 终端 2：启动 PC 前端发送器（自动开启 5 GHz `pico` 热点）
便携笔记本存在 `pc/.auto_hotspot` 标记时会自动开启 `SSID: pico` 5 GHz 热点（PICO 头显连该热点即可；不外带需保外网时传 `--no-hotspot`，收工恢复校园网/路由器执行 `bash pc/restore_wifi.sh`）：
```bash
cd ~/q1_deploy_yq52_onboard
bash pc/launch_pc_sender.sh --q1-ip 10.1.1.100
```

### 3. 终端 3：连接 Q1 板端启动控制器
确认机器人处于 `low_level_dev`（官方 MC 已停，`/aima/hal/joint/command` 发布者为 `0`），保护架承重就位：
```bash
ssh run@10.1.1.100
cd ~/q1_deploy_yq52_onboard/onboard
bash launch_onboard_tmux.sh --stand-start
```
如需在板端已预装的 12 个模型间永久切换默认模型（离线秒切）：
```bash
bash ~/q1_deploy_yq52_onboard/onboard/switch_model.sh --list
bash ~/q1_deploy_yq52_onboard/onboard/switch_model.sh yq52_s2_ema
```

### 4. 按键映射与阻尼安全退场

| 功能 | PC 终端或 Q1 终端键盘 | PICO 手柄 |
| :--- | :--- | :--- |
| 回主动稳站 `stand_hold` | `p` | 左手 **X** |
| 切入 5 点 PICO 遥操 `pico_tracker` | `v` | 右手 **A** |
| 切入串口 FGP 衣服遥操 `human_smpl` | `t` | 右手 **B** |
| 立正 1.2s 重新标定 PICO | `c` | 左手 **Y** |
| 5 帧阻尼（`kp=0, kd=5`）安全退场 | **先托稳机器人**，在 Q1 终端按 `q`，5 秒内按 `x` | 无 |
