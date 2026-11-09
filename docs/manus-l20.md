# MANUS 到 L20 的重定向

当前工作区只保留两条运行链路：MANUS 到 L20 的 MuJoCo 仿真，以及 MANUS 到
真实 L20 的 CAN 控制。通过 `side:=left`、`side:=right` 选择单手，或用
`side:=both` 同时启动双手，布局固定为 `l20_native_25`。

```text
MANUS raw_nodes
  -> manus_landmarks.py
  -> 21 点拇指 companion + native-25 四指 skeleton
  -> MANUS-L20 analytical retargeter / AdaptiveOptimizerAnalytical
  -> L20 qpos
  -> 20-byte control command
  -> SDK adapter / CAN driver
```

## 启动

```bash
./scripts/build.sh --packages-select \
  manus_ros2_msgs manus_l20_haptics_msgs manus_l20_retargeting \
  manus_l20_controller l20_description manus_ros2 manus_l20_bringup
```

左手仿真：

```bash
./scripts/run.sh sim \
  side:=left \
  manus_layout:=l20_native_25 \
  thumb_sim_mode:=angles
```

左手 MuJoCo 启动时会继续按位置/方向目标驱动，同时用前 10 帧分别标定
MANUS 拇指、食指、中指、无名指、小指末端坐标系与 L20 对应 distal 连杆的姿态偏移。
启动后先让左手自然放松并短暂停稳；日志出现“五指 frame alignment complete”后，
逐指姿态约束开始参与 IK。此姿态标定目前只接入 MuJoCo 仿真链路。

右手仿真只需改为 `side:=right`。真机 CAN 启动：

```bash
./scripts/run.sh hardware \
  side:=left \
  manus_layout:=l20_native_25 \
  enable_l20_hardware:=true \
  l20_can:=can0 \
  debug_thumb_command:=false
```

右手同理改为 `side:=right`。硬件测试应先使用
`enable_l20_hardware:=false` 做 dry-run。

仿真和硬件使用分开的 bringup 包。双手仿真仍只需更改 `side`：

```bash
./scripts/run.sh sim \
  side:=both \
  manus_layout:=l20_native_25 \
  thumb_sim_mode:=angles
```

双手真机：

```bash
./scripts/run.sh hardware \
  side:=both \
  manus_layout:=l20_native_25 \
  enable_l20_hardware:=true \
  l20_can:=can0 \
  debug_thumb_command:=false
```

双手真机默认共用 `l20_can`（通常为 `can0`）。如果左右手使用不同 CAN
接口，可额外设置 `l20_left_can:=can0 l20_right_can:=can1`。

## 依赖筛选

两条命令共同使用：

- `manus_ros2` 和 `manus_ros2_msgs`：读取 MANUS raw skeleton；
- `manus_l20_controller/manus_landmarks.py`：按语义字段生成固定骨架；
- `manus-l20-retargeting`：native-25 analytical IK；
- 左右手 retarget YAML、L20 command YAML 和 L20 URDF；
- `manus_l20_bringup`：MuJoCo launch，不依赖 CAN 驱动；
- `manus_l20_hardware_bringup`：CAN 硬件 launch；
- `tools/setup_xr_env.sh`：ROS Humble、Python 3.10 `xr` 环境以及 MuJoCo、
  Pinocchio、NLopt 等运行库。

只有硬件命令额外使用：

- `l20_driver` 和 `vendor/l20_sdk`：CAN/SDK 发送；
- `l20_sdk_command_adapter.py` 和 `l20_sdk_layout.py`：control-layout 到
  SDK-layout 的拇指 roll/yaw 槽位转换。

仿真不启动 CAN driver，也不需要 SDK adapter。

MANUS `.mcal` 标定文件由 launch 自动加载。标定 UI 和
`tools/manus_calibration_ui.py` 只用于生成这些文件，不参与运行时 IK。

## 骨架约定

21 点 companion 只服务已标定的拇指求解：

```text
拇指: MANUS MCP/PIP/DIP/TIP -> L20 CMC/MCP/IP/TIP
四指: MCP/PIP/DIP/TIP
```

native-25 skeleton 服务四根长手指：

```text
MANUS MCP -> L20 metacarpals
MANUS PIP -> L20 proximal
MANUS IP  -> L20 middle
MANUS DIP -> L20 distal
MANUS TIP -> L20 tip
```

L20 的 distal 是 URDF mimic 关节的观测点，不会增加独立 command byte。缺失、
重复、非有限或退化的 MANUS frame 会被丢弃。palm frame 固定使用 wrist、index
MCP、middle MCP，不随旧的输入槽位变化。

## 安全边界

`l20_command_left.yaml` 和 `l20_command_right.yaml` 中的 slot 范围、safe pose
及 `max_delta_per_cycle` 会由物理控制器启用。MANUS watchdog 或软件急停时，
控制器向配置的 safe command 逐步靠近。不要通过旧的 limiter 开关绕过这一层。
