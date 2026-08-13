# MANUS 手套到 LinkerHand L20 遥操作流程

本文档面向第一次拿到 MANUS 手套和 LinkerHand L20 的操作者，流程从手套标定开始，到启动双手遥操作程序结束。

## 1. 准备环境

打开一个终端，进入工作区并加载 ROS 2 环境：

```bash
cd /home/huangzizhe/Manus_L20_retarget
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source /home/huangzizhe/Manus_L20_retarget/install/setup.bash
```

如果只改过代码，后续一般只需要：

```bash
cd /home/huangzizhe/Manus_L20_retarget
source /home/huangzizhe/Manus_L20_retarget/install/setup.bash
```

## 2. 连接硬件

1. 将 MANUS 手套接收器插到电脑上。
2. 给左右手套上电，确认手套已配对。
3. 连接 LinkerHand L20 右手到 `can0`，左手到 `can1`。
4. 确认机械手周围没有障碍物，手指初始姿态安全。

检查 CAN 口是否存在：

```bash
ip -details link show can0
ip -details link show can1
```

如果 CAN 口未启动，手动启动：

```bash
sudo ip link set can0 down 2>/dev/null || true
sudo ip link set can1 down 2>/dev/null || true
sudo ip link set can0 up type can bitrate 1000000
sudo ip link set can1 up type can bitrate 1000000
```

再次检查：

```bash
ip -details link show can0
ip -details link show can1
```

## 3. 手套标定

第一次使用、换操作者、重新佩戴手套、或者感觉手指弯曲角度明显不准时，都建议重新标定 MANUS 手套。

进入标定工具目录：

```bash
cd /home/huangzizhe/Manus_L20_retarget/src/manus_l20_retarget/third_party/sharpa-manus-sdk/client/CalibrationGUI
./build.sh
./CalibrationGUI.out
```

GUI 打开后按以下流程操作：

1. 选择 `Left Glove` 或 `Right Glove`。
2. 点击 `Start Calibration`，或按 `F5`。
3. 按界面提示做手势。
4. 每一步完成后点击 `Next Step`，或按 `F9`。
5. 左右手都标定一遍。

标定完成后，程序会生成并自动同步以下文件：

```text
/home/huangzizhe/Manus_L20_retarget/src/manus_ros2/calibration/Calibration_left.mcal
/home/huangzizhe/Manus_L20_retarget/src/manus_ros2/calibration/Calibration_right.mcal
```

确认文件已生成：

```bash
ls -lh /home/huangzizhe/Manus_L20_retarget/src/manus_ros2/calibration/Calibration_*.mcal
```

这些 `.mcal` 文件会在启动 `manus_data_publisher` 时自动加载，不需要手动复制。

## 4. 标定后数据检查

新开一个终端：

```bash
cd /home/huangzizhe/Manus_L20_retarget
source /home/huangzizhe/Manus_L20_retarget/install/setup.bash
ros2 run manus_ros2 manus_data_publisher
```

再开一个终端查看话题：

```bash
cd /home/huangzizhe/Manus_L20_retarget
source /home/huangzizhe/Manus_L20_retarget/install/setup.bash
ros2 topic list | grep manus_glove
```

检查左右手套是否有数据：

```bash
ros2 topic hz /manus_glove_0
ros2 topic hz /manus_glove_1
```

如果只有一个手套，可能只会出现 `/manus_glove_0`。如果左右手对应反了，遥操作启动时交换 `right_input_topic` 和 `left_input_topic`。

检查完成后，在运行 `manus_data_publisher` 的终端按 `Ctrl+C` 退出。

## 5. 采集人手到 L20 映射数据

这一节采的是我们自己的 retarget 标定 YAML，不是 MANUS 官方 `.mcal`。

两者区别：

- 第 3 节 `.mcal`：MANUS 手套自己的标定文件，让手套输出更准。
- 本节 YAML：把 MANUS 人手动作映射到 L20 的 20 路控制命令。

如果只是日常启动，不需要每次都采。以下情况建议重采：

- 换操作者。
- 重新佩戴手套后动作明显变差。
- 修改了 `landmark_transform`、拇指 IK 策略或左右手逻辑。
- 想重新校准四指弯曲、四指 yaw、拇指弯曲或拇指 IK 平面。

先启动 MANUS 数据发布器。新开一个终端：

```bash
source /opt/ros/humble/setup.bash
cd /home/huangzizhe/Manus_L20_retarget
source /home/huangzizhe/Manus_L20_retarget/install/setup.bash

ros2 run manus_ros2 manus_data_publisher --ros-args \
  -p load_calibration:=true \
  -p left_calibration_path:=/home/huangzizhe/Manus_L20_retarget/src/manus_ros2/calibration/Calibration_left.mcal \
  -p right_calibration_path:=/home/huangzizhe/Manus_L20_retarget/src/manus_ros2/calibration/Calibration_right.mcal
```

保持这个终端运行，再开另一个终端采集 retarget YAML。

### 推荐：一键合并采集

现在推荐使用 `calibration_capture all`。它把重复姿态融合后，只需要采 5 次姿势，同时生成四类当前运行时使用的 YAML：

- `finger_flexion_ergonomics_right/left_calibration.yaml`: 四指 root/tip 的 ergonomics 弯曲标定。
- `finger_yaw_ergonomics_right/left_calibration.yaml`: 四指 yaw 的 ergonomics 标定。
- `thumb_right/left_flexion_ergonomics_mapping.yaml`: 拇指 root/tip 的 ergonomics 弯曲标定。
- `thumb_segment_frame_right/left.yaml`: 拇指 segment IK 双姿态 frame。

5 个姿势含义：

- `natural_open`: 自然张开，同时作为四指 open、四指 ergonomics yaw open、拇指弯曲 open、拇指 IK open。
- `four_finger_fist`: 四指完全弯曲握拳，只用于四指弯曲 closed。
- `finger_close`: 四指并拢，只用于四指 ergonomics yaw close。
- `finger_spread`: 四指外展，只用于四指 ergonomics yaw spread。
- `thumb_pinky_root_touch`: 大拇指触碰小拇指指根，同时用于拇指弯曲 touch、拇指 IK touch。

右手一键采集：

```bash
source /opt/ros/humble/setup.bash
cd /home/huangzizhe/Manus_L20_retarget
source /home/huangzizhe/Manus_L20_retarget/install/setup.bash

ros2 run manus_l20_retarget calibration_capture all \
  --hand right \
  --glove-topic /manus_glove_0 \
  --duration 2.0
```

左手一键采集。如果左手手套发布在 `/manus_glove_1`，使用下面命令；如果当前只有一只左手手套并发布在 `/manus_glove_0`，把 `/manus_glove_1` 改成 `/manus_glove_0`：

```bash
ros2 run manus_l20_retarget calibration_capture all \
  --hand left \
  --glove-topic /manus_glove_1 \
  --duration 2.0
```

注意：

- 采集命令会覆盖对应 YAML 里的 MANUS 标定数据。
- `thumb_segment_frame_*.yaml` 里的 L20 `robot_open_command` / `robot_touch_command` 会优先保留已有文件里的值，不会因为重新采 MANUS 手势就覆盖手动调好的 L20 参考姿态。
- `--hand left` 默认会使用 `left_glove_to_right_retarget`；右手默认使用 `right_glove_to_right_retarget`。
- 采集时不需要启动 L20 真机，只需要 MANUS 数据话题正常发布。
- 四指 yaw 固定由 MANUS ergonomics 的 `IndexSpread`、`MiddleSpread`、`RingSpread`、`PinkySpread` 映射到 L20 槽位 6-9；其三组姿势已经包含在一键采集流程中。
- 四指和拇指 root/tip 弯曲固定使用 ergonomics 标定，不再回退到旧的骨骼几何弯曲路径。

采集完成后确认 YAML 文件存在：

```bash
ls -lh /home/huangzizhe/Manus_L20_retarget/src/manus_l20_retarget/config/finger_*_ergonomics_*_calibration.yaml
ls -lh /home/huangzizhe/Manus_L20_retarget/src/manus_l20_retarget/config/thumb_*_flexion_ergonomics_mapping.yaml
ls -lh /home/huangzizhe/Manus_L20_retarget/src/manus_l20_retarget/config/thumb_segment_frame_*.yaml
```

## 6. 启动双手遥操作

确认已完成：

- 手套已标定。
- `Calibration_left.mcal` 和 `Calibration_right.mcal` 已存在。
- 人手到 L20 映射 YAML 已存在。
- `can0` 和 `can1` 已连接并 up。
- 机械手周围安全。

启动双手遥操作：

```bash
cd /home/huangzizhe/Manus_L20_retarget
source /home/huangzizhe/Manus_L20_retarget/install/setup.bash

ros2 launch bringup manus_l20_linkerhand_g20.launch.py \
  start_manus:=true \
  right_can:=can0 \
  left_can:=can1 \
  is_touch:=false \
  right_input_topic:=/manus_glove_0 \
  left_input_topic:=/manus_glove_1 \
  thumb_ik_debug:=true
```

启动后观察终端日志，确认能看到：

- MANUS publisher started / connected。
- Loaded glove calibration。
- `/manus_glove_0`、`/manus_glove_1` 有数据。
- LinkerHand driver 正常连接 `can0`、`can1`。

## 7. 使用 Wuji 自适应遥操算法

默认的 `calibrated` 模式保留原有的 ergonomics 标定映射。要改用 Wuji 的
`AdaptiveOptimizerAnalytical`，启动时设置 `retarget_mode:=wuji_adaptive`。该路径的数据流是：

```text
MANUS raw skeleton -> MediaPipe 21 landmarks -> Wuji optimizer -> L20 20-slot command
```

Wuji 算法源目录必须包含 `wuji_retargeting/`，并需要同一 Python 环境内可导入
`pinocchio` 与 `nlopt`。右手启动示例：

```bash
cd /home/huangzizhe/Manus_L20_retarget
source /opt/ros/humble/setup.bash
source install/setup.bash

ros2 launch bringup manus_l20_linkerhand_g20_right.launch.py \
  start_manus:=true \
  can:=can0 \
  retarget_mode:=wuji_adaptive \
  wuji_retargeting_root:=/path/to/wuji-retargeting-main \
  wuji_l20_urdf_path:=/path/to/linkerhand_L20v10.1_right.urdf
```

本机的 ROS Pinocchio 使用系统 `NumPy 1.21.5`，而用户目录中另装了 `NumPy 2.2.6`。
launch 已经为 retarget 节点固定 `PYTHONNOUSERSITE=1`，因此正常使用上述
`ros2 launch` 命令即可，不要对系统 Python 执行 `pip install --user numpy` 或卸载现有 NumPy。
若单独运行调试脚本，使用同样的环境变量：

```bash
PYTHONNOUSERSITE=1 /usr/bin/python3 your_debug_script.py
```

左手使用 `manus_l20_linkerhand_g20_left.launch.py`，同时传入左手 Wuji YAML
`wuji_l20_config_path:=.../wuji_l20_manus_left.yaml` 和左手 URDF。若省略
`wuji_l20_urdf_path`，节点会从当前 L20 MJCF 生成仅供 Pinocchio 使用的运动学 URDF；
传入厂商 URDF 时，节点会生成一个同目录的兼容副本用于统一拇指 link 命名，原始文件不变。

首次上真机前，先保持 L20 断电，确认 `/cb_right_hand_control_cmd` 或
`/cb_left_hand_control_cmd` 上的 `position` 始终为 20 个 `0..255` 数值，并检查张手、握拳、
捏合和拇指对掌的方向。

## 8. 常用检查命令

查看 MANUS 数据：

```bash
ros2 topic hz /manus_glove_0
ros2 topic hz /manus_glove_1
```

查看右手控制命令：

```bash
ros2 topic echo /cb_right_hand_control_cmd
```

查看左手控制命令：

```bash
ros2 topic echo /cb_left_hand_control_cmd
```

查看所有相关节点：

```bash
ros2 node list
```

查看所有相关话题：

```bash
ros2 topic list | grep -E "manus|cb_"
```

## 9. 常见问题

### 找不到 GLFW/glfw3.h

安装 GUI 编译依赖：

```bash
sudo apt-get update
sudo apt-get install -y build-essential libglfw3-dev libgl1-mesa-dev libglu1-mesa-dev
```

### 标定 GUI 可以打开，但显示没有手套

检查：

- 手套是否上电。
- MANUS 接收器是否插好。
- 手套是否已配对。
- 当前用户是否有 USB 设备权限。

### 启动遥操作后左右手反了

交换输入话题：

```bash
ros2 launch bringup manus_l20_linkerhand_g20.launch.py \
  start_manus:=true \
  right_can:=can0 \
  left_can:=can1 \
  right_input_topic:=/manus_glove_1 \
  left_input_topic:=/manus_glove_0
```

### 不想加载手套标定文件

临时禁用 `.mcal` 自动加载：

```bash
ros2 launch bringup manus_l20_linkerhand_g20.launch.py \
  start_manus:=true \
  load_manus_calibration:=false
```

### CAN 口不存在

先确认硬件是否识别：

```bash
ip link
lsusb
```

如果设备名不是 `can0` / `can1`，按实际名称修改 `right_can` 和 `left_can`。

## 10. 停止流程

1. 先松开手套动作，保持机械手在安全姿态。
2. 在遥操作 launch 终端按 `Ctrl+C`。
3. 如需关闭 CAN：

```bash
sudo ip link set can0 down
sudo ip link set can1 down
```
