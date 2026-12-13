# Nezha3 的 ROS 2 Humble / Gazebo 仿真

使用 Ubuntu 22.04、ROS 2 Humble、Gazebo Classic 11 和 CPU 版 C++11 ABI LibTorch。`lzhmine_gazebo` 从 LZHMine 的 `resources/robots/urdf2.1` 读取训练用的机器人和网格，从 `deploy/deploy_mujoco/nezha/policy/` 读取 G12 学生策略及同名 JSON 中的关节顺序、PD 增益和力矩限制。Gazebo 以 200 Hz 发布状态，策略以 50 Hz 运行。

## 启动仿真

在 LZHMine 仓库根目录启动有界面仿真：

```bash
cd ~/LZHMine
source /opt/ros/humble/setup.bash
source build/ros2/install/setup.bash
ros2 launch lzhmine_gazebo gazebo_nezha.launch.py terrain:=stairs_25cm
```

保持第一个终端运行，在第二个终端启动键盘控制节点，并把键盘焦点放在该终端。

```bash
cd ~/LZHMine
source /opt/ros/humble/setup.bash
source build/ros2/install/setup.bash
ros2 run lzhmine_gazebo keyboard_control
```

**键盘爬楼梯或高台**　Gazebo 默认已经开始运行。按 `0` 起立，等仿真终端显示 `standing`（首次起立约需 13 秒仿真时间），再按 `p` 切入手动策略。在起立过程中提前按 `p`，也会在起立完成后自动切入。连续按 8 次 `w`，前进指令即为 0.8 m/s。松开按键会保持指令，按空格清零。字母使用小写，单次按键即时生效。

| 按键 | 操作 |
|---|---|
| `0` / `1` | 起立 / 趴下 |
| `3` / `4` | 在等待或起立完成后执行参考工程的翻滚 / TBase 姿态序列 |
| `p` / `n` | 策略手动驾驶 / 策略导航（速度来自 ROS 2 的 `/cmd_vel`） |
| `o` | 起立完成后进入轮式驾驶，可前后行驶和转向 |
| `w` / `s` | 前后速度每次增加 / 减少 0.1 m/s |
| `j` / `l` | 横向速度每次向左 / 向右调整 0.1 m/s |
| `a` / `d` | 转向速度每次向左 / 向右调整 0.1 rad/s |
| 空格 | 将三个手动速度分量清零，保留当前模式 |
| 回车 | 暂停 / 继续 Gazebo 物理仿真 |
| `r` | 回到所选地形的起点并进入等待，再按 `0` 开始下一次 |

手动策略的前后、横移和转向速度上限分别为 ±1.0 m/s、±0.6 m/s 和 ±1.0 rad/s。`p` 与 `n` 可直接互切。从策略切到轮式时，先按 `0` 回到站姿，再按 `o`。

关闭 Gazebo 窗口或在启动仿真的终端按 Ctrl+C 结束仿真。

如需用 ROS 指令测试固定速度，直接启动仿真即可使用 `/cmd_vel`。已进入键盘驾驶时，切到 `n` 导航模式后再发送。发送零速度可清除导航速度指令。

```bash
ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist '{linear: {x: 0.8}}'
ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist '{}'
```

## 地形和策略

九条道位于同一世界文件。启动参数 `terrain` 决定机器人的出生位置，机器人朝 +X，关节初始化为部署配置中的默认角度。

| 类型 | 可填入的 `terrain` 值 | 尺寸 |
|---|---|---|
| 楼梯 | `stairs_15cm`、`stairs_20cm`、`stairs_25cm`、`stairs_30cm` | 名称表示单阶高度，踏面进深 30 cm，道宽 3 m，上下各 8 级，中央平台长 3 m。出生点距第一阶 1.05 m |
| 高台 | `platform_90cm`、`platform_95cm`、`platform_100cm`、`platform_105cm`、`platform_110cm` | 名称表示台面高度，台面为 5 m × 5 m。出生点距台前缘 2.15 m |

默认加载本仓库的 `g12_v4_20000.pt`。通过 `cfg` 填写去掉 `.pt` 后缀的策略文件名即可切换模型。Gazebo 按策略的观测配置构造四帧历史，支持 228 维的本体策略和含高度指令的 232 维策略。两者都输出 16 个动作。权重与配套的同名 `.json` 放在同一目录。以下命令在 100 cm 高台上运行第 30000 轮策略。

```bash
ros2 launch lzhmine_gazebo gazebo_nezha.launch.py terrain:=platform_100cm cfg:=g12_v4_30000
```

可用 `policy_path` 指向指定的 TorchScript 文件，支持绝对路径或相对于仓库根目录的路径。加入 `gui:=false` 可运行无界面仿真。节点使用 ROS 2 的 `/clock`、`/joint_states`、`/imu`、`/cmd_vel` 和 `/nezha/joint_targets`。Gazebo 的 `/gazebo/get_entity_state` 可查询机器人和各地形的位置。

## 构建

系统需已安装 `ros-humble-gazebo-ros-pkgs`、`ros-humble-robot-state-publisher`、`ros-humble-rclpy`、`ros-humble-std-srvs`、`libgazebo-dev`、`libyaml-cpp-dev` 和 LibTorch。本机 LibTorch 安装在 `~/libtorch`。首次安装或移动仓库后，运行以下命令以构建 ROS 2 包并登记本仓库的资源路径：

```bash
cd ~/LZHMine
source /opt/ros/humble/setup.bash
CMAKE_BUILD_PARALLEL_LEVEL=2 colcon --log-base build/ros2/log build \
  --base-paths deploy/deploy_gazebo --packages-select lzhmine_gazebo \
  --build-base build/ros2/build --install-base build/ros2/install \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DTorch_DIR="$HOME/libtorch/share/cmake/Torch"
source build/ros2/install/setup.bash
```

部署目录里的策略在启动时加载。导出新轮次后，重新启动并指定对应的 `cfg` 即可。
