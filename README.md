## 使用 uv 安装两个 Python 环境

在 Linux x86_64 上将训练和 MuJoCo 仿真分别安装，避免 Isaac Gym 的 Python 3.8 依赖进入 Python 3.11 环境：

| 用途 | 虚拟环境 | Python | 主要依赖 |
|---|---|---|---|
| 训练、play、导出 | `.venv` | 3.8（本机 3.8.20） | Isaac Gym Preview 4、PyTorch 2.4.1 / CUDA 12.1、NumPy 1.23.5、TensorBoard 2.14.0、protobuf 4.25.8 |
| MuJoCo 仿真 | `.venv-mujoco` | 3.11（本机 3.11.16） | MuJoCo 3.2.7、PyTorch 2.4.1 CPU、NumPy 1.26.4 |

依赖版本分别固定在 [`requirements/train.txt`](requirements/train.txt) 和 [`requirements/mujoco.txt`](requirements/mujoco.txt)。两端 PyTorch 均为 2.4.1，便于直接加载训练端导出的 TorchScript 策略；MuJoCo 环境默认在 CPU 上推理。PyTorch 安装源见[官方历史版本说明](https://pytorch.org/get-started/previous-versions/)，MuJoCo 使用[官方 Python 包](https://mujoco.readthedocs.io/en/3.2.7/python.html)。

本机已安装 uv，并已解压 Isaac Gym 到 `/home/crown/isaacgym`。重建或补齐环境可执行：

```bash
cd /home/crown/LZHMine
bash scripts/setup_envs.sh

# 也可只安装其中一个环境
bash scripts/setup_envs.sh train
bash scripts/setup_envs.sh mujoco
```

脚本默认从 `$HOME/isaacgym/python` 安装 SDK；其他位置通过 `ISAAC_GYM_PATH=/实际路径/isaacgym/python bash scripts/setup_envs.sh train` 指定。SDK 需事先自行解压，脚本不会下载它。训练还需要可用的 NVIDIA 驱动和 C++ 编译器（`g++`）；首次启动会自动编译 `gymtorch`。uv 在找不到所需 Python 时会自动下载解释器。已有环境会复用并检查 Python 版本，不会自动删除。

直接使用下文的 `.venv/bin/python` 或 `.venv-mujoco/bin/python` 即可，也可以按需激活：

```bash
source .venv/bin/activate          # Python 3.8：训练、play、导出
deactivate
source .venv-mujoco/bin/activate   # Python 3.11：MuJoCo 仿真
deactivate
```

`.python-version` 默认指定 3.8；仿真请明确使用 `.venv-mujoco/bin/python`。安装脚本结尾会执行 `uv pip check`。需要检查代码与仿真依赖时可运行现有测试；下面显式设置测试进程的 `PYTHONPATH`，避免已激活的 ROS 环境自动加载其他 Python 版本的 pytest 插件：

```bash
PYTHONPATH="$PWD:$PWD/rsl_rl" OMP_NUM_THREADS=1 \
  .venv/bin/python -m pytest legged_gym/tests tests/test_cts_deployment.py -q
PYTHONPATH="$PWD:$PWD/rsl_rl" OMP_NUM_THREADS=1 \
  .venv-mujoco/bin/python -m pytest tests/test_cts_deployment.py deploy/deploy_mujoco/tests -q
```

快速验证真实 GPU 训练可将下文命令改为 `--max_iterations 1 --num_envs 16 --run_name uv_env_smoke --no_wandb`。这只用于检查运行链路，生成的单轮策略不代表训练效果；正式训练需另外启动并设置训练预算。

## 训练

### G7 v1 楼梯课程

`g7_v1` 使用 Nezha 和 G7 的 MoE Student、Actor、Critic，沿用 W1W_2 的速度指令采样。地图每块 8 m × 8 m，上楼、下楼分别占 35%、30%，其余为坡地、离散障碍、碎石和瓦砾。课程从第 0 级到第 10 级，共 11 级。第 0 级单阶高 5 cm，每升一级增加 2.5 cm，第 10 级单阶高 30 cm。初始等级从 0、1 中采样。Nezha 默认腿姿的平地几何净高为 0.556 m。训练时，静止指令和 75% 的楼梯运动指令采用 0.52 m 的默认目标净高，其余运动指令在 0.40–0.62 m 均匀采样。楼梯运动的平移指令为 0.3–0.8 m/s。[实验配置](experiments/g7_v1/config.py)

每个轮子在机身稳定时首次落到下一阶，获得 0.125 的加权进度奖励。第 0–4 级依次要求整机稳定完成 3、4、6、7、8 阶，第 5–10 级均要求 9 阶。升级还要求累计平移指令里程至少 2 m、回合持续至少 16 s 且没有失败。非楼梯的升级依据为回合末水平位移超过 4 m 且未失败。

```bash
.venv/bin/python experiments/g7_v1/train.py --from_scratch --headless --num_envs 4096 --max_iterations 10000 --seed 10
tensorboard --logdir logs/nezha_moe_cts/g7_v1/
```

单环境默认回放上楼梯。使用 11 级课程训练的检查点，运行 `.venv/bin/python experiments/g7_v1/play.py --stair_level 10 --stair_direction up --command_x 0.6 --no_export` 可查看最高一级的 30 cm 单阶。可用 `--checkpoint_path` 指定模型文件。旧课程的检查点按自身保存的等级范围回放，第 6 级为 20 cm。将 `up` 换为 `down` 可查看下楼。使用 `--play_num_envs 20` 并省略楼梯参数可回放完整地图的多列地形。回放和固定地形评测读取检查点保存的默认目标净高，新训练的模型使用 0.52 m。[固定地形评测](legged_gym/evaluation/README.md)

### G7 v2 高台专训

`g7_v2` 用原 G7 的 MoE 学生、Actor 和 Critic 训练一套策略。训练地图只含凹台和凸台，各占 10 列。两种地形共用同一套奖励，从接近台沿直到台面行驶都启用。学生读取四帧本体观测与指令，共 228 维。[实验配置](experiments/g7_v2/config.py)

| 逐控制步计算的奖励项 | 系数 |
| --- | ---: |
| 平面线速度跟踪，指数核分母 0.25 | +3.0 |
| 机身系垂向速度平方 | −2.0 |
| 机身系滚转和偏航角速度平方和 | −0.05 |
| 16 个关节的绝对机械功率之和 | −0.00025 |
| 16 个关节的绝对角加速度之和 | −0.000022 |
| 12 个腿关节相对默认姿态的平方偏差和 | 前进 −0.6，静止 −1.5 |
| 4 个髋外展关节相对默认角的平方偏差和，叠加到腿部项 | −1.0 |
| 机身相对局部平均地面净高与 0.52 m 的平方偏差 | −10.0 |

前六行采用 MUJICA 高台技能的奖励形式。姿态以平面指令模长 0.1 m/s 分界，大于该值为运动，其余为静止。训练每 5 s 重采样，10% 的指令为静止，余下沿用 G12 v1 的 0.5–1.0 m/s 正向指令。各项乘控制周期后求和，按 Dreamwaq main 的做法将负的逐步总奖励截为零。[奖励实现](legged_gym/terrains/g7_v2_rewards.py)

功率与加速度系数按 Nezha 的一条 G12 v1 成功越过 1 m 凸台的轨迹估算。在同一轨迹上，分别令新项的平均代价接近 Dreamwaq main 的力矩平方项（−5e−6）和加速度平方项（−1e−7）。功率使用控制步首个物理子步的 PD 力矩估算，各系数仅作为训练初值。[Dreamwaq M20 原始权重](https://github.com/yusongmin1/Dreamwaq/blob/27ef3805c79bb88f996481faec154fcd8be681ce/legged_gym/envs/M20/m20_config.py)

高台沿用[原版 G12 v1 的 WF 课程](experiments/wf_platform.py)，共 0–19 级。第 `r` 级台高或坑深为 `0.20 + 0.05 × (r + u)` m，`u` 在 [0, 1) 内均匀采样，结果按 5 mm 取整。初始等级为 0–5，回合末水平位移超过 4.5 m 晋级，未晋级且位移小于「末步指令速率 × 回合时间上限 × 0.5」时降级。

```bash
.venv/bin/python experiments/g7_v2/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
.venv/bin/python experiments/g7_v2/play.py --platform_shape block --platform_height 1.0 --command_x 0.8 --command_y 0 --command_yaw 0 --no_export
```

### G7 v3 倒地恢复专训

`g7_v3` 在平地单独训练 Nezha 从倒地到站稳。它沿用 G7 的并行教师–学生训练，学生编码器、Actor 和 Critic 各有 8 个专家。学生读取四帧本体观测和恒为零的速度指令，共 228 维。教师训练时使用 295 维特权观测。导出的学生可直接输出 12 个腿关节位置动作和 4 个轮速动作。[实验配置](experiments/g7_v3/config.py)

每个回合 5 s。机器人从 1.10 m 高处、随机空间朝向释放，腿关节在默认角附近扰动 ±0.30 rad。前 2 s 在每个物理子步把全部 16 个电机的最终施加力矩置零。落地后，策略有 3 s 执行翻身和站稳，躯干或髋触地时回合继续。被动释放仅用于仿真生成初始状态。现阶段三个技能分别通过各自的实验入口调用。[恢复环境](legged_gym/envs/nezha/recovery_env.py)

奖励参考 Thunder recovery 的 Method 1。主动阶段对 12 个腿关节趋近默认站姿、机身达到 0.52 m 净高和机身转正分别给 +42、+120、+50 的系数，三项随回合进度的三次方增强。高度项在达到目标后饱和。四轮承重且净高达到 0.40 m 时获得支撑奖励，倾斜时转轮有早期奖励，后期则惩罚过高轮速。默认腿角为每条腿 `[0, 0.8, -1.6]` rad。站姿误差排除连续旋转的轮角。[上游配置](https://github.com/Kitjesen/recovery/blob/5b57477598963695be27474c0ba941a1ba4afd38/src/thunder_recovery/config/method1_deng/env_cfg.py) · [Nezha 奖励与验收阈值](legged_gym/terrains/recovery_rewards.py)

```bash
.venv/bin/python experiments/g7_v3/train.py --from_scratch --headless --num_envs 4096 --max_iterations 10000 --seed 10
tensorboard --logdir logs/nezha_moe_cts/g7_v3/
```

优先看 TensorBoard 的 `Recovery/student_fallen_success_rate` 与对应的 `student_fallen_episodes`。从零训练、每轮采样 24 步时，第一个完整回合在第 11 轮结束，届时才会有恢复率数据。按接管时实际姿态另计 `left`、`right`、`back`、`prone` 各组的样本数和恢复率，落地后已直立的回合单独计数。成功要求最后连续 1 s 机身净高在 0.48–0.58 m、倾角不超过 15°、腿角均方根误差不超过 0.20 rad，同时满足四轮承重、躯干和大小腿脱离支撑、机身与关节速度低于阈值。

以下命令分别用于观察一次背部释放、按默认模型评估 128 次随机释放并导出逐回合 CSV，以及在 MuJoCo 中回放导出的学生。可用 `--checkpoint_path` 给 Isaac Gym 回放指定检查点。CSV 的 `release_pose` 是释放方式，`takeover_pose` 是被动落地后策略实际接管的姿态。

```bash
.venv/bin/python experiments/g7_v3/play.py --recovery_pose back --recovery_episodes 1
.venv/bin/python experiments/g7_v3/play.py --headless --play_num_envs 16 --recovery_pose random --recovery_episodes 8 --seed 11 --recovery_csv logs/g7_v3_seed11.csv
.venv-mujoco/bin/python deploy/deploy_mujoco/deploy_mujoco.py --policy nezha/policy/g7_v3.pt --recovery-pose back --duration 5
```

### G7 v4 倒地恢复 · Recovery Method 1 对照

`g7_v4` 将 Thunder Recovery Method 1 的观测、奖励和释放过程移植到 Nezha，在 G7 的并行教师–学生 MoE 上从头训练。教师环境占 75%，学生占 25%，学生编码器、共享 Actor 和 Critic 各有 8 个专家。默认每轮采样 48 个控制步，训练 10,000 轮，每 200 轮保存检查点。[训练配置](experiments/g7_v4/config.py) · [上游任务配置](https://github.com/Kitjesen/recovery/blob/5b57477598963695be27474c0ba941a1ba4afd38/src/thunder_recovery/config/method1_deng/env_cfg.py)

| 输入 | 具体内容 |
|---|---|
| 学生，78 维 | 上次动作 16、重力投影 3、机身角速度 3、当前腿角 12、腿角速度 12、轮速 4、上一控制帧的腿角 12、腿角速度 12、轮速 4。腿角用绝对值。训练时只对当前传感器量加噪。 |
| 教师和 Critic，285 维 | 上述 78 维的无噪版本，再加机身线速度 3、机身角速度 3、机身世界高度 1、四轮接触标记 4、躯干与大小腿的接触力模长 9、平地高程扫描 187。 |
| 执行 | 每 20 ms 输出 12 个腿位置偏移和 4 个轮速目标。单位动作对应髋外展 0.125 rad、大小腿 0.25 rad、轮速 0.8 rad/s。保留 Nezha 的关节顺序、默认站姿、PD 增益及力矩上限。源码规定的上次动作顺序在观测入口按关节映射。 |

每个回合从 1.10 m 高处以随机方向释放。前 2 s 保留网络发出的动作记录，每个物理子步电机力矩为零，之后接管 3 s。站姿奖励按 16 个关节相对默认角的平方误差计算，包含 4 个持续旋转的轮角。机身高度奖励目标为 0.52 m，四轮接触力模长均超过 1 N 且机身高于 0.30 m 时可获得支撑奖励。腿部偏差常量项只计算 12 个腿关节。其他项及其随回合和训练进度的权重按 Method 1 计算。[观测](rsl_rl/rsl_rl/utils/recovery_observations.py) · [奖励](legged_gym/envs/nezha/recovery_v4_rewards.py)

仿真对各形状在 64 个材质桶中采样，用 0.3–0.8 的单一摩擦系数近似 Isaac Lab 中分开的静、动摩擦。躯干质量按标称值的 0.9–1.1 倍在创建各并行环境时采样，原版在回合重置时采样。每次释放重新采样躯干各轴的外力和外力矩并持续施加。平地扫描按 Isaac Lab 2.3.0 的传感器坐标约定取机身高度减去地面高度与 0.50 m 偏置。上一帧关节数据在每次控制决策前缓存一次，确保教师和学生看到同一时间点。[Isaac Gym 环境](legged_gym/envs/nezha/recovery_v4_env.py)

```bash
.venv/bin/python experiments/g7_v4/train.py --from_scratch --headless
tensorboard --logdir logs/nezha_moe_cts/g7_v4
.venv/bin/python experiments/g7_v4/play.py --headless --play_num_envs 16 --recovery_pose random --recovery_episodes 8 --seed 11 --recovery_csv logs/g7_v4_seed11.csv
```

`Episode/recovery_source_last_second_fraction` 是最后 50 帧中满足原版四条判据的比例，判据包括机身高于 0.30 m、16 轴角误差的 L2 范数小于 0.50 rad、最大关节速率小于 0.10 rad/s、重力投影误差的 L2 范数小于 0.10。`Recovery/student_fallen_success_rate` 按实际倒地的学生回合统计，要求最后连续 1 s 满足 Nezha 站稳条件。可与 `Recovery/teacher_fallen_success_rate`、各自的 `*_fallen_episodes` 及回放对照。默认同步释放，首批完整回合在第 6 个 rollout 中结束。

### G12 v1 原地转向与横移换步

[新版 g12_v1](experiments/g12_v1/config.py) 基于 [g12_v3](experiments/g12_v3/config.py)，沿用 21 列混合地形、0.53 m 目标净高、58 维单帧观测、232 维历史观测、296 维特权观测和双价值 MoE-CTS 策略。新 v1 与 v8 的有效奖励一致。转向与横移在 v1 中由常规价值输出估计，在 v8 中由第三个输出估计。原地转向要求平移指令模长 ≤ 0.10 m/s 且偏航角速度指令绝对值 ≥ 0.20 rad/s。横移要求横向速度指令绝对值 ≥ 0.10 m/s 且不小于纵向速度指令绝对值。详见[两组的配对训练说明](experiments/g12_v1/README.md#v1-与-v8-配对训练)。

| 地形和动作 | 字段 | v3 | 新 v1 |
|---|---|---:|---:|
| 常规（含楼梯）与高台 | `action_rate` 和 `smoothness` | 各 −0.015 | 各 −0.01 |
| 常规，含楼梯 | `lin_vel_z` | −0.5 | −0.5 |
| 符合专项条件时 | `lin_vel_z` | −0.5 | −0.8 |
| 符合专项条件时 | `action_rate` 和 `smoothness` | 各 −0.015 | 各 −0.015 |
| 常规和专项 | `wheel_vel_penalty` | −0.03 | −0.03 |
| 常规和专项 | `wheel_stop_penalty_all_speeds` | 开 | 关 |
| 高台 | `collision_trunk` 和 `collision_hip`，每个接触刚体 | −2.0 | −1.8 |
| 平地、不平路面和斜坡的原地转向与横移 | `maneuver_step` | 无 | 每次有效落地最高 +0.15 |
| 同上 | `orientation` 和 `ang_vel_xy` 叠加后 | −0.5 和 −0.1 | −0.70 和 −0.18 |
| 同上，符合条件的单轮短摆 | `wheel_contact_loss`，地形缓解前 | −0.2 | −0.04 |

平地、不平路面和各级斜坡保留 15% 静止指令，其余运动指令中各分配 10% 给原地转向和纯横移。上下楼梯沿用原有方向采样，运动指令中 25% 为纯横移，使用常规奖励，不采样原地转向。高台保持前进或静止。三项专项奖励和短摆减罚仅在平地、不平路面和斜坡上满足动作条件时启用。高台大腿和小腿碰撞权重仍为 −1.5，高台 `lin_vel_z` 仍为 −2.0。

从零训练可使用以下命令。

```bash
.venv/bin/python experiments/g12_v1/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

也可以将下方路径替换为兼容的 v3 训练检查点，用 `--init_from` 加载其参数并重建优化器，保留新版 v1 的地形、观测和奖励。

```bash
.venv/bin/python experiments/g12_v1/train.py --init_from /path/to/g12_v3/model_20000.pt --headless --num_envs 4096 --max_iterations 5000 --seed 10
```

训练日志位于 `logs/nezha_moe_cts/g12_v1/`。新版检查点标识为 `dual_maneuver_thresholds_0p10`，`--resume` 要求相同实验键和修订。旧版无修订号的 WF 检查点及上一版混合地形检查点可指定路径回放和导出，各版本共用默认导出路径 `deploy/deploy_mujoco/nezha/policy/g12_v1.pt`。只回放时请使用 `--no_export`。以下示例回放新版策略的 50 cm 凸台。

```bash
.venv/bin/python experiments/g12_v1/play.py \
  --checkpoint_path /path/to/g12_v1/model_20000.pt --platform_shape block \
  --platform_height 0.50 --platform_width 5.0 --command_x 0.8 --command_y 0 --command_yaw 0 \
  --play_num_envs 1 --play_steps 3000 --seed 10 --no_export \
  --platform_trace logs/g12_v1_block50_seed10.csv
```

轨迹中，`leg_pose_mae_rad` 记录 12 个腿关节相对默认姿态的平均绝对偏差。`terminal=1` 的行用 `termination_reason` 标明平稳落地（`stable_landing`）、跌倒（`fall`）或超时（`time_limit`）。只观看时可省略 `--platform_trace` 及其路径。

### G12 v2 在 v8 三任务架构中使用 Genesis 专项奖励

[新版 v2](experiments/g12_v2/config.py) 继承 [v8](experiments/g12_v8/config.py) 的观测、控制、指令、地形课程、共享 Actor、三路价值输出及 PPO。专项选择与 [v7](experiments/g12_v7/config.py) 一致。在允许专项的地形上，运动指令中专门采样的 10% 纯转向和 10% 纯横移使用 Wheel Quadruped Genesis 的 25 项奖励及第三路价值。其余 80% 随机运动指令始终走常规分支，即使速度恰好满足转向或横移条件。楼梯横移走常规分支，凸台与凹台走高台分支。

新版按 Nezha 的 URDF 轮位、实际离地高度、换步方向与净高指令计分。专项保留 Genesis 原始单步尺度，满课程时理论上界为 7.22，允许负分。常规和高台的稠密奖励上界分别维持 0.13 和 0.09，楼梯落阶进度另计。默认共享训练配置沿用 v8，增加 `--genesis_training` 会在全部任务上启用迁移后的 PPO 和域随机化。见[全部权重、实测判据和训练选项](experiments/g12_v2/README.md)。

训练地图共 21 列。常规区含 7 列上楼梯、6 列下楼梯，光滑坡、粗糙坡、碎石坑和乱石坑各 1 列。高台区含 2 列凸台和 2 列凹台。所有地形从 0 级开始，沿用 G7 v1 的机器人控制和域随机化设置。[地图生成](legged_gym/terrains/g12_mixed.py)

| | 常规地形 | 高台地形 |
|---|---|---|
| 奖励 | 沿用 G12 v8 的常规表，楼梯横移也使用此表 | 沿用 G12 v8，躯干和髋部碰撞各 −1.8，大腿和小腿碰撞各 −1.5，按接触刚体计分 |
| 课程 | 8 m × 8 m。上下楼梯为 0–15 级，单阶高从 5 cm 起，每级增加 2.5 cm，最高 42.5 cm。楼梯按稳定落阶数晋级。其余常规地形为 0–10 级，按位移和失败情况晋级 | 9 m × 9 m，0–19 级。高差幅值按 `0.20 + 0.05 × (等级 + u)` m 生成，`u` 在 [0, 1) 内均匀采样，按 5 mm 栅格取整。回合末水平位移超过 4.5 m 晋级 |
| 指令与净高 | 沿用 G12 v8 的速度指令，运动和静止的目标净高均固定为 0.53 m | 前进 0.5–1.0 m/s，每 5 s 重采样，静止指令占 10%，目标净高固定为 0.53 m |

高台的侧向和偏航指令均为零。若机器人执行前进指令时在台沿受阻，运动腿姿项仍然生效。

新版 v2 的检查点标记为 `v8_genesis_nezha_raw_reserved`。旧版检查点可按保存的配置回放，迁移到新版使用 `--init_from`。以下命令可与相同种子、相同预算的新版 v7 对照，比较两套专项奖励。

```bash
.venv/bin/python experiments/g12_v2/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

查看 v2 的训练曲线，或分别回放 42.5 cm 上楼梯和 100 cm 凸台。若 `logs/nezha_moe_cts/g12_v2/` 下还保留了旧版模型，回放时请加上 `--checkpoint_path logs/nezha_moe_cts/g12_v2/<本次训练目录>/model_20000.pt` 指明新版模型，避免相同迭代数的检查点冲突。

```bash
tensorboard --logdir logs/nezha_moe_cts/g12_v2/
.venv/bin/python experiments/g12_v2/play.py --stair_direction up --stair_level 15 --command_x 0.6 --no_export
.venv/bin/python experiments/g12_v2/play.py --platform_shape block --platform_height 1.0 --command_x 0.8 --no_export
```

### G12 v3 停车、动作平滑与高台碰撞

`g12_v3` 基于 v5，目标净高为 0.53 m。常规地形的 `wheel_vel_penalty` 权重全程为 −0.03。当前动作收到的前进、横向和偏航速度指令全部为零时，在任意机身水平速率下均按四个车轮角速度的绝对值之和扣分，包括机身停住后的车轮空转。非零指令沿用 v5 选择参与计分车轮的规则。机身滑动而车轮已经锁住时，零速跟踪项仍会计入机身速度误差。[v3 配置](experiments/g12_v3/config.py) · [轮速计算](legged_gym/envs/nezha/w1w2_rewards.py)

常规和高台的 `action_rate` 与 `smoothness` 均为 −0.015。常规地形满足横移或原地转向条件、且复位后已有三个有效动作时，四个髋外展通道各额外施加 −0.01 的二阶差分惩罚，每个髋的二阶差分权重合计为 −0.025。高台上所有通道的二阶差分权重均为 −0.015。

凸台和凹台按刚体分别记录碰撞。每个控制步末，净接触力大于 0.1 N 的躯干、每个髋部、每条大腿和每条小腿分别按 −2.0、−2.0、−1.5、−1.5 计分，同时接触的刚体分别累计。TensorBoard 的 `Episode/rew_collision_trunk`、`rew_collision_hip`、`rew_collision_thigh` 和 `rew_collision_calf` 对应这四项。

用 v5 训练检查点初始化新版 v3 可运行以下命令，将路径替换为实际文件。新版检查点标记为 `v5_platform_collision_smoothing_0p015`。v3 的 `play.py` 支持回放旧版检查点，包括动作平滑权重为 −0.15 的 `v5_stop_platform_body_collision`。

```bash
.venv/bin/python experiments/g12_v3/train.py \
  --init_from /path/to/g12_v5/model_20000.pt --headless --num_envs 4096 --seed 10
```

### G12 v4 目标净高

`g12_v4` 使用上述楼梯与高台混合地形，高台的 `run_still` 权重为 −0.07。普通地形、凸台和凹台上的运动与静止指令均将机身目标净高设为 0.53 m。训练、回放和导出策略使用同一默认高度，观测仍按 0.40–0.62 m 归一化。[v4 配置](experiments/g12_v4/config.py)

从已上传的 v3 模型初始化 v4 可运行以下命令。要从零训练，将 `--init_from logs/g12_v3/model_30000.pt` 换成 `--from_scratch`。

```bash
.venv/bin/python experiments/g12_v4/train.py \
  --init_from logs/g12_v3/model_30000.pt --headless --num_envs 4096 --seed 10
```

新检查点保存到 `logs/nezha_moe_cts/g12_v4/` 下的本次训练目录，版本为 `m20_posture_height_0p53_run_still_0p07`。先前使用 −0.10 的 `m20_posture_height_0p53` 模型仍可通过 `experiments/g12_v4/play.py` 回放。旧版同名 WF 模型可通过 `experiments/play_archived.py --group g12_v4 --checkpoint_path <模型路径>` 回放。

### G12 v4 单价值与双价值对照

A 组 [`g12_v4_single_value`](experiments/g12_v4_single_value/config.py) 直接使用 `g12_v4` 的训练环境。楼梯和平地使用常规奖励，凸台和凹台使用高台奖励。A 的 8 专家 MoE Critic 对每个状态输出一个价值，两类样本各用自己的回报目标更新同一个输出。B 组直接使用 `g12_v4`，其 Critic 输出两个价值，每条样本按地形选取常规或高台价值。两组使用相同的学生、Actor、0.53 m 净高指令和地形课程。

从仓库根目录启动 A 组。与从零训练的 B 组对照时，两组使用相同的种子、并行环境数和迭代数。

```bash
.venv/bin/python experiments/g12_v4_single_value/train.py \
  --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

使用相同的楼梯级高、凸台高度和评测种子比较两个学生策略的完整通过率。新训练日志支持按地形查看 PPO 更新前的价值解释方差和归一化均方根误差，如 `Value/high_platform/explained_variance` 和 `Value/ordinary/normalized_rmse`。归一化分母为该类地形本轮 GAE 回报目标的标准差。

```bash
tensorboard --logdir_spec A:logs/nezha_moe_cts/g12_v4_single_value,B:logs/nezha_moe_cts/g12_v4
```

### G12 v5 全身动作平滑与横移、转向时的四髋平滑奖励

`g12_v5` 在常规地形、凸台和凹台上都对 16 个动作通道计算 `smoothness`（连续三帧动作二阶差分的平方和），权重为 −0.01。`action_rate`（相邻两帧动作差的平方和）在常规地形的权重为 −0.01，在凸台和凹台为 −0.011。[v5 配置](experiments/g12_v5/config.py)

常规地形另有四髋专项 `hip_action_smoothness`，权重为 −0.01。复位后从第三个有效动作开始，根据机身坐标系下的速度指令判断。满足下列任一条件时，四髋外展动作的二阶差分合计系数为 −0.02。

- 横移时，侧向指令绝对值至少为 0.2 m/s，且不小于前向指令绝对值。
- 原地转向时，平面指令速度模长至多为 0.15 m/s，且偏航角速度指令绝对值至少为 0.25 rad/s。

课程、指令采样和训练超参数均沿用 v4。楼梯最高 15 级（42.5 cm），碎石坑与乱石坑最高 10 级，凹台与凸台最高 19 级。新版检查点标记为 `v4_platform_smoothness_hip_0p01`。

用已训练好的 v4 检查点初始化 v5。将下方示例路径换为选定的 v4 训练检查点；这里的 2,000 轮为追加训练轮数。模型保存到 `logs/nezha_moe_cts/g12_v5/` 下的新训练目录。

```bash
.venv/bin/python experiments/g12_v5/train.py \
  --init_from /path/to/g12_v4/model_20000.pt --headless --num_envs 4096 --max_iterations 2000 --seed 10
```

### G12 v6 基于 v5 的腿部平滑与高台碰撞对照

[`g12_v6`](experiments/g12_v6/config.py) 继承 v5 的地形课程、0.53 m 目标净高和动作平滑设置。v6 在常规地形将 `wheel_vel_penalty` 设为 −0.02，横移或原地转向时给八个大腿、小腿动作通道额外施加 −0.006 的二阶平滑惩罚。该项 `thigh_calf_action_smoothness` 从复位后的第三个控制步开始计入。凸台和凹台上的躯干、髋部、大腿和小腿碰撞按每个接触刚体 −1.5 计分。旧版 v7 沿用 v6 的动作平滑和碰撞设置。

| 常规横移或原地转向时各通道的二阶平滑总权重 | g12_v5、旧版 g12_v2（四拍换步） | g12_v6、旧版 g12_v7 |
|---|---:|---:|
| 髋外展 | −0.020 | −0.020 |
| 大腿、小腿 | −0.010 | −0.016 |
| 车轮动作 | −0.010 | −0.010 |

v6 的训练日志写入 `logs/nezha_moe_cts/g12_v6/`，策略默认导出为 `deploy/deploy_mujoco/nezha/policy/g12_v6.pt`。拆分前以 v2 名义训练的 v5 基线检查点，仍通过 `experiments/g12_v2/play.py --checkpoint_path <检查点路径>` 按保存的配置回放。

```bash
.venv/bin/python experiments/g12_v6/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

### G12 v7 与 v8 对照专项奖励的覆盖范围

[新版 g12_v7](experiments/g12_v7/config.py) 继承 [g12_v8](experiments/g12_v8/config.py) 的三套奖励及权重、三路 Critic、共享 Actor、观测、指令采样、地形课程和 PPO。唯一实验变量是 `commands.maneuver_reserved_only = True`。修订号为 `v8_reserved_maneuvers`。

在允许专项的平地、斜坡、碎石和乱石地块上，保留 15% 静止指令。下表比例均以剩余的运动指令抽样次数为分母。任务编号同时选择[奖励和价值输出](experiments/g12_v8/README.md#权重与计分)。

| 指令来源 | v7 | v8 |
|---|---|---|
| 专门采样的 10% 纯原地转向 | 专项 2 | 专项 2 |
| 专门采样的 10% 纯横移 | 专项 2 | 专项 2 |
| 其余 80% 随机运动指令 | 全部常规 0 | 满足转向或横移条件时用专项 2，其余常规 0 |
| 楼梯所有指令，含楼梯单独采样的横移 | 常规 0 | 常规 0 |
| 凹台和凸台所有指令 | 高台 1 | 高台 1 |

[采样器](legged_gym/envs/nezha/w1w2_env.py)按环境记录本次预留抽样的速度，重采样时仅更新相关环境。执行动作时仍检查分配地块与机身中心所在地块。随机指令即使与专项速度完全相同，也不触发专项附加项、单轮离地减罚或第三路价值。常规表自带的 `hip_action_smoothness` 仍按动作条件生效。采样来源不进入观测，部署接口不变。旧版 v7 的 3 Hz 高频倾斜惩罚只在回放旧配置时保留。

建议用相同种子和训练预算分别启动两组。训练日志位于 `logs/nezha_moe_cts/g12_v7/` 和 `logs/nezha_moe_cts/g12_v8/`。

```bash
.venv/bin/python experiments/g12_v7/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
.venv/bin/python experiments/g12_v8/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

用 TensorBoard 的 `Value/maneuver/samples` 观察每轮进入专项价值输出的步数。20% 仅指允许专项的地块上运动指令的预留采样概率。整批训练步数还受地形比例、静止指令和回合提前结束影响。对照时同时观察学生的楼梯、凹台和凸台平均等级，用相同指令回放转向及横移，比较速度误差和机身摆动。

旧版双价值检查点 `v6_maneuver_tilt_high_freq` 可按保存的配置回放和导出。切换至新版使用 `--init_from`，第三路价值从常规价值复制初始化。`--resume` 仅适用于新版同修订检查点。参见[采样与计分测试](legged_gym/tests/test_g12_v7_reserved.py)。

### G12 v8 常规、高台与转向横移三任务 Critic

[`g12_v8`](experiments/g12_v8/config.py) 直接继承 `g12_v1`。共享 MoE Critic 增加转向与横移价值输出。每个控制步只选一套奖励和对应的价值，楼梯横移仍归常规任务。学生观测和 Actor 保持不变。[三套权重、任务判据与训练指标](experiments/g12_v8/README.md)

从头训练时可与新版 v1 使用相同的多个种子和训练预算。若要对齐门控参数的初始值，建议[从同一双输出检查点分别启动两组](experiments/g12_v1/README.md#v1-与-v8-配对训练)。

```bash
.venv/bin/python experiments/g12_v8/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

### G12 v9 基于 v11 提高速度跟踪权重、减轻腿部运动惩罚

[`g12_v9`](experiments/g12_v9/config.py) 继承 [v11](experiments/g12_v11/config.py) 的双任务 Critic、采样、速度课程及高台奖励。在所有非高台地形（含上下楼梯）上，`track_linear_velocity` 和 `track_angular_velocity` 均设为 2.0，`leg_motion_penalty` 的基础权重统一设为 −0.005。[对照方法与旧版检查点说明](experiments/g12_v9/README.md)

```bash
.venv/bin/python experiments/g12_v9/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

### G12 v10 基于 v4 调整稳定性、动作平滑和接触奖励

[g12_v10](experiments/g12_v10/config.py) 继承 [g12_v4](experiments/g12_v4/config.py) 的地图、速度课程、指令采样、观测、共享 Actor、双价值 Critic 和 PPO。修订号为 `v4_stability_contact`。平地、坡道、碎石、乱石和上下楼梯均使用常规奖励及价值输出 0，包括原地转向和横移。凹台、凸台使用高台奖励及价值输出 1。没有第三路专项任务或额外的转向横移采样配额。

| 奖励项 | v4 常规 | v10 常规 | v4 高台 | v10 高台 |
|---|---:|---:|---:|---:|
| `orientation` | −0.5 | −1.5 | −0.5 | −0.5 |
| `action_rate` | −0.005 | −0.02 | −0.011 | −0.008 |
| `smoothness` | −0.005 | −0.02 | — | −0.008 |
| `wheel_contact_loss` | −0.2 | −0.01 | — | — |
| `termination` | −0.5 | −1.0 | −0.8 | −0.8 |
| `collision` | −0.5 | −1.0 | −1.0 | — |
| `collision_trunk`、`collision_hip` | — | — | — | 各 −2.0 |
| `collision_thigh`、`collision_calf` | — | — | — | 各 −1.5 |

表内为乘控制步长前的权重。高台按接触刚体分别扣分，移除原统一碰撞项，避免重复计分。常规轮速惩罚 `wheel_vel_penalty` 保持 −0.01。其余奖励沿用 v4。[地形计分测试](legged_gym/tests/test_g12_v2_course.py)

```bash
.venv/bin/python experiments/g12_v10/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

训练日志写入 `logs/nezha_moe_cts/g12_v10/`。只对同修订检查点使用 `--resume`。从 v4 初始化可用 `--init_from`。

### G12 v11 基于 v4 替换常规地形奖励

[g12_v11](experiments/g12_v11/config.py) 直接继承 v4。平地、斜坡、碎石、乱石、上下楼梯共用 Dog27 常规奖励和价值输出 0，凹台与凸台使用价值输出 1，高台 `action_rate` 和 `smoothness` 权重均为 −0.008，其余高台项沿用 v4。常规表包含 13 项通用奖励和 1 项只在上楼时触发的进度奖励。转向、横移均按地形计分。指令采样、速度课程、地形升降级、观测和训练参数均沿用 v4。[全部权重、Nezha 适配与对照方法](experiments/g12_v11/README.md)

```bash
.venv/bin/python experiments/g12_v11/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

v4、v10、v11 采用相同的双价值结构。v11 相比 v4 同时改变了常规奖励和高台动作惩罚。v10 与 v11 的高台动作惩罚相同，碰撞惩罚有差异。三组各自使用独立的日志目录和导出文件，跨组初始化用 `--init_from`，同组同修订续训用 `--resume`。

### G12 v12 基于 v9 增加楼梯落轮奖励与停滞惩罚

[g12_v12](experiments/g12_v12/config.py) 沿用 [v9](experiments/g12_v9/config.py) 的 14 项 Dog27 奖励、高台奖励、双任务 Critic、采样和课程。仅在上下楼梯时增加两项 [W1W2 楼梯奖励](legged_gym/terrains/w1w2_stair_course.py)。原有的 `commanded_uphill_progress` 保持 +3.0，仍只在满足上楼条件时生效。

| 新增项 | 权重 | 计分方式 |
|---|---:|---|
| `supported_stair_progress` | +0.25 | 单轮有效落地并突破本回合的最高阶数，每多一级加 0.0625 分。四轮各前进一级合计加 0.25 分。 |
| `stair_stall` | −0.25 | 累计运动指令超过 1 秒、接近楼梯且平移指令大于 0.1 m/s 时，沿指令速度低于目标一半开始扣分。完全停滞每秒扣 0.125 分。 |

```bash
.venv/bin/python experiments/g12_v12/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

在 TensorBoard 中查看 `Episode/rew_dog27_supported_stair_progress` 和 `Episode/rew_dog27_stair_stall`。对照 v9 时使用相同种子和训练预算，比较 `Episode/stair_supported_risers`、`Episode/stair_full_flight_rate` 和 `Episode/stair_failure_rate`。这些楼梯指标合并了上楼和下楼回合。

### G0–G6 与 G12 v4 的网络结构对照

G0–G6 使用 G12 v4 的混合地图、课程升级条件、常规与高台奖励、速度和净高指令、控制器以及 PPO 与蒸馏配置。默认目标净高为 0.53 m，高台运动腿姿项 `run_still` 权重为 −0.07。每组保留原来的隐藏层宽度，每个 MoE 模块有 8 个专家。教师均为 MLP，Critic 均输出常规和高台两项价值，按样本所属任务选择。部署时，学生将 232 维本体与指令历史（58 维 × 4 帧）编码成 32 维潜变量。Actor 接收潜变量和当前 58 维观测，输出 16 个动作。[G12 v4 配置](experiments/g12_v4/config.py)

| 训练入口所在目录 | 学生编码器 | Actor | Critic |
|---|---|---|---|
| `g0_mlp` | MLP | MLP | MLP |
| `g1_student_moe` | MoE | MLP | MLP |
| `g2_actor_moe` | MLP | MoE | MLP |
| `g3_student_actor_moe` | MoE | MoE | MLP |
| `g4_critic_moe` | MLP | MLP | MoE |
| `g5_student_critic_moe` | MoE | MLP | MoE |
| `g6_actor_critic_moe` | MLP | MoE | MoE |
| `g12_v4` | MoE | MoE | MoE |

在仓库根目录运行以下命令。将路径中的组名替换为表中对应目录，即可使用相同预算和种子训练各组。

```bash
.venv/bin/python experiments/g1_student_moe/train.py \
  --from_scratch --headless --max_iterations 20000 --num_envs 4096 --seed 10 --rl_device cuda:0
```

`g7_all_moe` 及早期 G0–G6 的 WF 检查点使用 228 维学生历史和单价值输出。回放已有 WF 模型时，可在对应组的 `play.py` 中用 `--checkpoint_path` 指定旧文件。新版结构消融请从零训练，使用本表的 `g12_v4` 作为同课程全 MoE 对照。

## Play

Isaac Gym 每轮从出生开始计时，上限为 **30 仿真秒**。楼梯或高台要求机器人到达中央阶面或台面，然后在另一侧平地平稳落地。凹形地形先下至底部，再从对岸回到平地。通过、跌倒或超时会自动开始下一轮。

有窗口的 `play.py` 默认持续运行，按 Esc、关闭窗口或 Ctrl+C 退出。无窗口的 `--headless` 默认执行 5000 个控制步。可用 `--play_steps N` 指定**整次回放**的步数，耗尽时结束进程，即使当轮仍在进行。例如控制周期为 0.02 s 时，`--play_steps 3000` 共运行 60 仿真秒。

在任一实验的 `play.py` 或固定地形评估命令中加入 `--joint-angles-csv logs/joint_angles/walk.csv`，即可在同一 CSV 逐步记录 Actor 的 16 维原始动作、12 个腿关节的目标角与实际角、4 个轮轴转角、指令与实际速度、四轮竖直接触力，以及 Student 和 Actor 的专家权重。每行带有机器人编号、回合编号和仿真时间。完整示例见[同步记录说明](legged_gym/evaluation/README.md#记录四条腿的实际关节角)。

```bash
cd /home/crown/LZHMine

# 选择对应实验：加载本组最新 checkpoint，播放并自动导出以组名命名的 .pt 文件。

# G0
.venv/bin/python experiments/g0_mlp/play.py \
  --load_run -1 --checkpoint -1 \
  --play_num_envs 1 --play_steps 5000 \
  --command_x 0.5 --command_y 0.0 --command_yaw 0.0 --rl_device cuda:0

# G1
.venv/bin/python experiments/g1_student_moe/play.py \
  --load_run -1 --checkpoint -1 \
  --play_num_envs 1 --play_steps 5000 \
  --command_x 0.5 --command_y 0.0 --command_yaw 0.0 --rl_device cuda:0

# G2
.venv/bin/python experiments/g2_actor_moe/play.py \
  --load_run -1 --checkpoint -1 \
  --play_num_envs 1 --play_steps 5000 \
  --command_x 0.5 --command_y 0.0 --command_yaw 0.0 --rl_device cuda:0

# G3
.venv/bin/python experiments/g3_student_actor_moe/play.py \
  --load_run -1 --checkpoint -1 \
  --play_num_envs 1 --play_steps 5000 \
  --command_x 0.5 --command_y 0.0 --command_yaw 0.0 --rl_device cuda:0

# G4
.venv/bin/python experiments/g4_critic_moe/play.py \
  --load_run -1 --checkpoint -1 \
  --play_num_envs 1 --play_steps 5000 \
  --command_x 0.5 --command_y 0.0 --command_yaw 0.0 --rl_device cuda:0

# G5
.venv/bin/python experiments/g5_student_critic_moe/play.py \
  --load_run -1 --checkpoint -1 \
  --play_num_envs 1 --play_steps 5000 \
  --command_x 0.5 --command_y 0.0 --command_yaw 0.0 --rl_device cuda:0

# G6
.venv/bin/python experiments/g6_actor_critic_moe/play.py \
  --load_run -1 --checkpoint -1 \
  --play_num_envs 1 --play_steps 5000 \
  --command_x 0.5 --command_y 0.0 --command_yaw 0.0 --rl_device cuda:0

# G7
.venv/bin/python experiments/g7_all_moe/play.py \
  --load_run -1 --checkpoint -1 \
  --play_num_envs 1 --play_steps 5000 \
  --command_x 0.5 --command_y 0.0 --command_yaw 0.0 --rl_device cuda:0
```

## 查看 TensorBoard

```bash
cd /home/crown/LZHMine

# 在另一个终端选择一条命令启动，浏览器访问对应地址。

# 全部实验：http://127.0.0.1:6007/#scalars
.venv/bin/tensorboard \
  --logdir /home/crown/LZHMine/logs/nezha_moe_cts \
  --host 127.0.0.1 --port 6008

# G0：http://127.0.0.1:6100/#scalars
.venv/bin/tensorboard \
  --logdir /home/crown/LZHMine/logs/nezha_moe_cts/g0_mlp \
  --host 127.0.0.1 --port 6100

# G1：http://127.0.0.1:6101/#scalars
.venv/bin/tensorboard \
  --logdir /home/crown/LZHMine/logs/nezha_moe_cts/g1_student_moe \
  --host 127.0.0.1 --port 6101

# G2：http://127.0.0.1:6102/#scalars
.venv/bin/tensorboard \
  --logdir /home/crown/LZHMine/logs/nezha_moe_cts/g2_actor_moe \
  --host 127.0.0.1 --port 6102

# G3：http://127.0.0.1:6103/#scalars
.venv/bin/tensorboard \
  --logdir /home/crown/LZHMine/logs/nezha_moe_cts/g3_student_actor_moe \
  --host 127.0.0.1 --port 6103

# G4：http://127.0.0.1:6104/#scalars
.venv/bin/tensorboard \
  --logdir /home/crown/LZHMine/logs/nezha_moe_cts/g4_critic_moe \
  --host 127.0.0.1 --port 6104

# G5：http://127.0.0.1:6105/#scalars
.venv/bin/tensorboard \
  --logdir /home/crown/LZHMine/logs/nezha_moe_cts/g5_student_critic_moe \
  --host 127.0.0.1 --port 6105

# G6：http://127.0.0.1:6106/#scalars
.venv/bin/tensorboard \
  --logdir /home/crown/LZHMine/logs/nezha_moe_cts/g6_actor_critic_moe \
  --host 127.0.0.1 --port 6106

# G7：http://127.0.0.1:6107/#scalars
.venv/bin/tensorboard \
  --logdir /home/crown/LZHMine/logs/nezha_moe_cts/g7_all_moe \
  --host 127.0.0.1 --port 6107
```

## Isaac Gym 观看与指标原始数据采集

评测器提供十种默认固定测试地形，包括单阶高 35、25、30 cm 的凹形和凸形楼梯，5×5 m、高 45 cm 的高台，以及平地、粗糙地面和 20° 斜坡。单组使用 `--viewer --no-record` 时，各机器人每轮最长运行 30 仿真秒并自动重试。楼梯和高台以机器人走过中央阶面或台面并在另一侧平地持续稳定支撑为成功。模型默认读取 `logs/<组名>/model_20000.pt`。下列 `--group all` 命令使用原 G0–G7 组名集合。评测新版 G0–G6 与 G12 v4 的对照时，请用 `--group <组名> --checkpoint-path <本次训练的模型路径>` 逐组指定检查点。

```bash
# 只看八组通过 30 cm 凸形楼梯，不写采集文件
.venv/bin/python legged_gym/scripts/evaluate_nezha_moe_cts.py \
  --group all --checkpoint 20000 --viewer --no-record \
  --terrain-types stairs_convex_30cm --episodes-per-env 3

# 正式采集：每组每地形 500 次，20 个并行槽各 25 轮，共 40000 次
.venv/bin/python legged_gym/scripts/evaluate_nezha_moe_cts.py \
  --group all --checkpoint 20000 --envs-per-terrain 20 --episodes-per-terrain 500 \
  --metric-successes-per-terrain 10 \
  --spawn-xy-jitter 0.02 --speed 0.8 --seed 10 --max-seconds 30 \
  --output-dir evaluations/cts_20000_protocol14_500_success10_seed10
```

观看时相机跟随机器人，N/B 切换目标，空格暂停，Esc 结束。正式采集的每组 5000 次尝试全部写入结果及索引；仅每种地形前 10 次成功保留详细指标，分别写入 `power.csv`、`cot.csv`、`tracking.csv`、`stability.csv`。`success_rate.csv` 统计全部尝试的成功率。各表以唯一 `trial_id` 关联，失败和超额成功不保存详细轨迹。地形名、八组名称、观看和采集完整命令见 [使用说明](legged_gym/evaluation/README.md)。

## ROS 2 Humble / Gazebo 仿真

LZHMine 的 `lzhmine_gazebo` 包使用仓库内的 Nezha3 训练 URDF 和已导出的 TorchScript 策略，在 Gazebo Classic 11 中加载四条楼梯和五座高台。[启动与键盘控制](deploy/deploy_gazebo/README.md)

## MuJoCo 仿真

在仓库根目录执行批量回放导出，策略会集中写入 `deploy/deploy_mujoco/nezha/policy/`。

```bash
.venv/bin/python experiments/play_all.py
```

在 [MuJoCo 配置文件](deploy/deploy_mujoco/configs/nezha_moe_cts.yaml) 中将 `policy_path` 设为所需的 .pt 文件，例如 `nezha/policy/g12_v1.pt`，然后启动窗口。

```bash
.venv-mujoco/bin/python deploy/deploy_mujoco/deploy_mujoco.py
```

按 `1` 或 `2` 切换到单阶高 25 cm 或 30 cm 的楼梯，按 `3` 或 `4` 切换到高 90 cm 或 100 cm 的高台。`W/S` 调前后速度，`A/D` 调横向速度，`Q/E` 调转向，空格停车，`R` 回当前起点。默认从零速度待命，按 Esc 或关闭窗口结束。导出不同版本检查点的命令见[部署说明](deploy/readme.md)。
