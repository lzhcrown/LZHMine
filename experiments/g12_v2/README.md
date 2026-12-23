# G12 v2 基于 v12 增加机身净高惩罚

[当前配置](config.py)继承 [g12_v12](../g12_v12/config.py)，修订号为 `v12_dog27_base_height_0p53`。常规地形含上下楼梯，新增 `base_height`，权重沿用高台的 −10.0。两类地形均以机身根节点相对 187 个地形采样点平均高度的净高为准，目标为 0.53 m。净高偏离目标 10 cm 时，单个控制步（0.02 s）扣 0.002 分。

v2 保留 v12 的 16 项常规奖励，加上高度项共 17 项。楼梯继续使用 `supported_stair_progress`（+0.25）和 `stair_stall`（−0.25）。对照训练请保持 `--genesis_training` 关闭，启用该选项会额外改变 PPO 和域随机化。高台奖励、指令采样和双输出 Critic 保持与基线一致。可在 TensorBoard 查看 `Episode/rew_dog27_base_height`。

```bash
.venv/bin/python experiments/g12_v2/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

从 v12 初始化时用 `--init_from <检查点路径>` 替换 `--from_scratch`。仅同修订的 v2 可直接 `--resume`。回放历史模型请指定 `--checkpoint_path`。

<details>
<summary>历史配置归档 · G12 v2 · Nezha 的 Genesis 转向与横移训练</summary>

下文仅用于解读旧检查点，历史训练命令中的同名入口现已指向新配置。

[专项配置](genesis.py) · [全局训练选项](training.py) · [计分实现](../../legged_gym/terrains/genesis_maneuver.py) · [步态判据](../../legged_gym/terrains/genesis_gait.py) · [任务选择](../../legged_gym/envs/nezha/mixed_course_env.py)

修订号 `v8_genesis_nezha_raw_reserved`。基于 [g12_v8](../g12_v8/README.md)，保留 21 列地形、指令采样、控制、共享 MoE Actor、三路 Critic 和教师学生蒸馏。与 [g12_v7](../g12_v7/config.py) 一样，启用 `commands.maneuver_reserved_only = True`。任务 2 使用适配后的 Genesis 奖励。加 `--genesis_training` 可同时启用迁移后的 PPO 与域随机化，这两者会影响全部任务。无需安装 Genesis。

| 任务编号 | 当前控制步的条件 | 计分和价值输出 |
|---|---|---|
| 0 | 楼梯所有指令，含横移。其他普通地形上的静止指令和全部普通随机指令，以及离开允许地块的专项指令 | v8 常规 24 项，常规价值 |
| 1 | 凹台、凸台 | v8 高台 20 项，高台价值 |
| 2 | 平地、各级光滑或粗糙斜坡、碎石或乱石地块，且指令来自预留的纯转向或纯横移采样 | Genesis 25 项，专项价值 |

允许专项的地块保留 15% 静止指令。其余运动指令中，10% 预留给纯原地转向，10% 预留给纯横移，80% 为一般随机采样。预留转向的偏航角速度绝对值至少为 0.20 rad/s，预留横移的横向速度绝对值至少为 0.10 m/s。执行动作时，分配地块和机身中心所在地块都要允许专项。

[采样器](../../legged_gym/envs/nezha/w1w2_env.py)记录每个环境的指令来源。普通随机指令即使与预留指令的速度完全相同，也只用常规奖励和常规价值。常规表内按指令触发的 `hip_action_smoothness` 仍保留。重采样不会影响上一条指令已执行动作的计分。采样来源只用于训练分支选择，无需修改学生输入或部署接口。

## 训练方法

以下命令从零训练，默认与新版 v7 使用相同的采样和任务分配，专项奖励替换为 Genesis。

```bash
.venv/bin/python experiments/g12_v2/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

如需同时测试全局 PPO 和域随机化，可加 `--genesis_training`。从 v8 或旧 v2 微调时使用 `--init_from`，下例需替换检查点路径。

```bash
.venv/bin/python experiments/g12_v2/train.py --init_from /path/to/g12_v8/model_20000.pt --headless --num_envs 4096 --max_iterations 5000 --seed 10
tensorboard --logdir logs/nezha_moe_cts/g12_v2/
```

- `--init_from` 保留已学习的动作标准差和训练时钟，重建优化器。使用成熟 v8 检查点通常会直接进入满权重阶段。两路价值的旧 v2 初始化第三路时复制常规价值，v8 会保留三路参数。
- `--resume` 仅续训本修订，自动恢复存档中的训练选项、环境、优化器和课程。切换训练选项需使用 `--init_from`。旧版 `v8_genesis_nezha_raw`、`v8_genesis_nezha`、`v8_genesis_maneuver` 和更早的双价值检查点仍可按原配置回放、评估和导出。
- 对照实验可用相同的初始化、环境数、预算和种子。新版 v7 与默认 v2 比较专项奖励，v7 与 v8 比较专项触发范围，默认 v2 与带 `--genesis_training` 的 v2 比较全局 PPO 与域随机化的合并影响。

## 单步奖励尺度

常规与高台继续按 50 Hz 的控制周期积分。专项直接采用 Genesis 的单步分数，保留每组封顶和能耗扣分。专项总分可以为负，不再乘控制周期或按常规分支缩放，也不追加 G12 的终止扣分。环境仍会按原规则结束回合。

| 任务 | 稠密正奖励上界的计算 | 每步上界 | 非超时终止额外扣分 |
|---|---|---:|---:|
| 常规 | (线速度 3 + 偏航 2 + 净高 1.5) × 0.02 | 0.130 | −0.010 |
| 高台 | (线速度 3 + 偏航 1.5) × 0.02 | 0.090 | −0.016 |
| 专项 | 满课程时代入 T = S = A = 1，E = 0 | 7.220 | 无 |

楼梯进度另计，每轮首次有效登上新一级增加 0.125。专项上界只表示代数上限，各分项未必能同时取满。T、S、A 分别为任务、风格和安全组的加权和，各自裁剪到 [0, 1]。E 为非负能耗组加权和，无上限。上游的 `survive` 恒为 1，在任务组内以 0.02 计入一次，组外再加 0.02。

```text
p = min(训练累计控制步数 / 48000, 1)
k = 0.5 + 0.5 p
r = 3 × (T + 0.6 k S + 0.8 k A − 0.3 k E) + 0.02
```

上游按存活时间和指令范围更新进度。这里使用可恢复的 G12 训练时钟，沿用 Genesis 的权重和分段阈值。默认每轮 24 步，第 9,600 步开始加入五个步态项，第 24,000 步启用其完整权重，第 48,000 步达到完整组权重。下表中三个值依次对应 p < 0.20、0.20 ≤ p < 0.50、p ≥ 0.50。v8 指令课程继续统计所有非高台样本的线速度跟踪表现，这项统计不额外加入 PPO 回报。

## 机器人和观测适配

- [Nezha URDF](../../resources/robots/urdf2.1/urdf/nezha3_description.urdf) 通过[默认姿态正运动学](../../legged_gym/evaluation/geometry.py)得到四轮各自的位置。轮半径 0.11 m，默认轴距约 0.862 m、轮距约 0.578 m。四轮中心相对于躯干略有偏置，按各自的位置计算站姿误差。
- 维持每帧 58 维、学生四帧 232 维、教师 296 维、16 维动作。运动指令和高度指令来自执行该动作时的快照。原先随机生成的四个隐含目标及错误的关节索引已移除。保留 `tracking_leg_length` 名称，改为跟踪现有 0.53 m 机身净高指令，轮子转角不会改变此分数。
- 原地转向取机身偏航角速度，横移取航向坐标系的横向速度。令 f = clip(实测轴速度 × 指令符号 / 指令绝对值, 0, 1)。四个速度跟踪项乘以 0.5 + 0.5 f，摆动得分受 f 约束。停住、反向时无正向进度，超速时 f 最大为 1，速度误差会降低对应子项，组内封顶可能掩盖这部分变化。
- 每轮竖直力超过 1 N 判为接触。取轮底距局部地面净空、轮心相对起摆前上升量的较小值。第一只轮实际抬升到 1 cm 后对齐 1.5 Hz 对角节律，左前和右后同相，右前和左后错开半周期。参考摆动为 0.20 s、峰值 5 cm 的半正弦。无外部相位输入。单轮摆动可得部分分，双轮摆动需要至少两轮支撑。
- 以机身坐标下的横向位移判断换脚方向，符号取自 `v_y + ω_z × x_i`。落地计分要求摆动持续 0.10–0.24 s、峰值 1–6.5 cm、顺目标方向移动至少 2 cm，且有实际跟踪进度及连续两帧落地。切换任务、反向、失稳或复位会清除未完成的摆动。
- 上游对部分步态项在低速时直接给满分。这里按实际抬轮和跟踪进度计分，防止专项指令下停住也能拿满分。G12 没有上游的 `obstacle_clearance_needed` 信号，采用上游缺省值 g = 0。正弦项乘 0.5 + 0.5g，调整后的腾空项乘 0.2 + 0.8g。
- 每条腿按髋、大腿、小腿、轮排列，轮关节索引为 3、7、11、15。各轴速度限值为 12、12、8、47 rad/s，力矩限值为 150、150、225、56 N·m。每步速度差和力矩分别按对应上限归一化。
- 继续使用 Nezha 的默认腿姿、PD 增益、动作延迟与各轴限幅。腿部动作比例 0.25，轮速动作比例 10，控制频率 50 Hz，物理频率 200 Hz。运动学、力矩、接触和地面信息供训练计分，部署策略输入保持不变。

## PPO 与域随机化

| 配置 | 默认 v2，沿用 v8 | v2 加 `--genesis_training` |
|---|---|---|
| 从零训练的动作标准差 | 1.0 | 0.5 |
| PPO 初始学习率 | 1e−3 | 1e−4 |
| 价值损失系数 | 1.0 | 0.5 |
| 学生蒸馏学习率 | 1e−3 | 1e−3 |
| 材料摩擦系数范围 | 0.2–1.25 | 0.2–1.6 |
| 躯干附加质量 | −1 至 +2 kg | −1.5 至 +1.5 kg |
| 躯干质心各轴偏移 | ±0.05 m | ±0.025 m |
| Kp、Kd 倍率 | 0.9–1.1 | 0.8–1.2 |

两种配置保持 ELU、Actor 和 Critic 隐层 [512, 256, 128]、γ = 0.99、λ = 0.95、5 轮更新、4 个小批次、裁剪 0.2、熵系数 0.01、自适应 KL 目标 0.01。上游 100 Hz 下 48 步和 G12 50 Hz 下 24 步均覆盖 0.48 s。保留 G12 的 75% 教师、25% 学生、三路价值、随机化执行粒度和地图课程。上游逐连杆随机化、独立关节目标、控制滤波及终止规则未直接移入。

## 专项 25 项与常规 24 项对照

子项沿用上游注册表的权重。跟踪与安全项多使用 exp(−平方误差 / σ²)。下表列出 Nezha 实际使用的定义。专项独立结算，不叠加 v8 的落足奖励、离地减罚或动作二阶差分。

| 组别 | Genesis 专项 | 组内权重 | G12 常规 | 常规权重 | 差异 |
|---|---|---:|---|---:|---|
| 任务 | `tracking_lin_x_vel` | 0.25 | — | — | 航向系纵向速度，σ = 0.2 m/s |
| 任务 | `tracking_lin_y_vel` | 0.25 | — | — | 航向系横向速度，σ = 0.1 m/s |
| 任务 | `tracking_lin_xy_yaw_frame` | 0.20 | `tracking_lin_vel` | +3.0 | 仅按偏航旋转到航向系，σ = 0.10 m/s。常规直接合并机身系 xy 误差，指数分母 0.25 |
| 任务 | `tracking_ang_vel` | 0.15 | `tracking_ang_vel` | +2.0 | 机身偏航角速度，σ = 0.6 rad/s |
| 任务 | `upright` | 0.10 | `orientation` | −0.5 | 机身水平给正分，常规直接扣水平重力投影平方和 |
| 任务 | `feet_distance_xy_exp` | 0.05 | — | — | 对照 URDF 默认四轮位置，平面位置误差按四轮求平方和，σ = 0.10 m |
| 任务 | `feet_air_time` | 0 → 0.10 → 0.20 | — | — | 在连续两帧重新接触后结算，目标摆动时长 0.20 s，σ = 0.06 s |
| 任务 | `tracking_leg_length` | 0.10 | — | — | 改为已观测的机身净高跟踪，目标 0.53 m，σ = 0.05 m |
| 任务 | `survive` | 0.02 | — | — | 每步恒为 1，组内加权后另有组外基线 |
| 风格 | `smooth` | 0.10 | `action_rate` | −0.01 | 腿轮动作增量按控制比例折算，按 16 轴求平方和后转为指数分，σ = 0.5 |
| 风格 | `symmetry` | 0.20 | — | — | 髋关节镜像取反，大腿和小腿同号比较。另计动作幅值镜像误差及同类关节动作方差，排除轮角，σ = 1 |
| 风格 | `air_time_adjusted` | 0 → 0.15 → 0.30 | — | — | 有效落地得分 × (0.2 + 0.8g) |
| 风格 | `sinusoid_foot_height` | 0 → 0.10 → 0.20 | — | — | 轮底离地量与半正弦轨迹比较，峰值 5 cm，σ = 1.25 cm |
| 风格 | `sinusoid_contact_timing` | 0 → 0.10 → 0.20 | — | — | 比较预期与实测摆动状态，按不匹配轮数衰减，σ = 0.5。要求抬高和顺向位移 |
| 风格 | `anti_phase_diagonal` | 0 → 0.07 → 0.15 | — | — | 对角两轮同时有效摆动才得分，同相与错相误差的 σ 均为 0.15 周期 |
| 安全 | `lin_vel_z` | 0.30 | `lin_vel_z` | −0.5 | 垂向速度越小正分越高，σ = 0.2，常规扣平方 |
| 安全 | `ang_vel_xy` | 0.20 | `ang_vel_xy` | −0.1 | 抑制俯仰与横滚角速度，σ = 0.5，常规扣平方和 |
| 安全 | `collision` | 0.30 | `collision` | −0.5 | 躯干、髋、大腿和小腿接触力平方和，σ = 10 N |
| 安全 | `dof_acc` | 0.05 | `leg_dof_acc` / `wheel_dof_acc` | −1e−7 / −2.5e−9 | 每个控制步的速度变化除以各关节速度上限，再取均方，σ = 0.25 |
| 安全 | `dof_force` | 0.05 | `torques` | −5e−6 | 每轴力矩除以自身额定上限，再取均方，σ = 0.35 |
| 安全 | `projected_gravity` | 0.10 | — | — | 与任务组 `upright` 复用同一公式，σ = 0.25 |
| 安全 | `feet_contact` | 0.15 | `wheel_contact_loss` | −0.2 | 至少两轮支撑，按其余轮实际有效摆动计分 |
| 安全 | `feet_stumble` | 0.15 | — | — | 任一轮水平合力超过竖直力绝对值四倍时从 1 降到 exp(−1/16)，另乘重力系数 |
| 能耗 | `joint_action_rate` | 0.05 | — | — | 12 个腿动作差乘 0.25 / 0.5 后求平方和 |
| 能耗 | `wheel_action_rate` | 0.05 | — | — | 4 个轮动作差乘 10 / 10 后求平方和 |
| 常规独有 | — | — | `smoothness` | −0.01 | 全身动作二阶差分 |
| 常规独有 | — | — | `hip_action_smoothness` | −0.01 | 满足动作条件和历史要求的髋关节二阶差分，楼梯横移仍可触发 |
| 常规独有 | — | — | `base_height` | −2.0 | 机身净高偏差 |
| 常规对应 | — | — | `height_tracking` | +1.5 | 专项对应 `tracking_leg_length` |
| 常规独有 | — | — | `stand_still` | −2.0 | 静止时偏离默认腿姿 |
| 常规独有 | — | — | `moving_hip_default` | −1.0 | 运动时髋关节偏离默认角度 |
| 常规独有 | — | — | `joint_pos_penalty` | −0.5 | 腿关节偏离默认姿态 |
| 常规独有 | — | — | `joint_power` | −2e−6 | 力矩与关节速度绝对值乘积之和 |
| 常规独有 | — | — | `wheel_speed` | −2e−4 | 车轮超速 |
| 常规独有 | — | — | `wheel_vel_penalty` | −0.03 | 依运动状态惩罚离地轮或全部轮的转速 |
| 常规独有 | — | — | `supported_stair_progress` | +0.5 | 楼梯有效落轮进度 |
| 常规独有 | — | — | `stair_stall` | −0.5 | 楼梯停滞 |
| 常规独有 | — | — | `termination` | −0.5 | 常规在截负后扣除非超时终止惩罚，专项不追加此项 |

## 验证和训练监控

以下为[合成传感器测试](../../legged_gym/tests/test_g12_v2_genesis.py)的 13 个控制步均值，p = 1。三列均保持直立、净高 0.53 m、零力矩和零动作差。第三列模拟一帧支撑、十帧左前与右后摆动、两帧落地确认，按峰值 4 cm 的正弦轨迹抬轮并顺指令移轮 4 cm。

| 指令 | 停住 | 四轮着地且速度跟踪准确 | 速度跟踪准确并对角换步 |
|---|---:|---:|---:|
| 转向 +0.40 rad/s | 4.9643 | 5.9600 | 6.3183 |
| 横移 −0.50 m/s | 4.3700 | 5.9600 | 6.3183 |

合成输入只能验证计分顺序。上表只覆盖一次对角抬轮，真实动作还会产生能耗和姿态变化。建议同时比较固定高度楼梯和高台的学生策略通过率。

**封顶对超速的影响**　在同样的理想四轮着地状态下，指令为 +0.40 rad/s，实测偏航从 +0.40 增至 +0.80 rad/s，偏航跟踪子项从 1 降至 0.6412。任务组的加权和从 1.1200 降至 1.0662，两者封顶后均为 1，总分都为 5.9600。安全组在这个例子中也达到上限。此处保留上游算法，训练时结合以下指标判断跟踪和稳定性。

| TensorBoard 指标 | 每轮采样的统计口径 |
|---|---|
| `Maneuver/turn_yaw_mae` | 仅原地转向，偏航角速度平均绝对误差，rad/s |
| `Maneuver/lateral_mae` | 仅横移，航向系横向速度平均绝对误差，m/s |
| `Maneuver/ang_vel_xy_rms` | 全部专项样本，横滚与俯仰角速度向量模长的均方根，rad/s |
| `Maneuver/task_cap_fraction` | 全部专项样本中任务组达到 1 的比例，范围 0–1 |

这四项仅统计实际进入专项的控制步，不计普通随机指令中的转向和横移。缺少对应样本时跳过该指标。`Value/maneuver/samples` 统计整个批次的专项步数。预留的 20% 以允许专项地形上的运动指令抽样次数为分母，整批控制步中专项所占的比例还会受到地形分布、静止指令和回合长度影响。

- 按 `ordinary`、`high_platform`、`maneuver` 查看 `Reward/<任务>/step_mean`、`step_std`、`zero_fraction`。这些指标按该任务的真实采样步数计算，在超时价值补偿前采集。
- 联合观察 `Value/<任务>/samples`、`raw_advantage_std`、`return_std` 和 `Loss/value_<任务>`，三路独立价值仍共享策略更新。楼梯事件可能放大常规方差。
- `Episode/genesis_landings_per_active_s` 统计重置批次中专项每秒确认落地的轮数。`Episode/rew_genesis_*` 下的 `task`、`style`、`safety`、`energy_pen`（负值）和 `survival_bonus` 表示计入总分的各组贡献，合计为 `total`。这些回合累计量按 G12 名义回合秒数折算，与专项单步均值的口径不同。
- [训练选项回归测试](../../legged_gym/tests/test_g12_v2_genesis_training.py) 覆盖从零训练、热启动、同修订续训和切换选项。

## 上游来源

采用 EmberLuo/wheel_quadruped_genesis 的提交 [79a5ea6](https://github.com/EmberLuo/wheel_quadruped_genesis/tree/79a5ea6481321ab9de3c01ad21feb763d97a4953)。核对了[默认训练 YAML](https://github.com/EmberLuo/wheel_quadruped_genesis/blob/79a5ea6481321ab9de3c01ad21feb763d97a4953/locomotion/config/wheel_legged.yaml)、[奖励注册表及公式](https://github.com/EmberLuo/wheel_quadruped_genesis/blob/79a5ea6481321ab9de3c01ad21feb763d97a4953/locomotion/wheel_legged_env/services/rewards.py)、[课程进度](https://github.com/EmberLuo/wheel_quadruped_genesis/blob/79a5ea6481321ab9de3c01ad21feb763d97a4953/locomotion/wheel_legged_env/services/progression.py#L113-L180)和[环境计分顺序](https://github.com/EmberLuo/wheel_quadruped_genesis/blob/79a5ea6481321ab9de3c01ad21feb763d97a4953/locomotion/wheel_legged_env/wheel_legged_env.py#L379-L531)。源码使用 [MIT 许可证](LICENSE.genesis)。

</details>
