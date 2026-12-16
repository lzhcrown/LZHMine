# G12 v9 按地形选择奖励、采样器与价值输出

[实验配置](config.py)的修订号为 `legbot_v3_speed_curriculum`。保留 v8 的 21 列混合地图、地形升降级、回合终止条件、域随机化、共享 MoE Actor、教师与学生比例和 PPO 设置。常规地形的奖励和速度采样一起改变，因此和 v8 对照时只能评估这套组合的效果。

| Critic 输出 | 地形和列数 | 奖励 | 训练指令 |
|---|---|---|---|
| 0 · `stairs` | 7 列上楼梯、6 列下楼梯 | v8 原常规表的 24 项，存放于 `rewards.scales` | v3 楼梯方向采样，每回合一次 |
| 1 · `high_platform` | 2 列凹台、2 列凸台 | v8 高台表的 20 项，存放于 `rewards.platform_scales` | v3 高台采样，每 5 s 一次 |
| 2 · `ordinary` | 光滑坡、粗糙坡、碎石、乱石各 1 列，含零坡度地块 | Legbot 的 16 项，存放于 `rewards.legbot_scales` | v3 速度范围和升档规则，Legbot 动态采样 |

[环境](../../legged_gym/envs/nezha/mixed_course_env.py)用分配地块选择任务，高台优先。奖励和 Critic 读取同一个任务编号。奖励依据策略执行动作前看到的指令计算，下一条指令从下一步生效。无地形标签的平面归到常规任务。楼梯上即使横移仍选楼梯，平地无论直行、转向、横移或静止都选常规。本实验取消 v8 的专项奖励、换步事件和两组各 10% 的预留运动指令。v8 的动作判据仍供楼梯表的四髋平滑项使用。[楼梯与高台逐项权重](../g12_v8/README.md#权重与计分)对应其中的“常规与楼梯”和“高台”两列。

## 指令怎样生成

[楼梯](../../legged_gym/envs/nezha/w1w2_env.py)按 v3 的概率先抽取 15% 静止。余下运动指令的平移速度模长均匀分布在 0.3–0.8 m/s。50% 沿正前方，25% 纯横移且左右等概率，25% 在全圆随机选方向并叠加 −0.4 到 +0.4 rad/s 的偏航指令。高台保持 10% 静止，余下沿正前方以 0.5–1.0 m/s 行驶。两者不受常规地形的速度上限或计时器影响。

[常规采样器](../../legged_gym/terrains/legbot_commands.py)复用仓库的 [WF 实现](../../rsl_rl/rsl_rl/utils/wf_curriculum.py)，对照上游 [Go2RLGymCommand](https://github.com/Robot-Nav/Legbot_lab/blob/0318aee2a7a0c1ebc20912f23c46d3c761f73d89/source/robot_lab/robot_lab/tasks/go2/mdp/commands.py) 和 [Legbot 的覆盖配置](https://github.com/Robot-Nav/Legbot_lab/blob/0318aee2a7a0c1ebc20912f23c46d3c761f73d89/source/robot_lab/robot_lab/tasks/legbot/env_cfg.py)。速度范围与扩展规则沿用 [v3 的分组](../../legged_gym/envs/nezha/w1w2_env.py)和[跟踪达标判据](../../legged_gym/envs/base/legged_robot.py)。取消原版按第 20,000、50,000、75,000 轮扩展速度的时间表和各地形额外的速度上限。

| 常规地形分组 | 纵向速度 m/s | 横向速度 m/s | 偏航速度 rad/s |
|---|---|---|---|
| 全局环境编号小于环境总数的 20% | 初始 ±2.0，逐步扩展到 ±3.0 | ±1.0，纵向速度绝对值达到 1.0 时置零 | ±2.0 |
| 其他环境编号 | 固定 ±1.0 | ±1.0 | ±2.0 |

**分组按全局环境编号固定。** 默认 4,096 个环境按地图列顺序分配。光滑坡 196 个、粗糙坡 195 个，含零坡度地块，都属于高速组。碎石和乱石各 195 个，都属于低速组。常规地形共 781 个环境，其中高速组约占一半。改变地图列顺序或环境数可能改变分配结果。

**升档依据速度跟踪表现。** 按 v3 的全局回合时钟检查当步复位的非高台环境，包含楼梯。分组计算平移跟踪分数，每组的回合累计分数均值除以最大回合步数，均严格超过满分的 80% 才升档。缺少任一组数据时保持原范围。每次将高速组纵向上下限各向外扩展 0.2 m/s，最高 ±3.0 m/s。横向和偏航范围固定。单独累计与 v3 同尺度的跟踪分数，仅用于升档，三套 PPO 奖励保持不变。TensorBoard 的 `Episode/max_command_x` 记录高速组当前上限。

**指令类型与抽样概率**

- 常规指令通常持续 5 s。动态采样根据剩余时间和目标行程计算纵、横速度的下界。沿用 G12 的 8 m 地块和 20 s 回合，在复位时用新回合的完整时间预算，避免上一回合超时使分母为零。
- 每次抽样有 20% 的概率取纵横轴的边界组合，偏航取下限、零或上限。连续抽中时将上一次极限指令反向。所有分支均遵守高速组的横向速度限制，累计目标行程使用实际下发的速度。
- 零平移分支的概率在前 1,500 轮从 0 线性升到 15%。只有剩余时间允许时才生效，持续时间可缩短。其中 20% 加入 ±2.0 rad/s 的偏航指令，得到纯原地转向。充分满足时间条件时，抽中纯转向的概率约为 3%。实际训练步占比取决于各指令持续时间。
- 连续抽样与极限组合都会训练横向运动，包括斜向运动和边横移边转向。原版不为严格的纯横移单设概率。建议用固定的纯横移指令另行回放验证。

## Legbot 常规奖励与 Nezha 适配

[计算实现](../../legged_gym/terrains/legbot_rewards.py)依据 Robot-Nav/Legbot_lab 的 `WF-CTS-MOE` 分支，固定参考提交 [0318aee](https://github.com/Robot-Nav/Legbot_lab/commit/0318aee2a7a0c1ebc20912f23c46d3c761f73d89)。可查阅[原版奖励配置](https://github.com/Robot-Nav/Legbot_lab/blob/0318aee2a7a0c1ebc20912f23c46d3c761f73d89/source/robot_lab/robot_lab/tasks/legbot/env_cfg.py)、[基础项](https://github.com/Robot-Nav/Legbot_lab/blob/0318aee2a7a0c1ebc20912f23c46d3c761f73d89/source/robot_lab/robot_lab/tasks/go2/mdp/rewards.py)、[站姿与轮轴项](https://github.com/Robot-Nav/Legbot_lab/blob/0318aee2a7a0c1ebc20912f23c46d3c761f73d89/source/robot_lab/robot_lab/tasks/legbot/env/rewards.py)和[权重调度](https://github.com/Robot-Nav/Legbot_lab/blob/0318aee2a7a0c1ebc20912f23c46d3c761f73d89/source/robot_lab/robot_lab/tasks/go2/mdp/curriculums.py)。

常规地形每步返回 `dt × Σ(weight × term)`，保留负值，控制周期约 0.02 s，只乘一次。楼梯和高台继续按 v8 的方式对连续项合计限幅并加终止惩罚。常规地形保留 G12 的终止判定，奖励表中没有额外的终止扣分。

| 上游项名 | 原始系数 | 计分信号 |
|---|---:|---|
| `track_lin_vel_xy_exp` | +2 | 机体系平移跟踪，误差平方和的负值除以 0.25 后取指数 |
| `track_ang_vel_z_exp` | +1 | 偏航角速度跟踪，误差平方的负值除以 0.25 后取指数 |
| `lin_vel_z_l2` | −2 → −1 | 垂向速度平方，前 1,500 轮线性变化 |
| `ang_vel_xy_l2` | −0.05 | 机体系横滚和俯仰角速度平方和 |
| `joint_acc_l2` | −1e−7 | 16 轴最后一个物理子步的加速度平方和 |
| `joint_power` | −2e−5 | 各轴力矩与角速度乘积的绝对值之和 |
| `joint_torques_l2` | −1e−4 | 16 轴施加力矩的平方和 |
| `base_height_l2` | −1 → −10 | 局部净高相对 0.53 m 的误差平方，前 5,000 轮线性变化 |
| `action_rate_l2` | −0.01 | 16 维策略动作一阶差分平方和 |
| `action_smoothness_l2` | −0.01 | 动作二阶差分平方和，从复位后的第三个真实控制步起计算 |
| `undesired_contacts` | −1 | 最近 3 个物理子步净接触力超过 5 N 的大腿、小腿刚体数，每个刚体至多计一次 |
| `joint_pos_limits` | −2 | 12 个腿关节超出 Nezha 位置限位的距离之和 |
| `hip_pos_penalty_l1` | −0.08 | 4 个髋关节的实测角相对默认角的绝对偏差之和 |
| `joint_pos_penalty_l1` | −0.01 | 8 个大腿、小腿关节的实测角相对默认角的绝对偏差之和 |
| `wheel_axis_alignment_l2` | −0.6 | 轮轴沿躯干前向和世界竖直方向的分量，扣除 2° 死区后按 0.2 归一化，平方后按轮平均 |
| `standing_joint_vel_l2` | −0.02 | 静止时腿和轮角速度分别除以 1 和 5 rad/s，各组取平方均值后相加 |

按 [Nezha URDF](../../resources/robots/urdf2.1/urdf/nezha3_description.urdf) 读取关节限位和刚体，使用现有每腿髋、大腿、小腿、轮的顺序以及默认角。轮轴为轮刚体局部 +Y，四元数顺序为 xyzw。沿用 Nezha 的 0.53 m 净高目标、腿位置和轮速控制、50 Hz 策略与 200 Hz 物理频率。上游的小扫描由当前 17 × 11 高度网格的中心区域沿横向插值成 5 × 4 点，覆盖 0.4 × 0.3 m。高度异常时取消该步的净高损失和额外站姿约束。学生仍接收 4 × 58 维历史观测，教师接收 296 维特权状态，部署接口不变。

平移指令模长低于 0.1 m/s 且偏航指令绝对值低于 0.1 rad/s 时视为静止。姿态倍率随躯干直立程度和地面平整度变化，平整度使用高度总体方差和 0.03 m 的尺度。静止时两项关节偏差惩罚最高加倍。轮轴对齐在静止时全额生效，在低横向、低偏航的直行时乘 0.25，横向或偏航达到对应阈值时关闭。该表没有主动抬腿、步态相位或离地惩罚项。

## 训练和验证

```bash
.venv/bin/python experiments/g12_v9/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

这个预算适合和同轮数的 v8 对照。速度升档时点取决于跟踪表现。旧版 v9 检查点（`legbot_terrain_tasks`）仍可回放和导出，用 `--init_from` 切换到新课程。用 `--init_from` 从 v8 热启动时，楼梯和常规输出均用 v8 的常规价值初始化，高台沿用高台价值，映射为 `[0, 1, 0]`。同版 `--resume` 保留三路输出、训练进度及已扩展的纵向速度范围。

在 TensorBoard 查看 `Value/{stairs,high_platform,ordinary}/samples`、`Reward/*/step_mean`、`Loss/value_*` 和 `Train/*_reward`。常规奖励分项在 `Episode/rew_legbot_*`，沿用框架的回合时长归一化和混合回合平均。新常规力矩平方项的系数绝对值为 v8 楼梯表的 20 倍，建议结合实际力矩、速度跟踪和回合长度解释总分。

`Legbot/` 指标只统计常规地形，合并教师与学生的实际执行步。转向取平移指令为零且偏航非零的步。横移取横向速度绝对值至少 0.10 m/s 且不小于纵向速度绝对值的步。两组仅用于诊断，均使用常规奖励和常规价值输出。

| 指标 | 用途 |
|---|---|
| `turn_fraction`、`lateral_fraction` | 两种指令分别占常规控制步的比例 |
| `turn_ang_vel_xy_rms`、`lateral_ang_vel_xy_rms` | 横滚与俯仰角速度合成值的均方根，rad/s |
| `turn_yaw_mae`、`turn_xy_speed` | 原地转向偏航跟踪平均绝对误差和平均平移漂移速度 |
| `lateral_mae` | 横向速度跟踪平均绝对误差，m/s |

以下命令回放学生策略，替换为实际检查点路径。建议对 v8 和 v9 使用相同的初始条件、种子和正反方向指令。比较摆动时同时检查跟踪误差，并观察楼梯、凹台、凸台的学生平均等级。

```bash
.venv/bin/python experiments/g12_v9/play.py --checkpoint_path /path/to/model_20000.pt --terrain plane --command_x 0 --command_y 0 --command_yaw 1 --play_num_envs 1 --play_steps 500 --seed 10 --no_export
.venv/bin/python experiments/g12_v9/play.py --checkpoint_path /path/to/model_20000.pt --terrain plane --command_x 0 --command_y 0.4 --command_yaw 0 --play_num_envs 1 --play_steps 500 --seed 10 --no_export
```
