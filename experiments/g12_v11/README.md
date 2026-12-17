# G12 v11 的双任务奖励

[配置](config.py)继承 [g12_v4](../g12_v4/config.py)，修订号为 `v4_dog27_platform_smoothing_0p008`。常规地形使用 Dog27 奖励，高台调整动作变化率和动作平滑惩罚。训练、回放和导出分别使用本目录下的 `train.py`、`play.py` 和 `export.py`。

| Critic 输出 | 地形 | 奖励表 | 指令采样 |
|---|---|---|---|
| 0 · `ordinary` | 平地、光滑坡、粗糙坡、碎石、乱石、上楼梯、下楼梯 | `rewards.scales`，Dog27 | 普通地块每 10 s 重采样，楼梯每回合一次 |
| 1 · `high_platform` | 凹台和凸台 | `rewards.platform_scales`，17 项 | 每 5 s 重采样 |

[混合地形环境](../../legged_gym/envs/nezha/mixed_course_env.py)与 PPO 都用 `high_platform_mask` 区分两个任务。沿用 v4 的共享 MoE Actor、双价值 Critic、教师和学生比例、0.53 m 净高指令、地形课程与速度课程。没有独立的楼梯或转向横移价值输出。高台的 `action_rate` 从 −0.011 调整到 −0.008，新增 `smoothness`，权重为 −0.008。其余高台奖励、截断和终止计分沿用 v4。

[指令采样](../../legged_gym/envs/nezha/w1w2_env.py)沿用 v4。高速组纵向范围从 ±2 m/s 逐步扩展到 ±3 m/s，低速组保持 ±1 m/s。楼梯运动指令中 50% 向前，25% 纯横移，25% 随机方向。高台以 0.5–1.0 m/s 向前行驶，10% 采样静止。转向和横移没有预留配额或专项奖励。

## Dog27 常规奖励与 Nezha 适配

[本地实现](../../legged_gym/terrains/dog27_rewards.py)采用 uwvwko-zzz/uw_rl_mjlab 在 [94636af](https://github.com/uwvwko-zzz/uw_rl_mjlab/commit/94636af2718b60d6d4202e2655b4fd1533a6df8c) 的 [Dog27-Rough-Blind 配置](https://github.com/uwvwko-zzz/uw_rl_mjlab/blob/94636af2718b60d6d4202e2655b4fd1533a6df8c/src/tasks/velocity/config/dog27/locomotion/env_cfgs.py#L252-L336)，包括[基础权重](https://github.com/uwvwko-zzz/uw_rl_mjlab/blob/94636af2718b60d6d4202e2655b4fd1533a6df8c/src/tasks/velocity/velocity_env_cfg.py#L261-L353)、[姿态和速度跟踪](https://github.com/uwvwko-zzz/uw_rl_mjlab/blob/94636af2718b60d6d4202e2655b4fd1533a6df8c/src/tasks/velocity/mdp/rewards.py#L43-L118)及[轮腿项](https://github.com/uwvwko-zzz/uw_rl_mjlab/blob/94636af2718b60d6d4202e2655b4fd1533a6df8c/src/tasks/velocity/config/yqz_000/mdp/wheel_rewards.py#L34-L204)。地图没有薄墙，省去上游的 `wall_completion`。

下表的权重只在常规地形生效，楼梯也使用这张表。令 `s = hypot(vx_cmd, vy_cmd) + abs(yaw_cmd)`，其中线速度单位为 m/s，偏航角速度单位为 rad/s。关节位姿参考 Nezha 默认站姿，每腿按髋、大腿、小腿排列，轮轴只参与动作与轮速相关项。

| 项名 | 权重 | 计分信号 |
|---|---:|---|
| `track_linear_velocity` | +1 | 机体系水平速度跟踪，误差平方和除以 0.25 后取负指数 |
| `track_angular_velocity` | +1 | 机体系偏航跟踪，偏航误差平方加上 0.05 倍横滚和俯仰角速度平方和，除以 0.5 后取负指数 |
| `body_orientation_l2` | −2.5 | 机体系单位重力投影的 x、y 分量平方和 |
| `pose` | +0.5 | 12 个腿关节角偏差按容差归一化，取均方的负指数 |
| `body_ang_vel` | −0.1 | 世界系躯干角速度的 x、y 分量平方和 |
| `is_terminated` | −200 | 沿用 G12 的失败判定，排除超时 |
| `joint_acc_l2` | −2.5 × 10⁻⁷ | 12 个腿关节在最后一个物理子步的角加速度平方和 |
| `joint_pos_limits` | −10 | 12 个腿关节超出各自 [90% 软限位](https://github.com/uwvwko-zzz/uw_rl_mjlab/blob/94636af2718b60d6d4202e2655b4fd1533a6df8c/src/assets/robots/dog27/dog27_constants.py#L90)的距离之和，按 URDF 限位中点向两侧计算 |
| `action_rate_l2` | −0.05 | 16 维动作一阶差分的平方和 |
| `stand_still` | −1 | s ≤ 0.10 时，12 个腿关节相对默认站姿的角偏差平方和 |
| `wheel_roll_tracking` | +0.35 | 四轮角速度跟踪，误差均方除以 8² 后取负指数，再按横移指令衰减 |
| `wheel_contact_bonus` | +0.05 | 当前接触的轮子数除以 4 |
| `leg_motion_penalty` | −0.01 | s > 0.05 时，12 个腿关节角速度均方，按倾角和接触情况减弱 |
| `commanded_uphill_progress` | +3 | [上楼进度](https://github.com/uwvwko-zzz/uw_rl_mjlab/blob/94636af2718b60d6d4202e2655b4fd1533a6df8c/src/tasks/velocity/config/yqz_000/mdp/wheel_rewards.py#L48-L65)，仅在上楼地块且指令朝外时计算世界系垂向速度 |

### 奖励结算

[常规任务](../../legged_gym/terrains/ordinary_rewards.py)按 `dt × Σ(weight × term)` 保留正负值，控制周期 0.02 s。失败当步的终止分项为 −4，超时为 0。高台奖励单独结算。常规区在换指令当步使用动作执行前看到的指令。速度课程单独沿用 v4 的平移跟踪权重 +3 和重采样时序，PPO 的平移跟踪权重为 +1。

上楼进度项按[楼梯课程](../../legged_gym/terrains/w1w2_stair_course.py)的地块方向判定。将机身平移指令旋转到世界系，沿地块中心指向机身的水平径向投影严格超过 0.10 m/s 时，计入限制在 [−1, 1] m/s 的世界系垂向速度。下楼、平地、斜坡和关闭地形课程的回放中该项为零。原 v4 的 `supported_stair_progress`、`stair_stall` 不再计入奖励，楼梯课程仍按 v4 的落轮和过阶判据升降级。

### 轮速与接触

[Nezha URDF](../../resources/robots/urdf2.1/urdf/nezha3_description.urdf) 的四个轮轴均沿局部 +Y 正向，半径 0.11 m，默认姿态下左右轮心相对躯干原点的横向坐标分别约 +0.2769 m、−0.3011 m。初始化时从 URDF 计算每轮目标所需的几何量，使用 `ωᵢ* = (vx_cmd − yaw_cmd × yᵢ) / rᵢ`。横向速度指令绝对值从 0 增至 0.25 m/s 时，轮速跟踪系数从 1 线性降到 0，之后保持为 0。Isaac Gym 提供每个轮刚体的净接触力，采用力的模长大于 1 N 近似上游的轮地接触标记，侧向碰撞也可能被计作接触。

### 姿态与运动

s < 0.10 时，髋、大腿、小腿的角容差为 0.05、0.10、0.15 rad。其余情况使用 0.15、0.35、0.50 rad。重力水平投影模长在 0.08 至 0.30 之间时，腿部运动惩罚逐渐减弱。轮接触比例从 0.85 降至 0 也会减弱此项。两种减免取较大者，最低保留 20% 惩罚。常规区没有额外的主动抬腿、指定步态或二阶动作平滑奖励。学生仍使用 4 × 58 维历史观测，教师使用 296 维特权状态，部署接口不变。

## 训练与对照

```bash
.venv/bin/python experiments/g12_v11/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

旧修订 `v4_dog27_ordinary` 的检查点仍可回放和导出。用旧模型开始新配置的训练时使用 `--init_from`，同修订续训使用 `--resume`。

建议三组均从头训练，使用相同的随机种子、并行环境数、迭代数和回放指令。三组计分方式不同，比较时重点看跟踪误差、机身摆动和固定难度下的通过率。

| 对照项 | v4 | [v10](../g12_v10/config.py) | v11 |
|---|---:|---:|---:|
| 常规机身倾斜 | −0.5 | −1.5 | −2.5 |
| 常规动作一阶、二阶差分 | −0.005、−0.005 | −0.02、−0.02 | −0.05、无二阶项 |
| 常规失败终止单步分项 | −0.01 | −0.02 | −4 |
| 高台动作一阶、二阶差分 | −0.011、无二阶项 | −0.008、−0.008 | −0.008、−0.008 |
| 高台碰撞 | 统一 −1 | 躯干和髋各 −2，大腿和小腿各 −1.5 | 统一 −1 |

v11 与 v4 的差异包括常规奖励和高台动作惩罚。v10 与 v11 的高台动作惩罚相同，碰撞惩罚仍有差异。TensorBoard 中可查阅 `Value/ordinary/samples`、`Value/high_platform/samples` 以及常规奖励分项 `Episode/rew_dog27_*`。分项沿用框架的回合时长归一化和混合回合平均。

`Dog27/` 指标统计所有非高台地形（含楼梯），合并教师与学生的实际执行步。转向取平移指令为零且偏航非零的步。横移取横向速度绝对值至少 0.10 m/s 且不小于纵向速度绝对值的步。两组仅用于诊断，均使用常规奖励和常规价值输出。

| 指标 | 用途 |
|---|---|
| `turn_fraction`、`lateral_fraction` | 两种指令分别占常规控制步的比例 |
| `turn_ang_vel_xy_rms`、`lateral_ang_vel_xy_rms` | 横滚与俯仰角速度合成值的均方根，rad/s |
| `turn_yaw_mae`、`turn_xy_speed` | 原地转向偏航跟踪平均绝对误差和平均平移漂移速度 |
| `lateral_mae` | 横向速度跟踪平均绝对误差，m/s |

以下命令回放学生策略，替换为实际检查点路径。v10 使用 `experiments/g12_v10/play.py` 和对应检查点。两组使用相同的初始条件、种子和正反方向指令。建议纯转向测试 ±0.5、±1.0、±2.0 rad/s，纯横移测试 ±0.2、±0.4 m/s。同时检查机身摆动、跟踪误差、转向漂移，以及上下楼梯、凹台和凸台的通过率。两组均可用 `--joint-angles-csv` 记录速度、关节运动和轮接触力。

```bash
.venv/bin/python experiments/g12_v11/play.py --checkpoint_path /path/to/model_20000.pt --terrain plane --command_x 0 --command_y 0 --command_yaw 1 --play_num_envs 1 --play_steps 500 --seed 10 --no_export
.venv/bin/python experiments/g12_v11/play.py --checkpoint_path /path/to/model_20000.pt --terrain plane --command_x 0 --command_y 0.4 --command_yaw 0 --play_num_envs 1 --play_steps 500 --seed 10 --no_export
```
