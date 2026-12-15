# G12 v8 常规、高台与转向横移三任务 Critic

[配置](config.py)直接继承 [g12_v1](../g12_v1/config.py)，修订号为 `three_task_maneuver_thresholds_0p10`。沿用 v1 的 21 列混合地图、指令采样、单轮换步判定、教师与学生分组、共享 Actor 和 PPO 超参数。学生输入仍为 4 × 58 维历史观测，输出 16 维动作。部署时无需提供任务编号。

## 任务选择

| 编号 | 任务 | 生效范围 | 奖励表 |
|---|---|---|---|
| 0 | `ordinary` | 上下楼梯的所有指令，含横移，以及平地、不平路面和斜坡上未触发专项的指令 | `rewards.scales` |
| 1 | `high_platform` | 凹台 `platform_pit` 和凸台 `platform_block` 的所有指令 | `rewards.platform_scales` |
| 2 | `maneuver` | 平地、不平路面和斜坡上符合下述判据的原地转向或横移 | `rewards.maneuver_scales` |

专项要求分配地块和机身中心当前所在地块都属于 `smooth_slope`、`rough_slope`、`gravel` 或 `rubble`。两种坡地的第 0 级涵盖平地。指令需满足以下任一条件。

- **原地转向**的平移指令模长 ≤ 0.10 m/s，偏航角速度指令绝对值 ≥ 0.20 rad/s。
- **横移**的横向速度指令绝对值 ≥ 0.10 m/s，且不小于纵向速度指令绝对值。

若两项判据同时满足，按原地转向计一次，仍使用任务 2。专项地形上恰好 0.10 m/s 的纯横移按运动计分，换步跟踪按实际指令幅值归一化。

符合地形条件的环境保留 15% 静止指令，运动指令中各预留 10% 给纯转向和纯横移。其余随机指令也按上述判据归类，所以实际专项样本比例会变化。楼梯运动指令中仍有 25% 纯横移，采用常规奖励及常规价值。详见 [v1 采样说明](../g12_v1/README.md)。

## 权重与计分

每步只用一列。常规、高台和专项分别有 24、20、25 项。专项表将 v1 的条件权重和三项 `maneuver_*` 附加奖励合并，移除两个楼梯专属项。两组的实际计分一致。下表列出全部配置系数，“—” 表示该任务未启用此项。环境按控制周期换算，`maneuver_step` 按有效落地事件计分。

| 奖励项 | 常规与楼梯 | 高台 | 专项 |
|---|---:|---:|---:|
| `tracking_lin_vel` | 3.0 | 3.0 | 3.0 |
| `tracking_ang_vel` | 2.0 | 1.5 | 2.0 |
| `lin_vel_z` | −0.5 | −2.0 | −0.8 |
| `base_height` | −2.0 | −10.0 | −2.0 |
| `height_tracking` | 1.5 | — | 1.5 |
| `action_rate` | −0.01 | −0.01 | −0.015 |
| `smoothness` | −0.01 | −0.01 | −0.015 |
| `hip_action_smoothness` | −0.01 | — | −0.01 |
| `stand_still` | −2.0 | −0.6 | −2.0 |
| `run_still` | — | −0.07 | — |
| `moving_hip_default` | −1.0 | — | −1.0 |
| `hip_default` | — | −0.6 | — |
| `joint_pos_penalty` | −0.5 | — | −0.5 |
| `dof_pos_limits` | — | −5.0 | — |
| `torques` | −5e−6 | −5e−6 | −5e−6 |
| `joint_power` | −2e−6 | — | −2e−6 |
| `dof_vel` | — | −1e−6 | — |
| `dof_acc` | — | −1e−7 | — |
| `leg_dof_acc` | −1e−7 | — | −1e−7 |
| `wheel_dof_acc` | −2.5e−9 | — | −2.5e−9 |
| `wheel_speed` | −2e−4 | — | −2e−4 |
| `wheel_vel_penalty` | −0.03 | — | −0.03 |
| `collision` | −0.5 | — | −0.5 |
| `collision_trunk` | — | −1.8 | — |
| `collision_hip` | — | −1.8 | — |
| `collision_thigh` | — | −1.5 | — |
| `collision_calf` | — | −1.5 | — |
| `supported_stair_progress` | +0.5 | — | — |
| `stair_stall` | −0.5 | — | — |
| `orientation` | −0.5 | −0.5 | −0.5 |
| `ang_vel_xy` | −0.1 | — | −0.1 |
| `ang_vel_xz` | — | −0.05 | — |
| `maneuver_orientation` | — | — | −0.20 |
| `maneuver_ang_vel_xy` | — | — | −0.08 |
| `maneuver_step` | — | — | +0.15 |
| `wheel_contact_loss` | −0.2 | — | −0.2 |
| `termination` | −0.5 | −0.8 | −0.5 |

- 专项的倾斜与横滚、俯仰角速度惩罚各包含基础项和附加项，合计权重分别为 **−0.70** 和 **−0.18**。偏航角速度不计入这两项。
- `hip_action_smoothness` 从第 3 个控制步起对符合动作判据的髋关节额外计分。楼梯横移和专项转向或横移的髋关节二阶差分总权重分别为 −0.020 和 −0.025。全速停车特例 `wheel_stop_penalty_all_speeds` 保持关闭。
- [单轮换步](../../legged_gym/terrains/maneuver_step.py)要求机身稳定，单轮摆动 0.10–0.24 s，有效抬升峰值 2–5 cm，沿所需方向相对机身横向移动至少 2 cm，随后连续两帧四轮着地。按摆动期间的速度跟踪比例计分，同轮冷却 0.30 s。合格单轮短摆采用 `maneuver_contact_loss_scale = 0.20`，离地代价系数由 −0.20 降至 −0.04，保留原有地形与直立系数。v8 沿用 v1 自主换步，不引入周期步态或接触时序奖励。

## 价值估计与监测

[环境](../../legged_gym/envs/nezha/mixed_course_env.py)在动作执行前按当前指令与地形选择任务。即使物理回调重采样，当前步的速度跟踪、地形减罚和专项计分也按执行时的指令计算。下一步和 rollout 末尾的价值估计读取新指令。

[MoE Critic](../../rsl_rl/rsl_rl/modules/actor_critic_moe_cts.py)共享主干和门控，每个专家输出三项价值。[PPO](../../rsl_rl/rsl_rl/algorithms/moe_cts.py)保存每步的任务编号，打乱后仍按该编号选取价值计算损失。回合中切换任务时 GAE 连续计算，优势仍在整个批次归一化。三个输出可分别拟合回报，Actor 和 Critic 共享参数仍可能造成任务间干扰。

在 `logs/nezha_moe_cts/g12_v8/` 查看以下指标，任务名取 `ordinary`、`high_platform` 或 `maneuver`。

| 指标 | 含义 |
|---|---|
| `Reward/<任务>/step_mean` | 每类样本的平均单步环境奖励，未加超时自举值 |
| `Value/<任务>/samples` | 本次采集分配给各价值输出的样本数 |
| `Value/<任务>/explained_variance`、`normalized_rmse` | 更新前价值预测与 GAE 回报目标的拟合情况，目标方差为零时省略 |
| `Loss/value_<任务>` | PPO 更新时该任务的价值损失 |
| `Terrain/<地形>/student_level_mean`、`teacher_level_mean` | 上下楼梯、凹台和凸台上学生与教师各自的平均等级 |
| `Episode/maneuver_steps_per_episode` | 每回合获得换步奖励的平均次数 |

`Train/ordinary_reward` 延续 v1 的非高台整回合统计，可能同时含常规和专项时段。比较三类任务请使用单步指标。评估攀爬时建议同步看学生的平均等级与固定高度回放成功率。单个环境达到的最高等级不足以说明稳定通过能力。与新版 v1（`dual_maneuver_thresholds_0p10`）比较时，v1 在专项样本上使用常规价值输出，v8 使用第三个输出。两组日志按同一判据区分样本。

## 启动与迁移

从项目根目录运行。与新版 v1 对照时，可[从同一份双输出检查点配对训练](../g12_v1/README.md#v1-与-v8-配对训练)。若比较从头训练效果，建议在多个种子下配对，保持训练预算相同。

```bash
.venv/bin/python experiments/g12_v8/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

也可用当前混合地形 v1 的检查点追加训练。将示例路径替换为实际检查点。

```bash
.venv/bin/python experiments/g12_v8/train.py --init_from /path/to/g12_v1/model_20000.pt --headless --num_envs 4096 --max_iterations 5000 --seed 10
```

`--init_from` 保留每个专家的常规与高台输出，用常规输出复制初始化专项输出。两套优化器重新建立，继承训练计数和兼容的速度指令范围。各环境重置，地形等级按 v8 初始配置重新分配。`--resume` 用于同修订的 v8 检查点。回放和导出入口为 [play.py](play.py) 与 [export.py](export.py)，默认导出到 `deploy/deploy_mujoco/nezha/policy/g12_v8.pt`。
