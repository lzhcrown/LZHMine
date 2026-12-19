# G12 v9 速度跟踪与腿部运动惩罚

[本实验](config.py)直接继承 [g12_v11](../g12_v11/README.md)，修订号为 `v11_dog27_tracking_2_leg_motion_0p005`。仅修改 Dog27 常规奖励的三项基础权重。

| 奖励项 | v11 | v9 |
|---|---:|---:|
| `track_linear_velocity` | 1.0 | 2.0 |
| `track_angular_velocity` | 1.0 | 2.0 |
| `leg_motion_penalty` | −0.01 | −0.005 |

平地、斜坡、碎石、乱石和上下楼梯共用上述权重，直行、转向、横移和混合指令均使用同一张表。保留 [Dog27](../../legged_gym/terrains/dog27_rewards.py) 原有的腿部运动判据和动态缩放。指令平移速度模长与偏航角速度绝对值之和大于 0.05 时才计算该惩罚，机身倾斜或轮子接触不足时仍可减弱惩罚。

Critic 输出 0 对应常规地形及楼梯，输出 1 对应凹台与凸台。高台奖励、速度课程的独立评分、指令采样、教师与学生分配、观测和 PPO 设置均沿用 v11。转向和横移只单独统计指标。

## 训练和对照

```bash
.venv/bin/python experiments/g12_v9/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

使用相同种子和训练预算与 v11 对照。比较 TensorBoard 中的 `Dog27/turn_yaw_mae`、`Dog27/lateral_mae`、`Dog27/turn_xy_speed` 和两类运动的 `ang_vel_xy_rms`，同时关注楼梯和高台的通过率。三项权重同时改变，无法仅凭两组总回报判断单项效果。

可通过 `--init_from` 从 v11 初始化。仅对新版 v9 同修订检查点使用 `--resume`。旧版 v9 的 `legbot_terrain_tasks` 和 `legbot_v3_speed_curriculum` 检查点使用三路 Critic，可按保存的配置回放和导出，无法直接用于新版的续训或初始化。

以下命令分别回放学生策略的原地转向和横向移动。把路径替换为对应检查点。

```bash
.venv/bin/python experiments/g12_v9/play.py --checkpoint_path /path/to/model_20000.pt --terrain plane --command_x 0 --command_y 0 --command_yaw 1 --play_num_envs 1 --play_steps 500 --seed 10 --no_export
.venv/bin/python experiments/g12_v9/play.py --checkpoint_path /path/to/model_20000.pt --terrain plane --command_x 0 --command_y 0.4 --command_yaw 0 --play_num_envs 1 --play_steps 500 --seed 10 --no_export
```
