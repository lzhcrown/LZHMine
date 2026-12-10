# g5_student_critic_moe：学生与 Critic MoE

本组在 G12 v4 混合地形上对照学生编码器（S）、Actor（A）和 Critic（C）的结构，开关为 **(S, A, C) = (1, 0, 1)**。教师编码器采用 MLP，教师与学生并行训练。

| 模块 | 本组结构 | 输入／输出 |
|---|---|---|
| 教师编码器 | MLP | 296 → 32 |
| 学生编码器 | 8 专家 MoE | 232 → 32 |
| Actor | MLP | 90 → 16 |
| Critic | 8 专家 MoE | 328 → 2 |

学生 MoE 使用 8 个专家及独立 Softmax 门控，对专家特征软加权后进行 L2 归一化；蒸馏附加系数 0.01 的批次专家使用均衡损失。

所有 MoE 都使用共享专家特征主干、独立输出头和本模块自己的门控，采用全部专家的稠密软加权。不同模块不共享门控，专家编号没有预设对应关系。Actor 和 Critic 的 MoE 不额外添加均衡或门控熵辅助损失。Critic 只在训练时使用，不进入部署策略。

地形、课程升降级、常规与高台奖励、指令、控制器及训练预算均沿用 [G12 v4 配置](../g12_v4/config.py)。学生读取包含目标净高指令的四帧历史（58 × 4）。Critic 输出常规和高台两项价值，训练时按样本的任务编号选取。各组网络类型与专家数见上表，隐藏层宽度沿用原配置。

## 训练与续训

以下命令在 `/home/bit/LZHMine` 执行。从零训练示例：

```bash
.venv/bin/python experiments/g5_student_critic_moe/train.py \
  --from_scratch --headless --max_iterations 20000 --num_envs 4096 --seed 10
```

日志保存到 `logs/nezha_moe_cts/g5_student_critic_moe/<实际运行目录>/`，每 1000 轮保存 checkpoint，正常结束时另存最后一轮。公平对照应使用相同的训练步数、并行环境数和配对种子，并从零开始。

```bash
.venv/bin/tensorboard --logdir /home/bit/LZHMine/logs/nezha_moe_cts \
  --host 127.0.0.1 --port 6007
```

续训示例，`--max_iterations 5000` 表示追加 5000 轮：

```bash
.venv/bin/python experiments/g5_student_critic_moe/train.py \
  --max_iterations 5000 --num_envs 4096 --seed 10 \
  --resume \
  --load_run /home/bit/LZHMine/logs/nezha_moe_cts/g5_student_critic_moe/实际运行目录 \
  --checkpoint 20000
```

续训时选择本组使用当前 G12 v4 课程训练的检查点。旧 WF 检查点使用 228 维学生历史和单个价值输出，训练曲线应单独比较。

## 学生评估、导出与 MuJoCo

```bash
.venv/bin/python experiments/g5_student_critic_moe/play.py \
  --checkpoint_path /home/bit/LZHMine/logs/nezha_moe_cts/g5_student_critic_moe/实际运行目录/model_20000.pt \
  --play_num_envs 1 --command_x 0.5
```

play 默认导出学生编码器及共享 Actor；使用 `--no_export` 可跳过导出。独立导出：

```bash
.venv/bin/python experiments/g5_student_critic_moe/export.py \
  --checkpoint /home/bit/LZHMine/logs/nezha_moe_cts/g5_student_critic_moe/实际运行目录/model_20000.pt
```

输出默认位于 `deploy/deploy_mujoco/nezha/policy/g5_student_critic_moe.pt`，输入为 `[N, 232]`、输出为 `[N, 16]`。教师与 Critic 不进入导出模型。

在 [MuJoCo 配置文件](../../deploy/deploy_mujoco/configs/nezha_moe_cts.yaml) 中将 `policy_path` 设为 `nezha/policy/g5_student_critic_moe.pt`，然后从仓库根目录启动。

```bash
.venv-mujoco/bin/python deploy/deploy_mujoco/deploy_mujoco.py
```

按数字键 1 至 4 切换楼梯或高台。驾驶按键见[部署说明](../../deploy/readme.md)。
