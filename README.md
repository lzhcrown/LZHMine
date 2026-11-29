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

### G12 高台与常规地形混合训练

Nezha 的 WF 训练地图有 20 行难度、20 列地形。原随机障碍占用的第 14–17 列依次改为两列凹台、两列凸台，合计占全图的 20%。每个 9 m × 9 m 的格子中央有一个 3.2 m × 3.2 m 方台，四周留出平地。凹台的出生点在坑底中央，凸台的出生点在台前低处，初始朝向正对台面。

训练从原有的第 0–9 级延伸到第 19 级。第 `r` 级的难度按 `d = (r + u) / 10` 采样，`u` 在 [0, 1) 内均匀取值。上、下楼梯的单阶踏面均为 **35 cm**，沿行进方向占 7 个 5 cm 网格，各等级的单阶高度沿用 `0.05 + 0.207d` m。凹台深度和凸台高度在 G0–G11 中均为 `0.05 + 0.225d` m，在 G12 中均为 `0.20 + 0.50d` m。实际高度按 5 mm 栅格量化。

G12 沿用 G7 的学生和 Actor。凹台和凸台共同使用高台奖励与 0.5–1.0 m/s 的前进命令。平地、楼梯及其余地形使用 G7 的奖励与命令采样。

高台奖励配置在 [platform_rewards.py](legged_gym/terrains/platform_rewards.py)。平面线速度跟踪权重为 3，核分母为 0.25。高台惩罚机身系垂向速度平方和滚转、偏航角速度平方，允许机身俯仰。关节姿态、力矩平方、关节速度和加速度、碰撞、动作差分、软位置限位及失败终止使用 Dreamwaq M20 的权重。高台按 M20 先将普通项加总并截负为零，再加终止项。训练时按所分配的地形选择奖励和 Critic 价值输出，导出学生策略使用与 G7 相同的本体观测。

从零训练：

```bash
.venv/bin/python experiments/g12_high_platform/train.py --from_scratch --num_envs 4096 --max_iterations 20000 --seed 10
```

从已有 G7 训练检查点微调，把路径换成实际的模型文件。两个价值输出均从 G7 的价值估计初始化。

```bash
.venv/bin/python experiments/g12_high_platform/train.py --init_from /path/to/g7/model_20000.pt --num_envs 4096 --max_iterations 5000 --seed 10
```

G12 的日志与检查点写入 `logs/nezha_moe_cts/g12_high_platform/`。从旧 G7 检查点用 `--init_from` 会启用新版 20 级地图。用 `--resume` 续训会恢复检查点保存的地图，包括旧版 10 级课程。TensorBoard 的 `Train/ordinary_reward` 和 `Train/high_platform_reward` 分别记录各自最近 100 个完整回合的平均累计奖励。机器人接近所属训练地形边界时按截断处理，以免驶入相邻地形后继续沿用前一地形的奖励。

### G12 v1 与 v2 机身目标净高对照

`g12_v2` 以 `g12_v1`（对应提交 `95a92ef`）为基线，唯一的实验变量是机身目标净高。两版在常规地形使用 G7 奖励，在凸台和凹台使用 v1 高台奖励，并沿用相同的奖励权重、速度指令、观测和网络配置。[v1 配置](experiments/g12_v1/config.py) · [v2 配置](experiments/g12_v2/config.py)

| 训练地形 | `g12_v1` 目标净高 | `g12_v2` 目标净高 |
|---|---|---|
| 平地、楼梯、坡地等常规地形 | 0.50 m | **0.55 m** |
| 凸台和凹台 | 0.52 m | **0.55 m** |

两个版本均使用 20 级地图和 Dreamwaq M20 的升降级规则。重置前，取机身末位置与出生参考点的水平距离 `D`。9 m 地块上，`D > 4.5 m` 升一级。其余回合若 `D < 0.5 × 回合时长上限 × 末步平面指令速率` 则降一级，否则保持原级。凸台的出生参考点在台前低处。课程等级衡量水平移动能力，固定高度评估可单独统计登顶后在另一侧平稳落地的成功率。原 `g12_high_platform` 使用同一套地形高度和深度公式，按回合内的最远水平位移超过 4.0 m 晋级。

比较 v1 和 v2 时，两条命令可使用同一个 G7 检查点、种子和训练轮数。

```bash
.venv/bin/python experiments/g12_v1/train.py \
  --init_from /path/to/g7/model_20000.pt --num_envs 4096 --max_iterations 3000 --seed 10
.venv/bin/python experiments/g12_v2/train.py \
  --init_from /path/to/g7/model_20000.pt --num_envs 4096 --max_iterations 3000 --seed 10
```

从头训练可将 `--init_from` 及其路径换成 `--from_scratch`。从已有 v1 策略开始 v2 实验时，用 v2 的 `train.py --init_from /path/to/g12_v1/model_XXXX.pt`，它会载入权重、重新初始化优化器并应用 0.55 m 配置。`--resume` 会恢复检查点保存的环境配置，包括旧版 v2 当次使用的奖励。

每版的训练、Isaac Gym 回放、导出和 MuJoCo 仿真入口分别为对应实验目录中的 `train.py`、`play.py`、`export.py` 和 `simulate.py`。日志和检查点写入 `logs/nezha_moe_cts/<版本>/`，默认导出位置为 `deploy/deploy_mujoco/nezha/policy/<版本>/policy.pt`，其中 `<版本>` 为 `g12_v1` 或 `g12_v2`。以下示例读取上传到 `logs/<版本>/model_20000.pt` 的检查点，分别回放两个版本的 50 cm 凸台并保存轨迹。记录时，`terminal=1` 的行用 `termination_reason` 标明平稳落地（`stable_landing`）、跌倒（`fall`）或超时（`time_limit`）。只观看时可省略 `--platform_trace` 及其路径。

```bash
for version in g12_v1 g12_v2; do
  .venv/bin/python "experiments/${version}/play.py" \
    --checkpoint_path "logs/${version}/model_20000.pt" --platform_shape block \
    --platform_height 0.50 --platform_width 5.0 --command_x 0.8 --command_y 0 --command_yaw 0 \
    --play_num_envs 1 --play_steps 3000 --seed 10 --no_export \
    --platform_trace "logs/${version}_block50_seed10.csv"
done
```

### G12 v3 高台运动站姿对照

`g12_v3` 从 `g12_v1` 派生，把高台运动站姿项 `run_still` 的权重从 −0.05 调到 G7 平地使用的 −0.10。在凸台和凹台的整个回合，只要平面速度指令的模大于 0.1 m/s，就累计四条腿共 12 个实际关节角相对默认角的绝对偏差。每条腿的髋、大腿和小腿参考角依次为 0、0.8、−1.6 rad，四个驱动轮继续使用速度控制。[v3 配置](experiments/g12_v3/config.py)

从已经验证可登台的 **v1 训练检查点** 开始微调。示例中的 1000 为追加训练轮数。

```bash
.venv/bin/python experiments/g12_v3/train.py \
  --init_from /path/to/g12_v1/model_XXXX.pt --num_envs 4096 --max_iterations 1000 --seed 10
```

使用各版本的 `play.py` 和相同的 `--platform_height 1.00 --platform_width 5.0 --command_x 0.8 --command_y 0 --command_yaw 0` 对照原 v1 和微调后的 v3。指定 `--platform_shape block --platform_trace <独立CSV路径>` 后，`leg_pose_mae_rad` 记录每一步 12 个腿关节相对默认角的平均绝对偏差。按相同种子分别统计越过高台并在另一侧平稳落地的成功率，在这些成功回合中比较四轮都在台面、仍有前进指令时的关节误差和实际前进速度。

### G12 v4 机身净高对照

`g12_v4` 继承 v3，将普通地形（含平地和楼梯）的目标净高从 0.50 m 调为 0.54 m，凸台和凹台从 0.52 m 调为 0.54 m。净高取机身根坐标相对局部采样地面平均高度的垂直距离。[v4 配置](experiments/g12_v4/config.py)

从 v3 检查点开始微调的示例

```bash
.venv/bin/python experiments/g12_v4/train.py \
  --init_from /path/to/g12_v3/model_XXXX.pt --num_envs 4096 --max_iterations 1000 --seed 10
```

### G12 v5 常规地形课程上限对照

`g12_v5` 从 `g12_v1` 派生。平地、上下楼梯及其他常规地形训练等级为 **0–9**，凸台和凹台为 **0–19**。每类地形通过自身最高等级后，按 v1 的规则在该类的有效等级内随机重采样。难度插值继续使用 `d = (等级 + u) / 10`，其中 `u` 在 [0, 1) 内按地块采样。第 9 级训练楼梯的单阶高度约为 23.5–25.5 cm，踏面宽 35 cm。第 19 级凸台高度和凹台深度为 115–120 cm。[v5 配置](experiments/g12_v5/config.py)

从已有 v1 检查点微调的示例

```bash
.venv/bin/python experiments/g12_v5/train.py \
  --init_from /path/to/g12_v1/model_XXXX.pt --num_envs 4096 --max_iterations 1000 --seed 10
```

### G12 v6 教师任务编号与独立 Critic

`g12_v6` 以 `g12_v1` 为基线，沿用两套奖励的权重、速度指令和地形课程。平地、楼梯及其他常规地形使用任务编号 0，凸台和凹台使用任务编号 1，两类课程均为 **0–19 级**。机身目标净高统一为 **0.55 m**（v1 常规地形为 0.50 m，高台为 0.52 m）。教师接收任务编号，每类地形使用独立的价值网络。[v6 配置](experiments/g12_v6/config.py)

| 模块 | v6 的输入和作用 |
| --- | --- |
| 教师 | 在 v1 的 295 维特权观测末尾追加一位任务编号，得到 296 维。原有的 187 个局部高程采样值直接随其余观测送入教师 MLP。 |
| 学生与共享 Actor | 学生用 4 帧、每帧 57 维的本体观测与速度指令估计教师隐变量。共享 Actor 据隐变量和当前帧生成 16 维动作。学生与 Actor 各有 8 个专家。导出的学生策略只需 228 维历史。 |
| Critic | 两个参数独立的 MLP 分别估计常规和高台回报。每条样本的 296 维特权观测与对应隐变量进入所属任务的 Critic。 |

直接从头训练运动策略即可，整个实验只需一段训练。

```bash
.venv/bin/python experiments/g12_v6/train.py --from_scratch --headless \
  --num_envs 4096 --max_iterations 20000 --seed 10 --run_name g12_v6_proprio_s10
```

TensorBoard 的 `Loss/value_ordinary` 和 `Loss/value_high_platform` 分别记录两个 Critic 的预测损失。与 G12 v1 比较时，两组使用同一种子、训练预算和速度指令，对照学生在连续楼梯上的动作、100 cm 凸台通过率和台面上的腿部姿态。这个对照同时包含教师任务编号、独立 Critic 和目标净高三项变化。

### G13 v1 主实验 · 先训练高程图编码器，再冻结编码器学习运动

G13 沿用 G12 v5 的两套奖励、速度指令和地形课程。平地、楼梯及其他常规地形为 0–9 级，凸台和凹台为 0–19 级。两个版本都用同一种学生输入，以检验地形几何特征能否帮助学生区分连续楼梯与孤立高台。

| 网络 | 每个控制步的输入 | 地图如何参与运动学习 |
| --- | --- | --- |
| v1 教师 | 296 维特权观测，其中包含 187 点局部高程图和任务编号（常规 0，高台 1） | 预训练编码器将高程图压缩为 16 维，运动训练期间冻结 |
| v2 教师 | 同一套 296 维特权观测 | 用本体状态、指令和任务编号查询高程图，教师地图注意力随运动策略共同训练 |
| v1、v2 学生 | 228 维四帧本体与指令历史，加上当前高程图经预训练编码器得到的 16 维几何特征 | 两组从同一个第一阶段权重初始化学生地图编码器并冻结；学生编码器融合历史和几何信息，共享 MoE Actor 生成 16 维动作 |

学生每个控制步都需要一张与机身位姿对齐的局部高程图。训练和仿真从当前地形采样；实机需要能提供同样扫描的地图来源。16 维特征取代学生的深度视觉输入，任务编号仅作为教师侧的特权信息。

**第二阶段的价值估计。** G13 v1 和 v2 都使用两个参数独立的标量价值网络，隐藏层均为 512、256、128。平地、楼梯和其他常规地形的样本交给常规 Critic，凸台和凹台的样本交给高台 Critic。两个网络用各自的回报目标更新。训练时以地形标签选择 Critic，部署时由 8 专家 Student 编码器和 8 专家 Actor 生成动作。TensorBoard 通过 `Loss/value_ordinary` 和 `Loss/value_high_platform` 分别记录两类样本的价值损失。

**第一阶段学习地形几何。** 在九类启用的 WF 地形上采样 187 点局部高程图，台沿附近加密采样。卷积和四个注意力查询将高程图压缩成 16 维特征，临时解码器根据遮挡、加噪后的输入重建干净的扫描。训练损失包含遮挡点误差、全图误差和相邻点高差误差。按独立验证集上遮挡点的平均绝对误差选取权重。[地图预训练](experiments/g13_v1/pretrain.py)

已有第一阶段编码器时可以直接用于第二阶段。服务器上可将权重放入 `logs/g13_v1/terrain_encoder.pt`，也可以运行以下命令生成。

```bash
.venv/bin/python experiments/g13_v1/pretrain.py \
  --epochs 64 --seed 10 --output logs/g13_v1/terrain_encoder.pt
```

每次预训练会在输出权重旁边的 `pretrain_tb/` 新建一个运行目录，按 epoch 写入 TensorBoard。可以在训练期间用第二个终端查看曲线。

```bash
.venv/bin/tensorboard --logdir logs/g13_v1/pretrain_tb --host 127.0.0.1 --port 6006
```

在 Scalars 中，`Validation/masked_mae_cm` 表示独立验证集上被遮挡采样点的平均绝对高度误差，单位为 cm，权重按这条曲线的最低点保存。`Validation/mean_fill_mae_cm` 是把每张图可见点的平均高度填入遮挡区所得的基线。`Validation/clean_mae_cm` 衡量完整高程图的重建误差。用 `Terrain/stairs_up/`、`Terrain/stairs_down/`、`Terrain/platform_block/` 和 `Terrain/platform_pit/` 可以比较四种地形各自的三项指标。`Train/reconstruction_loss` 记录每轮的加权训练损失。需要指定事件目录时可传 `--log-dir`。

**第二阶段学习动作。** v1 教师将 16 维地形特征与其余 109 维特权输入拼接，Critic 读取完整特权观测。动作网络从头训练，学生同步学习匹配教师隐变量。第一阶段的解码器只用于训练时的地图重建。[v1 配置](experiments/g13_v1/config.py)

```bash
.venv/bin/python experiments/g13_v1/train.py --from_scratch --headless \
  --map_encoder_checkpoint logs/g13_v1/terrain_encoder.pt \
  --num_envs 4096 --max_iterations 20000 --seed 10 --run_name g13_v1_task_critics_s10
```

上述命令直接复用第一阶段地图权重，从第 0 轮训练新的运动策略和两个 Critic。同一版本的双 Critic 运动检查点可以用 `--resume` 续训。对照旧 MoE Critic 可使用提交 `816c99f` 中的同名实验，在两个版本中固定第一阶段权重、种子、训练步数和评估地形。

### G13 v2 备选实验 · 地图编码与运动联合训练

如果 v1 在连续楼梯或高台的表现未达预期，再单独启动 v2。v2 的学生仍读取第一阶段的几何特征，教师使用独立的地图注意力。两组采用相同的学生输入、奖励、地形课程和训练预算，对照的是教师的地图表示和训练方式。[v2 配置](experiments/g13_v2/config.py) · [教师地图注意力](rsl_rl/rsl_rl/modules/teacher_map_attention.py)

```bash
.venv/bin/python experiments/g13_v2/train.py --from_scratch --headless \
  --map_encoder_checkpoint logs/g13_v1/terrain_encoder.pt \
  --num_envs 4096 --max_iterations 20000 --seed 10 --run_name g13_v2_task_critics_s10
```

### G13 固定地形评估

先评估 v1。若随后训练 v2，将 `GROUP` 和 `CKPT` 改为对应实验。两组使用相同的速度指令和种子，比较连续楼梯第二、三级的关节角、实际速度、100 cm 凸台的完整通过率和登顶后的腿姿。25 cm 楼梯接近训练单阶高度上限，35 cm 用于检验泛化。TensorBoard 的 `Terrain/{stairs_up,stairs_down,platform_block,platform_pit}/` 分别记录 `teacher_level_mean` 和 `student_level_mean`。

```bash
GROUP=g13_v1
CKPT=/path/to/trained/model_XXXX.pt
.venv/bin/python legged_gym/scripts/evaluate_nezha_moe_cts.py \
  --group "$GROUP" --checkpoint-path "$CKPT" --seed 10 --speed 0.8 \
  --terrain-types stairs_convex_25cm,stairs_convex_35cm,platform_100cm \
  --spawn-xy-jitter 0.05 --envs-per-terrain 4 --episodes-per-terrain 20 \
  --joint-angles-csv "evaluations/${GROUP}_student_geometry.csv"
```

### G0–G11 对照实验

基于 g7 的动作残差与时间平滑对照已增加为 g8–g11。四组配置、共同检查点初始化、训练/评估命令及结果判定见 [残差实验说明](experiments/RESIDUAL_EXPERIMENTS.md)。首轮使用 `--init_from` 从同一个 g7 checkpoint 公平微调。

```bash
cd /home/crown/LZHMine

# G0
.venv/bin/python experiments/g0_mlp/train.py \
  --max_iterations 20000 --num_envs 4096 --seed 10 --rl_device cuda:0

# G1
.venv/bin/python experiments/g1_student_moe/train.py \
  --max_iterations 20000 --num_envs 4096 --seed 10 --rl_device cuda:0

# G2
.venv/bin/python experiments/g2_actor_moe/train.py \
  --max_iterations 20000 --num_envs 4096 --seed 10 --rl_device cuda:0

# G3
.venv/bin/python experiments/g3_student_actor_moe/train.py \
  --max_iterations 20000 --num_envs 4096 --seed 10 --rl_device cuda:0

# G4
.venv/bin/python experiments/g4_critic_moe/train.py \
  --max_iterations 20000 --num_envs 4096 --seed 10 --rl_device cuda:0

# G5
.venv/bin/python experiments/g5_student_critic_moe/train.py \
  --max_iterations 20000 --num_envs 4096 --seed 10 --rl_device cuda:0

# G6
.venv/bin/python experiments/g6_actor_critic_moe/train.py \
  --max_iterations 20000 --num_envs 4096 --seed 10 --rl_device cuda:0

# G7
.venv/bin/python experiments/g7_all_moe/train.py \
  --max_iterations 20000 --num_envs 4096 --seed 10 --rl_device cuda:0
```

## Play

Isaac Gym 每轮从出生开始计时，上限为 **30 仿真秒**。楼梯或高台要求机器人到达中央阶面或台面，然后在另一侧平地平稳落地。凹形地形先下至底部，再从对岸回到平地。通过、跌倒或超时会自动开始下一轮。

有窗口的 `play.py` 默认持续运行，按 Esc、关闭窗口或 Ctrl+C 退出。无窗口的 `--headless` 默认执行 5000 个控制步。可用 `--play_steps N` 指定**整次回放**的步数，耗尽时结束进程，即使当轮仍在进行。例如控制周期为 0.02 s 时，`--play_steps 3000` 共运行 60 仿真秒。

在任一实验的 `play.py` 或固定地形评估命令中加入 `--joint-angles-csv logs/joint_angles/walk.csv`，即可在同一 CSV 逐步记录 Actor 的 16 维原始动作、12 个腿关节的目标角与实际角、4 个轮轴转角、指令与实际速度、四轮竖直接触力，以及 Student 和 Actor 的专家权重。每行带有机器人编号、回合编号和仿真时间。完整示例见[同步记录说明](legged_gym/evaluation/README.md#记录四条腿的实际关节角)。

```bash
cd /home/crown/LZHMine

# 选择对应实验：加载本组最新 checkpoint，播放并自动导出本组 policy.pt。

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

八组学生策略支持十种默认固定测试地形，包括单阶高 35、25、30 cm 的凹形和凸形楼梯，5×5 m、高 45 cm 的高台，以及平地、粗糙地面和 20° 斜坡。单组使用 `--viewer --no-record` 时，各机器人每轮最长运行 30 仿真秒并自动重试。楼梯和高台以机器人走过中央阶面或台面并在另一侧平地持续稳定支撑为成功。模型默认读取 `logs/<组名>/model_20000.pt`。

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

## MuJoCo 仿真

```bash
cd /home/crown/LZHMine

# 先执行对应实验的 play，生成 policy.pt；仿真自动读取本组策略。

# G0
.venv-mujoco/bin/python experiments/g0_mlp/simulate.py \
  --vx 0.5 --vy 0.0 --yaw 0.0

# G1
.venv-mujoco/bin/python experiments/g1_student_moe/simulate.py \
  --vx 0.5 --vy 0.0 --yaw 0.0

# G2
.venv-mujoco/bin/python experiments/g2_actor_moe/simulate.py \
  --vx 0.5 --vy 0.0 --yaw 0.0

# G3
.venv-mujoco/bin/python experiments/g3_student_actor_moe/simulate.py \
  --vx 0.5 --vy 0.0 --yaw 0.0

# G4
.venv-mujoco/bin/python experiments/g4_critic_moe/simulate.py \
  --vx 0.5 --vy 0.0 --yaw 0.0

# G5
.venv-mujoco/bin/python experiments/g5_student_critic_moe/simulate.py \
  --vx 0.5 --vy 0.0 --yaw 0.0

# G6
.venv-mujoco/bin/python experiments/g6_actor_critic_moe/simulate.py \
  --vx 0.5 --vy 0.0 --yaw 0.0

# G7
.venv-mujoco/bin/python experiments/g7_all_moe/simulate.py \
  --vx 0.5 --vy 0.0 --yaw 0.0
```
