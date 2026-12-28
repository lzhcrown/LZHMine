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

### G7 v3 倾倒恢复

`g7_v3` 按 [Dog27 Recovery](https://github.com/uwvwko-zzz/uw_rl_mjlab/blob/main/src/tasks/velocity/config/dog27/recovery/recovery_env_cfg.py) 的任务定义训练 Nezha。保留 G7 的并行教师–学生 MoE、单价值 Critic 和潜变量蒸馏。每轮采样 24 个控制步，默认 4,096 个环境，教师占 75%，学生占 25%。训练 10,001 轮，每 100 轮保存一次。旧恢复实验的检查点与新版动作和观测维度不兼容，新训练请从头开始。[实验配置](experiments/g7_v3/config.py)

| 项目 | 新版配置 |
| --- | --- |
| 地形与初态 | 平地、4 级楼梯（级高 10 cm，踏面 50 cm）和斜坡（8°、14°、20°）各约三分之一。初始倾角约 7% 在 0–10°，15% 在 165–180°，78% 在 60–165°，倾倒轴和朝向随机。按 URDF 碰撞几何确定释放高度并留 3–8 cm 余量，台阶按保守界计算。 |
| 观测 | 学生每帧 46 维，按项堆叠 5 帧共 230 维，包含角速度、重力投影、腿角残差、腿速、轮速和上次限速后的腿目标残差。教师和 Critic 读取 256 维单帧，另含 187 点地形高度、机身线速度、四轮腾空时间、接触状态和三轴接触力。归一化统计随检查点保存，学生导出时包含推理所需统计。 |
| 控制 | 每腿参考角 `[0, 0.8, -1.6, 0]` rad，顺序为髋、大腿、小腿、轮。策略输出 12 个腿动作，按参考角两侧可用行程映射到 90% 软限。前 0.30 s 跟随实测腿角，随后跟随策略，每个控制步目标变化最多 0.05 rad。四轮只施加速度阻尼。每腿仿真限矩为 `[150, 150, 225, 56]` N·m，与 G12 采用的 Nezha URDF 上限一致。 |
| 回合 | 每回合 8 s，无运动指令、推扰或晋级课程。相对地块中心任一水平坐标超出 ±2.5 m，或相对高度低于 −0.6 m 时提前终止。躯干或髋部触地允许继续恢复。 |

[奖励函数](legged_gym/envs/nezha/recovery_rewards.py) 沿用上游十项权重，按 0.02 s 控制周期积分一次。姿态、支撑及稳定项为 `upright +1.2`、`stand +3`、`stable +1.5`。起身后的约束为 `standing_spin −0.40`、`standing_drift −0.35`、`standing_target_rate −0.25`。其余为 `effort −0.60`、`action_rate −0.06`、`joint_limits −2`、`body_spin −0.04`。出力代价取全部 16 轴力矩平方均值，按本实验最大限矩 225 N·m 的平方归一化。无单独的机身高度奖励。

```bash
.venv/bin/python experiments/g7_v3/train.py --from_scratch --headless
tensorboard --logdir logs/nezha_moe_cts/g7_v3/
.venv/bin/python experiments/g7_v3/play.py --terrain stairs --recovery_pose back --recovery_episodes 1
.venv/bin/python experiments/g7_v3/play.py --headless --terrain mixed --play_num_envs 24 --recovery_episodes 8 --recovery_csv logs/g7_v3_recovery.csv
.venv-mujoco/bin/python deploy/deploy_mujoco/deploy_mujoco.py --policy nezha/policy/g7_v3.pt --recovery-pose left --duration 8
```

TensorBoard 的 `Recovery/recovered` 按所有已完成回合的末帧统计 Dog27 恢复率，含初始接近直立的样本。可用 `student_recovered`、`teacher_recovered` 和 `flat_recovered`、`stairs_recovered`、`slope_recovered` 分组查看。`Recovery/student_fallen_success_rate` 另按接管时确实倒地的学生回合统计，要求最后连续 1 s 满足 Nezha 的净高、倾角、关节误差、接触和速度阈值。这一额外指标不参与奖励，在斜坡上仍按重力方向判断倾角。Isaac Gym 回放支持 `mixed`、`flat`、`stairs`、`slope`，少于三个环境时混合回放逐回合轮换地形。MuJoCo 恢复回放使用平地。

### G7 v4 和 G12 v14 统一观测对照实验

[g7_v4](experiments/g7_v4/config.py) 单独训练摔倒恢复，[g12_v14](experiments/g12_v14/config.py) 训练常规地形、楼梯和高台。两者读取[同一份观测定义](rsl_rl/rsl_rl/utils/cts_observations.py)，分别沿用 `g7_v3` 和 `g12_v13` 的奖励、控制、地形、域随机化和优化器设置。两次训练独立保存参数。

| 输入 | 两个实验的统一定义 |
|---|---|
| 学生每帧 70 维 | 机身角速度 3、投影重力 3、速度指令 3、相对关节角 16、关节速度 16、上一步动作 16、目标净高 1、上次下发的腿部目标角相对参考角的偏差 12 |
| 学生历史 350 维 | 每个观测项按从旧到新排列 5 帧。重置时用首帧填满该环境的历史。 |
| 教师和 Critic 单帧 328 维 | 保留 v13 的 316 维特权观测，末尾追加同一组 12 维腿部目标偏差。沿用 v13 的 187 点高度扫描、三次物理子步接触力历史和当前轮地接触特征。 |

两组速度均按 FL、FR、RL、RR 排列，每腿依次为髋、大腿、小腿、轮。轮子位置列固定为零，轮速保留在从零计数的 3、7、11、15 列。两组学生均使用 v13 的逐项噪声、裁剪和缩放。关节速度训练噪声幅度为 2 rad/s，裁剪到 ±100 rad/s 后乘 0.05。特权观测不加噪。网络内部保留原实验的设置，只有恢复策略使用运行统计归一化，训练时学生的腿部位置还保留原编码器偏置随机化。

恢复任务速度指令为零，净高指令固定为 0.53 m。12 个腿动作填入 16 维动作历史，四个轮动作槽填零。恢复的目标偏差取限速后的目标减参考角，运动的目标偏差取裁剪后的腿动作乘 0.25。两者都记录随机传输延迟之前的下发目标。恢复仍输出 12 个腿动作并对轮子施加被动阻尼，运动仍输出 16 个轮腿动作。

两份原始基线检查点均使用 4096 个环境、种子 10 和 20000 轮。新实验默认对齐这一预算。输入形状变化后，两组均从头训练。

```bash
.venv/bin/python experiments/g7_v4/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
.venv/bin/python experiments/g12_v14/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

训练完成后，用相同种子和相同轮次分别对照。恢复组按实际倒地的回合统计成功率、各地形成功率和站稳用时。运动组按地形比较通过率、摔倒、超时和速度跟踪误差。下方示例每组恢复 192 回合，每种运动地形 100 回合。评测结果写入新的时间戳目录。

```bash
out="evaluations/unified_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
for group in g7_v3 g7_v4
do
  .venv/bin/python "experiments/$group/play.py" --headless --no_export --checkpoint 20000 \
    --seed 10 --terrain mixed --play_num_envs 24 --recovery_episodes 8 --recovery_csv "$out/$group.csv"
done
for group in g12_v13 g12_v14
do
  .venv/bin/python legged_gym/scripts/evaluate_nezha_moe_cts.py --group "$group" --checkpoint 20000 \
    --seed 10 --speed 0.8 --envs-per-terrain 10 --episodes-per-terrain 100 \
    --terrain-types flat,stairs_convex_30cm,platform_100cm --output-dir "$out/$group"
done
```

如果同组有多份同轮次模型，回放用 `--checkpoint_path`、固定地形评测用 `--checkpoint-path` 指定具体的 `model_20000.pt`。需要导出时运行所属实验的 `export.py --checkpoint <模型路径>`。策略输入已改为 350 维，沿用旧观测布局的外部部署程序需要同步适配。

### G13 v1 常规运动、高台与摔倒恢复联合训练

[实验配置](experiments/g13_v1/config.py)沿用 G12 v14 的运动课程，把 G7 v4 的原生恢复环境作为独立样本来源。三组共用一套 MoE-CTS 和一个 Actor。运动中摔倒只触发原运动任务的失败结算和重置，恢复回合始终从 G7 v4 的随机释放姿态开始。训练不包含运动跌倒后的制动、等待或接管。

| 任务 | 价值输出 | 环境数 | 教师 / 学生 | Actor 恢复标志 |
|---|---|---:|---:|---|
| 常规运动和楼梯 | 0 | 2652 | 1989 / 663 | 关 |
| 高台和凹台 | 1 | 624 | 468 / 156 | 关 |
| 独立恢复 | 2 | 820 | 615 / 205 | 开 |

表中给出默认 4096 个环境的分配。修改 `--num_envs` 后恢复数量取总数的五分之一向上取整，其他环境按 G12 原地图分配。每轮采集 24 步。PPO 在每个任务内分别归一化优势，价值函数按动作执行前的任务编号取值。两个原生 PhysX 场景各占一个进程，使用同一设备。恢复进程的随机种子为主种子加一。训练加 `--viewer` 只显示运动场景。

学生读取 70 维 × 5 帧，教师和 Critic 读取 328 维特权单帧。沿用 G12 v14 固定缩放和 PPO 配置。共享 Actor 的输入为 32 维隐变量、70 维当前帧和 1 位恢复标志，常规运动和高台没有额外地形标签。Critic 用 32 维隐变量和 328 维特权观测输出三个值。学生编码器、Actor 和 Critic 各有 8 个专家。

```bash
# 首次从零训练，每 1000 轮保存一次
.venv/bin/python experiments/g13_v1/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
.venv/bin/tensorboard --logdir logs/nezha_moe_cts/g13_v1/

# 示例，从同版第 10000 轮检查点再训练 10000 轮
.venv/bin/python experiments/g13_v1/train.py --resume --checkpoint 10000 --headless --max_iterations 10000 --seed 10
```

新 Actor 比两份基线多一个输入，不能直接使用它们的 `--init_from`。可先用 `--num_envs 64 --max_iterations 1 --no_wandb` 验证服务器上的双进程和 CUDA 共享是否正常。监控三组 `Value/<任务>/teacher_samples`、`Value/<任务>/student_samples`、`Loss/value_<任务>` 和 `Train/<任务>_reward`。恢复沿用 G7 v4 的平地、楼梯、坡地、10 项奖励、0.30 s 接管缓冲和 8 s 回合。`Recovery/student_fallen_success_rate` 的分母是接管时确实倒地的学生回合数，分子是其中在回合末连续站稳至少 1 s 的回合数。

以下 Isaac Gym 命令默认读取最新模型。可用 `--checkpoint_path` 指定检查点。恢复评测和运动评测分开进行。

```bash
.venv/bin/python experiments/g13_v1/play.py --stair_direction up --stair_level 6 --command_x 0.6 --no_export
.venv/bin/python experiments/g13_v1/play.py --platform_shape block --platform_height 1.0 --command_x 0.8 --no_export
.venv/bin/python experiments/g13_v1/play.py --recovery --terrain flat --recovery_pose back --no_export
.venv/bin/python experiments/g13_v1/play.py --recovery --headless --terrain mixed --play_num_envs 24 --recovery_episodes 8 --seed 10 --no_export --recovery_csv "logs/g13_v1_recovery_$(date +%Y%m%d_%H%M%S).csv"
.venv/bin/python experiments/g13_v1/export.py
```

导出的 `deploy/deploy_mujoco/nezha/policy/g13_v1.pt` 需要两个输入。调用 `policy(history, recovery_active)` 时，历史为浮点型 `[N,350]`，恢复标志为布尔型 `[N,1]` 或 `[N]`。返回 `[N,16]`。运动保留 G12 轮腿控制，恢复只把 12 个腿动作送入原 G7 的软限位和限速控制，四个轮动作置零、轮子被动阻尼。恢复时轮动作不参与 PPO 的概率、熵和 KL，实测轮速仍在观测内。配套 JSON 的 `control_config.joint_recovery` 保存恢复控制参数。

这套接口需要外部控制器提供恢复标志并切换动作解码。当前可用 Isaac Gym 分项验证，旧 MuJoCo、Gazebo 和实机控制器尚未接入联合策略的自动跌倒保护和恢复流程。

### G12 v1 和 v2 的机身净高对照

| 实验 | 直接基线 | 常规地形（含上下楼梯）的变化 | 楼梯额外两项 |
|---|---|---|---|
| [g12_v1](experiments/g12_v1/README.md) | [g12_v9](experiments/g12_v9/config.py) | 增加 `base_height`，权重 −10.0 | 无 |
| [g12_v2](experiments/g12_v2/README.md) | [g12_v12](experiments/g12_v12/config.py) | 增加 `base_height`，权重 −10.0 | 保留 `supported_stair_progress` +0.25 和 `stair_stall` −0.25 |

两组沿用各自基线的 0.53 m 高度指令、采样、速度课程、观测和双输出 Critic。转向与横移由所在地形的奖励表计分。高台奖励保持原样。

[常规奖励](legged_gym/terrains/dog27_rewards.py)与[高台奖励](legged_gym/envs/nezha/mixed_course_env.py)共用净高计算。用机身根节点的世界高度减去 187 个地形采样点的平均高度，得到净高 `h`（m）。每个控制步的高度项为 `−10 × (h − 0.53)² × dt`。在 TensorBoard 中，`Episode/rew_dog27_base_height` 记录常规地形，`Episode/rew_base_height` 记录高台。

从头训练时建议与对应基线使用相同的随机种子和训练预算。

```bash
.venv/bin/python experiments/g12_v1/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
.venv/bin/python experiments/g12_v2/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

从对应基线初始化可将 `--from_scratch` 换成 `--init_from <检查点路径>`。续训 `--resume` 要求实验名和修订号均匹配。回放旧版 v1 或 v2 请用 `--checkpoint_path` 指定模型，避免同名目录下的检查点混淆。

以下示例回放新版策略的 50 cm 凸台。

```bash
.venv/bin/python experiments/g12_v1/play.py \
  --checkpoint_path /path/to/g12_v1/model_20000.pt --platform_shape block \
  --platform_height 0.50 --platform_width 5.0 --command_x 0.8 --command_y 0 --command_yaw 0 \
  --play_num_envs 1 --play_steps 3000 --seed 10 --no_export \
  --platform_trace logs/g12_v1_block50_seed10.csv
```

轨迹中，`leg_pose_mae_rad` 记录 12 个腿关节相对默认姿态的平均绝对偏差。`terminal=1` 的行用 `termination_reason` 标明平稳落地（`stable_landing`）、跌倒（`fall`）或超时（`time_limit`）。只观看时可省略 `--platform_trace` 及其路径。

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

[`g12_v8`](experiments/g12_v8/config.py) 沿用[旧版 v1 换步配置](experiments/g12_v1/maneuver.py)。共享 MoE Critic 增加转向与横移价值输出。每个控制步只选一套奖励和对应的价值，楼梯横移仍归常规任务。学生观测和 Actor 保持不变。[三套权重、任务判据与训练指标](experiments/g12_v8/README.md)

与 v7 对照时，建议使用相同的多个种子和训练预算。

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

### G12 v12 价值估计对照实验

五组使用相同的 v12 环境、奖励、指令、课程、师生编码器、共享 Actor 和 PPO 配置。地形标签为常规 0（含楼梯）、高台 1（含凹台和凸台）。B、E 在 32 维隐变量和 296 维特权观测拼接后，向 Critic 追加一维真实标签。所有组的部署策略都只接收 232 维历史观测。

| 组别 | 实验 | Critic 输入 → 输出 | 价值头选择 | Critic 参数量 |
|---|---|---|---|---:|
| A | [g12_v12_single](experiments/g12_v12_single/config.py) | 328 → 1 | 共享 | 897,680 |
| B | [g12_v12_label_single](experiments/g12_v12_label_single/config.py) | 329 → 1 | 共享 | 898,704 |
| C | [g12_v12](experiments/g12_v12/config.py) | 328 → 2 | 真实标签 | 898,712 |
| D | [g12_v12_random_dual](experiments/g12_v12_random_dual/config.py) | 328 → 2 | 每回合随机标签 | 898,712 |
| E | [g12_v12_label_dual](experiments/g12_v12_label_dual/config.py) | 329 → 2 | 真实标签 | 899,736 |

D 用独立随机数流为每个新回合抽取价值头。选择第 1 号头的概率取初始化时高台环境占比（约 19%），回合内跨 rollout 保持不变。断点续训时仿真环境整体重置，沿用保存的随机数流重新抽取。查看 TensorBoard 的 `Routing/target_fraction`、`Routing/head1_fraction` 及按师生和真实地形分组的实际比例。五组的奖励和 `Value/ordinary`、`Value/high_platform` 统计始终按真实地形划分。

用相同种子从头训练时，将 `group` 依次设为表中的实验名。每组有独立的 `train.py`、`play.py`、`export.py` 和 `logs/nezha_moe_cts/<实验名>/` 目录。

```bash
group=g12_v12_label_single
.venv/bin/python "experiments/$group/train.py" --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

### G12 v13 基于 v12 增加轮地接触特权观测

[g12_v13](experiments/g12_v13/config.py) 沿用 v12 的奖励、地形、指令采样、课程和双任务 Critic。所有地形都保留 v12 的前 296 维特权观测，包括 16 维轮地接触力模长历史。新增 20 维按左前、右前、左后、右后排列，每轮三轴按 x、y、z 排列。

| 新增观测 | 维度 | 计算方式 |
|---|---:|---|
| `wheel_air_time` | 4 | 每个物理步累计各轮连续离地秒数，接触即清零，环境重置时独立清零 |
| `wheel_contact` | 4 | 当前轮体净接触力模长大于 0 时为 1，否则为 0 |
| `wheel_contact_forces` | 12 | 取最近一个物理步各轮的世界坐标系净接触力，逐分量计算 `sign(F) × log(1 + abs(F))` |

接触状态包含轮子碰到台阶立面的情况。奖励仍使用 v12 原有判据，常规地形的 `wheel_contact_bonus` 阈值为 1 N。教师编码器输入为 316 维，Critic 拼接 32 维潜变量后输入为 348 维。学生仍使用 58 × 4 维历史，部署无需增加传感器。

与 v12 做对照时，两组使用相同种子和训练预算，从头训练。

```bash
.venv/bin/python experiments/g12_v13/train.py --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

也可使用 `--init_from <v12 训练检查点路径>` 替换 `--from_scratch`，新增输入的权重列初始化为零。`--resume` 仅用于继续已有的 v13 训练。

### G12 v13 多层次 MoE 消融实验

以原有 `g12_v13` 为完整模型。三位编号依次对应 Student、Actor、Critic，1 表示保留原有 8 专家 MoE，0 表示换成等参数量的 MLP。所有组使用相同的 316 维特权观测、奖励、采样、课程及 PPO 配置。Critic 均以 316 维特权观测和 32 维隐变量为输入，按真实地形选择常规或高台价值头。

| 编号 | 实验名 | Student | Actor | Critic |
|---|---|---|---|---|
| M000 | `g12_v13_mlp` | MLP | MLP | MLP |
| M100 | `g12_v13_student_moe` | MoE | MLP | MLP |
| M010 | `g12_v13_actor_moe` | MLP | MoE | MLP |
| M110 | `g12_v13_student_actor_moe` | MoE | MoE | MLP |
| M001 | `g12_v13_critic_moe` | MLP | MLP | MoE |
| M101 | `g12_v13_student_critic_moe` | MoE | MLP | MoE |
| M011 | `g12_v13_actor_critic_moe` | MLP | MoE | MoE |
| M111 | `g12_v13` | MoE | MoE | MoE |

[替换配置](experiments/v13_ablation.py)逐模块匹配参数量，计入门控权重和偏置。每组训练参数共 3,051,736 个，导出的 Student 与 Actor 共 1,830,672 个。实际计算开销可通过训练吞吐量和部署延迟另行对照。

| 模块 | MLP 隐层宽度 | 每种结构的参数量 |
|---|---|---:|
| Student | 1072 → 572 → 492 | 1,161,224 |
| Actor | 1012 → 456 → 244 | 669,448 |
| Critic | 920 → 494 → 288 | 919,192 |

所有组均保留 Teacher 和隐变量蒸馏。只有 Student 使用 MoE 时才计算门控负载均衡损失。因此，Student 的消融同时衡量专家结构和配套正则项的作用。

各组使用相同的种子集合和训练预算，从头训练。将 `group` 替换为表中的实验名。每组的日志保存在 `logs/nezha_moe_cts/<实验名>/`。

```bash
group=g12_v13_actor_moe
.venv/bin/python "experiments/$group/train.py" --from_scratch --headless --num_envs 4096 --max_iterations 20000 --seed 10
```

训练后运行以下命令，将这 8 组已有的 TensorBoard 记录按编号、种子和运行目录分别导出到 `logs/g12_v13_csv/<时间戳>/`。跨组对照表中的空白表示该次运行未记录对应指标，例如 MLP 模块没有门控熵。

```bash
.venv/bin/python legged_gym/scripts/export_training_curves.py --suite v13
```

## Play

Isaac Gym 每轮从出生开始计时，上限为 **30 仿真秒**。楼梯或高台要求机器人到达中央阶面或台面，然后在另一侧平地平稳落地。凹形地形先下至底部，再从对岸回到平地。通过、跌倒或超时会自动开始下一轮。

有窗口的 `play.py` 默认持续运行，按 Esc、关闭窗口或 Ctrl+C 退出。无窗口的 `--headless` 默认执行 5000 个控制步。可用 `--play_steps N` 指定**整次回放**的步数，耗尽时结束进程，即使当轮仍在进行。例如控制周期为 0.02 s 时，`--play_steps 3000` 共运行 60 仿真秒。

在任一实验的 `play.py` 或固定地形评估命令中加入 `--joint-angles-csv logs/joint_angles/walk.csv`，即可在同一 CSV 逐步记录 Actor 的 16 维原始动作、12 个腿关节的目标角与实际角、4 个轮轴转角、指令与实际速度、四轮竖直接触力，以及 Student 和 Actor 的专家权重。每行带有机器人编号、回合编号和仿真时间。完整示例见[同步记录说明](legged_gym/evaluation/README.md#记录四条腿的实际关节角)。

```bash
# 加载本组最新检查点并导出学生策略
.venv/bin/python experiments/g12_v12/play.py \
  --load_run -1 --checkpoint -1 \
  --play_num_envs 1 --play_steps 5000 \
  --command_x 0.5 --command_y 0.0 --command_yaw 0.0 --rl_device cuda:0
```

## 查看 TensorBoard

在仓库根目录另开终端执行以下命令，浏览器访问 http://127.0.0.1:6008/ 。要查看全部实验，将日志目录改为 `logs/nezha_moe_cts`。

```bash
.venv/bin/tensorboard --logdir logs/nezha_moe_cts/g12_v12 --host 127.0.0.1 --port 6008
```

## Isaac Gym 观看与指标原始数据采集

固定地形评测默认使用 `g12_v12`。十种默认地形包括单阶高 35、25、30 cm 的凹形和凸形楼梯，5×5 m、高 45 cm 的高台，以及平地、粗糙地面和 20° 斜坡。楼梯和高台要求机器人到达中央阶面或台面，再到另一侧平地稳定落地。多个运行含同轮次模型时，用 `--checkpoint-path` 指定实际检查点文件。

```bash
# 观看学生通过 30 cm 凸形楼梯，不写采集文件
.venv/bin/python legged_gym/scripts/evaluate_nezha_moe_cts.py \
  --group g12_v12 --checkpoint 20000 --viewer --no-record \
  --terrain-types stairs_convex_30cm --episodes-per-env 3

# 每种地形 500 次，20 个并行槽各 25 轮
.venv/bin/python legged_gym/scripts/evaluate_nezha_moe_cts.py \
  --group g12_v12 --checkpoint 20000 --envs-per-terrain 20 --episodes-per-terrain 500 \
  --metric-successes-per-terrain 10 \
  --spawn-xy-jitter 0.02 --speed 0.8 --seed 10 --max-seconds 30 \
  --output-dir evaluations/g12_v12_20000_500_success10_seed10
```

观看时相机跟随机器人，N/B 切换目标，空格暂停，Esc 结束。采集示例将 5000 次尝试写入结果及索引，`success_rate.csv` 汇总成功率。每种地形前 10 次成功保留详细指标，分别写入 `power.csv`、`cot.csv`、`tracking.csv`、`stability.csv`。各表以 `trial_id` 关联。更多地形和采集选项见[使用说明](legged_gym/evaluation/README.md)。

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
