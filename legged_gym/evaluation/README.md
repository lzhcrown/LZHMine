# Isaac Gym CTS 学生策略原始数据采集

本目录使用 CTS 学生策略、Nezha 控制器和固定评估地形。楼梯与高台评估从接近障碍到在另一侧平稳落地的完整过程。平地、粗糙地面和斜坡沿用 `wheel_gym_CQ` 的四轮投影穿越判据。

默认只评测 `g12_v12`。用 `--group <实验名> --checkpoint-path <模型路径>` 指定单次训练。楼梯课程和高台专训分别用 `g7_v1` 和 `g7_v2`。倾倒恢复组 `g7_v3` 和 `g7_v4` 使用各自的 `experiments/<实验名>/play.py`。统一观测的恢复及运动对照命令见[训练说明](../../README.md#g7-v4-和-g12-v14-统一观测对照实验)。

`--group all` 批量运行所有已注册的运动组，包含上述两个专训组、全部 G12 组和 `g13_v1` 的运动模式。G13 的恢复评测另用 `experiments/g13_v1/play.py --recovery`。运行前请确保每组都有唯一匹配的检查点。只比较 G12 v12 的 A～E 五组时，请逐组指定 `g12_v12_single`、`g12_v12_label_single`、`g12_v12`、`g12_v12_random_dual` 和 `g12_v12_label_dual`。

G12 v13 的七组 MoE 消融与完整模型 `g12_v13` 均支持常规评测。只采集两套部署门控权重的 `--expert-weights-only` 适用于 `g12_v13` 和 `g12_v13_student_actor_moe`。其余六组可用 `--joint-angles-csv` 记录动作及已有的部署门控权重。使用 MLP 的模块没有专家权重列。

## 观看：不采集数据

在带图形桌面的终端进入仓库，使用训练环境 `.venv`：

```bash
cd /home/crown/LZHMine

# 各运动组使用各自最新的检查点评测同一块 30 cm 凸形楼梯，每组尝试 3 次
.venv/bin/python legged_gym/scripts/evaluate_nezha_moe_cts.py \
  --group all --checkpoint -1 --viewer --no-record \
  --terrain-types stairs_convex_30cm --envs-per-terrain 1 \
  --episodes-per-env 3 --speed 1.0 --max-seconds 30

# 只看 G12 v12 的 45 cm 高台
.venv/bin/python legged_gym/scripts/evaluate_nezha_moe_cts.py \
  --group g12_v12 --checkpoint 20000 --viewer --no-record \
  --terrain-types platform_45cm --episodes-per-env 3 --speed 1.0

# G12 v1 分别观看单阶高 35 cm 的凸形楼梯和顶面 5×5 m、高 50 cm 的方台
for terrain in stairs_convex_35cm platform_50cm; do
  .venv/bin/python legged_gym/scripts/evaluate_nezha_moe_cts.py \
    --group g12_v1 --checkpoint 20000 --viewer --no-record \
    --terrain-types "$terrain" --speed 0.8 --episodes-per-env 1 || break
done

# G12 v1 同时观看六种高台，每种一个机器人
.venv/bin/python legged_gym/scripts/evaluate_nezha_moe_cts.py \
  --group g12_v1 --checkpoint -1 --viewer --no-record --speed 0.8 \
  --terrain-types platform_85cm,platform_90cm,platform_95cm,platform_100cm,platform_105cm,platform_110cm

# 单组同时展示十种地形，每种一个机器人
.venv/bin/python legged_gym/scripts/evaluate_nezha_moe_cts.py \
  --group g12_v12 --checkpoint 20000 --viewer --no-record --episodes-per-env 3
```

`--viewer --no-record` 打开窗口，终端逐轮显示结果。每种地形默认有一个机器人。每轮从出生开始，成功、跌倒或用完 30 仿真秒就结束。单个模型默认持续观看，每个机器人结束后从自己的起点开始下一轮。**N/B** 切换机器人，**空格**暂停或继续，**Esc、关闭窗口或 Ctrl+C** 退出。暂停期间仿真时钟停止。

指定 `--episodes-per-env 3` 可让每个机器人各跑三轮后结束，也可用 `--episodes-per-terrain` 分配每种地形的总次数。多模型预览（`--group all`）默认每组每个机器人跑一轮，再轮到下一组，所有组轮转播放。显式指定次数时，各组完成配额后整条命令退出。无窗口的 `--no-record` 默认每个机器人跑一轮。预览默认只在终端显示结果。

在 Bash 中运行下面的循环，可逐个观看每种地形上的各组模型。每次只显示一个机器人，当前地形的所有组都完成后再进入下一种地形。Esc 或 Ctrl+C 中止循环。

```bash
for terrain in flat stairs_concave_{35,25,30}cm stairs_convex_{35,25,30}cm platform_45cm rough slope; do
  .venv/bin/python legged_gym/scripts/evaluate_nezha_moe_cts.py \
    --group all --checkpoint -1 --viewer --no-record \
    --terrain-types "$terrain" --envs-per-terrain 1 --episodes-per-env 1 \
    --speed 1.0 --max-seconds 30 || break
done
```

评测 G12 v5 动作平滑设置对楼梯通过能力的影响时，用 `--group g12_v5 --checkpoint-path <本次训练的模型路径>` 选择微调模型，并与初始化它的 v4 模型使用相同的地形、指令和种子。使用 `--terrain-types stairs_convex_35cm,stairs_concave_35cm` 可比较两种固定楼梯。

G7 楼梯课程策略使用 `--group g7_v1`。独立评测使用固定速度和检查点保存的默认目标净高，新训练的模型使用 0.52 m。下例选择单阶高 25 cm 的凸形楼梯，对应 11 级训练课程的第 8 级，第 10 级为 30 cm。要回放 25 cm 的训练地形，请使用该课程训练的检查点，运行 `.venv/bin/python experiments/g7_v1/play.py --stair_level 8 --stair_direction up --command_x 0.6 --no_export`。旧课程检查点按自身保存的等级范围回放，其训练上限为 20 cm，25 cm 固定地形可用于评测这些模型在更高台阶上的表现。

```bash
.venv/bin/python legged_gym/scripts/evaluate_nezha_moe_cts.py \
  --group g7_v1 --checkpoint -1 --terrain-types stairs_convex_25cm \
  --speed 0.6 --seed 10 --episodes-per-terrain 20
```

## 记录四条腿的实际关节角

在观看命令中加入 `--joint-angles-csv` 和输出路径即可将 Actor 原始动作、腿关节目标角、实际关节角、速度、竖直接触力和专家权重写入同一 CSV。以下命令记录 G12 v1 以 0.8 m/s 指令速度在平地上行走一轮。去掉 `--episodes-per-env 1` 可持续记录到关闭窗口。将 `flat` 改为 `platform_100cm` 或 `stairs_convex_35cm` 可切换地形。

```bash
.venv/bin/python legged_gym/scripts/evaluate_nezha_moe_cts.py \
  --group g12_v1 --checkpoint -1 --terrain-types flat --speed 0.8 \
  --viewer --no-record --episodes-per-env 1 \
  --joint-angles-csv "logs/joint_angles/g12_v1_flat_$(date +%Y%m%d_%H%M%S).csv"
```

每个控制步结束后，每个参与的机器人写一行，包含自动重置前的最后一帧。当前 G12 控制周期约为 0.02 s（50 Hz）。用 `env_id`、`terrain` 和从 1 开始的 `attempt` 选取机器人、地形和轮次。`attempt_step`、`attempt_time_s` 分别是本轮步数和秒数。`sim_step`、`sim_time_s` 跨回合连续计数。上一轮的终止行和下一轮的初始行可以具有相同的总仿真时间，通过 `attempt` 区分。`terminal=1` 标记自然结束的采样，`termination_reason` 给出结束原因。

角度直接来自 Isaac Gym 的关节位置，单位为弧度。列名前缀 `FL`、`FR`、`RL`、`RR` 分别代表左前、右前、左后、右后。每条腿的 `hip`、`thigh`、`calf` 对应髋、大腿、小腿三个关节，例如 `FL_thigh_joint_rad` 是左前大腿实际角度。`foot` 列单独记录对应驱动轮的转角。

| 同步数据 | CSV 列及含义 |
|---|---|
| Actor 原始动作 | 16 个 `*_actor_raw_action` 列按关节名称标识，覆盖 12 个腿关节和 4 个驱动轮。取自该步确定性推理的最终输出，包含策略启用的残差，位于环境裁剪和控制器缩放之前，数值无量纲。 |
| 腿关节目标角 | 位置控制下，12 个 `*_target_rad` 列保存该控制步最后一个物理子步实际使用的 PD 目标。可将 `FL_thigh_joint_actor_raw_action`、`FL_thigh_joint_target_rad` 和 `FL_thigh_joint_rad` 三列对齐查看左前大腿的网络输出、目标角和执行后的实测角。速度或力矩控制下目标角列留空。 |
| 速度指令 | `command_vx_body_m_s`、`command_vy_body_m_s`、`command_yaw_rate_rad_s` 为生成本步动作时的前进、侧向和转向指令。 |
| 实际速度 | `base_vx_body_m_s`、`base_vy_body_m_s` 为机身坐标系的纵向、横向线速度（m/s），`base_yaw_rate_body_rad_s` 为机身绕自身 z 轴的角速度（rad/s）。 |
| 竖直接触力 | 从 `FL_wheel_force_z_world_N` 到 `RR_wheel_force_z_world_N` 分别记录四个轮体在世界坐标 z 方向的净接触力，向上为正，单位 N。`wheel_force_z_sum_world_N` 是这四列的代数和。 |
| 专家权重 | `student_expert_00_weight`、`actor_expert_00_weight` 等列为各专家的门控权重，按各网络实际专家数展开。G12 v1 每组 8 列，两组权重各自归一化。使用普通 MLP 的模块没有对应的专家列。 |

每行的速度指令、原始动作和专家权重对应控制步开始时的同一次决策，目标角取自控制器，实际速度、轮子接触力和关节角取自该步结束时的物理状态。接触力按控制步末的最新物理采样记录。每轮 0 秒行记录初始状态和速度指令，尚未执行的动作、目标角、接触力和专家权重留空。

关闭窗口或按 Esc 时会保存已经采样的行。输出路径应使用新文件名。单模型的所有地形和轮次写入同一个文件。多模型批次以文件名区分模型，例如 `angles_g12_v12.csv`。连续轮转第二次播放该组时写入 `angles_g12_v12_2.csv`。

## 采集：观看确认后手动执行

```bash
# 检查模型路径和新协议，不启动仿真
.venv/bin/python legged_gym/scripts/evaluate_nezha_moe_cts.py --dry-run

# G12 v12 在十种地形上各尝试 500 次，共 5000 次
# 每种地形 20 个并行槽，每槽自动重复 25 轮
.venv/bin/python legged_gym/scripts/evaluate_nezha_moe_cts.py \
  --group g12_v12 --checkpoint 20000 --envs-per-terrain 20 --episodes-per-terrain 500 \
  --metric-successes-per-terrain 10 \
  --spawn-xy-jitter 0.02 --speed 0.8 --seed 10 --max-seconds 30 \
  --output-dir evaluations/g12_v12_20000_protocol14_500_success10_seed10

# 重新校验某组 CSV
.venv/bin/python legged_gym/scripts/validate_evaluation_capture.py \
  evaluations/g12_v12_20000_protocol14_500_success10_seed10
```

去掉 `--no-record` 即为采集模式。默认无窗口，每组每地形 500 次、20 个并行槽。`--episodes-per-terrain` 指定每种地形的总次数，须能被 `--envs-per-terrain` 整除。例如 500 次分给 10 个槽，每槽跑 50 轮。也可用 `--episodes-per-env` 指定每槽次数。输出目录需为新目录。

正式命令速度设为 0.8 m/s、每次最多 30 s，出生位置在 X/Y 方向各加 ±2 cm 的可复现随机偏移。比较多组时请使用相同种子与偏移序列。若要复用固定出生条件，将 `--spawn-xy-jitter 0.02` 改为 `0`。重复次数不改变地形形状，不代表重新生成 500 种地形。

每组模型仍运行十种地形各 500 次（共 5000 次），每轮保存尝试结果用于成功率。详细指标仅保留每组、每种地形按完成顺序的前 10 次成功，同一个控制步完成时按环境编号排序；`--metric-successes-per-terrain` 可修改该配额，设为 0 时仅保存结果。某地形不足 10 次成功时保存实际成功次数，不额外增加尝试。成功但计量窗口为零的轮次仍占一个成功名额并保留零样本标记，不补选或把缺失指标填零。

结果尚未确定时，以紧凑数值数组在内存暂存候选窗口。失败、超时、中断和超额成功不写详细轨迹；某地形达到配额后立即释放该地形的其余缓存。每种地形完整完成 500 次后，主成功率为 `success / 500`，包含进区前失败/超时；中断不算完成次数。新模式须重新启动进程并使用新目录；旧模式已写出的 CSV 不会自动转换或删除。

默认读取 `logs/<组名>/model_20000.pt`，也支持 `logs/nezha_moe_cts/<组名>/<运行目录>/model_20000.pt`。`--log-root` 可指定其他根目录；`--checkpoint -1` 选择各组最大数字轮次。相同轮次存在多个运行时拒绝自动选择，需指定 `--checkpoint-path`。加载时检查学生、Actor、Critic 的结构与专家数量，恢复 checkpoint 的观测 schema、环境及控制参数。另一台电脑的机器人资源路径会映射到本仓库的同名 `resources/` 路径，并记录资源 SHA256。

输出目录必须不存在，避免覆盖之前数据。指定 `--group all` 后，各组依次在独立进程运行，共用评估种子、地形、速度和尝试次数。单组出错即停止批处理，保留已有文件和状态。缺少任何一组模型时在启动前报错。所有 CSV 自动逐行校验，结果写入 `data_validation.json`。

## 固定协议

### G12 v12 Student / Actor 专家权重

下面的命令只采集 G12 v12 两个部署模块的专家权重。

```bash
.venv/bin/python legged_gym/scripts/evaluate_nezha_moe_cts.py \
  --group g12_v12 --checkpoint 20000 --expert-weights-only \
  --envs-per-terrain 20 --episodes-per-terrain 500 \
  --metric-successes-per-terrain 10 \
  --spawn-xy-jitter 0.02 --speed 0.8 --seed 10 --max-seconds 30 \
  --output-dir evaluations/g12_v12_student_actor_experts_20000_seed10
```

每组地形仍运行 500 次，仅保留其前 10 次成功的完整计量窗口；不足 10 次则保留实际次数。每种地形分别写入 `experts/<地形>/student_weights.csv`、`experts/<地形>/actor_weights.csv`。G12 v12 每个模块各有 8 个专家，对应 `expert_00_weight`～`expert_07_weight`，每行权重之和约为 1。两个模块的专家编号各自独立。

权重来自生成实际动作的同一次前向计算，时间戳是控制区间起点的观测时刻；每行同时记录区间起止时间、`control_step`、`trial_id`、模型与地形。首次检测到进入测试区的区间仍排除，之后包含终止控制区间。此模式不计算 Critic，也不重复输出功率、COT、速度跟踪等详细采样文件；保留所有轮次结果、索引、通过时间和成功率。采集结束自动校验概率和、地形标注、时钟、样本数和成功轮次筛选。`--expert-weights-only` 要求 Student 和 Actor 均为 MoE，且不能与 `--no-record` 同用。

默认的十种地形含 45 cm 高台。其余高度可通过 `--terrain-types` 显式选择。楼梯名称中的 `concave` 表示先下后上，`convex` 表示先上后下。

| 地形 | `--terrain-types` 名称 |
|---|---|
| 平地 | `flat` |
| 凹形楼梯，单阶 35/25/30 cm | `stairs_concave_35cm` / `stairs_concave_25cm` / `stairs_concave_30cm` |
| 凸形楼梯，单阶 35/25/30 cm | `stairs_convex_35cm` / `stairs_convex_25cm` / `stairs_convex_30cm` |
| 高台，顶面 5×5 m、高 45 cm | `platform_45cm` |
| 可选高台，高 50、55、60、65 cm | `platform_50cm` / `platform_55cm` / `platform_60cm` / `platform_65cm` |
| 可选高台，高 70、75、80 cm | `platform_70cm` / `platform_75cm` / `platform_80cm` |
| 可选高台，高 85、90、95 cm | `platform_85cm` / `platform_90cm` / `platform_95cm` |
| 可选高台，高 100、105、110 cm | `platform_100cm` / `platform_105cm` / `platform_110cm` |
| 粗糙地面 | `rough` |
| 20° 斜坡，水平长 6.5 m、宽 5.6 m | `slope` |

- 除 `slope` 外，测试区为 **7.8×7.8 m**，前后各 1.5 m 支撑平台。阶梯每侧 8 级、踏面 0.3 m、中央平台 3 m；35/25/30 cm 是单级高度，对应中央平台总高度或深度 2.8/2.0/2.4 m。粗糙度幅值参数 0.04 m。
- `slope` 为 **20°、水平长 6.5 m、实际宽 5.6 m** 的斜坡，测试区边界也为 6.5×5.6 m。前后平台各 1.5×5.6 m，含平台的评估走廊总水平长度 9.5 m；高端平台按 5 mm 高度网格量化后为 2.365 m，并向走廊外延伸同高支撑。两侧不再延伸坡面，外侧为零高度地面，侧缘存在落差。坡宽对齐 2 cm 网格，中心最多偏移半个网格；机器人出生和目标位置使用实际坡面中心线。通过判据仍允许四轮清空同一侧向边界，与原协议一致。
- 所有高度的高台均居中放在 7.8×7.8 m 测试区内，台面为 5×5 m，四周是竖直台阶。区内前后各留 1.4 m 平地。
- 默认机体坐标指令为 `[vx, vy, wz]=[1,0,0]`。每轮从出生起最多运行 **30 仿真秒**，包括接近、穿越和落地。可用 `--max-seconds` 缩短每轮时限。负 `--speed` 支持保持机体 yaw=0 的倒车，目标岸也随行进方向反转。
- 关闭观测噪声、课程、推扰、关节初始随机化、动作延迟及力矩随机缩放；训练的默认随机力矩缩放仍保留。
- 第一只轮的碰撞圆柱 XY 投影进入测试区后开始计量，首次检测到进入的那个控制区间不计入。此后一直采样到成功、跌倒或超时，保留后退、再进入及前后轴之间的间隔。
- **高台和楼梯**先验证四轮抵达障碍中央面。凸台和凸形楼梯取最高面，凹形楼梯取谷底平面。随后四轮要沿指令方向越过最后一道台沿，落在对岸平地。接触阶段要求四个轮底距目标平面均不超过 8 cm，至少三个轮子的向上接触力各大于 1 N。
- **平稳落地**还要求机身倾角约 37° 以内，机身在世界坐标系中的垂向速度绝对值不超过 0.3 m/s，滚转和俯仰角速度的合量不超过 1 rad/s。满足落地条件连续 0.20 s 时，本轮记为 `success`（`stable_landing`）。机器人可以继续水平向前行驶。绕过障碍、仅登顶或在空中飞过均不能完成这一过程。
- **平地、粗糙地面和斜坡**沿用几何穿越规则。所有轮子都进入过测试区，再完整越过同一条对侧或侧向边界即可通过，具体边界记录在 `metadata_json.exit_edge`。
- 机体相对竖直倾斜超过 60° 记作跌倒；跌倒优先于同时通过，通过优先于同时超时。接触、后退或暂时离开走廊不单独判失败。NaN/Inf 中止采集，记为中断而非跌倒。
- 边界事件精度为一个控制步。当前模型控制频率约 50 Hz，物理频率约 200 Hz；实际 dt 以 metadata 和 CSV 为准。

无出生扰动时重复槽位的初始条件相同，不能将重复结果当作独立环境样本。正式比较可配对使用多个种子及出生扰动，并另行规划不同速度、坡度及地形难度。每地形单次通过只表示该次尝试成功，不能据此声称稳定通过率为 100%。

## 文件和计算输入

每组目录生成：

| 文件 | 内容及用途 |
|---|---|
| `success_rate.csv` | 全部尝试按地形和总体汇总，含成功/失败/超时计数、成功率和已选成功轮次数 |
| `traversal_time.csv` | 每次尝试的时间记录；所有成功轮次都提供地形内通过耗时和从出生到通过的总耗时，不受前 10 次详细轨迹配额限制；失败/超时/中断的通过耗时留空 |
| `power.csv` | 所选成功轮次：每物理子步 dt、16 个关节实际力矩及步前/步后角速度，用于机械功率分析 |
| `cot.csv` | 所选成功轮次：每控制区间的净功/绝对功/正功梯形积分增量、整机质量、重力、当前/前一位置及目标方向，可独立重建能量、实际距离和 COT |
| `tracking.csv` | 所选成功轮次：每控制步的机体线/角速度、速度指令和 dt，用于跟踪误差分析 |
| `stability.csv` | 所选成功轮次：每控制步世界速度、加速度、姿态和角速度，用于稳定性分析 |
| `episodes.csv` | 每次尝试的地形、状态、原因、计量窗口、进入/退出时刻、总质量、重力、样本数和起终状态；包含尚未进入地形便失败/超时的尝试 |
| `trial_index.csv` | 每轮一行的筛选索引：唯一轮次 ID、模型、地形、结果及原因、计量时长、样本数、出生种子、指令速度、出生/目标坐标及离开边界 |
| `summary.csv` | 按地形和总体汇总事件计数，分别保留已进入/未进入尝试及中断数 |
| `metadata.json` | 模型/资源/源代码 SHA256、环境配置、地形参数、关节名称映射、dt、协议及运行状态 |
| `data_validation.json` | CSV 连续性、子步与控制步对应、终止状态、样本数、指令和有限值校验结果 |

批次根目录还有 `batch.json` 和包含各组计数的 `event_counts.csv`。每次单组采集生成唯一 `run_id`，同时写入 `metadata.json`。轮次表和四类指标 CSV 每行都有 `run_id`、`trial_id`，ID 格式为 `<run_id>/<模型组>/<地形>/env0000/ep0000`；环境编号与环境内轮次从 0 开始。终止结果以 `episodes.csv` / `trial_index.csv` 为准。新模式不再输出 `physics.csv`、`trajectory.csv`，也不在每条采样行重复写大段 metadata JSON；历史全量文件仍可用校验器检查。`j00`～`j15` 与 `metadata.json.joint_names` 顺序一致，含四个轮关节。

后续筛选时，在 `trial_index.csv` 选择 `metrics_selected=True` 的轮次，再按 `trial_id` 提取各指标文件的全部行。`success_rank` 是该地形按完成顺序的成功序号；`recorded_control_samples` / `recorded_physics_samples` 为实际保留样本数，原 `control_sample_count` / `physics_sample_count` 为计量窗口内步数。所有尝试均有索引，只有选中的成功轮次有详细指标。进一步选择最佳单次时保留所选 ID 和筛选依据，成功率仍使用全部 500 次完整尝试。

通过耗时使用仿真时钟。`traversal_time_s = exit_time_s - entry_time_s` 从第一只轮进入测试区开始，楼梯和高台计至对岸稳定落地，其他地形计至四轮通过。`total_time_to_success_s = trial_elapsed_s` 还包含出生后的接近阶段。`time_resolution_s` 为控制步分辨率，当前模型约为 0.02 s。所有成功轮次均记录耗时，包括 `metrics_selected=False` 的轮次。跌倒、超时和中断的轮次只保留已运行时间。

比较历史成功率或通过耗时前，先查看 `metadata.json` 中的 `protocol.version`。本规则自版本 14 起生效。版本 13 的楼梯和高台成功依据四轮离开测试区，当时允许侧向退出。历史数据仍按各自采集时的判据解释。

已完成的旧采集可直接从 `episodes.csv` 补算，无须重跑仿真：

```bash
.venv/bin/python legged_gym/scripts/backfill_traversal_times.py \
  evaluations/cts_20000_terrain_v12_500_success10_seed10
```

每组新增 `traversal_time.csv`，批次根目录新增 `traversal_times_all.csv` 和带源文件 SHA256 的 `traversal_time_backfill.json`。原始 CSV 不修改；补算工具拒绝覆盖已存在的输出。后续新采集自动写出每组的 `traversal_time.csv`。

除成功率、通过耗时及 COT 能量增量外，最终指标仍在后处理计算：

- 每关节机械功率 `p_j=τ_j·ω_j`。每子步有前后两端角速度；可用梯形积分分别计算净功、绝对功和正功，三者不可混用。这里没有电流、电压、驱动效率数据，因此不是电功率或电池能耗。
- `cot.csv` 的 `energy_net_trap_j`、`energy_abs_trap_j`、`energy_positive_trap_j` 是该控制区间内各物理子步、各关节的梯形积分之和：分别对端点的 `p`、`abs(p)`、`max(p,0)` 积分。这些是区间增量而非累计值；保留 `power.csv` 可重新选择其他积分方法。校验器核对能量增量与原始力矩/角速度是否一致。
- `COT=E/(m·g·d)`，其中质量是整机所有刚体质量之和，距离由同一计量窗口的实际位置计算；可分别报告平面路径长度及沿目标方向净位移。距离为零时应标记不可定义，不应代入固定地形长度。
- 速度跟踪可对机体坐标 `vx/vy/wz` 与同坐标指令计算 MAE/RMSE；角速度单位为 rad/s。所选成功轮次保留完整计量窗口，不再额外裁剪热身区间。
- 通过率建议同时报告 `success/(success+failure+timeout)`（所有完整尝试）和 `started_success/started_tests`（已进入测试区的完整尝试），中断不并入失败，进区前失败另外呈现。计数必须按地形及模型分开。

测试地形、穿越、采集和生命周期测试来自参考实现并适配当前 CTS；正常训练不启用记录器。生成数据位于已忽略的 `evaluations/` 下。
