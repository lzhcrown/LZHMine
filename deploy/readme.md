# Nezha MuJoCo 手动仿真

从仓库根目录运行以下命令。Isaac Gym 的 `.venv` 负责回放和导出，MuJoCo 的 `.venv-mujoco` 负责键盘驾驶。

## 选策略和启动

在 [nezha_moe_cts.yaml](deploy_mujoco/configs/nezha_moe_cts.yaml) 中修改 `policy_path`。策略统一放在 `deploy/deploy_mujoco/nezha/policy/`，YAML 中的相对路径以 `deploy/deploy_mujoco/` 为基准。

```yaml
policy_path: "nezha/policy/g12_v1.pt"
```

```bash
.venv-mujoco/bin/python deploy/deploy_mujoco/deploy_mujoco.py
```

修改策略后重新启动窗口。默认在第一条道静止待命。四条道都位于[同一个场景](deploy_mujoco/nezha/mjcf/scene.xml)。按数字键可移到相应的平地起点，同时清零速度指令和策略历史。

| 数字键 | MuJoCo 地形 | Isaac Gym 固定评估地形 | 尺寸 |
|---|---|---|---|
| 1 | `stairs_25cm` | `stairs_convex_25cm` | 单阶高 25 cm，踏面深 30 cm，上下各 8 级 |
| 2 | `stairs_30cm` | `stairs_convex_30cm` | 单阶高 30 cm，踏面深 30 cm，上下各 8 级 |
| 3 | `platform_90cm` | `platform_90cm` | 高 90 cm，台面 5 m × 5 m |
| 4 | `platform_100cm` | `platform_100cm` | 高 100 cm，台面 5 m × 5 m |

以固定评估的无扰动出生点为基准，沿正前方到第一级立面的距离为 1.05 m，到高台立面的距离为 2.15 m。四条道的中心距为 11.8 m。

楼梯从四面向 3 m × 3 m 的中央顶面升高，每级踏面由自地面竖起的相邻碰撞块组成。高台同样由并排的落地碰撞块组成，四周各有一条 30 cm 宽的边块，与中央 4.4 m × 4.4 m 的方块齐平。训练入口 `g7_v1/play.py --stair_direction up` 使用另一种从中央低处向外攀爬的地形。

用 `g7_v1` 在 30 cm 楼梯上以 0.6 m/s 起步：

```bash
.venv-mujoco/bin/python deploy/deploy_mujoco/deploy_mujoco.py \
  --policy nezha/policy/g7_v1.pt --terrain stairs_30cm --vx 0.6
```

点击窗口后，`W/S` 增减前向速度，`A/D` 调横向速度，`Q/E` 调转向速度。空格停车，`R` 回当前测试道起点。窗口持续运行，按 Esc 或关闭窗口退出。

## 用 play 导出

批量导出所有已有检查点的实验。在 Isaac Gym 中逐组回放一个控制步，生成 TorchScript 策略和同名 JSON 元数据。

```bash
.venv/bin/python experiments/play_all.py
```

用单组入口指定检查点的示例：

```bash
.venv/bin/python experiments/g12_v1/play.py \
  --checkpoint_path logs/g12_v1/model_20000.pt --terrain plane \
  --headless --sim_device cpu --rl_device cpu --pipeline cpu \
  --num_threads 1 --play_num_envs 1 --play_steps 1
```

批量命令会按 `g12_v4` 的检查点版本选择混合地形或旧版 WF 回放入口。要导出加入髋关节平滑奖励后微调的 `g12_v5`，可用 `experiments/g12_v5/play.py --checkpoint_path <本次训练的模型路径>` 指定模型。

只重新导出指定策略时，可给批量命令传入组名。

```bash
.venv/bin/python experiments/play_all.py --groups g7_v2 g12_v1
```

## 策略输入与控制

原 WF 的学生输入为 57 维 × 4 帧，共 228 维。当前 G0–G6、G12 v4 和 G12 v5 还包含目标净高指令，学生输入为 58 维 × 4 帧，共 232 维。两者均输出 16 个动作。观测维数、尺度、裁剪、轮关节位置掩码和 term-major 历史顺序读取模型元数据。runtime 保留真实轮速。reset 清除旧历史，下一次传感器帧填满历史。

MuJoCo 日志中的 `expert_i` 权重表示学生编码器的门控概率。Actor 权重可通过导出模型的 `get_actor_expert_probabilities` 查询，参数与策略推理相同。

策略每 0.02 s 更新一次，低层 PD 每个物理步计算：12 个腿关节用位置目标，4 个轮关节用速度目标。默认腿部尺度 0.25、轮速尺度 10。runtime 校验 checkpoint 导出的控制元数据与 YAML 一致，包括默认姿态、PD 增益、力矩限制、关节顺序与控制周期。
