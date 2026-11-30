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

| 数字键 | 地形 | 尺寸 |
|---|---|---|
| 1 | `stairs_25cm` | 单阶高 25 cm，踏面深 30 cm，上下各 8 级 |
| 2 | `stairs_30cm` | 单阶高 30 cm，踏面深 30 cm，上下各 8 级 |
| 3 | `platform_90cm` | 高 90 cm，台面 5 m × 5 m |
| 4 | `platform_100cm` | 高 100 cm，台面 5 m × 5 m |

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

`g12_v2`、`g12_v3` 在不同训练版本中复用了组名。早期上传到 `logs/g12_v2/` 和 `logs/g12_v3/` 的原版模型分别导出为 `g12_v2_legacy.pt` 和 `g12_v3_legacy.pt`。当前版本训练产生的策略分别使用 `g12_v2_dreamwaq_highplatform.pt` 和 `g12_v3_task_heads.pt`。批量命令也会读取已退出训练目录的 `g12_v4`、`g12_v5`、`g12_v6` 模型。

只重新导出指定策略时，可给批量命令传入组名。

```bash
.venv/bin/python experiments/play_all.py --groups g12_v1 g12_v2_legacy
```

## 策略输入与控制

学生使用 57 维本体与指令的 4 帧历史，共 228 维，输出 16 个动作。观测维数、尺度、裁剪、轮关节位置掩码和 term-major 历史顺序读取模型元数据。runtime 保留真实轮速。reset 清除旧历史，下一次传感器帧填满历史。

**G13 v1 和 v2 还需要当前地形扫描。** MuJoCo 从场景中取机器人周围的 17 × 11 个高程，按机身航向排列。实机若使用 `runtime.step(..., height_scan=...)`，每个控制步提供 187 个以米计的 `机身 z − 0.5 m − 地表 z`，沿 x 方向从 −0.8 至 +0.8 m 最先变化，沿 y 从 −0.5 至 +0.5 m 换行，间距 0.1 m。runtime 执行裁剪和缩放。直接调用 TorchScript 时，接口为 `policy(history, scaled_scan)`，第二个参数应已经完成 `clamp(-1, 1) × 2.5`，形状为 `[N,187]`。冻结编码器包含在导出文件内，学生从中取得 16 维几何特征。

MuJoCo 日志中的 `expert_i` 权重表示学生编码器的门控概率。Actor 权重可通过导出模型的 `get_actor_expert_probabilities` 查询，参数与策略推理相同。新版 G12 v3 的 Actor 有常规地形和高台两个动作头，学生根据观测为两个动作分配权重。

策略每 0.02 s 更新一次，低层 PD 每个物理步计算：12 个腿关节用位置目标，4 个轮关节用速度目标。默认腿部尺度 0.25、轮速尺度 10。runtime 校验 checkpoint 导出的控制元数据与 YAML 一致，包括默认姿态、PD 增益、力矩限制、关节顺序与控制周期。
