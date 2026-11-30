"""Compare a feedback-controlled Isaac Gym trial to its unperturbed replay."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from ._bootstrap import configure_runtime
else:
    from _bootstrap import configure_runtime
configure_runtime()
from legged_gym.evaluation.verify_target_probe import verify_pair


def series(rows, field):
    result = np.array([float(row[field]) for row in rows])
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite samples in {field}")
    return result


def first_sustained(time, values, mask, threshold):
    """First of two adjacent samples exceeding the analysis threshold."""
    exceeds = mask & (np.abs(values) > threshold)
    pairs = np.flatnonzero(exceeds[:-1] & exceeds[1:])
    return float(time[pairs[0]]) if len(pairs) else None


def summarize(time, difference, before, response, floor, sham_max):
    prior = float(np.max(np.abs(difference[before])))
    threshold = max(floor, 2 * prior, 2 * sham_max)
    samples = np.flatnonzero(response)
    peak = samples[np.argmax(np.abs(difference[samples]))]
    return {
        "pre_max": prior,
        "sham_max": sham_max,
        "delta_peak": float(difference[peak]),
        "time_peak": float(time[peak]),
        "threshold": threshold,
        "onset": first_sustained(time, difference, response, threshold),
    }


def make_figure(path, name, start, phys_end, duration, draw_mask, phys_mask, front, rear, force):
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"]
    fig, axes = plt.subplots(4, 1, figsize=(8.4, 8.3), sharex=True)
    primary, secondary = "#136780", "#bf5622"
    axes[0].step(start[draw_mask], front[0][draw_mask], where="post", color=primary,
                 label="对照组施加目标", linewidth=1.6)
    axes[0].step(start[draw_mask], front[1][draw_mask], where="post", color=secondary,
                 label="干预组施加目标", linewidth=1.6)
    axes[0].step(start[draw_mask], front[2][draw_mask], where="post", color="#595959",
                 label="干预组策略目标", linewidth=1.15, linestyle=":")
    axes[0].set_ylabel("右前大腿目标 (°)")
    for axis, leg in zip(axes[1:3], ("RL", "RR")):
        actual, target = rear[leg]
        axis.plot(phys_end[phys_mask], actual[phys_mask], color=primary, label="实际角差")
        axis.step(start[draw_mask], target[draw_mask], where="post", color=secondary,
                  linestyle="--", label="策略目标角差")
        axis.set_ylabel(("左" if leg == "RL" else "右") + "后小腿 (°)")
    for leg, color, label in (("RL", primary, "左后轮"), ("RR", secondary, "右后轮")):
        axes[3].plot(phys_end[phys_mask], force[leg][phys_mask], color=color, label=label)
    axes[3].set_ylabel("轮载差 (N)")
    axes[3].set_xlabel("相对修正开始的仿真时间 (s)")
    for n, ax in enumerate(axes):
        ax.axvspan(0, duration, facecolor="#f2cf75", alpha=.26, zorder=-2)
        ax.axvline(0, color="#555555", linewidth=.75, zorder=-1)
        if n:
            ax.axhline(0, color="#888888", linewidth=.7, zorder=-1)
        ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=8)
        ax.grid(axis="y", color="#cccccc", linewidth=.5, alpha=.65)
        ax.spines[["right", "top"]].set_visible(False)
        ax.margins(x=.005, y=.21)
    fig.suptitle(f"{name} · 右前大腿短时修正", fontsize=15)
    fig.text(.5, .935, "淡黄色为修正区间。下三图为干预组减对照组。", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def load_table(path):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty trace: {path}")
    fields = ("step", "substep", "t_start_s", "t_end_s", "pulse_window",
              "all_wheels_on_top_start", "stable_start")
    table = {}
    for key in rows[0]:
        if key in fields or key.endswith(("_rad", "_N", "_Nm", "_m", "_m_s", "_rad_s", "_weight", "_raw_action")):
            if rows[0][key] in ("True", "False"):
                table[key] = np.array([row[key] == "True" for row in rows])
            else:
                table[key] = series(rows, key)
    if "start_state_sha256" in rows[0]:
        table["start_state_sha256"] = np.array([row["start_state_sha256"] for row in rows])
    return table


def read_arm(folder):
    return (load_table(folder / "control.csv"), load_table(folder / "physics.csv"),
            json.loads((folder / "run.json").read_text(encoding="utf-8")))


def align_pair(a, b):
    n = min(len(a["step"]), len(b["step"]))
    for field in ("step", "t_start_s", "t_end_s", "substep"):
        if field in a and not np.array_equal(a[field][:n], b[field][:n]):
            raise ValueError(f"Unaligned pair: {field}")
    return {key: val[:n] for key, val in a.items()}, {key: val[:n] for key, val in b.items()}


def sham_maximum(a, b, field, factor=1.0):
    n = min(len(a[field]), len(b[field]))
    return float(np.max(np.abs(a[field][:n] - b[field][:n])) * factor)


def comparison(directory, terrain, pairs):
    verified = verify_pair(directory, terrain)
    cb, pb, meta = read_arm(directory / terrain / "baseline")
    cs, ps, smeta = read_arm(directory / terrain / "sham")
    ci, pi, imeta = read_arm(directory / terrain / "intervention")
    trigger, steps = int(imeta["trigger_step"]), int(imeta["pulse_steps"])
    for other in (meta, smeta):
        if trigger != int(other["trigger_step"]) or steps != int(other["pulse_steps"]):
            raise ValueError("Arms do not share a trigger and pulse schedule")
    if trigger <= 0 or steps <= 0:
        raise ValueError("No valid positive-length pulse after baseline")
    degrees = 180 / np.pi
    dt = float(imeta["control_dt_s"])
    duration = steps * dt
    base_ctrl, sham_ctrl = align_pair(cb, cs)
    base_phys, sham_phys = align_pair(pb, ps)
    ca, ci = align_pair(cb, ci)
    pa, pi = align_pair(pb, pi)
    origin = ca["t_start_s"][ca["step"] == trigger].item()
    cstart, cend = ca["t_start_s"] - origin, ca["t_end_s"] - origin
    pstart, pend = pa["t_start_s"] - origin, pa["t_end_s"] - origin
    cutoff = min(.5, cend[-1], pend[-1])
    if terrain == "platform_100cm":
        # Status is recorded at interval start. Exclude the interval that may
        # have carried a wheel across the edge before the first outside sample.
        left = np.flatnonzero((cstart >= -1e-9) & ~(
            ca["all_wheels_on_top_start"].astype(bool) & ci["all_wheels_on_top_start"].astype(bool)))
        if len(left):
            cutoff = min(cutoff, cstart[max(left[0] - 1, 0)])
    if cutoff <= dt:
        raise ValueError(f"{terrain}: trajectories left the analysis region too early")
    cwin = (cstart >= -1e-9) & (cend <= cutoff + 1e-9)
    pwin = (pstart >= -1e-9) & (pend <= cutoff + 1e-9)
    cpre = ca["step"] < trigger
    ppre = pa["step"] < trigger
    stable = cpre & (cstart >= -.4 - 1e-9)
    result = dict(cutoff_s=float(cutoff), duration_s=duration, dt_s=dt,
                  physics_dt_s=float(imeta["physics_dt_s"]), trigger_time_s=float(origin),
                  prefix_equal=verified["pretrigger_identical"], trigger_state_sha256=verified["trigger_state_sha256"],
                  sham_equal=verified["baseline_sham_identical"], sham_control_steps=len(cs["step"]),
                  outcomes={k: m["outcome"] for k, m in (("baseline", meta), ("sham", smeta),
                                                          ("intervention", imeta))},
                  rear={}, front={}, before={}, default_distance={}, first_step={}, body={})

    front = [a[key] * degrees for a, key in ((ca, "FR_thigh_applied_target_rad"),
             (ci, "FR_thigh_applied_target_rad"), (ci, "FR_thigh_policy_target_rad"))]
    pulse = (ci["step"] >= trigger) & (ci["step"] < trigger + steps)
    adjustment = (front[1] - front[2])[pulse]
    result["front"]["adjustment_min_deg"] = float(np.min(adjustment))
    result["front"]["adjustment_max_deg"] = float(np.max(adjustment))
    for joint, name, right, left_leg in (("front_thigh", "thigh", "FR", "FL"), ("rear_calf", "calf", "RR", "RL")):
        right_values = ca[f"{right}_{name}_policy_target_rad"][stable] * degrees
        left_values = ca[f"{left_leg}_{name}_policy_target_rad"][stable] * degrees
        diff = right_values - left_values
        result["before"][joint] = dict(mean_right_deg=float(np.mean(right_values)),
                                       mean_left_deg=float(np.mean(left_values)),
                                       mean_difference_deg=float(np.mean(diff)),
                                       min_difference_deg=float(np.min(diff)), max_difference_deg=float(np.max(diff)))
    for axis in ("roll", "pitch", "yaw"):
        key = f"base_{axis}_rad"
        angle = np.unwrap(ca[key]) * degrees
        delta = np.rad2deg(np.arctan2(np.sin(ci[key] - ca[key]), np.cos(ci[key] - ca[key])))
        peak = np.argmax(np.abs(delta[cwin]))
        result["body"][axis] = dict(baseline_mean_deg=float(np.mean(angle[stable])),
                                    peak_difference_deg=float(delta[cwin][peak]))
    result["body"]["baseline_vx_m_s"] = float(np.mean(ca["base_vx_body_m_s"][stable]))
    rear, forces = {}, {}
    for leg in ("RL", "RR"):
        actual, target, fz = f"{leg}_calf_actual_rad", f"{leg}_calf_policy_target_rad", f"{leg}_wheel_fz_N"
        target_diff = (ci[target] - ca[target]) * degrees
        actual_diff = (pi[actual] - pa[actual]) * degrees
        fz_diff = pi[fz] - pa[fz]
        rear[leg] = (actual_diff, target_diff)
        forces[leg] = fz_diff
        metrics = {}
        for key, time, delta, before, window, minimum, sham_bound in (
                ("target_deg", cstart, target_diff, cpre, cwin, .1, sham_maximum(base_ctrl, sham_ctrl, target, degrees)),
                ("actual_deg", pend, actual_diff, ppre, pwin, .1, sham_maximum(base_phys, sham_phys, actual, degrees)),
                ("load_N", pend, fz_diff, ppre, pwin, 5., sham_maximum(base_phys, sham_phys, fz))):
            metrics[key] = summarize(time, delta, before, window, minimum, sham_bound)
        result["rear"][leg] = metrics
        dflt = float(imeta["default_angles_rad"][leg + "_calf"])
        end = np.flatnonzero(cwin & (ci["step"] < trigger + steps))[-1]
        result["default_distance"][leg] = float((abs(ci[actual][end] - dflt) -
                                                 abs(ca[actual][end] - dflt)) * degrees)
        first = pa["step"] == trigger
        result["first_step"][leg] = {
            "target_delta_deg": float(target_diff[ca["step"] == trigger].item()),
            "first_substep_actual_deg": float(actual_diff[first][0]),
            "first_substep_load_N": float(fz_diff[first][0]),
            "actual_peak_abs_deg": float(np.max(np.abs(actual_diff[first]))),
            "load_peak_abs_N": float(np.max(np.abs(fz_diff[first]))),
        }
    # Include baseline and the whole response window without displaying a later
    # descent as if it were the response of a robot driving on the platform.
    draw = (cstart >= -.4 - 1e-9) & (cend <= cutoff + 1e-9)
    phys_draw = (pstart >= -.4 - 1e-9) & (pend <= cutoff + 1e-9)
    fields = ("FL_thigh_policy_target_rad", "FR_thigh_policy_target_rad",
              "FR_thigh_applied_target_rad", "FR_thigh_actual_rad",
              "RL_calf_policy_target_rad", "RL_calf_actual_rad",
              "RR_calf_policy_target_rad", "RR_calf_actual_rad",
              "RL_wheel_fz_N", "RR_wheel_fz_N", "base_roll_rad", "base_pitch_rad")
    for i in np.flatnonzero(phys_draw):
        row = dict(terrain=terrain, step=int(pa["step"][i]), substep=int(pa["substep"][i]),
                   relative_t_start_s=pstart[i], relative_t_end_s=pend[i],
                   pulse_window=int(pa["pulse_window"][i]))
        for field in fields:
            row["baseline_" + field] = pa[field][i]
            row["intervention_" + field] = pi[field][i]
            row["delta_" + field] = pi[field][i] - pa[field][i]
        pairs.append(row)
    name = "100 cm 高台台面" if terrain == "platform_100cm" else "平地"
    make_figure(directory / f"{terrain}_response.png", name, cstart, pend, duration, draw, phys_draw,
                front, rear, forces)
    return result


def format_onset(metric):
    return "—" if metric["onset"] is None else f'{metric["onset"] * 1000:.0f}'


def write_report(directory, results):
    lines = [
        "# 冻结 v1 的右前大腿目标角干预",
        "",
        "相同速度指令下，对照组与干预组从同一状态继续运行。只在下发给控制器时将右前大腿目标朝默认角修正，"
        "两组策略都根据本组后续观测持续推理。另一次零修正复跑用于核对仿真自身的重复性。",
        "",
        "以下差值均取干预组减对照组。策略目标角按控制区间起点计时，实际角和世界竖直轮载按物理子步终点计时。"
        "每个指标的判读阈值取干预前配对最大差的两倍、零修正复跑全程最大差的两倍与判读下限三者中的最大值。"
        "角度下限为 0.1°，轮载下限为 5 N。连续两帧越过阈值才报告首次变化，峰值包含单帧。"
        "这些阈值是描述仿真差值的刻度，并非统计显著性检验。",
    ]
    if set(results) == {"platform_100cm", "flat"}:
        high = results["platform_100cm"]["before"]["front_thigh"]["mean_difference_deg"]
        flat = results["flat"]["before"]["front_thigh"]["mean_difference_deg"]
        lines.extend(["", f'在本次稳定行驶状态，右前大腿与左前大腿的目标角之差在台上为 {high:+.2f}°，'
                      f'平地为 {flat:+.2f}°。两条未经干预的基线可直接比较。'])
    for terrain, r in results.items():
        name = "100 cm 高台台面" if terrain == "platform_100cm" else "平地"
        lo, hi = r["front"]["adjustment_min_deg"], r["front"]["adjustment_max_deg"]
        amount = f'约 {(hi+lo)/2:+.2f}°' if hi-lo < .01 else f'{lo:+.2f}° 至 {hi:+.2f}°'
        lines.extend(["", "## " + name, "",
                      f'在第 {r["trigger_time_s"]:.3f} s 启动修正。修正持续 {r["duration_s"]:.3f} s，'
                      f'修正量为{amount}。'
                      f'比较窗口截至修正后 {r["cutoff_s"]:.3f} s。控制步长 {1000*r["dt_s"]:.0f} ms，'
                      f'物理步长 {1000*r["physics_dt_s"]:.1f} ms。',
                      ""])
        lines.append(f'零修正复跑与对照组在所检查的全程 {r["sham_control_steps"]} 个控制步及其子步上逐值相同。'
                     '干预前两组的记录相同，触发时的状态哈希也相同。')
        if terrain == "flat":
            lines.append('平地数据的 `all_wheels_on_top_start` 表示四个轮子的投影均在平地测量区内，且轮底高度在允许范围内。')
        for label, key in (("两前大腿", "front_thigh"), ("两后小腿", "rear_calf")):
            b = r["before"][key]
            lines.append(f'修正前最后 0.4 s，{label}的策略目标均值为右 {b["mean_right_deg"]:.2f}°、'
                         f'左 {b["mean_left_deg"]:.2f}°，右减左均值为 {b["mean_difference_deg"]:+.2f}°'
                         f'（范围 {b["min_difference_deg"]:+.2f}° 至 {b["max_difference_deg"]:+.2f}°）。')
        body = r["body"]
        lines.append(f'该稳定窗口内，对照组平均前进速度 {body["baseline_vx_m_s"]:.3f} m/s、'
                     f'侧倾 {body["roll"]["baseline_mean_deg"]:+.2f}°、俯仰 {body["pitch"]["baseline_mean_deg"]:+.2f}°。'
                     f'干预后比较窗口内机身侧倾、俯仰、偏航与对照组的最大差分别为'
                     f' {body["roll"]["peak_difference_deg"]:+.2f}°、{body["pitch"]["peak_difference_deg"]:+.2f}°、'
                     f'{body["yaw"]["peak_difference_deg"]:+.2f}°。')
        lines.extend(["", "| 后腿 | 指标 | 首次持续变化 (ms) | 最大绝对差处的有符号差 | 峰值时刻 (ms) |",
                      "|---|---|---:|---:|---:|"])
        for leg, label in (("RL", "左后"), ("RR", "右后")):
            for key, desc, unit in (("target_deg", "策略目标角", "°"), ("actual_deg", "实际角", "°"),
                                    ("load_N", "轮载", " N")):
                entry = r["rear"][leg][key]
                lines.append(f'| {label} | {desc} | {format_onset(entry)} | {entry["delta_peak"]:+.3f}{unit} |'
                             f' {entry["time_peak"]*1000:.0f} |')
        lines.extend(["", "表中“—”表示在该窗口内未连续两帧越过判读阈值。", ""])
        for leg, label in (("RL", "左后"), ("RR", "右后")):
            early = r["first_step"][leg]
            lines.append(f'首个控制步内，{label}小腿目标差为 {early["target_delta_deg"]:+.5f}°，'
                         f'第一个物理子步末（+{r["physics_dt_s"]*1000:.0f} ms）的实际角差为 {early["first_substep_actual_deg"]:+.5f}°，'
                         f'轮载差为 {early["first_substep_load_N"]:+.3f} N。该控制步内的最大绝对差分别为 '
                         f'{early["actual_peak_abs_deg"]:.4f}° 和 {early["load_peak_abs_N"]:.2f} N。')
        l, rdist = (r["default_distance"][leg] for leg in ("RL", "RR"))
        lines.extend(["", f'修正末端，实际角到其默认角的距离相对对照组变化为左后 {l:+.3f}°、右后 {rdist:+.3f}°。'
                      '负值表示向默认角靠近。', ""])
        mechanical = any(
            r["first_step"][leg]["target_delta_deg"] == 0 and
            (r["first_step"][leg]["actual_peak_abs_deg"] > r["rear"][leg]["actual_deg"]["threshold"]
             or r["first_step"][leg]["load_peak_abs_N"] > r["rear"][leg]["load_N"]["threshold"])
            for leg in ("RL", "RR"))
        active = [label for leg, label in (("RL", "左后"), ("RR", "右后"))
                  if r["rear"][leg]["target_deg"]["onset"] is not None]
        if mechanical:
            lines.append('首个控制步内后腿目标保持相同时，后腿实际角或轮载已出现可辨差值，支持力学传递在这段时间内参与了响应。')
        elif any(item["actual_peak_abs_deg"] or item["load_peak_abs_N"] for item in r["first_step"].values()):
            lines.append('首个控制步内已记录到微小的实际角或轮载差值，幅度均低于判读下限。该时段的后腿目标仍相同，'
                         '因此这些非零差值体现了力学传递。')
        else:
            lines.append('首个控制步内，两条后腿的实际角与轮载均和对照组相同。')
        if active:
            lines.append(f'随后{"、".join(active)}小腿的策略目标也发生了可辨变化，说明这次干预引起了冻结策略的闭环反馈。')
        else:
            lines.append('在比较窗口内，两条后小腿的策略目标均未持续越过设定阈值。')
        lines.extend(["", f'[查看该地形的角度与轮载曲线]({terrain}_response.png)'])
    lines.extend(["", "## 解释范围", "",
                  "一次短时修正检验的是该行驶状态附近的因果响应。相同时间戳上的物理子步终点也是下一次策略观测可能采样的时刻。"
                  "首次越阈时间受采样率和阈值影响，不能单靠毫秒级先后划分整个恢复过程的贡献比例。"
                  "本试验保持训练权重不变，也只修正了右前大腿目标，因此不能单独确定某个奖励项的作用，或将观察到的左右偏置推广到其他状态和训练种子。"])
    (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Folder with per-terrain baseline/sham/intervention captures")
    parser.add_argument("--terrains", nargs="+", choices=["platform_100cm", "flat"])
    args = parser.parse_args()
    terrains = args.terrains or [name for name in ("platform_100cm", "flat") if (args.directory / name).is_dir()]
    if not terrains:
        parser.error("No platform_100cm or flat captures in the supplied directory")
    pairs = []
    results = {terrain: comparison(args.directory, terrain, pairs) for terrain in terrains}
    with (args.directory / "paired_response.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=pairs[0])
        writer.writeheader()
        writer.writerows(pairs)
    (args.directory / "response_metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False)
                                                           + "\n", encoding="utf-8")
    write_report(args.directory, results)
    print(args.directory / "report.md")


if __name__ == "__main__":
    main()
