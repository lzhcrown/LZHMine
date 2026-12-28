"""Play the recovery student in its training environment and score complete attempts."""

import csv
from contextlib import nullcontext
from itertools import count
from pathlib import Path

import torch
from rsl_rl.utils.recovery_observations import LEG_INDICES


TAKEOVER_GROUPS = {-1: "nonfallen", 0: "left", 1: "right", 2: "back", 3: "prone"}


def configure_recovery_play(cfg, args):
    if args.terrain not in ("mixed", "flat", "plane", "stairs", "slope") or any(getattr(args, option, None) is not None for option in
            ("platform_shape", "platform_height", "platform_width", "platform_trace",
             "stair_level", "stair_direction", "joint_angles_csv")):
        raise ValueError("Use --terrain mixed, flat, stairs or slope with --recovery_pose for recovery")
    if any((args.command_x, args.command_y, args.command_yaw)):
        raise ValueError("Recovery requires zero velocity commands")
    if args.recovery_episodes is not None and args.recovery_episodes < 1:
        raise ValueError("--recovery_episodes must be positive")
    cfg.recovery.terrain_kind = "flat" if args.terrain == "plane" else args.terrain
    if args.recovery_pose is not None:
        cfg.recovery.initial_pose = args.recovery_pose


def play_recovery(env, policy, args):
    observations = env.get_observations()
    active = (observations.new_ones(env.num_envs, dtype=torch.bool)
              if getattr(policy, "recovery_conditioned", False) else None)
    limit = args.recovery_episodes
    if limit is None and args.play_steps is None and args.headless:
        limit = 1
    episode_counts = [0] * env.num_envs
    attempts = {name: 0 for name in TAKEOVER_GROUPS.values()}
    successes = dict.fromkeys(attempts, 0)
    time_sum = 0.
    recovered_count = 0
    csv_path = Path(args.recovery_csv).expanduser() if args.recovery_csv else None
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
    with (csv_path.open("x", newline="") if csv_path else nullcontext()) as stream, torch.inference_mode():
        writer = csv.writer(stream) if stream is not None else None
        if writer is not None:
            writer.writerow(("env_id", "episode", "release_pose", "takeover_pose", "success", "time_from_takeover_s",
                             "terrain", "recovered"))
        for step in count(1):
            if active is None:
                actions = policy.act_inference(observations)
            else:
                actions = policy.act_inference(observations, recovery_active=active)[:, LEG_INDICES]
            result = env.step(actions)
            observations = result[0]
            outcomes = result[4].get("recovery_outcomes")
            if outcomes is not None:
                for env_id, group, success, time_s, terrain_id, recovered in zip(*(
                        outcomes[key].tolist() for key in ("env_ids", "group", "success", "time_s", "terrain", "recovered"))):
                    if limit is not None and episode_counts[env_id] >= limit:
                        continue
                    episode_counts[env_id] += 1
                    name = TAKEOVER_GROUPS[group]
                    recovered_count += int(recovered)
                    terrain = env.terrain.column_types[terrain_id]
                    confirmed = group >= 0 and bool(success)
                    attempts[name] += 1
                    successes[name] += int(confirmed)
                    if confirmed:
                        time_sum += time_s
                    if writer is not None:
                        writer.writerow((env_id, episode_counts[env_id], env.cfg.recovery.initial_pose, name,
                                         int(confirmed), time_s if confirmed else "", terrain, int(recovered)))
                    if env.num_envs == 1 and not args.headless:
                        print(f"takeover={name} | stable recovery={confirmed} | time={time_s:.2f}s", flush=True)
            if limit is not None and min(episode_counts) >= limit:
                break
            if args.play_steps is not None and step >= args.play_steps:
                break
    eligible = sum(attempts.values()) - attempts["nonfallen"]
    total_success = sum(successes.values())
    rate = f"{total_success / eligible:.1%}" if eligible else "n/a"
    latency = f"{time_sum / total_success:.2f}s" if total_success else "n/a"
    print(f"Recovery | recovered={recovered_count}/{sum(episode_counts)} | nonfallen={attempts['nonfallen']} | "
          f"success/fallen={total_success}/{eligible} ({rate}) | mean time to confirmed stand={latency}")
    for name in ("left", "right", "back", "prone"):
        print(f"  {name}: {successes[name]}/{attempts[name]}")
    if limit is not None and min(episode_counts) < limit:
        print(f"Playback step limit reached before all {limit} episodes per environment were completed.")
