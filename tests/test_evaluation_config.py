"""Checkpoint selection and fixed protocol isolation for all CTS ablations."""
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile

import pytest

from experiments.common import inference_experiment_config
from experiments.registry import (EXPERIMENT_KEYS, G12_V13_ABLATION_KEYS, RECOVERY_EXPERIMENT_KEYS,
                                  get_experiment, validate_experiment_revision)
from legged_gym.evaluation.config import parse_args, resolve_checkpoint, configure_evaluation, protocol_dict, selected_groups


def test_upload_and_training_run_paths_are_selected_without_crossing_groups():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for index, group in enumerate(EXPERIMENT_KEYS):
            experiment_name = Path(get_experiment(group).RUNNER['experiment_name'])
            folder = root / experiment_name.name if index % 2 == 0 else root / experiment_name / 'run_a'
            folder.mkdir(parents=True)
            for iteration in (9000, 20000):
                (folder / ('model_%d.pt' % iteration)).touch()
        args = parse_args(['--log-root', str(root), '--checkpoint', '-1'])
        for group in EXPERIMENT_KEYS:
            path = resolve_checkpoint(args, group)
            assert path.name == 'model_20000.pt'
            assert Path(get_experiment(group).RUNNER['experiment_name']).name in path.parts
        extra = root / EXPERIMENT_KEYS[0] / 'run_b'
        extra.mkdir()
        (extra / 'model_20000.pt').touch()
        with pytest.raises(ValueError, match='Ambiguous'):
            resolve_checkpoint(args, EXPERIMENT_KEYS[0])


@pytest.mark.parametrize(('group', 'iteration'), [
    ('g12_v1', 20000),
    ('g12_v2', 23000), ('g12_v3', 20000), ('g12_v6', 23000), ('g12_v7', 20000), ('g12_v8', 20000),
    ('g12_v9', 20000), ('g12_v10', 20000), ('g12_v11', 20000), ('g12_v12', 20000),
    ('g12_v13', 20000),
    *((key, 20000) for key in G12_V13_ABLATION_KEYS),
])
def test_g12_w1w2_preview_finds_the_uploaded_checkpoint(tmp_path, group, iteration):
    path = tmp_path / group / f'model_{iteration}.pt'
    path.parent.mkdir()
    path.touch()
    args = parse_args(['--group', group, '--log-root', str(tmp_path), '--checkpoint', str(iteration),
                       '--terrain-types', 'stairs_convex_35cm,platform_100cm', '--viewer', '--no-record'])
    assert resolve_checkpoint(args, args.group) == path


def test_v11_previous_platform_weights_are_replayable_but_not_resumed_as_new():
    group = get_experiment('g12_v11')
    runner = dict(group.RUNNER, experiment_revision='v4_dog27_ordinary')
    checkpoint = {'train_config': {'runner': runner}}
    assert inference_experiment_config(group.KEY, checkpoint) == (group.TASK_NAME, group.POLICY)
    with pytest.raises(ValueError, match='earlier revision'):
        validate_experiment_revision(group.KEY, checkpoint)


@pytest.mark.parametrize('revision', ['legbot_terrain_tasks', 'legbot_v3_speed_curriculum'])
def test_v9_inference_recovers_legbot_critic_without_changing_dog27_policy(revision):
    v9, v11 = get_experiment('g12_v9'), get_experiment('g12_v11')
    assert v9.POLICY == v11.POLICY
    checkpoint = {'train_config': {'runner': dict(v9.RUNNER)}}
    assert inference_experiment_config(v9.KEY, checkpoint) == (v9.TASK_NAME, v9.POLICY)
    checkpoint['train_config']['runner']['experiment_revision'] = revision
    assert inference_experiment_config(v9.KEY, checkpoint) == (v9.TASK_NAME, dict(v9.POLICY, critic_task_count=3))
    assert v9.POLICY['critic_task_count'] == 2
    with pytest.raises(ValueError, match='earlier revision'):
        validate_experiment_revision(v9.KEY, checkpoint)
    with pytest.raises(ValueError, match='checkpoint from'):
        inference_experiment_config(v11.KEY, checkpoint)
    checkpoint['train_config']['runner']['experiment_revision'] = v11.REVISION
    with pytest.raises(ValueError, match='earlier revision'):
        inference_experiment_config(v9.KEY, checkpoint)


@pytest.mark.parametrize(('revision', 'value_heads'), [
    ('w1w2_platform', 2), ('v5_thigh_calf_smoothness_wheel_0p02', 2),
    ('v6_turn_orientation_maneuver_ang_vel_xy', 2), ('v1_genesis_maneuver_gait', 2),
    ('v8_genesis_maneuver', 3), ('v8_genesis_nezha', 3), ('v8_genesis_nezha_raw', 3),
    ('v8_genesis_nezha_raw_reserved', 3),
])
def test_evaluation_accepts_the_previous_g12_v2_revision_only_for_its_own_group(revision, value_heads):
    runner = {'experiment_key': 'g12_v2', 'experiment_revision': revision}
    checkpoint = {'train_config': {'runner': runner}}
    with pytest.raises(ValueError, match='earlier revision'):
        validate_experiment_revision('g12_v2', checkpoint)
    validate_experiment_revision('g12_v2', checkpoint, allow_archived=True)
    group = get_experiment('g12_v2')
    task, archived_policy = inference_experiment_config('g12_v2', checkpoint)
    assert task == group.TASK_NAME
    assert archived_policy == dict(group.POLICY, critic_task_count=value_heads)
    assert group.POLICY['critic_task_count'] == 2
    for other_group in ('g12_v1', 'g12_v3', 'g12_v6', 'g12_v8', 'g12_v12'):
        with pytest.raises(ValueError):
            validate_experiment_revision(other_group, checkpoint, allow_archived=True)
    runner['experiment_revision'] = 'unknown'
    with pytest.raises(ValueError):
        validate_experiment_revision('g12_v2', checkpoint, allow_archived=True)


def test_v7_evaluation_uses_the_critic_layout_from_the_saved_revision():
    group = get_experiment('g12_v7')
    runner = {'experiment_key': group.KEY, 'experiment_revision': 'v6_maneuver_tilt_high_freq'}
    checkpoint = {'train_config': {'runner': runner}}
    task, archived = inference_experiment_config(group.KEY, checkpoint)
    assert task == group.TASK_NAME
    assert archived == dict(group.POLICY, critic_task_count=2)
    assert group.POLICY['critic_task_count'] == 3
    with pytest.raises(ValueError, match='earlier revision'):
        validate_experiment_revision(group.KEY, checkpoint)
    with pytest.raises(ValueError, match='checkpoint from'):
        inference_experiment_config('g12_v8', checkpoint)
    runner['experiment_revision'] = 'v8_reserved_maneuvers'
    validate_experiment_revision(group.KEY, checkpoint)
    assert inference_experiment_config(group.KEY, checkpoint) == (group.TASK_NAME, group.POLICY)
    runner['experiment_revision'] = 'three_task_maneuver_thresholds_0p10'
    with pytest.raises(ValueError, match='earlier revision'):
        inference_experiment_config(group.KEY, checkpoint)


def test_evaluation_overrides_do_not_mutate_training_snapshot():
    cfg = NS(env=NS(), noise=NS(add_noise=True), init_state=NS(rand_init_dof=True),
        domain_rand=NS(randomize_motor_strength=True, delay=True),
        commands=NS(curriculum=True, heading_command=True, curriculum_profile='legbot_wf', ranges=NS()),
        terrain=NS(generator_profile='legbot_wf', curriculum=True), sim=NS(physx=NS()))
    args = parse_args(['--envs-per-terrain', '2', '--speed', '-1'])
    result = configure_evaluation(cfg, args, 'g12_v12', Path('/tmp/model_20000.pt'))
    assert result.env.num_envs == 20
    assert result.evaluation.episodes_per_env == 250
    assert result.evaluation.command_vx == -1.
    assert result.commands.curriculum_profile == 'evaluation'
    assert result.terrain.generator_profile == 'evaluation'
    assert result.terrain.slope_angle_deg == 20.
    assert result.terrain.slope_length_m == 6.5
    assert result.terrain.slope_width_m == 5.6
    assert not result.domain_rand.randomize_torque_scale
    assert not result.domain_rand.randomize_motor_strength
    assert not result.domain_rand.delay
    assert cfg.domain_rand.randomize_motor_strength and cfg.domain_rand.delay
    assert cfg.terrain.curriculum and cfg.commands.curriculum
    assert not hasattr(cfg.domain_rand, 'randomize_torque_scale')


@pytest.mark.parametrize('arguments', [
    ['--speed', 'nan'], ['--speed', '0'], ['--max-seconds', 'inf'], ['--max-seconds', '30.01'],
    ['--envs-per-terrain', '0'], ['--spawn-xy-jitter', '.06'],
    ['--terrain-types', 'flat,flat'], ['--group', 'all', '--checkpoint-path', '/tmp/model.pt'],
    ['--group', 'g12_v12', '--skill-id', '0'],
    ['--episodes-per-terrain', '0'], ['--episodes-per-terrain', '-500'],
    ['--episodes-per-env', '0'], ['--episodes-per-env', '-1'],
    ['--envs-per-terrain', '16', '--episodes-per-terrain', '500'],
    ['--episodes-per-terrain', '500', '--episodes-per-env', '25'],
    ['--metric-successes-per-terrain', '-1'],
    ['--group', 'all', '--expert-weights-only', '--no-record'],
    ['--group', 'g7_v3', '--expert-weights-only'],
    ['--group', 'g12_v12', '--expert-weights-only', '--no-record'],
])
def test_invalid_protocol_rejected(arguments):
    with pytest.raises(SystemExit):
        parse_args(arguments)


def test_preview_defaults_and_rejects_output_destination():
    args = parse_args(['--no-record', '--viewer'])
    assert args.envs_per_terrain == 1
    assert args.episodes_per_env is None and args.episodes_per_terrain is None
    assert protocol_dict(args)['total_attempts'] is None
    assert args.max_seconds == 30.
    headless = parse_args(['--no-record'])
    assert headless.episodes_per_env == headless.episodes_per_terrain == 1
    assert len(args.terrain_types) == 10
    assert 'platform_45cm' in args.terrain_types
    assert all(f'platform_{cm}cm' not in args.terrain_types for cm in range(50, 111, 5))
    assert args.output_dir is None
    assert protocol_dict(args)['write_files'] is False
    assert protocol_dict(args)['terrain_roi_size_xy_m']['slope'] == [6.5, 5.6]
    with pytest.raises(SystemExit):
        parse_args(['--no-record', '--output-dir', '/tmp/not-a-capture'])


def test_joint_angle_csv_previews_and_batch_destinations(tmp_path):
    from legged_gym.scripts.evaluate_nezha_moe_cts import child_command
    path = tmp_path / 'leg_angles.csv'
    args = parse_args(['--group', 'all', '--joint-angles-csv', str(path), '--no-record'])
    assert protocol_dict(args)['write_files'] and args.output_dir is None
    group = 'g12_v12'
    for sweep, name in ((1, 'leg_angles_g12_v12.csv'), (2, 'leg_angles_g12_v12_2.csv')):
        child = child_command(args, group, Path('model_20000.pt'), sweep=sweep)
        assert parse_args(child[2:]).joint_angles_csv == tmp_path / name
    single = parse_args(['--group', group, '--joint-angles-csv', str(path)])
    assert parse_args(child_command(single, group, Path('model_20000.pt'), tmp_path / 'run')[2:]).joint_angles_csv == path


def test_joint_angle_csv_cannot_replace_the_final_summary(tmp_path, monkeypatch):
    from legged_gym.scripts import evaluate_nezha_moe_cts as entry
    monkeypatch.setattr(entry, 'resolve_checkpoint', lambda *args: Path('model_20000.pt'))
    output = tmp_path / 'capture'
    with pytest.raises(ValueError, match='joint angle CSV path'):
        entry.main(['--group', 'g12_v1', '--output-dir', str(output),
                    '--joint-angles-csv', str(output / 'summary.csv')])
    assert not output.exists()


@pytest.mark.parametrize('group', ['g7_v2', 'g12_v1'])
def test_stair_and_platform_preview_selection(group):
    terrains = ['stairs_convex_35cm'] + [f'platform_{cm}cm' for cm in range(45, 111, 5)]
    args = parse_args(['--group', group, '--terrain-types', ','.join(terrains),
                       '--viewer', '--no-record'])
    assert protocol_dict(args)['terrain_types'] == terrains


def test_recording_defaults_to_exactly_500_attempts_per_terrain_and_model():
    args = parse_args([])
    protocol = protocol_dict(args)
    assert args.envs_per_terrain == 20
    assert args.episodes_per_env == 25
    assert protocol['episodes_per_terrain'] == 500
    assert protocol['total_attempts'] == 5000
    assert protocol['metric_successes_per_terrain'] == 10
    assert protocol['data_mode'] == 'first_successes_split'
    assert selected_groups(args.group) == ('g12_v12',)


def test_only_explicit_all_selects_all_locomotion_groups():
    assert selected_groups(parse_args(['--checkpoint-path', '/tmp/model.pt']).group) == ('g12_v12',)
    batch = selected_groups(parse_args(['--group', 'all']).group)
    assert set(batch) == set(EXPERIMENT_KEYS) - set(RECOVERY_EXPERIMENT_KEYS)
    assert len(batch) == len(set(batch))
    assert {'g7_v1', 'g7_v2', 'g12_v12', 'g12_v12_single', 'g12_v12_random_dual'} <= set(batch)


@pytest.mark.parametrize('group', ['g12_v13', *G12_V13_ABLATION_KEYS])
def test_v13_expert_capture_needs_both_deployed_gates(group):
    assert parse_args(['--group', group]).group == group
    args = ['--group', group, '--expert-weights-only']
    if group in ('g12_v13', 'g12_v13_student_actor_moe'):
        assert parse_args(args).expert_weights_only
    else:
        with pytest.raises(SystemExit):
            parse_args(args)


def test_default_expert_only_command_round_trip():
    from legged_gym.scripts.evaluate_nezha_moe_cts import child_command
    args = parse_args(['--expert-weights-only'])
    child = parse_args(child_command(args, 'g12_v12', Path('/tmp/model_20000.pt'), Path('/tmp/gates'))[2:])
    assert protocol_dict(args) == protocol_dict(child)
    assert protocol_dict(args)['data_mode'] == 'expert_weights_only'


@pytest.mark.parametrize('slots', [1, 10, 20, 25])
def test_terrain_total_and_batch_child_command_preserve_exact_quota(slots):
    from legged_gym.scripts.evaluate_nezha_moe_cts import child_command
    args = parse_args(['--terrain-types', 'flat,slope', '--envs-per-terrain', str(slots),
                       '--episodes-per-terrain', '500', '--metric-successes-per-terrain', '7'])
    child = parse_args(child_command(args, 'g12_v12', Path('/tmp/model_20000.pt'),
                                    Path('/tmp/formal-capture'))[2:])
    for resolved in (args, child):
        assert resolved.envs_per_terrain * resolved.episodes_per_env == 500
        assert protocol_dict(resolved)['total_attempts'] == 1000
        assert resolved.metric_successes_per_terrain == 7
    assert protocol_dict(child) == protocol_dict(args)


@pytest.mark.parametrize('mode', [[], ['--no-record', '--viewer']])
def test_explicit_per_slot_quota_remains_available_and_round_trips(mode):
    from legged_gym.scripts.evaluate_nezha_moe_cts import child_command
    args = parse_args(mode + ['--envs-per-terrain', '16', '--episodes-per-env', '3'])
    child = parse_args(child_command(args, 'g12_v12', Path('/tmp/model_20000.pt'),
                                    Path('/tmp/legacy-capture'))[2:])
    assert child.episodes_per_env == 3
    assert child.episodes_per_terrain == 48
    assert protocol_dict(child) == protocol_dict(args)


def test_preview_single_and_batch_never_create_capture_files(tmp_path, monkeypatch):
    from legged_gym.scripts import evaluate_nezha_moe_cts as entry
    from unittest.mock import Mock
    monkeypatch.setattr(entry, 'REPO_ROOT', tmp_path)
    monkeypatch.setattr(entry, 'resolve_checkpoint', lambda args, group: tmp_path / group / 'model_20000.pt')
    single = Mock(return_value=0)
    monkeypatch.setattr(entry, 'evaluate_one', single)
    assert entry.main(['--group', 'g12_v12', '--no-record', '--viewer']) == 0
    assert single.call_args.args[-1] is None
    child = Mock(return_value=NS(returncode=0))
    monkeypatch.setattr(entry.subprocess, 'run', child)
    assert entry.main(['--group', 'all', '--no-record', '--viewer', '--episodes-per-env', '2']) == 0
    groups = selected_groups('all')
    assert child.call_count == len(groups)
    for call in child.call_args_list:
        command = call.args[0]
        assert '--no-record' in command and '--viewer' in command
        assert '--output-dir' not in command
    assert list(tmp_path.iterdir()) == []

    # With no explicit count, visit every group before restarting the first.
    child.reset_mock()
    child.side_effect = [NS(returncode=0)] * len(groups) + [NS(returncode=130)]
    assert entry.main(['--group', 'all', '--no-record', '--viewer']) == 130
    children = [parse_args(call.args[0][2:]) for call in child.call_args_list]
    assert [args.group for args in children] == [*groups, groups[0]]
    assert all(args.episodes_per_env == 1 for args in children)
