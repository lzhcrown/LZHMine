from types import SimpleNamespace

from rsl_rl.runners.on_policy_runner_cts import MoECTSOnPolicyRunner
from rsl_rl.utils.cts_checkpoint import load_cts_checkpoint
from test_cts_runner import FakeVectorEnv, runner_config


class DreamwaqCommandEnv(FakeVectorEnv):
    def __init__(self):
        super().__init__()
        self.cfg = SimpleNamespace(commands=SimpleNamespace(
            curriculum_profile="dreamwaq_cts", curriculum=True))
        self.command_ranges = {"lin_vel_x": [-1.0, 1.0]}

    def reset(self):
        self.range_at_reset = self.command_ranges["lin_vel_x"].copy()
        return super().reset()


def test_dreamwaq_command_curriculum_restored_before_first_command(tmp_path):
    runner = MoECTSOnPolicyRunner(DreamwaqCommandEnv(), runner_config())
    runner.env.command_ranges["lin_vel_x"] = [-1.5, 2.5]
    path = tmp_path / "dreamwaq.pt"
    runner.save(path)
    assert load_cts_checkpoint(path)["command_curriculum_state"] == {
        "profile": "dreamwaq_cts", "ranges": {"lin_vel_x": [-1.5, 2.5]}}

    resumed = MoECTSOnPolicyRunner(DreamwaqCommandEnv(), runner_config())
    resumed.load(path)
    assert resumed.env.range_at_reset == [-1.5, 2.5]


def test_dreamwaq_ignores_other_profiles_and_disabled_curriculum(tmp_path):
    runner = MoECTSOnPolicyRunner(DreamwaqCommandEnv(), runner_config())
    path = tmp_path / "disabled.pt"
    runner._restore_training_progress({
        "iter": 10, "command_curriculum_state": {
            "profile": "nezha_reward", "ranges": {"lin_vel_x": [-2.5, 2.5]}}})
    assert runner.env.range_at_reset == [-1.0, 1.0]
    runner.env.cfg.commands.curriculum = False
    runner.save(path)
    assert "command_curriculum_state" not in load_cts_checkpoint(path)


def test_w1w2_restore_keeps_configured_clearance_and_restores_speed_progress():
    env = DreamwaqCommandEnv()
    env.cfg.commands.curriculum_profile = "w1w2_stair_course"
    env.command_ranges["range_height"] = [.52, .52]
    runner = MoECTSOnPolicyRunner(env, runner_config())
    runner._restore_training_progress({
        "iter": 10, "command_curriculum_state": {"profile": "w1w2_stair_course",
        "ranges": {"range_height": [.40, .62], "lin_vel_x": [-1.5, 2.5]}}})
    assert env.command_ranges["range_height"] == [.52, .52]
    assert env.range_at_reset == [-1.5, 2.5]
