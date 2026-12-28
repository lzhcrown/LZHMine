"""Run G7 in its own PhysX process and exchange one fixed set of rollout buffers."""

from contextlib import suppress
from types import SimpleNamespace
import traceback
import weakref

# Spawn imports this module before unpickling the environment and torch tensors.
from isaacgym import gymapi
import torch
import torch.multiprocessing as mp


def _buffers(cfg, device):
    n = cfg.env.num_envs
    privileged = cfg.env.num_privileged_obs

    def vector(dtype):
        return torch.empty(n, device=device, dtype=dtype)

    # torch.multiprocessing shares these CPU storages or CUDA IPC handles once,
    # at spawn. The parent owns them until the child has exited.
    return SimpleNamespace(
        actions=torch.empty(n, cfg.env.num_actions, device=device),
        obs=torch.empty(n, cfg.env.num_observations, device=device),
        privileged=torch.empty(n, privileged, device=device),
        rewards=vector(torch.float32),
        dones=vector(torch.long),
        time_outs=vector(torch.bool),
        lengths=torch.zeros(n, device=device, dtype=torch.long),
        terminal=torch.empty(n, privileged, device=device),
        outcomes=dict(env_ids=vector(torch.long), group=vector(torch.long), terrain=vector(torch.long),
                      success=vector(torch.bool), recovered=vector(torch.bool), time_s=vector(torch.float32)),
        # G7 logs one value per reward and the mean terrain level.
        episode=torch.empty(len(vars(cfg.rewards.scales)) + 1, device=device),
    )


def _step(env, buf):
    obs, privileged, rewards, dones, infos, ids, terminal = env.step(buf.actions)
    buf.obs.copy_(obs)
    buf.privileged.copy_(privileged)
    buf.rewards.copy_(rewards)
    buf.dones.copy_(dones)
    buf.time_outs.copy_(env.time_out_buf)
    count = ids.numel()
    if not count:
        return 0, ()
    buf.terminal[:count].copy_(terminal)
    for key, value in infos["recovery_outcomes"].items():
        buf.outcomes[key][:count].copy_(value)
    episode = infos["episode"]
    buf.episode[:len(episode)].copy_(torch.stack(tuple(episode.values())))
    return count, tuple(episode)


def _run(pipe, cfg, sim_params, physics_engine, sim_device, buf, actions_ready):
    env = None
    try:
        from legged_gym.envs.nezha.recovery_env import NezhaRecoveryEnv
        from legged_gym.utils.helpers import set_seed

        if buf.actions.is_cuda:
            torch.cuda.set_device(buf.actions.device)
        set_seed(cfg.seed)
        env = NezhaRecoveryEnv(cfg, sim_params, physics_engine, sim_device, headless=True)
        pipe.send(("ready", (env.dt, list(env.dof_names), cfg.recovery.leg_limits)))
        with torch.inference_mode():
            while True:
                try:
                    command, payload = pipe.recv()
                except EOFError:
                    break  # The parent exited.
                if command == "close":
                    break
                if actions_ready is not None:
                    # The parent has submitted all reads of the previous batch
                    # and the write of this step's actions on its current stream.
                    actions_ready.wait()
                if command == "reset":
                    env.common_step_counter, cfg.recovery.steps_per_iteration = payload
                    obs, privileged = env.reset()
                    buf.obs.copy_(obs)
                    buf.privileged.copy_(privileged)
                    result = None
                elif command == "step":
                    result = _step(env, buf)
                else:
                    raise ValueError("Unknown G13 recovery command {!r}".format(command))
                buf.lengths.copy_(env.episode_length_buf)
                if buf.actions.is_cuda:
                    # The parent runs its own scene concurrently. Send completion
                    # only after all writes to its IPC buffers have finished.
                    torch.cuda.current_stream().synchronize()
                pipe.send((command, result))
    except BaseException:
        with suppress(OSError):
            pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()
        if env is not None:
            env.gym.destroy_sim(env.sim)


def _shutdown(process, pipe, buffers, actions_ready):
    # Keep buffers and the producer event alive through join, including on GC.
    with suppress(OSError):
        pipe.send(("close", None))
    process.join(timeout=5)
    if process.is_alive():
        process.terminate()
        process.join(timeout=2)
    if process.is_alive():
        process.kill()
        process.join()
    pipe.close()
    process.close()


class RecoveryWorker:
    """Single outstanding step. Consume returned views before the next request."""

    def __init__(self, cfg, sim_params, physics_engine, sim_device):
        if physics_engine != gymapi.SIM_PHYSX:
            raise ValueError("G13 recovery requires PhysX")
        self.device = sim_device if sim_params.use_gpu_pipeline and sim_device.startswith("cuda") else "cpu"
        self._cfg = cfg
        self._buf = _buffers(cfg, self.device)
        self.episode_length_buf = self._buf.lengths
        self._actions_ready = None
        if self._buf.actions.is_cuda:
            with torch.cuda.device(self.device):
                self._actions_ready = torch.cuda.Event(interprocess=True)
                self._actions_ready.record()
        ctx = mp.get_context("spawn")
        self._pipe, child_pipe = ctx.Pipe()
        # Gym Preview 4 provides a pickle implementation on SimParams itself,
        # including nested PhysX options, but not on PhysXParams separately.
        self._process = ctx.Process(
            name="G13-recovery", target=_run, daemon=True,
            args=(child_pipe, cfg, sim_params, physics_engine, sim_device, self._buf, self._actions_ready),
        )
        try:
            self._process.start()
        except BaseException:
            self._pipe.close()
            raise
        finally:
            child_pipe.close()
        self._finalize = weakref.finalize(
            self, _shutdown, self._process, self._pipe, self._buf, self._actions_ready,
        )
        self._pending = "ready"
        self.dt, self.dof_names, cfg.recovery.leg_limits = self._receive("ready")

    def _send(self, command, payload=None):
        if not self._finalize.alive or self._pending is not None:
            raise RuntimeError("G13 recovery worker is closed or already busy")
        if self._actions_ready is not None:
            self._actions_ready.record(torch.cuda.current_stream(self.device))
        try:
            self._pipe.send((command, payload))
        except OSError as exc:
            self.close()
            raise RuntimeError("G13 recovery worker disconnected during " + command) from exc
        self._pending = command

    def _receive(self, expected):
        if not self._finalize.alive or self._pending != expected:
            raise RuntimeError("No pending G13 recovery " + expected)
        try:
            if not self._pipe.poll(300 if expected == "ready" else 60):
                raise TimeoutError("G13 recovery timed out during " + expected)
            command, payload = self._pipe.recv()
            if command == "error":
                raise RuntimeError("G13 recovery failed during {}\n{}".format(expected, payload))
            if command != expected:
                raise RuntimeError("Unexpected G13 recovery reply " + command)
        except TimeoutError:
            self.close()
            raise
        except (EOFError, OSError) as exc:
            self._process.join(timeout=1)
            code = self._process.exitcode
            self.close()
            raise RuntimeError("G13 recovery disconnected during {} (exit code {})".format(expected, code)) from exc
        except BaseException:
            self.close()
            raise
        self._pending = None
        return payload

    def reset(self, common_step_counter):
        self._send("reset", (int(common_step_counter), self._cfg.recovery.steps_per_iteration))
        self._receive("reset")
        return self._buf.obs, self._buf.privileged

    def step_async(self, actions12):
        if self._pending is not None:
            raise RuntimeError("Wait for the previous recovery step before submitting actions")
        if actions12.shape != self._buf.actions.shape:
            raise ValueError("Expected recovery actions shaped {}".format(tuple(self._buf.actions.shape)))
        self._buf.actions.copy_(actions12.detach())
        self._send("step")

    def step_wait(self):
        count, names = self._receive("step")
        buf = self._buf
        infos = {"time_outs": buf.time_outs}
        ids = buf.outcomes["env_ids"][:count]
        if count:
            # The runner retains these metrics until the end of the rollout.
            infos["recovery_outcomes"] = {k: v[:count].clone() for k, v in buf.outcomes.items()}
            infos["episode"] = dict(zip(names, buf.episode[:len(names)].clone().unbind()))
        return buf.obs, buf.privileged, buf.rewards, buf.dones, infos, ids, buf.terminal[:count]

    def close(self):
        self._finalize()
