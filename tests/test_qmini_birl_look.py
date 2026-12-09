import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    import train_qmini_birl_look as look
    from train_qmini_birl import JOINT_NAMES


class QMiniBirlLookTest(unittest.TestCase):
    def test_imu_acceleration_uses_local_velocity_difference(self):
        data = SimpleNamespace(
            body_link_quat_w=torch.tensor([[[2 ** -0.5, 0., 0., 2 ** -0.5]]]),
            body_link_ang_vel_w=torch.zeros(1, 1, 3),
            body_com_lin_vel_w=torch.zeros(1, 1, 3),
            joint_pos=torch.zeros(1, 10),
            joint_vel=torch.zeros(1, 10),
        )
        robot = SimpleNamespace(body_names=["imu_in_torso"], joint_names=JOINT_NAMES, data=data)
        env = SimpleNamespace(
            scene={"robot": robot}, num_envs=1, device="cpu", physics_dt=0.001, _sim_step_counter=2,
        )
        history = look.BirlImuHistory(None, env)
        history(env)
        data.body_com_lin_vel_w[0, 0, 1] = 0.001
        history(env)
        torch.testing.assert_close(history.sample_acceleration(1), torch.tensor([[1., 0., 9.8]]))
        history.reset()
        data.body_com_lin_vel_w.fill_(10.)
        history(env)
        torch.testing.assert_close(history.sample_acceleration(1), torch.tensor([[0., 0., 9.8]]))

    def test_look_keeps_walking_physics_and_halves_push(self):
        walking = look.make_birl_env_cfg(64, 42)
        gesture = look.make_env_cfg(64, 42, no_push=False)
        self.assertIs(walking.scene.entities["robot"].spec_fn, gesture.scene.entities["robot"].spec_fn)
        self.assertEqual(walking.sim.mujoco.timestep, gesture.sim.mujoco.timestep)
        self.assertEqual(walking.decimation, gesture.decimation)
        walk_push = walking.events["push"]
        look_push = gesture.events["push"]
        self.assertIs(walk_push.func, look_push.func)
        self.assertEqual(walk_push.interval_range_s, look_push.interval_range_s)
        self.assertEqual(walk_push.is_global_time, look_push.is_global_time)
        self.assertEqual(look_push.params["amplitude_scale"], 0.5)
        self.assertEqual(gesture.scene.terrain.terrain_type, "generator")

    def test_no_push_removes_only_the_interval_event(self):
        with_push = look.make_env_cfg(64, 42, no_push=False)
        without_push = look.make_env_cfg(64, 42, no_push=True)
        self.assertEqual(without_push.events.keys(), with_push.events.keys() - {"push"})
        self.assertEqual(without_push.rewards, with_push.rewards)
        self.assertEqual(without_push.commands, with_push.commands)

    def test_command_holds_intermediate_targets_and_slews_to_zero(self):
        cfg = look.make_env_cfg(64, 42).commands["twist"]
        commands = torch.tensor([[0., 0.5 * look.PITCH_LIMIT, 0.3 * look.YAW_LIMIT]])
        term = object.__new__(look.mdp.QMiniLookCommand)
        term.cfg = cfg
        term._env = type("Env", (), {"step_dt": 0.015})()
        term._command = torch.zeros_like(commands)
        term.target = commands.clone()
        term._update_command()
        self.assertGreater(term.command[0, 1].item(), 0.)
        self.assertLess(term.command[0, 1].item(), commands[0, 1].item())
        for _ in range(40):
            term._update_command()
        torch.testing.assert_close(term.command, commands)
        term.target.zero_()
        term._update_command()
        self.assertGreater(term.command[0, 1].item(), 0.)
        self.assertLess(term.command[0, 1].item(), commands[0, 1].item())
        for _ in range(40):
            term._update_command()
        torch.testing.assert_close(term.command, torch.zeros_like(commands))
