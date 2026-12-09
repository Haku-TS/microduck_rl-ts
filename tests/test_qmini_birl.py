import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    import train_qmini_birl as walk
    from train_qmini_birl import JOINT_NAMES


class QMiniBirlTest(unittest.TestCase):
    def test_retained_walking_config(self):
        cfg = walk.make_env_cfg(64, 42)
        self.assertEqual(cfg.sim.mujoco.timestep, 0.001)
        self.assertEqual(cfg.decimation, 15)
        self.assertEqual(cfg.scene.terrain.terrain_type, "generator")
        self.assertEqual(cfg.events["reset_joints"].params["position_range"], (-0.1, 0.1))
        self.assertEqual(cfg.events["reset_joints"].params["velocity_range"], (-0.5, 0.5))
        self.assertEqual(cfg.events["push"].interval_range_s, (3., 3.))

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
        history = walk.BirlImuHistory(None, env)
        history(env)
        data.body_com_lin_vel_w[0, 0, 1] = 0.001
        history(env)
        torch.testing.assert_close(history.sample_acceleration(1), torch.tensor([[1., 0., 9.8]]))
        history.reset()
        data.body_com_lin_vel_w.fill_(10.)
        history(env)
        torch.testing.assert_close(history.sample_acceleration(1), torch.tensor([[0., 0., 9.8]]))
