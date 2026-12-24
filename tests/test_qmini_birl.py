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


class QMiniLookTest(unittest.TestCase):
    def test_all_initial_poses_match_ideal_and_point_forward(self):
        import numpy as np
        import mujoco
        with patch.object(sys, "path", [str(Path(walk.__file__).parent), *sys.path]):
            import train_qmini_birl_look as look
        poses, soles = look.initial_pose_bank()
        model = look.rubber_spec().compile()
        data = mujoco.MjData(model)
        self.assertEqual(poses.shape, (156, 17))
        np.testing.assert_allclose(soles[:, :, 2].min(1), 0., atol=1e-8)
        self.assertLess(soles[:, :, 2].reshape(-1, 2, 6).min(2).max(), .0005)
        for i, pose in enumerate(poses):
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            left, right = (data.body("ankle_pitch_" + side) for side in "lr")
            np.testing.assert_allclose(left.xpos - right.xpos, [0., .32, 0.], atol=.0002)
            for foot in (left, right):
                np.testing.assert_allclose(foot.xmat.reshape(3, 3)[:, 0], [1., 0., 0.], atol=.0002)
            angles = look.euler(torch.tensor(pose[None, 3:7])).rad2deg()[0]
            np.testing.assert_allclose(angles, [0., (5-i%12)*5, (i//12-6)*2.5], atol=1e-6)
            self.assertTrue(.41 <= data.body("imu_in_torso").xpos[2] <= .44)

    def test_single_transition_and_hold(self):
        with patch.object(sys, "path", [str(Path(walk.__file__).parent), *sys.path]):
            import train_qmini_birl_look as look
        start = torch.tensor([[1., -25/30]]).repeat(5, 1)
        end = torch.tensor([[-1., 1.]]).repeat(5, 1)
        age = torch.tensor([0., .001, .5, 1., 2.]) * look.TRANSITION_SECONDS
        goals = look.transition_goal(start, end, age)
        torch.testing.assert_close(goals[0], start[0])
        torch.testing.assert_close(goals[1], start[1])
        torch.testing.assert_close(goals[2], (start[2] + end[2]) / 2)
        torch.testing.assert_close(goals[3:], end[3:])
        self.assertTrue(torch.all(goals[:, 0].diff() <= 0))
        self.assertTrue(torch.all(goals[:, 1].diff() >= 0))
        self.assertGreater(look.EPISODE_SECONDS, look.TRANSITION_SECONDS)

    def test_explicit_reset_refreshes_all_anchors_before_observations(self):
        from unittest.mock import Mock
        with patch.object(sys, "path", [str(Path(walk.__file__).parent), *sys.path]):
            import train_qmini_birl_look as look
        wrapper = look.LookEnv.__new__(look.LookEnv)
        calls = []
        wrapper.reset_rows = lambda done: calls.append(("anchor", done.tolist()))
        wrapper.refresh_observations = lambda done: calls.append(("observe", done.tolist()))
        wrapper.get_observations = Mock(return_value="fresh")
        wrapper.device = torch.device("cpu")
        wrapper.num_envs = 2
        with patch.object(walk.BirlEnv, "reset", return_value=("old", {})):
            self.assertEqual(wrapper.reset(), ("fresh", {}))
        self.assertEqual(calls, [("anchor", [True, True]), ("observe", [True, True])])

    def test_rubber_feet_are_look_only(self):
        with patch.object(sys, "path", [str(Path(walk.__file__).parent), *sys.path]):
            import train_qmini_birl_look as look
        model = look.make_look_cfg(2, 42).scene.entities["robot"].spec_fn().compile()
        original = walk.birl_robot_spec().compile()
        self.assertEqual(model.ngeom, original.ngeom + 10)
        self.assertAlmostEqual(model.body_mass.sum(), original.body_mass.sum())
        ids = [model.geom(name).id for name in look.PAD_NAMES]
        self.assertEqual(ids, sorted(ids))
        for side in "lr":
            self.assertGreaterEqual(original.geom("foot_collision_" + side).id, 0)
            with self.assertRaises(KeyError):
                model.geom("foot_collision_" + side)
        self.assertLess(look.WEIGHTS["foot_flatness"], 0.)

    def test_pad_tilt_relative_to_ground(self):
        with patch.object(sys, "path", [str(Path(walk.__file__).parent), *sys.path]):
            import train_qmini_birl_look as look
        x = torch.tensor([-1., -1., 0., 0., 1., 1.]) * look.PAD_X
        y = torch.tensor([-1., 1.] * 3) * look.PAD_Y
        slope = x * 0.1 - y * 0.2
        torch.testing.assert_close(look.pad_tilt(slope), torch.tensor([0.1, -0.2]).asin())
        torch.testing.assert_close(look.pad_tilt(slope - slope), torch.zeros(2))

    def test_look_reward_priorities(self):
        with patch.object(sys, "path", [str(Path(walk.__file__).parent), *sys.path]):
            import train_qmini_birl_look as look
        self.assertNotIn("stability", look.WEIGHTS)
        self.assertEqual(len(look.WEIGHTS), 14)
        pose = torch.zeros(3, 10)
        pose[0, 0] = pose[1, 3] = pose[2, 8] = 0.2
        scores = look.pose_tracking(pose, torch.zeros_like(pose))
        self.assertLess(scores[1], scores[0])
        self.assertEqual(scores[1], scores[2])
        rates = torch.eye(3) * 0.3
        moving = look.angular_cost(rates, torch.zeros(3))
        still = look.angular_cost(rates, torch.ones(3))
        self.assertEqual(moving[0], still[0])
        self.assertTrue((moving[1:] < still[1:]).all())

    def test_stance_terrain_is_opt_in(self):
        with patch.object(sys, "path", [str(Path(walk.__file__).parent), *sys.path]):
            import train_qmini_birl_look as look
        for factory, mixed in [(walk.make_env_cfg, False), (look.make_look_cfg, True)]:
            cfg = factory(64, 42)
            self.assertEqual(cfg.scene.terrain.terrain_generator.sub_terrains["q2"].mixed_stance, mixed)
        for name in ("foot_position", "foot_heading", "height_range", "smooth", "body_motion"):
            self.assertLess(look.WEIGHTS[name], 0.)

    def test_look_episode_mix(self):
        with patch.object(sys, "path", [str(Path(walk.__file__).parent), *sys.path]):
            import train_qmini_birl_look as look
        buckets = torch.arange(100)
        with patch.object(torch, "randint", side_effect=[buckets, buckets, buckets % 8]):
            idx, start, end, hold = look.sample_episode(100, "cpu")
        self.assertTrue((end[40:55] == 0).all())
        for rows, axis in [(slice(55, 65), 1), (slice(65, 75), 0)]:
            self.assertTrue((start[rows, axis] == 0).all() and (end[rows, axis] == 0).all())
        self.assertEqual(len(end[75:85].unique(dim=0)), 8)
        self.assertTrue((start[85:95] == 0).all())
        torch.testing.assert_close(hold, buckets >= 95)
        torch.testing.assert_close(start[hold], end[hold])
        torch.testing.assert_close(idx, ((start[:, 0]*6+6)*12 + start[:, 1]*6+5).round().long())
        env = SimpleNamespace(look_hold=hold, step_dt=.015, max_episode_length=534,
                              episode_length_buf=torch.full((100,), 267))
        torch.testing.assert_close(look.look_timeout(env), ~hold)
        env.episode_length_buf.fill_(534)
        self.assertTrue(look.look_timeout(env).all())

    def test_look_rotated_stance(self):
        with patch.object(sys, "path", [str(Path(walk.__file__).parent), *sys.path]):
            import train_qmini_birl_look as look
        yaw = torch.tensor([0., 45., 90., 179., -179.]).deg2rad()
        feet = look.wrap(yaw[:, None] + torch.tensor([4., -4.]).deg2rad())
        for turn in (0., 15., -15.):
            target = torch.full_like(yaw, turn).deg2rad()
            actual = look.relative_yaw(look.wrap(yaw + target), feet)
            torch.testing.assert_close(actual, target)
        left = torch.stack((-yaw.sin(), yaw.cos()), 1) * .16
        xy = torch.stack((left, -left), 1)
        cost, stagger, _, width = look.stance_errors(xy, torch.zeros_like(left), look.foot_heading(feet))
        torch.testing.assert_close(cost, torch.zeros_like(yaw))
        torch.testing.assert_close(stagger, torch.zeros_like(yaw))
        torch.testing.assert_close(width, torch.full_like(yaw, .32))

    def test_foot_heading_costs(self):
        with patch.object(sys, "path", [str(Path(walk.__file__).parent), *sys.path]):
            from train_qmini_birl_look import heading_cost, stance_errors
        angles = torch.deg2rad(torch.tensor([[1., -1.], [-13., 13.], [15., 15.], [30., 30.]]))
        cost = heading_cost(angles)
        self.assertTrue(0 == cost[0] < cost[1] < cost[2] < cost[3])
        feet = torch.tensor([[[0., .16], [0., -.16]]]).repeat(6, 1, 1)
        feet[:, 0, 0] = torch.tensor([0., .03, .02, .025, .05, .08])
        feet[2:, 1, 0] = -feet[2:, 0, 0]
        cost, stagger, _, _ = stance_errors(feet, torch.zeros(6, 2), torch.zeros(6))
        self.assertTrue(0 == cost[0] == cost[1] < cost[2] < cost[3] < cost[4] < cost[5])
        self.assertAlmostEqual(float(stagger[5]), .16)
        feet[:, :, 0] = .05
        self.assertTrue((stance_errors(feet, torch.zeros(6, 2), torch.zeros(6))[0] > 0).all())

    def test_compiled_stance_heights(self):
        import mujoco
        import numpy as np
        from mjlab_microduck.tasks.qmini_birl_terrain import Q2TerrainCfg, TILE_SIZE

        spec = mujoco.MjSpec()
        spec.worldbody.add_body(name="terrain")
        cfg = Q2TerrainCfg(mixed_stance=True, size=(TILE_SIZE, TILE_SIZE))
        rng = np.random.default_rng(42)
        for _ in range(20):
            cfg.function(0., spec, rng)
        model = spec.compile()
        peaks = model.hfield_data.reshape(20, -1).max(axis=1) * model.hfield_size[:, 2]
        np.testing.assert_allclose(peaks, [0.] * 14 + [0.01] * 4 + [0.04] * 2)

    def test_v8_grid_and_command_bounds(self):
        with patch.object(sys, "path", [str(Path(walk.__file__).parent), *sys.path]):
            import train_qmini_birl_look as look
            from play_qmini_turn import cycle
        table = look.reference_table("cpu")
        self.assertEqual(table.shape, (13, 12, 11))
        targets = torch.tensor([[0., 0.], [0., 1.], [0., -25./30], [1., 0.], [-1., 0.]])
        expected = table[[6, 6, 6, 12, 0], [5, 11, 0, 5, 5]]
        torch.testing.assert_close(look.reference_at(table, targets), expected)
        for i, t in enumerate([0, 2, 7, 12, 17]):
            torch.testing.assert_close(torch.tensor(cycle(t)).float(), targets[i])
        self.assertTrue((look.tracking_score(torch.tensor([0., .1, .3, .45]), .08, .96).diff() < 0).all())

    def test_approved_look_poses(self):
        import numpy as np
        import mujoco
        root = Path(walk.__file__).resolve().parents[1]
        model = mujoco.MjModel.from_xml_path(str(root / "src/mjlab_microduck/robot/qmini/robot.xml"))
        data = mujoco.MjData(model)
        grid = np.loadtxt(root / "scripts/qmini_look_references.csv", delimiter=",")
        self.assertEqual(grid.shape, (143, 13))
        for yaw, pitch, clip, frame in [
            (0, 0, "imu43_wide32", 0), (0, 25, "look32_loop", 37), (0, -25, "look32_loop", 111),
            (30, 0, "look32_loop", 185), (-30, 0, "look32_loop", 259),
        ]:
            data.qpos[:] = np.loadtxt(root / f"previews/qmini_{clip}.csv", delimiter=",")[frame, 1:]
            mujoco.mj_kinematics(model, data)
            row = grid[
                (yaw + 30) // 5 * 11 + (pitch + 25) // 5]
            np.testing.assert_allclose(row[:2], [yaw, pitch])
            np.testing.assert_allclose(row[2:12], data.qpos[7:], atol=1e-8)
            self.assertAlmostEqual(row[-1], data.body("imu_in_torso").xpos[2], places=7)

    def test_look_mirror(self):
        from mjlab_microduck.tasks.qmini_birl_policy import look_mirror_batch, mirror_look_actor
        x = torch.arange(129.).reshape(1, 129)
        reflected = mirror_look_actor(x)
        torch.testing.assert_close(mirror_look_actor(reflected), x)
        for frame in range(3):
            start = frame * 43
            for idx in (0, 2, 4, 6):
                self.assertEqual(reflected[0, start+idx], -x[0, start+idx])
            for idx in (7, 17, 27):
                self.assertEqual(reflected[0, start+idx], -x[0, start+idx+5])
        actions = torch.arange(12.).reshape(1, 12)
        batch, targets = look_mirror_batch(None, {"actor": x}, actions)
        torch.testing.assert_close(batch["actor"][1:], reflected)
        torch.testing.assert_close(targets[1, 2:7], -actions[0, 7:])
        _, twice = look_mirror_batch(None, None, targets[1:])
        torch.testing.assert_close(twice[1:], actions)

    def test_wide_stance_and_asymmetry(self):
        with patch.object(sys, "path", [str(Path(walk.__file__).parent), *sys.path]):
            import train_qmini_birl_look as look
        table = look.reference_table("cpu")
        torch.testing.assert_close(table[:, :, :5], -table.flip(0)[:, :, 5:10], atol=1e-5, rtol=0.)
        target = table[-1, 5, :10].repeat(3, 1)
        pose = target.clone()
        pose[:, 0] += torch.deg2rad(torch.tensor([0., 12., 22.]))
        loss = 1 - look.pose_tracking(pose, target)
        self.assertTrue(0 == loss[0] < loss[1] < loss[2])
        robot = look.make_look_cfg(64, 42).scene.entities["robot"]
        torch.testing.assert_close(torch.tensor(list(robot.init_state.joint_pos.values())), table[6,5,:10])
        self.assertAlmostEqual(robot.init_state.pos[2] + .015, table[6, 5, 10].item(), places=7)
        self.assertEqual(look.REFERENCE_STANCE_WIDTH, .32)
        self.assertTrue(look.make_look_cfg(2, 42).events["reset_base"].params["random_start"])

    def test_height_cost_penalizes_deep_crouch_and_straight_legs(self):
        with patch.object(sys, "path", [str(Path(walk.__file__).parent), *sys.path]):
            from train_qmini_birl_look import height_cost
        heights = torch.tensor([.35, .40, .41, .43, .44, .45, .50])
        costs = height_cost(heights)
        torch.testing.assert_close(costs, costs.flip(0))
        self.assertTrue(costs[0] > costs[1] > costs[2] == costs[3] == costs[4] == 0.)

    def test_terrain_matches_mujoco_rays(self):
        import mujoco
        import numpy as np
        from mjlab_microduck.tasks.qmini_birl_terrain import Q2TerrainCfg, TILE_SIZE, TILE_SAMPLES
        with patch.object(sys, "path", [str(Path(walk.__file__).parent), *sys.path]):
            from train_qmini_birl_look import terrain_height
        spec = mujoco.MjSpec()
        spec.worldbody.add_body(name="terrain")
        rng = np.random.default_rng(42)
        cfg = Q2TerrainCfg(size=(TILE_SIZE, TILE_SIZE))
        for i in range(2):
            out = cfg.function(0., spec, rng)
            out.geometries[0].geom.pos = [(i - .5) * TILE_SIZE, 0., 0.]
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        vertices = model.hfield_data.reshape(2, 1, TILE_SAMPLES+1, TILE_SAMPLES+1)
        heights = torch.tensor(vertices[:, :, :-1, :-1] * model.hfield_size[0, 2])
        xy = rng.uniform([-14.99, -7.49], [14.99, 7.49], (120, 2))
        xy[:2] = [[-.002, 7.498], [.002, -7.498]]
        expected = [1. - mujoco.mj_rayHfield(model, data, int(x > 0), np.array([x, y, 1.]),
                                             np.array([0., 0., -1.])) for x, y in xy]
        points = torch.tensor(xy, dtype=torch.float32)
        actual = terrain_height(heights.float(), points)
        torch.testing.assert_close(actual, torch.tensor(expected), atol=1e-6, rtol=0.)
        self.assertEqual(terrain_height(None, points).abs().max(), 0.)

    def test_all_look_reference_heights_from_collision_soles(self):
        import mujoco
        import numpy as np
        from scipy.spatial.transform import Rotation
        root = Path(walk.__file__).resolve().parents[1]
        model = mujoco.MjModel.from_xml_path(str(root / "src/mjlab_microduck/robot/qmini/robot.xml"))
        data = mujoco.MjData(model)
        for yaw, pitch, *angles, height in np.loadtxt(root / "scripts/qmini_look_v8.csv", delimiter=","):
            quat = Rotation.from_euler("ZY", [yaw, -pitch], degrees=True).as_quat()
            data.qpos[:] = np.r_[0., 0., .4, np.roll(quat, 1), angles]
            mujoco.mj_fwdPosition(model, data)
            left, right = (data.body("ankle_pitch_" + side) for side in "lr")
            np.testing.assert_allclose(left.xpos - right.xpos, [0., .32, 0.], atol=.0002)
            self.assertTrue((angles >= model.jnt_range[1:, 0]).all())
            self.assertTrue((angles <= model.jnt_range[1:, 1]).all())
            for side in "lr":
                np.testing.assert_allclose(data.body("ankle_pitch_" + side).xmat.reshape(3, 3)[:, 0],
                                           [1., 0., 0.], atol=.0002)
                geom = model.geom("foot_collision_" + side).id
                mesh = model.geom_dataid[geom]
                start = model.mesh_vertadr[mesh]
                vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
                floor = data.geom_xpos[geom, 2] + (vertices @ data.geom_xmat[geom].reshape(3, 3)[2]).min()
                self.assertAlmostEqual(data.body("imu_in_torso").xpos[2] - floor, height, delta=.002)
