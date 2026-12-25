import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    import train_qmini_look_v11 as v
    from mjlab_microduck.tasks.qmini_birl_policy import mirror_look_actor


class GridTests(unittest.TestCase):
    def test_pose_indices(self):
        ids = torch.arange(9)
        indices = v.pose_index(ids)
        table = v.look.reference_table("cpu")
        torch.testing.assert_close(table.flatten(0, 1)[indices], v.look.reference_at(table, v.directions(ids)))
        self.assertEqual(indices[4], v.look.NEUTRAL_INDEX)
        self.assertEqual(len(indices.unique()), 9)

    def test_transitions(self):
        pairs = torch.cartesian_prod(torch.arange(9), torch.arange(9))
        a, b = pairs[pairs[:, 0] != pairs[:, 1]].T
        start, end = v.directions(a), v.directions(b)
        duration = torch.full((72,), 1.5)
        zero = torch.zeros_like(start)
        for u in (0., .5, 1., 2.):
            p, rate = v.trajectory(start, zero, end, duration*u, duration)
            torch.testing.assert_close(p, torch.lerp(start, end, min(1., u)))
            torch.testing.assert_close(rate, end-start if u == .5 else zero)
        pose, vel = v.trajectory(start, zero, end, duration*.35, duration)
        p, r = v.trajectory(pose, vel, start, duration*0, duration)
        torch.testing.assert_close(p, pose)
        torch.testing.assert_close(r, vel)

    def test_curriculum_and_config(self):
        cfg = v.make_cfg(9, 42, iterations=100)
        steps = cfg.events["reset_base"].params["total_steps"]
        self.assertEqual(steps, 2400)
        for row in v.STAGES:
            env = SimpleNamespace(common_step_counter=round(steps*row[0]), grid_steps=steps)
            self.assertEqual(v.stage(env), row)
        self.assertTrue(cfg.scene.terrain.terrain_generator.sub_terrains["q2"].grid_stance)
        self.assertNotIn("push", cfg.events)
        for name in ("parallel", "landing", "airborne", "unneeded_step", "fall"):
            self.assertLess(cfg.rewards[name].weight, 0)
        self.assertGreater(cfg.rewards["balance"].weight, 0)

    def test_plan_symmetry_and_export(self):
        x = torch.ones(2, 129)
        plan = mirror_look_actor(x).view(2, 3, 43)[..., 37:]
        torch.testing.assert_close(plan, torch.tensor([-1., 1.] * 3).expand_as(plan))
        actor = torch.nn.Linear(129, 12, bias=False)
        with torch.no_grad():
            actor.weight.zero_()
            actor.weight[2, -6] = 1.
        result = v.GridPolicy(actor)(x)
        self.assertTrue((result[:, 2] == 1).all())
        self.assertTrue((result[:, :2] == 0).all())

    def test_cpu_stage_forces_and_partial_reset(self):
        env = v.look.ManagerBasedRlEnv(v.make_cfg(20, 42), device="cpu")
        self.addCleanup(env.close)
        wrapper = v.GridEnv(env)
        actions = torch.zeros(20, 12)
        for phase, _, impulse, _ in v.STAGES:
            env.common_step_counter = round(phase * env.grid_steps)
            wrapper.reset()
            wrapper.next_push.zero_()
            obs, reward, _, _ = wrapper.step(actions)
            self.assertEqual(tuple(obs["actor"].shape), (20, 129))
            for x in (obs["actor"], obs["critic"], reward, *wrapper.reward_terms.values()):
                self.assertTrue(torch.isfinite(x).all())
            self.assertEqual(bool(env.sim.data.xfrc_applied.any()), bool(impulse))
            wrapper.push_end.zero_()
            wrapper.apply_push()
            self.assertFalse(env.sim.data.xfrc_applied.any())
            wrapper.episode_duration[::2] = 0.
            obs, _, done, _ = wrapper.step(actions)
            self.assertTrue(done[::2].all())
            self.assertFalse(done[1::2].any())
            self.assertFalse(wrapper.push[::2].any())
            history = obs["actor"][::2].reshape(-1, 3, 43)
            torch.testing.assert_close(history[:, 0], history[:, 2])
