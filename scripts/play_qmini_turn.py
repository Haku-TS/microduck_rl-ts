"""Standalone torso tracking viewer. Angles in degrees, left/up positive."""

import argparse
from math import cos, pi, sin
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.viewer import NativeMujocoViewer
from mjlab.viewer.native.visualizer import MujocoNativeDebugVisualizer

from train_qmini_birl_look import foot_heading
from play_qmini_birl_look import (
    DeploymentPolicy, LookPreviewEnv, PITCH_LIMIT, YAW_LIMIT, load_birl_actor,
    make_look_cfg,
)

RUN = Path(__file__).resolve().parents[1] / "logs/rsl_rl/qmini_birl_look_v10_mixed_seed42"
LIMITS = np.degrees([YAW_LIMIT, PITCH_LIMIT])


def cycle(seconds):
    # Two seconds to reach each extreme, one second to hold, two to return.
    axis = int(seconds // 5) % 4
    u = min(seconds % 5, 5 - seconds % 5, 2.)
    amount = (1 - cos(pi * u / 2)) / 2
    return np.array([(0, 1), (0, -25/30), (1, 0), (-1, 0)][axis]) * amount


class TurnEnv(LookPreviewEnv):
    def __init__(self, env, target, episode=False):
        self.episode = episode
        super().__init__(env, target)

    def update_goal(self):
        if self.episode:
            super().update_goal()
        elif self.target is None:
            self.goal[0] = self.goal.new_tensor(cycle(self.env.common_step_counter * self.env.step_dt))
        else:
            self.goal.copy_(self.target)

    def angles(self):
        _, pitch, yaw = self.base_euler[0]
        actual = np.degrees([float(self.sensors.current_yaw()[0]), -float(pitch)])
        return self.goal[0].cpu().numpy() * LIMITS, actual


class TurnViewer(NativeMujocoViewer):
    def _set_status_overlay(self, viewer):
        target, actual = self.env.angles()
        error = target - actual
        error[0] = (error[0] + 180) % 360 - 180
        labels = "Degrees\nTarget (orange)\nActual (blue)\nError\nPlayback"
        values = "Yaw      Pitch\n" + "\n".join(
            f"{y:+6.1f}    {p:+6.1f}" for y, p in (target, actual, error)
        )
        status = self.get_status()
        values += "\n" + ("Paused" if status.paused else status.speed_label)
        viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150.value,
                          mujoco.mjtGridPos.mjGRID_TOPLEFT.value, labels, values))

    def _update_debug_visualizers(self, viewer):
        scene = viewer.user_scn
        scene.ngeom = 0
        vis = MujocoNativeDebugVisualizer(scene, self.mjm, 0)
        start = self.mjd.body("robot/imu_in_torso").xpos + np.array([0., 0., 0.16])
        for angles, length, color in zip(self.env.angles(), (0.31, 0.24),
                                         ((1., .48, .06, 1.), (.1, .55, 1., 1.)), strict=True):
            yaw, pitch = np.radians(angles)
            yaw += float(foot_heading(self.env.sensors.foot_yaws())[0])
            direction = np.array([cos(yaw)*cos(pitch), sin(yaw)*cos(pitch), sin(pitch)])
            vis.add_arrow(start, start + direction * length, color, width=.008)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help=".pt checkpoint (default: latest for selected version)")
    parser.add_argument("--v11", action="store_true", help="Replay V11 grid episodes on flat ground without pushes.")
    parser.add_argument("--yaw", type=float)
    parser.add_argument("--pitch", type=float)
    parser.add_argument("--episode", action="store_true", help="Watch mixed transitions and static holds.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--headless-seconds", type=float)
    args = parser.parse_args()
    if args.v11:
        args.episode = True
    if args.episode and (args.yaw is not None or args.pitch is not None):
        parser.error("--episode samples its own targets")
    run = RUN.parent / "qmini_look_v11" if args.v11 else RUN
    path = args.model or max((p for p in run.glob("model_*.pt") if p.stem[6:].isdigit()
                              and p.stat().st_size), key=lambda p: int(p.stem[6:]), default=None)
    if not path or not path.is_file():
        parser.error(f"No checkpoint found in {run}. Specify --model FILE.pt")
    target = None
    if args.yaw is not None or args.pitch is not None:
        pair = np.array([args.yaw or 0., args.pitch or 0.]) / LIMITS
        if not np.all(np.abs(pair) <= 1 + 1e-8) or pair[1] < -25/30 - 1e-8:
            parser.error("Yaw must be within ±15°, pitch within -25° to +30°")
        target = torch.tensor(pair, device=args.device, dtype=torch.float32)
    print("Loading", path)
    if args.v11:
        from train_qmini_look_v11 import GridEnv, GridPolicy, make_cfg

        class GridPreview(GridEnv):
            def angles(self):
                return TurnEnv.angles(self)

            def apply_push(self):
                pass

        cfg = make_cfg(1, args.seed)
        adapter = GridPolicy
    else:
        cfg = make_look_cfg(1, args.seed, random_start=args.episode)
        adapter = DeploymentPolicy
    actor = adapter(load_birl_actor(path)).to(args.device).eval()
    cfg.commands["twist"].debug_vis = False
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    env = ManagerBasedRlEnv(cfg, device=args.device)
    try:
        if args.v11:
            wrapper = GridPreview(env)
            # Start in the transition stage. Disable pushes for the entire preview.
            env.common_step_counter = env.grid_steps // 5
        else:
            wrapper = TurnEnv(env, target, episode=args.episode)
        obs, _ = wrapper.reset()

        @torch.no_grad()
        def policy(batch):
            return actor(batch["actor"])

        if args.headless_seconds is None:
            env.sim.mj_model.vis.map.znear = 0.05 / env.sim.mj_model.stat.extent
            TurnViewer(wrapper, policy).run()
        else:
            if not np.isfinite(args.headless_seconds) or args.headless_seconds < env.step_dt:
                parser.error("Duration must cover at least one control step")
            resets = 0
            for i in range(round(args.headless_seconds / env.step_dt)):
                obs, _, done, _ = wrapper.step(policy(obs))
                resets += int(done[0])
                if i % round(.5 / env.step_dt) == 0:
                    goal, actual = wrapper.angles()
                    print("target", goal.round(1), "actual", actual.round(1))
            print("resets", resets)
    finally:
        env.close()


if __name__ == "__main__":
    main()
