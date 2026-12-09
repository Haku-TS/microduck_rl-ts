"""Play a QMini walking checkpoint with its BIRL training environment."""

import argparse
from math import isfinite
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.viewer import NativeMujocoViewer

from play_qmini_sdk_onnx import load_birl_actor
from train_qmini_birl import BirlEnv, make_env_cfg


class WalkingPreviewEnv(BirlEnv):
    def reset(self):
        _, info = super().reset()
        done = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.reset_rows(done)
        self.refresh_observations(done)
        return self.get_observations(), info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vx", type=float, default=0.25)
    parser.add_argument("--yaw-rate", type=float, default=0.)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--headless-seconds", type=float)
    args = parser.parse_args()
    if not all(map(isfinite, (args.vx, args.yaw_rate))):
        parser.error("velocity commands must be finite")
    if args.headless_seconds is not None and (
        not isfinite(args.headless_seconds) or args.headless_seconds < 0.015
    ):
        parser.error("--headless-seconds must cover at least one control step")

    actor = load_birl_actor(args.model).to(args.device)
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    env_state = (checkpoint.get("infos") or {}).get("env_state", {})
    cfg = make_env_cfg(1, args.seed)
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (args.vx, args.vx)
    twist.ranges.lin_vel_y = (0., 0.)
    twist.ranges.ang_vel_z = (args.yaw_rate, args.yaw_rate)

    env = ManagerBasedRlEnv(cfg, device=args.device)
    try:
        env.common_step_counter = env_state.get("common_step_counter", 0)
        wrapper = WalkingPreviewEnv(env)
        # The single preview robot must receive the command rather than
        # occupying the training batch's dedicated stationary slot.
        wrapper.stationary_envs.zero_()
        obs, _ = wrapper.reset()

        @torch.inference_mode()
        def policy(obs):
            return actor(obs["actor"])

        print(f"Loaded {args.model} | BIRL training environment | "
              f"command {wrapper.commands[0].tolist()}", flush=True)
        if args.headless_seconds is None:
            model = env.sim.mj_model
            model.vis.map.znear = 0.05 / model.stat.extent
            NativeMujocoViewer(wrapper, policy).run()
            return

        resets = 0
        with torch.inference_mode():
            for _ in range(round(args.headless_seconds / env.step_dt)):
                obs, _, done, _ = wrapper.step(policy(obs))
                resets += int(done[0].item())
        print(f"IMU z={wrapper.imu_height[0].item():.3f} m  resets={resets}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
