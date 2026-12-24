"""Play the QMini torso-turn policy in its BIRL training environment."""

import argparse
from math import degrees, isfinite
from pathlib import Path

import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.viewer import NativeMujocoViewer

from play_qmini_sdk_onnx import load_birl_actor
from train_qmini_birl_look import DeploymentPolicy, LookEnv, PITCH_LIMIT, YAW_LIMIT, make_look_cfg


class LookPreviewEnv(LookEnv):
    def __init__(self, env, target):
        self.target = target
        super().__init__(env)

    def update_goal(self):
        if self.target is None:
            super().update_goal()
        else:
            self.goal.copy_(self.target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--yaw", type=float, help="Fixed yaw target in degrees, positive left.")
    parser.add_argument("--pitch", type=float, help="Fixed pitch target in degrees, positive up.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--flat", action="store_true", help="Preview on a flat plane.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--headless-seconds", type=float)
    args = parser.parse_args()
    for name, angle, limit in (("yaw", args.yaw, YAW_LIMIT), ("pitch", args.pitch, PITCH_LIMIT)):
        low = -25. if name == "pitch" else -degrees(limit)
        if angle is not None and (not isfinite(angle) or not low - 1e-9 <= angle <= degrees(limit) + 1e-9):
            parser.error(f"--{name} must be between {low:g} and {degrees(limit):g} degrees")

    print(f"Loading {args.model}")
    if args.model.suffix == ".pt":
        actor = DeploymentPolicy(load_birl_actor(args.model)).to(args.device).eval()
    else:
        actor = None
        session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
    target = None
    if args.yaw is not None or args.pitch is not None:
        target = torch.tensor([[(args.yaw or 0.) / degrees(YAW_LIMIT),
                                (args.pitch or 0.) / degrees(PITCH_LIMIT)]], device=args.device)
    cfg = make_look_cfg(1, args.seed, random_start=args.yaw is None and args.pitch is None)
    if args.flat:
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
    env = ManagerBasedRlEnv(cfg, device=args.device)
    try:
        wrapper = LookPreviewEnv(env, target)
        obs, _ = wrapper.reset()

        @torch.inference_mode()
        def policy(observations):
            if actor is not None:
                return actor(observations["actor"])
            action = session.run(None, {input_name: observations["actor"].cpu().numpy()})[0]
            return torch.from_numpy(action).to(args.device)

        if args.headless_seconds is None:
            model = env.sim.mj_model
            model.vis.map.znear = 0.05 / model.stat.extent
            NativeMujocoViewer(wrapper, policy).run()
            return
        if not isfinite(args.headless_seconds) or args.headless_seconds < env.step_dt:
            parser.error("--headless-seconds must cover at least one control step")

        resets = 0
        heights = []
        with torch.inference_mode():
            for _ in range(round(args.headless_seconds / env.step_dt)):
                obs, _, done, _ = wrapper.step(policy(obs))
                resets += int(done[0])
                heights.append(torch.stack([wrapper.look_metrics[key][0] for key in
                                            ("imu_height_cm", "target_height_cm", "low_4cm_fraction")]))
        height, target_height, low = torch.stack(heights).mean(0).tolist()
        print(f"mean IMU={height:.2f} cm target={target_height:.2f} cm "
              f"more than 4 cm low={low:.1%}")
        roll, pitch, yaw = wrapper.base_euler[0]
        heading = wrapper.sensors.current_yaw()[0]
        print(f"yaw={degrees(float(heading)):.1f}° pitch={-degrees(float(pitch)):.1f}° "
              f"roll={degrees(float(roll)):.1f}° resets={resets}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
