"""Preview the latest QMini BIRL look policy with a looping command sequence."""

import argparse
from math import isfinite
from pathlib import Path

import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.viewer import NativeMujocoViewer

from mjlab_microduck.tasks import mdp
from train_qmini_birl_look import LookEnv, OUTPUT_DIR, PITCH_LIMIT, YAW_LIMIT, make_env_cfg


HOLD_SECONDS = 3.0
DEMO_COMMANDS = ((0., 0.), (0.5, 0.3), (0., 0.), (0., -0.6), (-0.45, 0.35))


class LookPreviewEnv(LookEnv):
    def reset(self):
        _, info = super().reset()
        done = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.reset_rows(done)
        self.refresh_observations(done)
        return self.get_observations(), info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=OUTPUT_DIR / "latest.onnx")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--flat", action="store_true", help="Use a flat plane instead of Q2 terrain.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--headless-seconds", type=float)
    args = parser.parse_args()
    if args.headless_seconds is not None and (not isfinite(args.headless_seconds) or args.headless_seconds <= 0):
        parser.error("--headless-seconds must be finite and positive")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    policy = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
    metadata = policy.get_modelmeta().custom_metadata_map
    if metadata.get("task") != "qmini_birl_look":
        parser.error("--model must be an exported QMini BIRL look policy")
    input_name = policy.get_inputs()[0].name

    cfg = make_env_cfg(1, args.seed, no_push=True)
    if args.flat:
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
    command = cfg.commands["twist"]
    command.play_sequence = tuple((pitch * PITCH_LIMIT, yaw * YAW_LIMIT) for pitch, yaw in DEMO_COMMANDS)
    command.resampling_time_range = (HOLD_SECONDS, HOLD_SECONDS)
    cfg.terminations.pop("time_out")
    for name in ("pose_range", "velocity_range"):
        ranges = cfg.events["reset_base"].params[name]
        cfg.events["reset_base"].params[name] = dict.fromkeys(ranges, (0., 0.))
    cfg.events["reset_joints"].params.update(position_range=(0., 0.), velocity_range=(0., 0.))

    env = ManagerBasedRlEnv(cfg, device=args.device)
    try:
        wrapper = LookPreviewEnv(env)

        def act(obs):
            output, = policy.run(None, {input_name: obs["actor"].cpu().numpy()})
            # The ONNX includes the two legacy cadence outputs. LookEnv
            # inserts them itself when integrating the ten motor actions.
            return torch.as_tensor(output[:, 2:], device=wrapper.device)

        print(f"Loaded {args.model} ({metadata['checkpoint']})", flush=True)
        if args.headless_seconds is None:
            if not args.flat:
                model = env.sim.mj_model
                model.vis.map.znear = 0.05 / model.stat.extent
            NativeMujocoViewer(wrapper, act).run()
            return

        cmd_term = env.command_manager.get_term("twist")
        resets = 0
        with torch.inference_mode():
            obs = wrapper.get_observations()
            for tick in range(round(args.headless_seconds / env.step_dt)):
                target = cmd_term.target[0, 1:].clone()
                obs, _, done, _ = wrapper.step(act(obs))
                resets += int(done[0].item())
                if not torch.equal(target, cmd_term.target[0, 1:]) and not done[0].item():
                    active = cmd_term.command[0, 1:]
                    pitch, yaw = torch.rad2deg(active + mdp.qmini_birl_look_pose_error(env)[0]).tolist()
                    target_pitch, target_yaw = torch.rad2deg(target).tolist()
                    print(f"t={(tick + 1) * env.step_dt:.2f}s  pitch {pitch:.1f}° / {target_pitch:.1f}°"
                          f"  yaw {yaw:.1f}° / {target_yaw:.1f}° (actual / target)", flush=True)
        print(f"Resets: {resets}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
