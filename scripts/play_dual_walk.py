"""Play Microduck and QMini ONNX policies in one MuJoCo physics world."""

import argparse
from pathlib import Path
from queue import Empty, SimpleQueue

import numpy as np
import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
from tensordict import TensorDict

from mjlab_microduck.tasks.dual_walk_env_cfg import (
    DEFAULT_MICRODUCK_TWIST,
    DEFAULT_QMINI_TWIST,
    make_dual_walk_env_cfg,
    set_fixed_twist,
)


class DualWalkPolicy:
    def __init__(
        self,
        env: ManagerBasedRlEnv,
        paths: tuple[Path, Path],
        twists: tuple[tuple[float, float, float], tuple[float, float, float]],
    ) -> None:
        self.env = env
        self.twists = twists
        self.commands = ("twist", "qmini_twist")
        self.enabled = [True, True]
        self.keys: SimpleQueue[int] = SimpleQueue()

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.sessions = [
            ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )
            for path in paths
        ]
        for label, session, shape in zip(
            ("Microduck", "QMini"), self.sessions, ((61, 14), (42, 10)), strict=True
        ):
            inputs, outputs = session.get_inputs(), session.get_outputs()
            obs_dim, action_dim = shape
            if (
                len(inputs) != 1
                or len(outputs) != 1
                or inputs[0].shape != [1, obs_dim]
                or outputs[0].shape != [1, action_dim]
                or inputs[0].type != "tensor(float)"
                or outputs[0].type != "tensor(float)"
            ):
                raise ValueError(
                    f"{label} needs a single float32 ONNX input [1, {obs_dim}] "
                    f"and output [1, {action_dim}]. Export it with scripts/export.py."
                )

    def on_key(self, key: int) -> None:
        # The native viewer invokes this callback from its GUI thread.
        if key in (ord("1"), ord("2")):
            self.keys.put(key - ord("1"))

    def __call__(self, obs: TensorDict) -> torch.Tensor:
        while True:
            try:
                index = self.keys.get_nowait()
            except Empty:
                break
            self.enabled[index] = not self.enabled[index]
            twist = self.twists[index] if self.enabled[index] else (0.0, 0.0, 0.0)
            term = self.env.command_manager.get_term(self.commands[index])
            set_fixed_twist(term.cfg, twist)
            term.is_heading_env.fill_(bool(term.cfg.rel_heading_envs))
            term.command[:] = term.command.new_tensor(twist)

        actions = []
        for group, session in zip(("microduck_actor", "qmini_actor"), self.sessions, strict=True):
            inputs = obs[group].detach().cpu().numpy()
            action, = session.run(None, {session.get_inputs()[0].name: inputs})
            if not np.isfinite(action).all():
                raise RuntimeError(f"{group} ONNX produced a non-finite action.")
            actions.append(torch.from_numpy(action))
        return torch.cat(actions, dim=-1).to(self.env.device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--microduck-onnx", required=True, type=Path)
    parser.add_argument("--qmini-onnx", required=True, type=Path)
    for robot, twist in (
        ("microduck", DEFAULT_MICRODUCK_TWIST),
        ("qmini", DEFAULT_QMINI_TWIST),
    ):
        parser.add_argument(
            f"--{robot}-twist", nargs=3, type=float, default=twist,
            metavar=("VX", "VY", "YAW_RATE"),
            help="Body-frame command in m/s and rad/s (default: %(default)s). "
            "Zero yaw rate follows the selected heading during travel.",
        )
    parser.add_argument("--straight", action="store_true", help="Keep the starting heading.")
    parser.add_argument("--seed", type=int, help="Reproduce the random heading sequence.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--viewer", choices=("native", "viser", "headless"), default="native")
    parser.add_argument("--steps", type=int, default=300, help="Number of steps in headless mode.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive.")
    twists = tuple(args.microduck_twist), tuple(args.qmini_twist)
    if not np.isfinite(twists).all():
        parser.error("Twist values must be finite.")

    cfg = make_dual_walk_env_cfg(*twists, random_headings=not args.straight)
    if not args.straight and args.seed is None:
        cfg.seed = None
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    try:
        wrapper = RslRlVecEnvWrapper(env)
        if args.seed is not None:
            env.reset(seed=args.seed)
        policy = DualWalkPolicy(env, (args.microduck_onnx, args.qmini_onnx), twists)
        if args.viewer == "native":
            print("Press 1 to stop/resume Microduck and 2 to stop/resume QMini.")
            NativeMujocoViewer(wrapper, policy, key_callback=policy.on_key).run()
        elif args.viewer == "viser":
            ViserPlayViewer(wrapper, policy).run()
        else:
            with torch.inference_mode():
                obs = wrapper.get_observations()
                resets = 0
                for _ in range(args.steps):
                    obs, _, done, _ = wrapper.step(policy(obs))
                    resets += int(done.item())
            print(
                f"Ran {args.steps} shared steps ({args.steps * env.step_dt:.2f} s), "
                f"{resets} scene resets."
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
