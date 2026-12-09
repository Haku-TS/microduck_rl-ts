"""Play the RoboTamer SDK QMini walking policy in MuJoCo."""

import argparse
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from scipy.spatial.transform import Rotation

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.viewer import NativeMujocoViewer
from mjlab_microduck.tasks.qmini_birl_terrain import make_q2_terrain
from mjlab_microduck.tasks.qmini_velocity_env_cfg import make_qmini_velocity_env_cfg

ROOT = Path(__file__).resolve().parents[1]
WALK_MODEL = ROOT / "policies/qmini_sdk_org_walk.onnx"
CONTROL_DT = 0.015
JOINT_NAMES = tuple(
    f"{joint}_{leg}"
    for leg in ("l", "r")
    for joint in ("hip_yaw", "hip_roll", "hip_pitch", "knee_pitch", "ankle_pitch")
)
REFERENCE = np.array([0.4, -0.1, -1.5, 1.0, -1.3, -0.4, 0.1, 1.5, -1.0, 1.3])
ACTION_LOW = np.array([0.5] * 2 + [-15.0] * 10)
ACTION_HIGH = np.array([3.5] * 2 + [15.0] * 10)


def load_birl_actor(checkpoint_path: Path) -> torch.nn.Sequential:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint["actor_state_dict"]
    if any(key.startswith("obs_normalizer.") for key in state):
        raise ValueError("Expected a QMini BIRL checkpoint without observation normalization")
    actor = torch.nn.Sequential(
        torch.nn.Linear(129, 512), torch.nn.ReLU(),
        torch.nn.Linear(512, 256), torch.nn.ReLU(),
        torch.nn.Linear(256, 12),
    )
    actor.load_state_dict({
        key.removeprefix("mlp."): value for key, value in state.items() if key.startswith("mlp.")
    })
    mean_type = state.get("distribution._extra_state", "linear")
    if mean_type == "tanh":
        actor.append(torch.nn.Tanh())
    elif mean_type != "linear":
        raise ValueError(f"Unsupported BIRL Gaussian mean type: {mean_type!r}")
    return actor.eval()


class SdkWalkingPolicy:
    """Translate SDK observations and incremental policy outputs to joint targets."""

    def __init__(self, env, model_path: Path, reference: np.ndarray = REFERENCE):
        self.env = env
        self.robot = env.scene["robot"]
        self.imu_body_id = self.robot.body_names.index("imu_in_torso")
        self.reference = reference.copy()
        self.joint_ids = [self.robot.joint_names.index(name) for name in JOINT_NAMES]
        action_names = env.action_manager.get_term("joint_pos").target_names
        self.action_order = [JOINT_NAMES.index(name) for name in action_names]
        self.lower, self.upper = self.robot.data.default_joint_pos_limits[0, self.joint_ids].cpu().numpy().T
        if np.any(reference < self.lower) or np.any(reference > self.upper):
            raise ValueError("--ref-joint-act must be within the model joint limits")

        self.actor = load_birl_actor(model_path) if model_path.suffix == ".pt" else None
        if self.actor is None:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
            policy_input = self.session.get_inputs()[0]
            policy_output = self.session.get_outputs()[0]
            if policy_input.shape[-1] != 129 or policy_output.shape[-1] != 12:
                raise ValueError(
                    f"Expected SDK policy dimensions 129 → 12, got {policy_input.shape} → {policy_output.shape}"
                )
            self.input_name = policy_input.name
            self.output_name = policy_output.name
        self.target = self.reference.copy()
        self.phase = np.zeros(2)
        self.frequency = np.full(2, 0.5)
        self.history = deque(maxlen=3)

    def reset(self, target: torch.Tensor | None = None) -> None:
        self.target[:] = (
            self.reference if target is None else
            target[0].detach().cpu().numpy()[np.argsort(self.action_order)]
        )
        self.phase.fill(0.0)
        self.frequency.fill(0.5)
        self.history.clear()

    def observation(self, command: np.ndarray) -> np.ndarray:
        data = self.robot.data
        body = self.imu_body_id
        attitude = Rotation.from_quat(data.body_link_quat_w[0, body].cpu().numpy(), scalar_first=True)
        qpos = data.joint_pos[0, self.joint_ids].cpu().numpy()
        qvel = data.joint_vel[0, self.joint_ids].cpu().numpy()
        angular_velocity = attitude.inv().apply(data.body_link_ang_vel_w[0, body].cpu().numpy())
        walking = np.linalg.norm(command) >= 0.15
        return np.concatenate((
            command, attitude.as_euler("xyz")[:2], 0.5 * angular_velocity,
            qpos - self.reference, 0.1 * qvel, self.target - qpos,
            walking * np.sin(self.phase), walking * np.cos(self.phase),
            walking * (0.3 * self.frequency - 1.0),
        )).clip(-3.0, 3.0).astype(np.float32)

    def __call__(self, command: np.ndarray) -> torch.Tensor:
        observation = self.observation(command)
        if not self.history:
            self.history.extend([observation] * 3)
        else:
            self.history.append(observation)
        stack = np.concatenate(self.history).reshape(1, 129)
        if self.actor is None:
            output = self.session.run([self.output_name], {self.input_name: stack})[0].reshape(12)
        else:
            with torch.inference_mode():
                output = self.actor(torch.from_numpy(stack)).numpy().reshape(12)
        action = ACTION_LOW + 0.5 * (output.clip(-1.0, 1.0) + 1.0) * (ACTION_HIGH - ACTION_LOW)
        self.frequency[:] = self.decode_frequency(action)
        self.phase[:] = (self.phase + 2 * np.pi * self.frequency * CONTROL_DT) % (2 * np.pi)
        self.target[:] = np.clip(self.target + CONTROL_DT * action[2:], self.lower, self.upper)
        targets = self.target[self.action_order]
        return torch.as_tensor(targets, dtype=torch.float32, device=self.env.device).unsqueeze(0)

    def decode_frequency(self, action: np.ndarray) -> np.ndarray:
        return action[:2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=WALK_MODEL,
                        help="SDK ONNX policy or QMini BIRL training checkpoint (.pt)")
    parser.add_argument("--vx", type=float, default=0.25)
    parser.add_argument("--yaw-rate", type=float, default=0.0)
    parser.add_argument("--ref-joint-act", type=float, nargs=len(JOINT_NAMES), default=REFERENCE)
    parser.add_argument("--headless-seconds", type=float)
    parser.add_argument("--q2-terrain", action="store_true", help="Use the BIRL rough training terrain")
    parser.add_argument("--seed", type=int, help="Seed for playback resets and the Q2 terrain")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.headless_seconds is not None and args.headless_seconds < CONTROL_DT:
        parser.error("--headless-seconds must cover at least one control step")

    reference = np.asarray(args.ref_joint_act, dtype=float)
    if not np.isfinite(reference).all():
        parser.error("--ref-joint-act must contain finite joint angles")
    command = np.array([np.clip(args.vx, -0.3, 0.5), np.clip(args.yaw_rate, -1.0, 1.0)])

    cfg = make_qmini_velocity_env_cfg(play=True)
    cfg.scene.num_envs = 1
    cfg.decimation = round(CONTROL_DT / cfg.sim.mujoco.timestep)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.q2_terrain:
        cfg.scene.terrain.terrain_type = "generator"
        cfg.scene.terrain.terrain_generator = make_q2_terrain(args.seed if args.seed is not None else 42)
        cfg.sim.nconmax = 96
    robot_cfg = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = replace(
        robot_cfg,
        init_state=replace(
            robot_cfg.init_state,
            pos=(0., 0., 0.45) if args.q2_terrain else robot_cfg.init_state.pos,
            joint_pos=dict(zip(JOINT_NAMES, reference.tolist(), strict=True)),
        ),
    )
    # The SDK integrates joint targets before passing them to the simulator.
    cfg.actions["joint_pos"].scale = 1.0
    cfg.actions["joint_pos"].use_default_offset = False
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (float(command[0]),) * 2
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (float(command[1]),) * 2
    twist.rel_standing_envs = 0.0

    env = ManagerBasedRlEnv(cfg, device=args.device)
    wrapper = RslRlVecEnvWrapper(env)
    try:
        walking_policy = SdkWalkingPolicy(env, args.model, reference)

        def policy(_obs):
            if env.episode_length_buf[0].item() == 0:
                walking_policy.reset()
            return walking_policy(command)

        obs, _ = wrapper.reset()
        print(f"Loaded {args.model} | command {command} | {CONTROL_DT * 1000:.0f} ms", flush=True)
        if args.headless_seconds is None:
            if args.q2_terrain:
                # MuJoCo scales the near clip by the full terrain extent, while
                # this tracking camera is only a few meters from the robot.
                model = env.sim.mj_model
                model.vis.map.znear = 0.05 / model.stat.extent
            NativeMujocoViewer(wrapper, policy).run()
            return

        with torch.inference_mode():
            done = False
            tracking = []
            body = walking_policy.imu_body_id
            data = walking_policy.robot.data
            position = data.body_link_pos_w[0, body].cpu().numpy().copy()
            for tick in range(round(args.headless_seconds / CONTROL_DT)):
                obs, _, reset, _ = wrapper.step(policy(obs))
                if reset[0].item():
                    done = True
                    break
                position = data.body_link_pos_w[0, body].cpu().numpy().copy()
                attitude = Rotation.from_quat(data.body_link_quat_w[0, body].cpu().numpy(), scalar_first=True)
                velocity = attitude.inv().apply(data.body_com_lin_vel_w[0, body].cpu().numpy())
                angular_velocity = attitude.inv().apply(data.body_link_ang_vel_w[0, body].cpu().numpy())
                tracking.append((velocity[0], angular_velocity[2]))
        print(f"t={(tick + 1) * CONTROL_DT:.2f}s  IMU xy={position[:2].round(3)}  z={position[2]:.3f}  reset={done}")
        if tracking:
            speeds = np.asarray(tracking)
            print(f"mean vx={speeds[:, 0].mean():.3f} m/s  mean yaw rate={speeds[:, 1].mean():.3f} rad/s")
    finally:
        wrapper.close()


if __name__ == "__main__":
    main()
