"""Train continuous QMini look commands on the BIRL walking physics."""

import argparse
from dataclasses import asdict
from math import pi, radians, tau
from pathlib import Path

import onnx
import torch
from mjlab.envs import ManagerBasedRlEnv, mdp as lab_mdp
from mjlab.managers import MetricsTermCfg, RewardTermCfg
from mjlab.rl import MjlabOnPolicyRunner

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.qmini_velocity_env_cfg import QMiniRlCfg
from train_qmini_birl import BirlEnv, BirlImuHistory, euler, make_env_cfg as make_birl_env_cfg


PITCH_LIMIT = radians(12)
YAW_LIMIT = radians(15)
PITCH_RATE = radians(20)
YAW_RATE = radians(30)
FRAME_SIZE = 43
OBS_SIZE = 3 * FRAME_SIZE
HEADING_SLOT = 37
OUTPUT_DIR = Path("logs/rsl_rl/qmini_birl_look_no_teacher_seed42")


def wrap_angle(angle):
    return (angle + pi) % tau - pi


class LookImuHistory(BirlImuHistory):
    """Delay heading on the same clock as the other orientation components."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.heading = self.buffer.new_zeros(self.buffer.shape[:2])
        self.heading_noise = self.buffer.new_zeros(env.num_envs)

    def __call__(self, env):
        if env._sim_step_counter % 5 == 1:
            self.heading_noise.uniform_(-0.15, 0.15)
        self.heading[self.index] = euler(self.quaternion())[:, 2] + self.heading_noise
        return super().__call__(env)

    def sample_heading(self, delay):
        index = (self.index - self.age.clamp(min=1, max=delay)) % self.heading.shape[0]
        current = euler(self.quaternion())[:, 2]
        return torch.where(self.age > 0, self.heading[index, self.env_ids], current)


def make_env_cfg(num_envs, seed, *, no_push: bool = True):
    cfg = make_birl_env_cfg(num_envs, seed)
    cfg.events["reset_joints"].params.update(position_range=(0.1, 0.1), velocity_range=(2., 2.))
    cfg.commands["twist"] = mdp.QMiniLookCommandCfg(
        ranges=((0., 0.), (-PITCH_LIMIT, PITCH_LIMIT), (-YAW_LIMIT, YAW_LIMIT)),
        rate=YAW_RATE,
        pitch_rate=PITCH_RATE,
        resampling_time_range=(3.5, 5.0),
        zero_command_prob=0.25,
    )
    if no_push:
        cfg.events.pop("push")
    else:
        cfg.events["push"].params["amplitude_scale"] = 0.5
    cfg.rewards = {
        "look": RewardTermCfg(func=mdp.qmini_birl_look_tracking, weight=9.0),
        "roll": RewardTermCfg(func=mdp.qmini_sdk_look_roll_cost, weight=-0.6),
        "stay": RewardTermCfg(func=mdp.qmini_sdk_look_translation, weight=-1.0),
        "hold_still": RewardTermCfg(func=mdp.qmini_sdk_look_stillness, weight=-0.2),
        "action_rate": RewardTermCfg(func=mdp.qmini_birl_look_action_rate, weight=-0.12),
        "default_pose": RewardTermCfg(func=mdp.qmini_birl_look_default_pose_cost, weight=-0.5),
        "base_height": RewardTermCfg(func=mdp.qmini_birl_look_base_height_cost, weight=-1.0),
        "fall": RewardTermCfg(func=lab_mdp.is_terminated, weight=-40.0),
    }
    cfg.metrics = {
        "sdk_sensors": MetricsTermCfg(func=LookImuHistory, per_substep=True),
        "pitch_error_deg": MetricsTermCfg(func=mdp.qmini_birl_look_error_deg, params={"axis": 0}),
        "yaw_error_deg": MetricsTermCfg(func=mdp.qmini_birl_look_error_deg, params={"axis": 1}),
    }
    return cfg


class LookEnv(BirlEnv):
    def __init__(self, env):
        self.look_origin = torch.zeros(env.num_envs, device=env.device)
        self.limits = self.look_origin.new_tensor([PITCH_LIMIT, YAW_LIMIT])
        super().__init__(env)
        self.num_actions = 10

    def read_base_pos(self):
        return self.data.root_link_pos_w

    def read_base_lin_vel(self, imu_quat):
        return self.data.root_link_lin_vel_b

    def read_foot_lin_vel_w(self):
        return self.data.body_link_lin_vel_w[:, self.ankle_ids]

    def reset_rows(self, done):
        super().reset_rows(done)
        self.foot_phase[done] = 0.
        self.pm_f[done] = 0.
        self.look_origin[done] = euler(self.sensors.quaternion())[done, 2]

    def refresh_observations(self, done):
        super().refresh_observations(done)
        command = self.env.command_manager.get_term("twist")
        normalized = command.command[:, 1:] / self.limits
        heading = wrap_angle(self.base_euler[:, 2] - self.look_origin)
        sensed_heading = wrap_angle(self.sensors.sample_heading(self.delays[0]) - self.look_origin)

        actor = self.actor_history[:, -1]
        actor[:, :2] = normalized
        actor[:, HEADING_SLOT:] = 0.
        actor[:, HEADING_SLOT] = sensed_heading.clamp(-3., 3.)
        self.actor_history[done] = actor[done, None]

        critic = self.critic_history[:, -1]
        critic[:, :2] = normalized
        critic[:, 2:4] = mdp.qmini_birl_look_pose_error(self.env)
        critic[:, 52:58] = 0.
        critic[:, 52] = heading
        critic[:, 53:55] = command.target[:, 1:] / self.limits
        self.critic_history[done] = critic[done, None]

    def action_frequency(self, actions):
        return torch.zeros_like(actions[:, :2])

    def step(self, actions):
        return super().step(torch.cat((torch.zeros_like(actions[:, :2]), actions), dim=1))


class DeploymentActor(torch.nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, obs):
        frames = obs.reshape(-1, 3, FRAME_SIZE)
        masked = torch.cat((frames[:, :, :HEADING_SLOT + 1],
                            torch.zeros_like(frames[:, :, HEADING_SLOT + 1:])), dim=2)
        motors = self.actor(masked.flatten(1)).clamp(-1., 1.)
        return torch.cat((torch.zeros_like(motors[:, :2]), motors), dim=1)


class LookRunner(MjlabOnPolicyRunner):
    def save(self, path, infos=None):
        super().save(path, infos)
        directory = Path(path).parent
        pending = directory / ".latest.onnx"
        policy = DeploymentActor(self.alg.get_policy().as_onnx(verbose=False).cpu().eval())
        torch.onnx.export(
            policy, torch.zeros(1, OBS_SIZE), str(pending), opset_version=13,
            input_names=["input"], output_names=["output"], dynamo=False,
        )
        model = onnx.load(pending)
        onnx.helper.set_model_props(model, {
            "task": "qmini_birl_look",
            "frame_layout": "3 x 43; 0=pitch_up_cmd, 1=yaw_left_cmd (slewed, normalized); "
                            "37=heading since neutral (rad); 38:43 zero",
            "frequency_outputs": "0,0",
            "pitch_limit_deg": "12", "yaw_limit_deg": "15",
            "pitch_rate_deg_s": "20", "yaw_rate_deg_s": "30",
            "checkpoint": Path(path).name,
        })
        onnx.checker.check_model(model)
        onnx.save_model(model, pending)
        pending.replace(directory / "latest.onnx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--push", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = OUTPUT_DIR
        if not args.push:
            output_dir = OUTPUT_DIR.with_name(f"qmini_birl_look_no_teacher_seed{args.seed}")
    env = ManagerBasedRlEnv(make_env_cfg(args.num_envs, args.seed, no_push=not args.push), device=args.device)
    try:
        wrapper = LookEnv(env)
        cfg = asdict(QMiniRlCfg)
        cfg.update(seed=args.seed, logger="tensorboard", num_steps_per_env=24,
                   upload_model=False, save_interval=200, run_name=output_dir.name)
        for name in ("actor", "critic"):
            cfg[name].update(hidden_dims=(512, 256), activation="relu", obs_normalization=False)
        cfg["actor"]["distribution_cfg"].update(
            class_name="mjlab_microduck.tasks.qmini_birl_policy:TanhMeanGaussianDistribution",
            init_std=0.18,
        )
        cfg["algorithm"].update(
            class_name="mjlab_microduck.tasks.qmini_birl_policy:QMiniBirlPPO",
            num_learning_epochs=3, entropy_coef=0.0005, gamma=0.995,
        )
        runner = LookRunner(wrapper, cfg, log_dir=str(output_dir), device=args.device)
        runner.learn(num_learning_iterations=args.iterations)
    finally:
        env.close()


if __name__ == "__main__":
    main()
