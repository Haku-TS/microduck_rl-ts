"""Train phase-free QMini head gestures through the original SDK interface."""

import argparse
from dataclasses import asdict, dataclass, replace
from math import radians
from pathlib import Path

import onnx
import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv, mdp as lab_mdp
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, MetricsTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import euler_xyz_from_quat, quat_apply_inverse
from tensordict import TensorDict

from mjlab_microduck.robot.qmini_constants import QMINI_BASE, QMINI_FOOT_GEOMS, QMINI_FOOT_SITES, get_qmini_spec
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.qmini_look_diagonal_env_cfg import make_qmini_look_diagonal_env_cfg
from mjlab_microduck.tasks.qmini_side_swing_env_cfg import STAND_JOINT_POS
from mjlab_microduck.tasks.qmini_velocity_env_cfg import QMiniRlCfg
from play_qmini_sdk_onnx import CONTROL_DT, JOINT_NAMES, REFERENCE

LIMIT = radians(25)
HISTORY = 50
OUTPUT_DIR = Path("logs/rsl_rl/qmini_sdk_look_roll_parallel")


class MixedLookCommand(mdp.QMiniLookCommand):
    def _resample_command(self, env_ids):
        previous = self.target[env_ids, 1:].abs().amax(dim=1) > 0
        super()._resample_command(env_ids)
        choices = self.target.new_tensor([
            [0, 1], [0, -1], [1, 0], [-1, 0], [1, 1], [1, -1], [-1, 1], [-1, -1],
        ])
        draw = torch.rand(len(env_ids), device=self.device)
        full = env_ids[draw < 0.45]
        self.target[full, 1:] = choices[torch.randint(len(choices), (len(full),), device=self.device)] * LIMIT
        idle = (env_ids < self.cfg.idle_envs) | (previous & (draw > 0.65))
        self.target[env_ids[idle]] = 0


@dataclass(kw_only=True)
class MixedLookCommandCfg(mdp.QMiniLookCommandCfg):
    idle_envs: int

    def build(self, env):
        return MixedLookCommand(self, env)


class DelayedSensors:
    """1 ms sensor history with the original QMini delay and noise ranges."""

    def __init__(self, cfg, env):
        self.robot = env.scene["robot"]
        self.body_id = self.robot.body_names.index("imu_in_torso")
        self.order = [self.robot.joint_names.index(j) for j in JOINT_NAMES]
        self.buffer = torch.zeros((HISTORY, env.num_envs, 25), device=env.device)
        self.index = 0
        self.age = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.env_ids = torch.arange(env.num_envs, device=env.device)
        self.noise_scale = self.buffer.new_tensor([0.15] * 2 + [0.3] * 3 + [0.1] * 10 + [1.2] * 10)
        self.noise = torch.zeros_like(self.buffer[0])
        env.qmini_sdk_sensors = self

    def quaternion(self):
        return self.robot.data.body_link_quat_w[:, self.body_id]

    def read(self):
        data = self.robot.data
        quaternion = self.quaternion()
        roll, pitch, _ = euler_xyz_from_quat(quaternion)
        gyro = quat_apply_inverse(quaternion, data.body_link_ang_vel_w[:, self.body_id])
        return torch.cat((roll[:, None], pitch[:, None], gyro,
                          data.joint_pos[:, self.order], data.joint_vel[:, self.order]), dim=1)

    def reset(self, env_ids=None):
        self.age[slice(None) if env_ids is None else env_ids] = 0

    def __call__(self, env):
        if env._sim_step_counter % 5 == 1:
            self.noise.uniform_(-1, 1).mul_(self.noise_scale)
        self.buffer[self.index] = self.read() + self.noise
        self.index = (self.index + 1) % HISTORY
        self.age.add_(1).clamp_(max=HISTORY)
        return torch.zeros_like(self.age, dtype=torch.float32)

    def sample(self, delays):
        angle, rate, joint = [(self.index - self.age.clamp(min=1, max=d)) % HISTORY for d in delays]
        delayed = torch.cat((self.buffer[angle, self.env_ids, :2],
                             self.buffer[rate, self.env_ids, 2:5],
                             self.buffer[joint, self.env_ids, 5:]), dim=1)
        return torch.where(self.age[:, None] > 0, delayed, self.read())


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def randomize_inertial_properties(env, env_ids):
    robot = env.scene["robot"]
    env_ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    ids = robot.indexing.body_ids
    base = robot.body_names.index(QMINI_BASE)
    shape = (len(env_ids), 1)
    scale = torch.empty(shape, device=env.device).uniform_(0.5, 1.5).expand(-1, len(ids)).clone()
    scale[:, base].uniform_(0.4, 1.7)
    inertia = torch.empty(shape + (1,), device=env.device).uniform_(0.5, 1.5)
    env.sim.model.body_mass[env_ids[:, None], ids] = env.sim.get_default_field("body_mass")[ids] * scale
    env.sim.model.body_inertia[env_ids[:, None], ids] = env.sim.get_default_field("body_inertia")[ids] * inertia


@requires_model_fields("actuator_gainprm", "actuator_biasprm")
def randomize_motor_response(env, env_ids):
    ids = torch.cat([actuator.global_ctrl_ids for actuator in env.scene["robot"].actuators])
    strength, kp, kd = torch.empty((3, len(env_ids), len(ids)), device=env.device).uniform_(0.8, 1.2)
    gain = env.sim.get_default_field("actuator_gainprm")[ids, 0]
    bias = env.sim.get_default_field("actuator_biasprm")[ids]
    env.sim.model.actuator_gainprm[env_ids[:, None], ids, 0] = gain * strength * kp
    env.sim.model.actuator_biasprm[env_ids[:, None], ids, 1] = bias[:, 1] * strength * kp
    env.sim.model.actuator_biasprm[env_ids[:, None], ids, 2] = bias[:, 2] * strength * kd


@requires_model_fields("geom_solref")
def randomize_contact_recovery(env, env_ids, asset_cfg):
    env_ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    ids = env.scene[asset_cfg.name].indexing.geom_ids[asset_cfg.geom_ids]
    # Approximate restitution as the damping ratio of a compliant contact.
    log_restitution = torch.empty((len(env_ids), 1), device=env.device).uniform_(1e-5, 0.1).log()
    damping = -log_restitution / (log_restitution.square() + torch.pi**2).sqrt()
    env.sim.model.geom_solref[env_ids[:, None], ids, 1] = damping


def training_robot_spec():
    spec = get_qmini_spec()
    for name in QMINI_FOOT_GEOMS:
        spec.geom(name).priority = 1
    return spec


def make_env_cfg(num_envs, seed):
    cfg = make_qmini_look_diagonal_env_cfg()
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    cfg.decimation = round(CONTROL_DT / cfg.sim.mujoco.timestep)
    cfg.episode_length_s = 12.0
    cfg.curriculum.clear()
    stance = STAND_JOINT_POS | {"hip_roll_l": -0.1 + radians(7), "hip_roll_r": 0.1 - radians(7)}
    robot = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = replace(
        robot, spec_fn=training_robot_spec, init_state=replace(robot.init_state, joint_pos=stance),
    )
    cfg.actions["joint_pos"].scale = 1.0
    cfg.actions["joint_pos"].use_default_offset = False
    cfg.commands["twist"] = MixedLookCommandCfg(
        ranges=((0., 0.), (-LIMIT, LIMIT), (-LIMIT, LIMIT)), rate=radians(32),
        pitch_rate=radians(20), resampling_time_range=(3.5, 5.0), zero_command_prob=0.12,
        idle_envs=min(96, max(1, round(num_envs * 96 / 4096))),
    )
    cfg.observations["actor"].enable_corruption = False
    cfg.metrics["sdk_sensors"] = MetricsTermCfg(func=DelayedSensors, per_substep=True)
    feet = SceneEntityCfg("robot", geom_names=QMINI_FOOT_GEOMS)
    cfg.events = {
        "reset_base": EventTermCfg(func=lab_mdp.reset_root_state_uniform, mode="reset", params={
            "pose_range": {"z": (0., 0.01), **dict.fromkeys(("roll", "pitch", "yaw"), (-0.2, 0.2))},
            "velocity_range": dict.fromkeys(("x", "y", "roll", "pitch", "yaw"), (-0.5, 0.5)) | {"z": (-0.2, 0.2)},
        }),
        "reset_joints": EventTermCfg(func=lab_mdp.reset_joints_by_offset, mode="reset",
                                   params={"position_range": (-0.1, 0.1), "velocity_range": (-2., 2.)}),
        "contact_friction": EventTermCfg(func=dr.geom_friction, mode="startup", params={
            "ranges": (0.2, 1.5), "asset_cfg": feet, "shared_random": True,
        }),
        "contact_restitution": EventTermCfg(func=randomize_contact_recovery, mode="startup", params={"asset_cfg": feet}),
        "joint_friction": EventTermCfg(func=dr.joint_friction, mode="startup", params={"ranges": (0.8, 1.2)}),
        "joint_damping": EventTermCfg(func=dr.joint_damping, mode="startup", params={"ranges": (0.8, 1.2)}),
        "mass_inertia": EventTermCfg(func=randomize_inertial_properties, mode="startup"),
        "motor_response": EventTermCfg(func=randomize_motor_response, mode="reset"),
        "push": EventTermCfg(func=mdp.qmini_sdk_look_push, mode="interval",
                             interval_range_s=(3., 3.), is_global_time=True),
    }
    cfg.rewards = {
        **{name: cfg.rewards[name] for name in ("height", "joint_limits", "action_acceleration")},
        "look": RewardTermCfg(func=mdp.qmini_sdk_look_tracking, weight=9.0),
        "roll_offset": RewardTermCfg(func=mdp.qmini_sdk_look_roll_cost, weight=-0.35),
        "foot_parallel": RewardTermCfg(func=mdp.qmini_sdk_look_foot_parallel_cost, weight=-0.2, params={
            "asset_cfg": SceneEntityCfg("robot", site_names=QMINI_FOOT_SITES, preserve_order=True),
            "sensor_name": "feet_ground_contact",
        }),
        "idle_stance": RewardTermCfg(func=mdp.qmini_sdk_look_idle_stance, weight=0.6),
        "stay": RewardTermCfg(func=mdp.qmini_sdk_look_translation, weight=-1.0),
        "settled_motion": RewardTermCfg(func=mdp.qmini_sdk_look_stillness, weight=-0.4),
        "fall": RewardTermCfg(func=lab_mdp.is_terminated, weight=-40.0),
    }
    return cfg


class SdkLookEnv(RslRlVecEnvWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.sensors = env.qmini_sdk_sensors
        self.robot = env.scene["robot"].data
        self.reference = torch.as_tensor(REFERENCE, dtype=torch.float32, device=self.device)
        self.order = [JOINT_NAMES.index(j) for j in env.action_manager.get_term("joint_pos").target_names]
        self.limits = self.robot.default_joint_pos_limits[0, self.sensors.order]
        self.angles = self.robot.default_joint_pos[:, self.sensors.order].clone()
        self.history = torch.zeros((self.num_envs, 3, 43), device=self.device)
        self.delays = (20, 20, 10)
        env.qmini_look_origin = self.robot.heading_w.clone()
        self.refresh(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))

    def refresh(self, done):
        if self.env.common_step_counter % 200 == 0:
            self.delays = tuple(torch.randint(lo, hi + 1, ()).item() for lo, hi in ((20, 50), (20, 50), (10, 40)))
        self.angles[done] = self.robot.default_joint_pos[done][:, self.sensors.order]
        self.env.qmini_look_origin[done] = self.robot.heading_w[done]
        sensed = self.sensors.sample(self.delays)
        command = self.env.command_manager.get_term("twist").target[:, 1:] / LIMIT
        pitch, yaw = command.unbind(dim=1)
        vx = torch.where(pitch >= 0, 0.5 * pitch, 0.3 * pitch)
        active = vx.square() + yaw.square() >= 0.15**2
        # The gesture actor receives a stationary command anywhere inside the SDK deadzone.
        pose_command = torch.stack((vx, yaw), dim=1) * active[:, None]
        q = sensed[:, 5:15]
        frame = torch.cat((pose_command, sensed[:, :2], 0.5 * sensed[:, 2:5],
                           q - self.reference, 0.1 * sensed[:, 15:], self.angles - q,
                           torch.zeros((self.num_envs, 6), device=self.device)), dim=1).clamp(-3, 3)
        self.history = torch.cat((self.history[:, 1:], frame[:, None]), dim=1)
        self.history[done] = frame[done, None]

    def format_obs(self, obs):
        return TensorDict({"actor": self.history.flatten(1), "critic": obs["critic"]}, batch_size=[self.num_envs])

    def get_observations(self):
        return self.format_obs(self.env.observation_manager.compute())

    def step(self, actions):
        self.angles = (self.angles + (15 * CONTROL_DT) * actions.clamp(-1, 1)).clamp(
            self.limits[:, 0], self.limits[:, 1],
        )
        obs, reward, done, info = super().step(self.angles[:, self.order])
        self.refresh(done.bool())
        return self.format_obs(obs), reward, done, info


class DeploymentActor(torch.nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor
        mask = torch.ones((1, 3, 43), dtype=torch.bool)
        mask[:, :, 37:] = False
        self.register_buffer("mask", mask.flatten(1))

    def forward(self, obs):
        frame = torch.where(self.mask, obs, 0.).reshape(-1, 3, 43)
        command = frame[:, :, :2]
        active = command.square().sum(dim=2, keepdim=True) >= 0.15**2
        obs = torch.cat((torch.where(active, command, 0.0), frame[:, :, 2:]), dim=2).flatten(1)
        velocity = self.actor(obs).clamp(-1., 1.)
        return torch.cat((torch.full_like(velocity[:, :2], -1.0), velocity), dim=1)


class LookRunner(MjlabOnPolicyRunner):
    def save(self, path, infos=None):
        super().save(path, infos)
        checkpoint = Path(path)
        deployment = DeploymentActor(self.alg.get_policy().as_onnx(verbose=False).cpu().eval())
        pending = checkpoint.parent / ".latest.onnx"
        torch.onnx.export(deployment, torch.zeros(1, 129), str(pending), opset_version=13,
                          input_names=["input"], output_names=["output"], dynamo=False)
        onnx.checker.check_model(str(pending))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(pending), options, providers=["CPUExecutionProvider"])
        assert session.get_inputs()[0].shape == [1, 129]
        assert session.get_outputs()[0].shape == [1, 12]
        pending.replace(checkpoint.parent / "latest.onnx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    env = ManagerBasedRlEnv(make_env_cfg(args.num_envs, args.seed), device=args.device)
    try:
        config = asdict(QMiniRlCfg)
        config.update(seed=args.seed, num_steps_per_env=24, logger="tensorboard",
                      upload_model=False, save_interval=200, run_name=args.output_dir.name)
        config["actor"].update(hidden_dims=(512, 256), activation="relu", obs_normalization=False)
        config["actor"]["distribution_cfg"]["init_std"] = 0.18
        config["critic"].update(hidden_dims=(512, 256), activation="relu")
        config["algorithm"].update(num_learning_epochs=3, entropy_coef=0.0005, gamma=0.995)
        runner = LookRunner(SdkLookEnv(env), config, log_dir=str(args.output_dir), device=args.device)
        with torch.no_grad():
            output = runner.alg.get_policy().mlp[-1]
            output.weight.zero_()
            output.bias.zero_()
        runner.learn(num_learning_iterations=args.iterations)
    finally:
        env.close()


if __name__ == "__main__":
    main()
