"""Train the original QMini BIRL walking recipe on the mjlab QMini model."""

import argparse
from dataclasses import asdict, replace
from math import pi, tau
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv, mdp as lab_mdp
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, MetricsTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.lab_api.math import euler_xyz_from_quat, quat_apply_inverse
from tensordict import TensorDict

from mjlab_microduck.robot.qmini_constants import QMINI_FOOT_GEOMS, get_qmini_spec
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.qmini_birl_terrain import (
    HEIGHT_SPACING, TERRAIN_TILES, TILE_SAMPLES, TILE_SIZE, make_q2_terrain,
)
from mjlab_microduck.tasks.qmini_velocity_env_cfg import QMiniRlCfg, make_qmini_velocity_env_cfg
from qmini_training_log import training_log
from play_qmini_sdk_onnx import CONTROL_DT, JOINT_NAMES, REFERENCE


IMU_GRAVITY_Z = 9.8
HISTORY = 50
ANKLE_BODIES = ("ankle_pitch_l", "ankle_pitch_r")
ANKLE_HEIGHT_OFFSET = 0.10


def birl_robot_spec():
    spec = get_qmini_spec()
    for name in QMINI_FOOT_GEOMS:
        spec.geom(name).priority = 1
    return spec


class BirlImuHistory:
    """Sample delayed QMini measurements with per-substep velocity differences."""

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
        self.last_velocity = self.buffer.new_zeros((env.num_envs, 3))
        self.acceleration = self.buffer.new_zeros((*self.buffer.shape[:2], 3))
        self.acceleration_noise = torch.zeros_like(self.last_velocity)

    def quaternion(self):
        return self.robot.data.body_link_quat_w[:, self.body_id]

    def read(self):
        scene = self.robot.data
        quaternion = self.quaternion()
        gyro = quat_apply_inverse(quaternion, scene.body_link_ang_vel_w[:, self.body_id])
        return torch.cat((euler(quaternion)[:, :2], gyro,
                          scene.joint_pos[:, self.order], scene.joint_vel[:, self.order]), dim=1)

    def reset(self, env_ids=None):
        self.age[slice(None) if env_ids is None else env_ids] = 0

    def __call__(self, env):
        velocity = self.robot.data.body_com_lin_vel_w[:, self.body_id]
        delta = torch.where(self.age[:, None] > 0, velocity - self.last_velocity, 0.)
        accel = quat_apply_inverse(self.quaternion(), delta / env.physics_dt).clamp(-30., 30.)
        accel[:, 2] += IMU_GRAVITY_Z
        if env._sim_step_counter % 5 == 1:
            self.acceleration_noise.uniform_(-3., 3.)
        self.acceleration[self.index] = (accel + self.acceleration_noise).clamp(-30., 30.)
        self.last_velocity.copy_(velocity)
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

    def sample_acceleration(self, delay):
        index = (self.index - self.age.clamp(min=1, max=delay)) % self.acceleration.shape[0]
        sample = self.acceleration[index, self.env_ids]
        return torch.where(self.age[:, None] > 0, sample, sample.new_tensor([0., 0., IMU_GRAVITY_Z]))


def make_env_cfg(num_envs, seed):
    cfg = make_qmini_velocity_env_cfg()
    robot = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = replace(
        robot, spec_fn=birl_robot_spec,
        init_state=replace(robot.init_state, pos=(0., 0., 0.45),
                           joint_pos=dict(zip(JOINT_NAMES, REFERENCE.tolist(), strict=True))),
    )
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    cfg.sim.nconmax = 96
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = make_q2_terrain(seed)
    cfg.decimation = 15
    cfg.actions["joint_pos"].scale = 1.
    cfg.actions["joint_pos"].use_default_offset = False
    cfg.commands["twist"].rel_standing_envs = 0.
    cfg.commands["twist"].rel_forward_envs = 0.
    cfg.commands["twist"].rel_world_envs = 0.
    cfg.commands["twist"].init_velocity_prob = 0.
    cfg.observations.clear()
    contact = SceneEntityCfg("robot", geom_names=".*")
    cfg.events = {
        "reset_base": EventTermCfg(func=lab_mdp.reset_root_state_uniform, mode="reset", params={
            "pose_range": {
                "z": (0., 0.), **dict.fromkeys(("roll", "pitch", "yaw"), (-0.2, 0.2)),
                "x": (-1., 1.), "y": (-1., 1.),
            },
            "velocity_range": dict.fromkeys(("x", "y", "roll", "pitch", "yaw"), (-0.5, 0.5)) | {"z": (-0.2, 0.2)},
        }),
        "reset_joints": EventTermCfg(func=lab_mdp.reset_joints_by_offset, mode="reset", params={
            "position_range": (-0.1, 0.1), "velocity_range": (-0.5, 0.5),
        }),
        "contact_friction": EventTermCfg(func=dr.geom_friction, mode="startup", params={
            "ranges": (0.2, 1.5), "asset_cfg": contact, "shared_random": True,
        }),
        "contact_restitution": EventTermCfg(
            func=mdp.qmini_birl_randomize_contact_recovery, mode="startup", params={"asset_cfg": contact},
        ),
        "joint_friction": EventTermCfg(func=dr.joint_friction, mode="startup", params={
            "ranges": (0.8, 1.2), "operation": "scale",
        }),
        "joint_damping": EventTermCfg(func=dr.joint_damping, mode="startup", params={
            "ranges": (0.8, 1.2), "operation": "scale",
        }),
        "mass_inertia": EventTermCfg(func=mdp.qmini_birl_randomize_inertial_properties, mode="startup"),
        "motor_response": EventTermCfg(func=mdp.qmini_birl_randomize_motor_response, mode="reset"),
        "push": EventTermCfg(func=mdp.qmini_birl_push, mode="interval",
                             interval_range_s=(3., 3.), is_global_time=True),
    }
    cfg.rewards = {"birl": RewardTermCfg(func=mdp.qmini_birl_reward, weight=1.)}
    cfg.scene.sensors = (
        *[sensor for sensor in cfg.scene.sensors if sensor.name != "foot_height_scan"],
        ContactSensorCfg(
            name="birl_fall_contact",
            primary=ContactMatch(mode="body", pattern=("base_link", "hip_.*", "knee_.*"), entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"), reduce="netforce", num_slots=1,
        ),
    )
    cfg.terminations["fell_over"] = TerminationTermCfg(func=mdp.qmini_birl_fall)
    cfg.metrics = {
        "sdk_sensors": MetricsTermCfg(func=BirlImuHistory, per_substep=True),
        "birl_tracking": MetricsTermCfg(func=lambda env: env.qmini_birl.task_reward),
    }
    return cfg


def euler(quaternion):
    angles = torch.stack(euler_xyz_from_quat(quaternion.reshape(-1, 4)), dim=-1)
    angles = angles.reshape(*quaternion.shape[:-1], 3)
    return (angles + pi) % tau - pi


class BirlEnv(RslRlVecEnvWrapper):
    def __init__(self, env):
        super().__init__(env)
        env.qmini_birl = self
        self.num_actions = 12
        self.num_legs = 2
        self.sensors = env.qmini_sdk_sensors
        robot = env.scene["robot"]
        self.data = robot.data
        self.imu_body_id = self.sensors.body_id
        self.ankle_ids = [robot.body_names.index(name) for name in ANKLE_BODIES]
        # The compiler stores heightfield rows along world y and columns along x.
        # Read the same 0.1 m bins as the original reward, at the current foot XY.
        self.terrain_heights = None
        if env.sim.mj_model.nhfield:
            vertices = env.sim.mj_model.hfield_data.reshape(
                TERRAIN_TILES, TERRAIN_TILES, TILE_SAMPLES + 1, TILE_SAMPLES + 1
            )
            self.terrain_heights = torch.as_tensor(
                vertices[:, :, :TILE_SAMPLES, :TILE_SAMPLES], device=self.device
            ) * torch.as_tensor(
                env.sim.mj_model.hfield_size[:, 2].reshape(TERRAIN_TILES, TERRAIN_TILES, 1, 1),
                device=self.device, dtype=torch.float32,
            )
        self.action_order = [JOINT_NAMES.index(j) for j in env.action_manager.get_term("joint_pos").target_names]
        self.ref_joint_action = torch.tensor(REFERENCE, dtype=torch.float32, device=self.device)
        self.lower, self.upper = self.data.default_joint_pos_limits[0, self.sensors.order].unbind(-1)
        self.current_joint_act = self.ref_joint_action.expand(self.num_envs, -1).clone()
        self.gravity_reference = self.current_joint_act.new_tensor([0., 0., IMU_GRAVITY_Z])
        self.kp = self.current_joint_act.new_tensor([55., 105., 75., 45., 30.] * 2)
        self.kd = self.current_joint_act.new_tensor([0.3, 2.5, 0.3, 0.5, 0.25] * 2)
        self.torque_limits = self.current_joint_act.new_tensor([20., 60., 20., 20., 20.] * 2)
        self.foot_phase = self.current_joint_act.new_zeros(self.num_envs, 2)
        self.pm_f = torch.full_like(self.foot_phase, 0.5)
        self.last_foot_frc = torch.zeros_like(self.foot_phase)
        self.task_reward = self.foot_phase[:, 0].clone()
        self.action_history = [self.current_joint_act.clone() for _ in range(3)]
        self.net_out_history = [self.current_joint_act.new_zeros(self.num_envs, 12) for _ in range(3)]
        self.actor_history = self.current_joint_act.new_zeros(self.num_envs, 3, 43)
        self.critic_history = self.current_joint_act.new_zeros(self.num_envs, 3, 127)
        self.delays = (20, 20, 10)
        self.stationary_envs = torch.arange(self.num_envs, device=self.device) < max(
            1, round(self.num_envs * 96 / 4096)
        )
        self.reset_rows(torch.ones(self.num_envs, device=self.device, dtype=torch.bool))
        self.refresh_observations(torch.ones(self.num_envs, device=self.device, dtype=torch.bool))

    def reset_rows(self, done):
        self.current_joint_act[done] = self.ref_joint_action
        self.foot_phase[done] = torch.rand_like(self.foot_phase[done]) * tau
        self.pm_f[done] = 0.5
        self.last_foot_frc[done] = 0.
        for actions, output in zip(self.action_history, self.net_out_history, strict=True):
            actions[done] = self.ref_joint_action
            output[done] = 0.

    @property
    def imu_height(self):
        return self.data.body_link_pos_w[:, self.imu_body_id, 2]

    def read_base_pos(self):
        return self.data.body_link_pos_w[:, self.imu_body_id]

    def read_base_lin_vel(self, imu_quat):
        # Isaac Gym's rigid-body tensor reports position at the link origin
        # and linear velocity at its center of mass.
        velocity_w = self.data.body_com_lin_vel_w[:, self.imu_body_id]
        return quat_apply_inverse(imu_quat, velocity_w)

    def read_foot_lin_vel_w(self):
        return self.data.body_com_lin_vel_w[:, self.ankle_ids]

    def sample_ground(self, xy):
        """Original walking policy uses the lower corner of each grid cell."""
        edge = TERRAIN_TILES * TILE_SIZE / 2
        samples = ((xy + edge) / HEIGHT_SPACING).floor().long()
        sample_count = TERRAIN_TILES * TILE_SAMPLES
        inside = ((samples >= 0) & (samples < sample_count)).all(dim=-1)
        x, y = samples.clamp(0, sample_count - 1).unbind(-1)
        if self.terrain_heights is not None:
            ground_z = self.terrain_heights[x // TILE_SAMPLES, y // TILE_SAMPLES,
                                            y % TILE_SAMPLES, x % TILE_SAMPLES]
            return torch.where(inside, ground_z, 0.)
        return torch.zeros_like(xy[..., 0])

    def update_reward_state(self):
        data = self.data
        command = self.env.command_manager.get_command("twist")
        moving = (command.norm(dim=1) >= 0.15) & ~self.stationary_envs
        self.static_flag = moving[:, None].float()
        self.commands = command * self.static_flag * (command.abs() >= 0.15)
        self.base_pos = self.read_base_pos()
        imu_quat = self.sensors.quaternion()
        self.base_euler = euler(imu_quat)
        self.base_lin_vel = self.read_base_lin_vel(imu_quat)
        self.base_ang_vel = quat_apply_inverse(imu_quat, data.body_link_ang_vel_w[:, self.imu_body_id])
        self.base_acc = self.sensors.sample_acceleration(self.delays[1])
        self.joint_pos = data.joint_pos[:, self.sensors.order]
        self.joint_vel = data.joint_vel[:, self.sensors.order]
        self.react_tau = self.kp * (self.current_joint_act - self.joint_pos) - self.kd * self.joint_vel
        ankle_pos = data.body_link_pos_w[:, self.ankle_ids]
        foot_pos = ankle_pos.clone()
        foot_pos[..., 2] -= ANKLE_HEIGHT_OFFSET
        self.ground_z = self.sample_ground(foot_pos[..., :2])
        self.foot_height = foot_pos[..., 2] - self.ground_z
        heading = self.base_euler[:, 2]
        yaw_quat = torch.stack((torch.cos(heading / 2), torch.zeros_like(heading),
                                torch.zeros_like(heading), torch.sin(heading / 2)), dim=1)
        foot_heading = yaw_quat[:, None, :].expand(-1, len(self.ankle_ids), -1)
        self.base_pos_hd = quat_apply_inverse(yaw_quat, self.base_pos)
        self.foot_pos_hd = quat_apply_inverse(foot_heading, foot_pos).flatten(1)
        ankle_vel = self.read_foot_lin_vel_w()
        self.foot_vel = quat_apply_inverse(foot_heading, ankle_vel).flatten(1)
        self.foot_euler = euler(data.body_link_quat_w[:, self.ankle_ids]).flatten(1)
        self.foot_frc = self.env.scene["feet_ground_contact"].data.force.norm(dim=-1).clamp(max=1000.)
        self.foot_support_mask = self.foot_phase < 1.2 * pi
        self.foot_swing_mask = ~self.foot_support_mask

    def critic_height(self):
        return self.imu_height

    def refresh_observations(self, done):
        self.update_reward_state()
        if self.env.common_step_counter % 200 == 0:
            self.delays = tuple(torch.randint(lo, hi + 1, ()).item() for lo, hi in ((20, 50), (20, 50), (10, 40)))
        sensed = self.sensors.sample(self.delays)
        noisy_q = sensed[:, 5:15]
        command = self.commands[:, [0, 2]]
        phase, frequency = self.gait_observations()
        actor = torch.cat((command, sensed[:, :2], 0.5 * sensed[:, 2:5],
                           noisy_q - self.ref_joint_action, 0.1 * sensed[:, 15:],
                           self.current_joint_act - noisy_q, phase, frequency), dim=1).clamp(-3, 3)
        motor_output = self.net_out_history[-1][:, 2:] / 15.
        critic = torch.cat((
            command, command - torch.stack((self.base_lin_vel[:, 0], self.base_ang_vel[:, 2]), dim=1),
            self.base_lin_vel, self.base_euler[:, :2], 0.5 * self.base_ang_vel,
            self.joint_pos - self.ref_joint_action, 0.1 * self.joint_vel,
            self.current_joint_act - self.ref_joint_action, self.current_joint_act - noisy_q,
            phase, frequency, motor_output, self.foot_height.clamp(-0.5, 0.5) * 10.,
            (self.critic_height()[:, None] - 0.4) * 10., self.foot_vel.clamp(-8., 8.) * 0.5,
            self.base_acc.clamp(-20., 20.) * 0.2, self.foot_frc.clamp(0., 200.) * 0.01,
            motor_output, sensed[:, :2], 0.5 * sensed[:, 2:5],
            noisy_q - self.ref_joint_action, 0.1 * sensed[:, 15:], self.current_joint_act - noisy_q,
        ), dim=1)
        self.actor_history = torch.cat((self.actor_history[:, 1:], actor[:, None]), dim=1)
        self.critic_history = torch.cat((self.critic_history[:, 1:], critic[:, None]), dim=1)
        self.actor_history[done] = actor[done, None]
        self.critic_history[done] = critic[done, None]

    def get_observations(self):
        return TensorDict({"actor": self.actor_history.flatten(1),
                           "critic": self.critic_history.flatten(1)}, batch_size=[self.num_envs])

    def action_frequency(self, actions):
        return 2.0 + 1.5 * actions[:, :2]

    def gait_observations(self):
        phase = torch.cat((self.foot_phase.sin(), self.foot_phase.cos()), dim=1)
        return phase * self.static_flag, (self.pm_f * 0.3 - 1.) * self.static_flag

    def advance_gait(self, actions):
        self.pm_f = self.action_frequency(actions)
        self.foot_phase = (self.foot_phase + tau * CONTROL_DT * self.pm_f) % tau

    def step(self, actions):
        actions = actions.clamp(-1., 1.)
        self.advance_gait(actions)
        joint_rates = 15. * actions[:, 2:]
        self.current_joint_act = (self.current_joint_act + CONTROL_DT * joint_rates).clamp(self.lower, self.upper)
        self.action_history = self.action_history[1:] + [self.current_joint_act.clone()]
        self.net_out_history = self.net_out_history[1:] + [torch.cat((self.pm_f, joint_rates), dim=1)]
        _, reward, done, info = super().step(self.current_joint_act[:, self.action_order])
        self.reset_rows(done.bool())
        self.refresh_observations(done.bool())
        return self.get_observations(), reward, done, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=Path("logs/rsl_rl/qmini_birl_walk"))
    args = parser.parse_args()
    with training_log(args.output_dir):
        train(args)


def train(args):
    env = ManagerBasedRlEnv(make_env_cfg(args.num_envs, args.seed), device=args.device)
    try:
        wrapper = BirlEnv(env)
        cfg = asdict(QMiniRlCfg)
        cfg.update(seed=args.seed, logger="tensorboard", num_steps_per_env=24,
                   upload_model=False, save_interval=200, run_name=args.output_dir.name)
        for name in ("actor", "critic"):
            cfg[name].update(hidden_dims=(512, 256), activation="relu", obs_normalization=False)
        cfg["actor"]["distribution_cfg"].update(
            class_name="mjlab_microduck.tasks.qmini_birl_policy:TanhMeanGaussianDistribution",
            init_std=0.8,
        )
        cfg["algorithm"].update(
            class_name="mjlab_microduck.tasks.qmini_birl_policy:QMiniBirlPPO",
            num_learning_epochs=3, entropy_coef=0.0005, gamma=0.995,
        )
        runner = MjlabOnPolicyRunner(wrapper, cfg, log_dir=str(args.output_dir), device=args.device)
        runner.learn(num_learning_iterations=args.iterations)
        runner.export_policy_to_onnx(str(args.output_dir), filename="policy.onnx")
    finally:
        env.close()


if __name__ == "__main__":
    main()
