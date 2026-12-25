"""Train a sampled fixed-foot transition or static hold per episode."""

import argparse
from dataclasses import asdict, replace
from math import pi, radians
from pathlib import Path

import mujoco
import numpy as np
import torch
import onnx
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import MetricsTermCfg, RewardTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.sensor import ContactMatch
from mjlab.managers import SceneEntityCfg
from mjlab.managers.event_manager import requires_model_fields
from train_qmini_birl import birl_robot_spec, ANKLE_BODIES
from mjlab.rl import MjlabOnPolicyRunner

from train_qmini_birl import BirlEnv, BirlImuHistory, QMiniRlCfg, euler, make_env_cfg
from mjlab_microduck.tasks.qmini_birl_terrain import HEIGHT_SPACING, TERRAIN_TILES, TILE_SAMPLES
from qmini_training_log import training_log
from play_qmini_sdk_onnx import CONTROL_DT, JOINT_NAMES

YAW_LIMIT = radians(15)
PITCH_LIMIT = radians(30)
PITCH_MIN = -25. / 30.  # Normalized by the positive limit.
GAMMA = 0.995
REFERENCE_STANCE_WIDTH = 0.320
STAGGER_TOLERANCE = 0.030
TRANSITION_SECONDS = 2.
EPISODE_SECONDS = 4.
HOLD_SECONDS = 8.
NEUTRAL_INDEX = 6 * 12 + 5


# Heel, center, toe, two pads per row. Dimensions in metres.
PAD_NAMES = tuple(f"sole_{side}_{i}" for side in "lr" for i in range(6))
PAD_X = 0.052
PAD_Y = 0.023


def rubber_spec():
    spec = birl_robot_spec()
    for side, offset in (("l", -0.012), ("r", 0.012)):
        spec.delete(spec.geom("foot_collision_" + side))
        body = spec.body("ankle_pitch_" + side)
        for i in range(6):
            x = (i // 2 - 1) * PAD_X
            y = offset + (2 * (i % 2) - 1) * PAD_Y
            bottom = -0.0945 + (0.001 if x else 0.)
            body.add_geom(name=f"sole_{side}_{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                          size=[0.012, 0., 0.], pos=[x, y, bottom + 0.012],
                          density=0., priority=1, group=3, rgba=[0., 0., 0., 0.],
                          solref=[0.019, 1.], solimp=[0.7, 0.7, 0.005, 0.5, 2.])
    return spec


@requires_model_fields("geom_solref")
def rubber_response(env, env_ids, asset_cfg):
    # Shared within each robot to avoid a built-in left/right bias.
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ids = env.scene["robot"].indexing.geom_ids[asset_cfg.geom_ids]
    values = torch.empty((len(env_ids), 1, 2), device=env.device)
    values[..., 0].uniform_(0.017, 0.021)
    values[..., 1].uniform_(0.95, 1.05)
    env.sim.model.geom_solref[env_ids[:, None], ids] = values


def pad_tilt(clearance):
    # Compare matching rows/columns after subtracting local ground and pad crown.
    rows = clearance.reshape(*clearance.shape[:-1], 3, 2)
    pitch = ((rows[..., 2, :] - rows[..., 0, :]).mean(-1) / (2 * PAD_X))
    roll = ((rows[..., 1] - rows[..., 0]).mean(-1) / (2 * PAD_Y))
    return torch.stack((pitch, roll), -1).clamp(-1., 1.).asin()


def wrap(angle):
    return (angle + pi) % (2 * pi) - pi


def foot_heading(angles):
    return torch.atan2(angles.sin().sum(-1), angles.cos().sum(-1))


def relative_yaw(torso, feet):
    return wrap(torso - foot_heading(feet))


class LookImuHistory(BirlImuHistory):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.ankle_ids = [self.robot.body_names.index(name) for name in ANKLE_BODIES]
        self.yaw_history = self.buffer.new_zeros(self.buffer.shape[:2])

    def foot_yaws(self):
        return euler(self.robot.data.body_link_quat_w[:, self.ankle_ids])[..., 2]

    def current_yaw(self):
        return relative_yaw(euler(self.quaternion())[:, 2], self.foot_yaws())

    def __call__(self, env):
        # Delay the whole measurement so both orientations share one timestamp.
        self.yaw_history[self.index] = self.current_yaw()
        return super().__call__(env)

    def yaw(self, delay):
        index = (self.index - self.age.clamp(min=1, max=delay)) % self.yaw_history.shape[0]
        return torch.where(self.age > 0, self.yaw_history[index, self.env_ids],
                           self.current_yaw())


def initial_pose_bank():
    """Recover full root poses from the ideal-view fixed-foot IK joint grid."""
    model = rubber_spec().compile()
    data = mujoco.MjData(model)
    if tuple(model.joint(i).name for i in range(1, model.njnt)) != tuple(JOINT_NAMES):
        raise ValueError("Unexpected QMini joint order")
    ankles = [model.body(name).id for name in ANKLE_BODIES]
    pads = [model.geom(name).id for name in PAD_NAMES]
    rows = np.loadtxt(Path(__file__).with_name("qmini_look_v8.csv"), delimiter=",")
    poses, soles = [], []
    for yaw, pitch, *angles, _ in rows:
        quat = np.empty(4)
        mujoco.mju_euler2Quat(quat, np.radians([yaw, -pitch, 0.]), "zyx")
        data.qpos[:] = np.r_[0., 0., 0., quat, angles]
        mujoco.mj_fwdPosition(model, data)
        # Align ankle midpoint to the local origin and the lowest rubber pad to ground.
        bottom = data.geom_xpos[pads].copy()
        bottom[:, 2] -= model.geom_size[pads, 0]
        offset = -np.r_[data.xpos[ankles, :2].mean(0), bottom[:, 2].min()]
        poses.append(np.r_[offset, quat, angles])
        soles.append(bottom + offset)
    return np.stack(poses), np.stack(soles)


def spawn_sites(env, soles):
    """Choose nearby terrain sites with comparable support under both feet."""
    xy = env.scene.env_origins[:, :2]
    model = env.sim.mj_model
    if not model.nhfield:
        return xy, None
    heights = model.hfield_data.reshape(TERRAIN_TILES, TERRAIN_TILES, TILE_SAMPLES + 1, TILE_SAMPLES + 1)
    heights = (heights[:, :, :-1, :-1] * model.hfield_size[:, 2, None, None].reshape(
        TERRAIN_TILES, TERRAIN_TILES, 1, 1))
    heights = torch.as_tensor(heights, device=env.device, dtype=torch.float32)
    # Search once per tile, not per reset. Flat tiles keep their original center.
    origins, inverse = xy.unique(dim=0, return_inverse=True)
    offsets = torch.arange(-5, 6, device=env.device) * HEIGHT_SPACING
    offsets = torch.cartesian_prod(offsets, offsets)
    sites = origins[:, None, :] + offsets
    ground = terrain_height(heights, sites[:, :, None, :] + soles[NEUTRAL_INDEX, :, :2])
    base = (ground - soles[NEUTRAL_INDEX, :, 2]).reshape(len(origins), -1, 2, 6)
    peaks = base.amax(-1)
    score = ((peaks[..., 0] - peaks[..., 1]).abs()
             + .25 * (ground.amax(-1) - ground.amin(-1)) + .0001 * offsets.norm(dim=1))
    best = sites[torch.arange(len(origins), device=env.device), score.argmin(1)]
    return best[inverse], heights


def reset_stance(env, env_ids, random_start=True, *, sampler=None):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if not hasattr(env, "look_spawn"):
        poses, soles = [torch.as_tensor(x, device=env.device, dtype=torch.float32)
                        for x in initial_pose_bank()]
        sites, heights = spawn_sites(env, soles)
        env.look_spawn = poses, soles, sites, heights
        env.look_start = torch.zeros(env.num_envs, 2, device=env.device)
        env.look_end = torch.zeros_like(env.look_start)
        env.look_hold = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    poses, soles, sites, heights = env.look_spawn
    idx, start, end, hold = (sampler or sample_episode)(len(env_ids), env.device, random_start)
    env.look_start[env_ids] = start
    env.look_end[env_ids] = end
    env.look_hold[env_ids] = hold
    pose = poses[idx]
    xy = sites[env_ids]
    pose[:, :2] += xy
    if heights is not None:
        pads = soles[idx]
        ground = terrain_height(heights, xy[:, None, :] + pads[..., :2])
        pose[:, 2] += (ground - pads[..., 2]).amax(1)
    robot = env.scene["robot"]
    robot.write_root_link_pose_to_sim(pose[:, :7], env_ids=env_ids)
    robot.write_root_link_velocity_to_sim(torch.zeros_like(pose[:, :6]), env_ids=env_ids)
    robot.write_joint_state_to_sim(pose[:, 7:], torch.zeros_like(pose[:, 7:]), env_ids=env_ids)


def terrain_height(heights, xy):
    """MuJoCo splits each heightfield cell along the (0,0) to (1,1) diagonal."""
    if heights is None:
        return torch.zeros_like(xy[..., 0])
    tiles_x, tiles_y, ny, nx = heights.shape
    x, y = (xy / HEIGHT_SPACING).unbind(-1)
    x, y = x + tiles_x * nx / 2, y + tiles_y * ny / 2
    inside = (x >= 0) & (x < tiles_x * nx) & (y >= 0) & (y < tiles_y * ny)
    i, j = x.floor().long(), y.floor().long()
    u, v = x - i, y - j
    tx, ty = (i // nx).clamp(0, tiles_x-1), (j // ny).clamp(0, tiles_y-1)
    i, j = i % nx, j % ny
    # Q2 pads the final row and column by repeating their last vertices.
    ii, jj = (i + 1).clamp_max(nx-1), (j + 1).clamp_max(ny-1)
    a, b = heights[tx, ty, j, i], heights[tx, ty, j, ii]
    c, d = heights[tx, ty, jj, i], heights[tx, ty, jj, ii]
    z = a + (b-a)*u + (c-a)*v + torch.minimum(u, v)*(d-b-c+a)
    return torch.where(inside, z, 0.)


def huber(x):
    clipped = x.clamp_max(1.)
    return x - clipped + .5 * clipped.square()


def height_cost(height):
    return huber(((.41 - height).clamp_min(0.) + (height - .44).clamp_min(0.)) / .025)


def tracking_score(error, sigma, span):
    return .6 * torch.exp(-(error / sigma).square()) + .4 * (1. - error.abs() / span).clamp_min(0.)


def stance_errors(feet, origin, heading):
    # Project onto the current foot axes. Allow 3 cm of relative stagger without
    # penalizing the same displacement twice via separate fore/aft anchors.
    forward = torch.stack((heading.cos(), heading.sin()), 1)
    left = torch.stack((-heading.sin(), heading.cos()), 1)
    offset = feet - origin[:, None]
    x = (offset * forward[:, None]).sum(-1)
    y = (offset * left[:, None]).sum(-1)
    lateral = y - y.new_tensor([.5, -.5]) * REFERENCE_STANCE_WIDTH
    stagger = (x[:, 0] - x[:, 1]).abs()
    drift = x.mean(1).abs()
    cost = (huber((lateral.abs() - .005).clamp_min(0.) / .025).mean(1)
            + huber((drift - .015).clamp_min(0.) / .035)
            + huber((stagger - STAGGER_TOLERANCE).clamp_min(0.) / .035))
    return cost, stagger, torch.sqrt(x.square() + lateral.square()), y[:, 0] - y[:, 1]


def heading_cost(error):
    return huber((error.abs() - radians(2)).clamp_min(0.) / radians(8)).mean(1)


def pose_tracking(pose, target):
    # Two knees carry twice the weight of each other servo in one normalized score.
    squared = (pose - target).square()
    error = (squared.sum(1) + squared[:, 3] + squared[:, 8]) / 12.
    return (-error / 0.22**2).exp()


def angular_cost(body_rate, settled):
    # Roll is never commanded. Relax pitch/yaw during transitions and sweeps.
    roll = (body_rate[:, 0] / 0.6).square()
    turn = (body_rate[:, 1:] / 0.6).square().sum(1)
    return (roll + (0.15 + 0.85 * settled) * turn).clamp_max(1.)


def look_metric(env, name):
    return env.qmini_birl.look_metrics[name]


def reference_table(device):
    # 2.5 degree yaw / 5 degree pitch IK grid in SDK order, with IMU height measured above the soles.
    rows = np.loadtxt(Path(__file__).with_name("qmini_look_v8.csv"), delimiter=",")
    angles = np.array([(y, p) for y in np.arange(-15, 15.1, 2.5) for p in range(-25, 31, 5)])
    if (rows.shape != (156, 13) or not np.isfinite(rows).all()
            or not np.array_equal(rows[:, :2], angles)
            or not np.all((rows[:, -1] >= .41) & (rows[:, -1] <= .44))):
        raise ValueError("Invalid QMini reference grid, command order or IMU height in meters")
    return torch.as_tensor(rows[:, 2:].reshape(13, 12, 11), device=device, dtype=torch.float32)


def reference_at(table, goal):
    u = (goal[:, 0].clamp(-1., 1.) + 1.) * 6
    v = goal[:, 1].clamp(PITCH_MIN, 1.) * 6 + 5
    i, j = u.long().clamp_max(11), v.long().clamp_max(10)
    a, b = (u - i)[:, None], (v - j)[:, None]
    return torch.lerp(torch.lerp(table[i, j], table[i + 1, j], a),
                      torch.lerp(table[i, j + 1], table[i + 1, j + 1], a), b)


def sample_endpoint(start):
    # Independent uniform yaw and pitch, including the asymmetric pitch limits.
    random = torch.rand_like(start)
    return torch.stack((2. * random[:, 0] - 1.,
                        PITCH_MIN + (1. - PITCH_MIN) * random[:, 1]), 1)


def sample_episode(count, device, random_start=True):
    # Percentages apply at reset, independent of episode duration.
    bucket = torch.randint(100, (count,), device=device)
    idx = torch.randint(156, (count,), device=device)
    yaw_only = (bucket >= 55) & (bucket < 65)
    pitch_only = (bucket >= 65) & (bucket < 75)
    extreme = (bucket >= 75) & (bucket < 85)
    hold = bucket >= 95
    idx = torch.where(yaw_only, idx // 12 * 12 + 5, idx)
    idx = torch.where(pitch_only, 6 * 12 + idx % 12, idx)
    idx = torch.where((bucket >= 85) & ~hold, NEUTRAL_INDEX, idx)
    if not random_start:
        idx.fill_(NEUTRAL_INDEX)
        hold.zero_()
    start = torch.stack(((idx // 12 - 6) / 6., (idx % 12 - 5) / 6.), 1)
    end = sample_endpoint(start)  # 0..39 unrestricted, 85..94 from neutral
    end[(bucket >= 40) & (bucket < 55)] = 0.
    end[yaw_only, 1] = 0.
    end[pitch_only, 0] = 0.
    edge = torch.randint(8, (count,), device=device)
    limits = start.new_tensor([[-1, 0], [1, 0], [0, PITCH_MIN], [0, 1],
                               [-1, PITCH_MIN], [-1, 1], [1, PITCH_MIN], [1, 1]])
    end = torch.where(extreme[:, None], limits[edge], end)
    end = torch.where(hold[:, None], start, end)
    return idx, start, end, hold


def look_timeout(env):
    return env.episode_length_buf >= torch.where(
        env.look_hold, env.max_episode_length, int(np.ceil(EPISODE_SECONDS / env.step_dt)))


def transition_goal(start, end, age):
    u = (age / TRANSITION_SECONDS).clamp(0., 1.)
    blend = (u.pow(3) * (10. + u * (6. * u - 15.))).clamp(0., 1.)
    return torch.lerp(start, end, blend[:, None])


def term(env, name):
    look = env.qmini_birl
    if look.reward_step != env.common_step_counter:
        look.measure_reward()
        look.reward_step = env.common_step_counter
    return look.reward_terms[name]


WEIGHTS = {
    "yaw_tracking": 2.5, "pitch_tracking": 3., "pose_tracking": 1., "roll": -.6,
    "foot_position": -1.5, "foot_heading": -1., "foot_flatness": -.5,
    "support": .5, "slip": -.3, "height_range": -1.,
    "body_motion": -.4, "smooth": -.3, "limits": -.5, "fall": -5. / CONTROL_DT,
}


def make_look_cfg(num_envs, seed, *, random_start=True):
    cfg = make_env_cfg(num_envs, seed)
    if random_start:
        cfg.episode_length_s = HOLD_SECONDS
        cfg.terminations["time_out"].func = look_timeout
    cfg.commands["twist"].debug_vis = False
    cfg.scene.terrain.terrain_generator.sub_terrains["q2"].mixed_stance = True
    neutral = reference_table("cpu")[6, 5]
    robot = cfg.scene.entities["robot"]
    # Level torso: IMU origin is 15 mm above the root in robot.xml.
    initial = replace(robot.init_state, pos=(0., 0., float(neutral[10]) - 0.015),
                      joint_pos=dict(zip(JOINT_NAMES, neutral[:10].tolist(), strict=True)))
    cfg.scene.entities["robot"] = replace(robot, init_state=initial, spec_fn=rubber_spec)
    feet = next(x for x in cfg.scene.sensors if x.name == "feet_ground_contact")
    feet.primary = ContactMatch(mode="body", pattern=ANKLE_BODIES, entity="robot")
    cfg.scene.sensors += (replace(feet, name="sole_load", track_air_time=False,
                                  primary=ContactMatch(mode="geom", pattern=PAD_NAMES, entity="robot")),)
    response = cfg.events["contact_restitution"]
    response.func = rubber_response
    response.params = {"asset_cfg": SceneEntityCfg("robot", geom_names=PAD_NAMES)}
    reset = cfg.events["reset_base"]
    reset.func = reset_stance
    reset.params = {"random_start": random_start}
    cfg.events.pop("reset_joints")
    cfg.events.pop("push")
    cfg.metrics = {"sdk_sensors": MetricsTermCfg(func=LookImuHistory, per_substep=True)}
    for name in ("imu_height_cm", "target_height_cm", "height_error_cm", "low_4cm_fraction",
                 "yaw_error_deg", "pitch_error_deg", "stagger_cm", "width_cm", "toe_error_deg", "pivot_deg",
                 "left_drift_cm", "right_drift_cm", "height_outside", "joint_speed_rms", "impact",
                 "load_imbalance", "action_jerk_rms", "stance_drift_cm",
                 "left_pitch_deg", "right_pitch_deg", "left_roll_deg", "right_roll_deg", "edge_support", "double_flat",
                 "quiet_pitch_rate", "quiet_roll_rate"):
        cfg.metrics[name] = MetricsTermCfg(func=look_metric, params={"name": name})
    cfg.rewards = {
        name: RewardTermCfg(func=term, weight=weight, params={"name": name})
        for name, weight in WEIGHTS.items()
    }
    return cfg


class LookEnv(BirlEnv):
    def sample_ground(self, xy):
        return terrain_height(self.terrain_heights, xy)

    def critic_height(self):
        return self.imu_height - self.ground_z.mean(dim=1)

    def reset(self):
        _, info = super().reset()
        done = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.reset_rows(done)
        self.refresh_observations(done)
        return self.get_observations(), info

    def reset_rows(self, done):
        super().reset_rows(done)
        self.pm_f[done] = 0.
        if not hasattr(self, "initial_heading"):
            self.initial_heading = torch.zeros(self.num_envs, device=self.device)
            self.goal = torch.zeros(self.num_envs, 2, device=self.device)
            self.goal_age = torch.zeros_like(self.initial_heading)
            self.start_goal = torch.zeros_like(self.goal)
            self.end_goal = torch.zeros_like(self.goal)
            self.goal_rate = torch.zeros_like(self.goal)
            self.previous_contact = torch.zeros(self.num_envs, 2, device=self.device, dtype=torch.bool)
            self.reward_step = -1
            self.reward_terms = {}
            body_ids = self.env.scene["robot"].indexing.body_ids
            self.body_ids = body_ids
            model = self.env.sim.mj_model
            self.pad_ids = [model.geom("robot/" + name).id for name in PAD_NAMES]
            self.crown = self.goal.new_tensor([.001, .001, 0., 0., .001, .001])
            self.references = reference_table(self.device)
            self.stance_origin = torch.zeros_like(self.goal)
        # Match the initial position command and history to the sampled pose.
        # No feedforward, residual action or fixed servo offset.
        start = self.env.look_start[done]
        self.start_goal[done] = start
        self.end_goal[done] = self.env.look_end[done]
        initial = self.data.joint_pos[done][:, self.sensors.order]
        self.current_joint_act[done] = initial
        for frame in self.action_history:
            frame[done] = initial
        masses = self.env.sim.model.body_mass[:, self.body_ids]
        self.weight = masses.sum(dim=1) * 9.81
        self.mass_fraction = (masses / masses.sum(dim=1, keepdim=True)).unsqueeze(-1)
        self.stance_origin[done] = self.data.body_link_pos_w[:, self.ankle_ids, :2].mean(1)[done]
        self.goal[done] = start
        self.goal_rate[done] = 0.
        # Anchor only the anti-pivot penalty to the reset stance.
        self.initial_heading[done] = foot_heading(self.sensors.foot_yaws()[done])
        self.goal_age[done] = 0.

    def advance_gait(self, actions):
        pass

    def gait_observations(self):
        return self.foot_phase.new_zeros((self.num_envs, 4)), torch.zeros_like(self.pm_f)

    def update_goal(self):
        self.goal.copy_(transition_goal(self.start_goal, self.end_goal, self.goal_age))

    def refresh_observations(self, done):
        super().refresh_observations(done)
        self.goal_age.add_((~done) * CONTROL_DT)
        previous = self.goal.clone()
        self.update_goal()
        self.goal_rate.copy_((self.goal - previous) / CONTROL_DT)
        self.goal_rate[done] = 0.
        delayed_yaw = self.sensors.yaw(self.delays[0])
        yaw_error = wrap(self.goal[:, 0] * YAW_LIMIT - delayed_yaw) / YAW_LIMIT
        actor = self.actor_history[:, -1]
        actor[:, 0] = yaw_error.clamp(-3., 3.)
        # Slot 3 is the same delayed, noisy IMU pitch available to the policy.
        actor[:, 1] = (self.goal[:, 1] + actor[:, 3] / PITCH_LIMIT).clamp(-3., 3.)
        actor[:, 37:43] = 0.
        critic = self.critic_history[:, -1]
        critic[:, :2] = actor[:, :2]
        critic[:, 2] = wrap(self.goal[:, 0] * YAW_LIMIT -
                            relative_yaw(self.base_euler[:, 2], self.sensors.foot_yaws())) / YAW_LIMIT
        critic[:, 3] = self.goal[:, 1] + self.base_euler[:, 1] / PITCH_LIMIT
        critic[:, 52:58] = 0.
        self.actor_history[done] = actor[done, None]
        self.critic_history[done] = critic[done, None]
        self.previous_contact = self.env.scene["feet_ground_contact"].data.force.norm(dim=-1) > 5.

    def pads(self):
        centers = self.env.sim.data.geom_xpos[:, self.pad_ids].reshape(-1, 2, 6, 3)
        load = self.env.scene["sole_load"].data.force[..., 2].abs().reshape(-1, 2, 6)
        return centers, load

    def support_state(self):
        force = self.env.scene["feet_ground_contact"].data.force.norm(dim=-1)
        contact = force > 5.
        centers, load = self.pads()
        active = load * contact[..., None]
        total = active.sum((1, 2)).clamp_min(1.)
        support = (centers[..., :2] * active[..., None]).sum((1, 2)) / total[:, None]
        root_xy = (self.data.body_com_pos_w[:, :, :2] * self.mass_fraction).sum(1)
        velocity = (self.data.body_com_lin_vel_w[:, :, :2] * self.mass_fraction).sum(1)
        distance = (root_xy + 0.12 * velocity - support).norm(dim=1)
        potential = (-(distance / 0.13).square()).exp() * contact.any(dim=1)
        return potential, contact, force, centers, load

    def settled_fraction(self):
        return ((self.goal_age - TRANSITION_SECONDS) / .5).clamp(0., 1.)

    def measure_reward(self):
        potential, contact, force, centers, load = self.support_state()
        attitude = euler(self.sensors.quaternion())
        foot_yaw = self.sensors.foot_yaws()
        heading = foot_heading(foot_yaw)
        yaw = wrap(attitude[:, 2] - heading)
        yaw_error = wrap(self.goal[:, 0] * YAW_LIMIT - yaw)
        pitch_error = self.goal[:, 1] * PITCH_LIMIT + attitude[:, 1]
        pose = self.data.joint_pos[:, self.sensors.order]
        joint_speed = self.data.joint_vel[:, self.sensors.order]
        body_rate = quat_apply_inverse(self.sensors.quaternion(), self.data.root_link_ang_vel_w)
        foot_speed = self.data.body_link_lin_vel_w[:, self.ankle_ids, :2].norm(dim=-1)
        current = self.net_out_history[-1][:, 2:]
        previous = self.net_out_history[-2][:, 2:]
        g = potential
        tracking = 0.25 + 0.75 * contact.any(dim=1).float()

        def cost(error, scale):
            return (error / scale).square().clamp(max=1.)

        relative = (pose - self.lower) / (self.upper - self.lower)
        feet_xy = self.data.body_link_pos_w[:, self.ankle_ids, :2]
        position, stagger, drift, width = stance_errors(feet_xy, self.stance_origin, heading)
        double_support = contact.all(dim=1)
        landed = contact & ~self.previous_contact
        fallen = self.env.termination_manager.terminated
        iteration = self.env.common_step_counter / 24

        def ramp(start, end):
            return min(1., max(0., (iteration - start) / (end - start)))

        smoothing = ramp(600, 1600)
        toe_error = wrap(foot_yaw - heading[:, None])
        pivot = wrap(heading - self.initial_heading)
        # Penalize splay and collective rotation independently, once each.
        heading_loss = heading_cost(toe_error) + heading_cost(pivot[:, None])
        settled = self.settled_fraction()
        ref = reference_at(self.references, self.goal)
        # Damp torso motion assuming planted feet. A foot pivot must not raise the target rate.
        yaw_rate = self.goal_rate[:, 0] * YAW_LIMIT
        pitch = self.goal[:, 1] * PITCH_LIMIT
        desired_rate = torch.stack((yaw_rate * pitch.sin(), -self.goal_rate[:, 1] * PITCH_LIMIT,
                                    yaw_rate * pitch.cos()), 1)
        imbalance = (force[:, 0] - force[:, 1]).abs() / force.sum(1).clamp_min(1.)
        supported = double_support.float()
        delta = current - previous
        jerk = delta - (previous - self.net_out_history[-3][:, 2:])
        # Match the critic and the reference table: IMU above local terrain,
        # not ankle clearance or root height. No assumed ankle offset involved.
        ground = self.sample_ground(feet_xy)
        height = self.imu_height - ground.mean(dim=1)
        height_error = height - ref[:, 10]
        clearance = centers[..., 2] - self.crown - self.sample_ground(centers[..., :2])
        tilt = pad_tilt(clearance).abs()
        angle = tilt.norm(dim=-1)
        flat_cost = cost((angle - radians(2)).clamp_min(0.), radians(10))
        rows = load.reshape(-1, 2, 3, 2).sum(-1)
        edge = (rows[..., 2] - rows[..., 0]).abs() / rows.sum(-1).clamp_min(1.)
        edge_cost = cost((edge - 0.65).clamp_min(0.), 0.35)
        flat = ((flat_cost + 0.35 * edge_cost) * contact).mean(1)
        self.look_metrics = {
            "left_pitch_deg": tilt[:, 0, 0].rad2deg(),
            "right_pitch_deg": tilt[:, 1, 0].rad2deg(),
            "left_roll_deg": tilt[:, 0, 1].rad2deg(),
            "right_roll_deg": tilt[:, 1, 1].rad2deg(),
            "edge_support": ((edge > 0.65) & contact).float().mean(1),
            "double_flat": ((angle < radians(3)) & contact).all(1).float(),
            "quiet_pitch_rate": body_rate[:, 1].abs() * settled,
            "quiet_roll_rate": body_rate[:, 0].abs() * settled,
            "imu_height_cm": 100 * height,
            "target_height_cm": 100 * ref[:, 10],
            "height_error_cm": 100 * height_error,
            "low_4cm_fraction": (height_error < -0.04).float(),
            "load_imbalance": imbalance,
            "action_jerk_rms": jerk.square().mean(1).sqrt(),
            "stance_drift_cm": drift.mean(1) * 100.,
            "left_drift_cm": drift[:, 0] * 100.,
            "right_drift_cm": drift[:, 1] * 100.,
            "stagger_cm": stagger * 100.,
            "width_cm": width * 100.,
            "pivot_deg": pivot.abs().rad2deg(),
            "toe_error_deg": toe_error.abs().mean(1).rad2deg(),
            "yaw_error_deg": yaw_error.abs().rad2deg(),
            "pitch_error_deg": pitch_error.abs().rad2deg(),
            "height_outside": ((height < .41) | (height > .44)).float(),
            "joint_speed_rms": joint_speed.square().mean(1).sqrt(),
            "impact": (landed * (force / self.weight[:, None] - 1.).clamp_min(0.)).mean(1),
        }
        self.reward_terms = {
            "foot_flatness": flat * (0.6 + 0.4 * settled) * (0.3 + 0.7 * g),
            "yaw_tracking": tracking * tracking_score(yaw_error, radians(4), 2 * YAW_LIMIT),
            "pitch_tracking": tracking * tracking_score(pitch_error, radians(5), radians(55)),
            "roll": cost(attitude[:, 0], radians(6)),
            "height_range": height_cost(height),
            "pose_tracking": g * (.45 + .55 * settled) * pose_tracking(pose, ref[:, :10]),
            "foot_position": (.25 + .75 * g) * position,
            "foot_heading": (.25 + .75 * g) * heading_loss,
            "support": supported,
            "body_motion": angular_cost(body_rate - desired_rate, settled),
            "slip": (contact * cost(foot_speed, .10)).mean(1),
            "smooth": (.15 + .85 * smoothing) * cost(delta, 10.).mean(1),
            "limits": cost(((relative - .5).abs() - .47).clamp_min(0.), .03).mean(1),
            "fall": fallen.float(),
        }


class DeploymentPolicy(torch.nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, observation):
        frames = observation.reshape(-1, 3, 43)
        masked = torch.cat((frames[..., :37], torch.zeros_like(frames[..., 37:])), dim=-1)
        action = self.actor(masked.flatten(1))
        return torch.cat((torch.zeros_like(action[:, :2]), action[:, 2:]), dim=1)


def export_policy(runner, output_dir, *, adapter=DeploymentPolicy, metadata=None):
    policy = adapter(runner.alg.get_policy().as_onnx(verbose=False)).cpu().eval()
    path = output_dir / "policy.onnx"
    torch.onnx.export(policy, torch.zeros(1, 129), str(path), opset_version=18,
                      input_names=["input"], output_names=["output"], dynamo=False)
    model = onnx.load(path)
    onnx.helper.set_model_props(model, metadata or {
        "task": "qmini_birl_look", "look_version": "V10", "pitch_range_deg": "-25,30",
        "command_slots": "0=wrapped yaw error / 15deg, 1=pitch-up error / 30deg",
        "yaw_reference": "wrap(torso yaw - circular mean of current left/right ankle yaw), sampled together",
        "zero_obs_slots": "37:43 in each 43D frame",
        "zero_action_slots": "0:2",
    })
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=Path("logs/rsl_rl/qmini_birl_look"))
    args = parser.parse_args()
    with training_log(args.output_dir):
        train(args)


def train(args, *, make_cfg=make_look_cfg, wrapper_type=LookEnv, export=export_policy):
    env = ManagerBasedRlEnv(make_cfg(args.num_envs, args.seed), device=args.device)
    try:
        wrapper = wrapper_type(env)
        cfg = asdict(QMiniRlCfg)
        cfg.update(seed=args.seed, logger="tensorboard", num_steps_per_env=24,
                   upload_model=False, save_interval=200, run_name=args.output_dir.name)
        for name in ("actor", "critic"):
            cfg[name].update(hidden_dims=(512, 256), activation="relu", obs_normalization=False)
        cfg["actor"]["distribution_cfg"].update(
            class_name="mjlab_microduck.tasks.qmini_birl_policy:TanhMeanGaussianDistribution",
            init_std=0.18,
        )
        cfg["algorithm"].update(
            class_name="mjlab_microduck.tasks.qmini_birl_policy:QMiniBirlPPO",
            symmetry_cfg=dict(
                use_data_augmentation=False, use_mirror_loss=True, mirror_loss_coeff=1.0,
                data_augmentation_func="mjlab_microduck.tasks.qmini_birl_policy:look_mirror_batch",
            ),
            num_learning_epochs=3, entropy_coef=0.0005, gamma=GAMMA,
        )
        runner = MjlabOnPolicyRunner(wrapper, cfg, log_dir=str(args.output_dir), device=args.device)
        runner.learn(num_learning_iterations=args.iterations)
        export(runner, args.output_dir)
    finally:
        env.close()


if __name__ == "__main__":
    main()
