"""Shared flat-ground physics for the two separately trained walking policies."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import pi

import mujoco
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers import SceneEntityCfg
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import wrap_to_pi
from mjlab.viewer import ViewerConfig

from .mdp import VelocityCommandCommandOnly, VelocityCommandCommandOnlyCfg

MICRODUCK_TASK = "Mjlab-Velocity-Flat-MicroDuck"
QMINI_TASK = "Mjlab-Velocity-Flat-QMini"
DEFAULT_MICRODUCK_TWIST = (0.4, 0.0, 0.0)
DEFAULT_QMINI_TWIST = (0.2, 0.0, 0.0)
HEADING_INTERVAL_S = 5.0
ARENA_HALF_WIDTH = 1.0
ENCOUNTER_PROBABILITY = 0.5
MICRODUCK_CONTACT_BIT = 4
QMINI_CONTACT_BIT = 8


class ArenaVelocityCommand(VelocityCommandCommandOnly):
    cfg: ArenaVelocityCommandCfg

    def __init__(self, cfg: ArenaVelocityCommandCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self.returning = torch.zeros_like(self.is_standing_env)
        self.turn_direction = torch.ones_like(self.heading_target)
        self.encounter = torch.zeros_like(self.returning)
        self.yaw_torque = self.vel_command_b.new_zeros((env.num_envs, 1, 3))

    def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
        self.returning[env_ids] = False
        return super().reset(env_ids)

    def _update_command(self) -> None:
        # Restore the requested twist after the previous tick's boundary correction.
        self.vel_command_b[:, 0] = self.cfg.ranges.lin_vel_x[0]
        self.vel_command_b[:, 1] = self.cfg.ranges.lin_vel_y[0]
        self.vel_command_b[:, 2] = self.cfg.ranges.ang_vel_z[0]
        super()._update_command()

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        # Microduck draws once for the pair at each direction change.
        if self.cfg.encounter_probability > 0.0:
            self.encounter[env_ids] = (
                torch.rand(len(env_ids), device=self.device) < self.cfg.encounter_probability
            )

    def compute(self, dt: float) -> None:
        super().compute(dt)
        position = self.robot.data.root_link_pos_w[:, :2] - self._env.scene.env_origins[:, :2]
        lookahead = position + 0.25 * self.robot.data.root_link_lin_vel_w[:, :2]
        near_edge = (lookahead.abs().amax(dim=1) >= ARENA_HALF_WIDTH - self.cfg.turn_margin)
        back_inside = position.abs().amax(dim=1) <= ARENA_HALF_WIDTH - 0.65
        starting_return = near_edge & ~self.returning
        active = self.vel_command_b.ne(0.0).any(dim=1)
        self.returning[:] = near_edge | (self.returning & ~back_inside)
        returning = self.returning & active
        encounter = self._env.command_manager.get_term("twist").encounter
        approaching = encounter & self.is_heading_env & active & ~returning
        peer = self._env.scene[self.cfg.peer_name]
        to_peer = peer.data.root_link_pos_w[:, :2] - self.robot.data.root_link_pos_w[:, :2]
        direction_xy = torch.where(approaching[:, None], to_peer, -position)
        target = torch.atan2(direction_xy[:, 1], direction_xy[:, 0])
        error = wrap_to_pi(target - self.robot.data.heading_w)
        direction = torch.where(error < 0.0, -1.0, 1.0)
        self.turn_direction[:] = torch.where(starting_return, direction, self.turn_direction)

        # Keep the initial turn direction near 180 degrees, where the shortest
        # turn flips sign with slight heading and position changes.
        error = torch.where(
            returning & (error.abs() > 2.5), self.turn_direction * error.abs(), error
        )
        # QMini's walking policy needs some forward command to turn reliably.
        speed = (self.cfg.return_speed * error.cos()).clamp(min=self.cfg.turn_speed)
        yaw_rate = (self.cfg.heading_control_stiffness * error).clamp(-1.0, 1.0)
        inward = torch.stack((speed, torch.zeros_like(speed), yaw_rate), dim=1)
        steering = returning | approaching
        self.vel_command_b[:] = torch.where(steering[:, None], inward, self.vel_command_b)
        if self.cfg.max_yaw_assist > 0.0:
            yaw_error = yaw_rate - self.robot.data.root_link_ang_vel_w[:, 2]
            limit = self.cfg.max_yaw_assist
            self.yaw_torque[:, 0, 2] = (8.0 * yaw_error).clamp(-limit, limit) * steering
            self.robot.data.write_external_wrench(None, self.yaw_torque, body_ids=[0])


@dataclass(kw_only=True)
class ArenaVelocityCommandCfg(VelocityCommandCommandOnlyCfg):
    return_speed: float
    peer_name: str
    turn_speed: float = 0.0
    turn_margin: float = 0.4
    max_yaw_assist: float = 0.0
    encounter_probability: float = 0.0

    def build(self, env: ManagerBasedRlEnv) -> ArenaVelocityCommand:
        return ArenaVelocityCommand(self, env)


def _add_arena_geometry(spec: mujoco.MjSpec) -> None:
    half_width = ARENA_HALF_WIDTH
    wall_thickness = 0.02
    for side, sign in (("negative", -1), ("positive", 1)):
        for index, axis in enumerate(("x", "y")):
            line_pos = [0.0, 0.0, 0.002]
            line_pos[index] = sign * half_width
            line_size = [half_width, half_width, 0.002]
            line_size[index] = 0.012
            spec.worldbody.add_geom(
                name=f"arena_boundary_{axis}_{side}",
                type=mujoco.mjtGeom.mjGEOM_BOX, pos=line_pos, size=line_size,
                rgba=(0.95, 0.67, 0.2, 1.0), contype=0, conaffinity=0,
            )
            wall_pos = [0.0, 0.0, 0.35]
            wall_pos[index] = sign * (half_width + wall_thickness)
            wall_size = [half_width + wall_thickness, half_width + wall_thickness, 0.35]
            wall_size[index] = wall_thickness
            spec.worldbody.add_geom(
                name=f"arena_wall_{axis}_{side}",
                type=mujoco.mjtGeom.mjGEOM_BOX, pos=wall_pos, size=wall_size,
                rgba=(0.0, 0.0, 0.0, 0.0), contype=0, conaffinity=1, group=3,
            )

    # Give the two robots body contact without changing their floor or self contacts.
    duck_meshes = {"trunk_base", "top_head_shell", "bottom_head_shell"}
    for body in spec.bodies:
        if body.name.startswith("robot/"):
            for geom in list(body.geoms):
                if geom.contype & 1:
                    geom.conaffinity |= QMINI_CONTACT_BIT
                mesh = geom.meshname
                if mesh.removeprefix("robot/") in duck_meshes:
                    body.add_geom(
                        name=f"robot/encounter_{mesh.removeprefix('robot/')}",
                        type=mujoco.mjtGeom.mjGEOM_MESH,
                        meshname=mesh, pos=geom.pos, quat=geom.quat,
                        contype=MICRODUCK_CONTACT_BIT, conaffinity=QMINI_CONTACT_BIT,
                        density=0.0, rgba=(0.0, 0.0, 0.0, 0.0), group=3,
                    )
        elif body.name.startswith("qmini/"):
            for geom in body.geoms:
                if geom.contype & 1:
                    geom.conaffinity |= MICRODUCK_CONTACT_BIT

    spec.body("qmini/base_link").add_geom(
        name="qmini/encounter_body", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        size=(0.16, 0.105, 0.10), pos=(0.01, 0.0, -0.065),
        contype=QMINI_CONTACT_BIT, conaffinity=MICRODUCK_CONTACT_BIT,
        density=0.0, rgba=(0.0, 0.0, 0.0, 0.0), group=3,
    )


def set_fixed_twist(
    command_cfg: UniformVelocityCommandCfg, twist: tuple[float, float, float]
) -> None:
    """Set a body-frame twist, tracking the current target heading during travel."""
    command_cfg.ranges.lin_vel_x = (twist[0], twist[0])
    command_cfg.ranges.lin_vel_y = (twist[1], twist[1])
    hold_heading = twist[2] == 0.0 and (twist[0] != 0.0 or twist[1] != 0.0)
    command_cfg.rel_heading_envs = float(hold_heading)
    command_cfg.ranges.ang_vel_z = (-1.0, 1.0) if hold_heading else (twist[2], twist[2])


def make_dual_walk_env_cfg(
    microduck_twist: tuple[float, float, float] = DEFAULT_MICRODUCK_TWIST,
    qmini_twist: tuple[float, float, float] = DEFAULT_QMINI_TWIST,
    *,
    random_headings: bool = True,
) -> ManagerBasedRlEnvCfg:
    cfg = load_env_cfg(MICRODUCK_TASK, play=True)
    qmini = load_env_cfg(QMINI_TASK, play=True)
    # Preserve the "robot" entity name used by Microduck-specific MDP terms.
    cfg.scene.entities["qmini"] = qmini.scene.entities["robot"]
    cfg.scene.sensors = ()  # The two actors need only proprioception and commands.
    cfg.scene.num_envs = 1
    cfg.seed = 42
    # Keep Microduck's BAM physics cadence. Both policies run at 50 Hz.
    cfg.sim.nconmax += qmini.sim.nconmax
    cfg.sim.njmax += qmini.sim.njmax
    cfg.episode_length_s = 120.0
    cfg.scene.spec_fn = _add_arena_geometry
    cfg.viewer.origin_type = ViewerConfig.OriginType.WORLD
    cfg.viewer.lookat = (0.0, 0.0, 0.15)
    cfg.viewer.distance = 3.0
    cfg.viewer.elevation = -55.0
    cfg.viewer.azimuth = 135.0

    cfg.actions["qmini_joint_pos"] = replace(
        qmini.actions["joint_pos"], entity_name="qmini"
    )
    microduck_actor = cfg.observations["actor"]
    microduck_actor.enable_corruption = False
    microduck_actor.terms["actions"].params["action_name"] = "joint_pos"
    qmini_actor = qmini.observations["actor"]
    for name in ("base_lin_vel", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
        qmini_actor.terms[name].params["asset_cfg"] = SceneEntityCfg("qmini")
    qmini_actor.terms["actions"].params["action_name"] = "qmini_joint_pos"
    qmini_actor.terms["command"].params["command_name"] = "qmini_twist"
    cfg.observations = {"microduck_actor": microduck_actor, "qmini_actor": qmini_actor}

    cfg.commands["qmini_twist"] = replace(qmini.commands["twist"], entity_name="qmini")
    cfg.commands["twist"].rel_turn_in_place_envs = 0.0
    # Schedule between the last two control ticks so float32 countdown error
    # cannot defer a direction change by one tick on every interval.
    step_dt = cfg.sim.mujoco.timestep * cfg.decimation
    interval = HEADING_INTERVAL_S - 0.5 * step_dt if random_headings else cfg.episode_length_s
    for name, twist, return_speed, turn_speed, turn_margin, max_yaw_assist in (
        ("twist", microduck_twist, DEFAULT_MICRODUCK_TWIST[0], 0.0, 0.4, 0.0),
        ("qmini_twist", qmini_twist, DEFAULT_QMINI_TWIST[0], 0.16, 0.5, 6.0),
    ):
        encounter_probability = (
            ENCOUNTER_PROBABILITY if random_headings and name == "twist" else 0.0
        )
        command = ArenaVelocityCommandCfg(
            **vars(cfg.commands[name]),
            return_speed=return_speed,
            peer_name="qmini" if name == "twist" else "robot",
            turn_speed=turn_speed,
            turn_margin=turn_margin,
            max_yaw_assist=max_yaw_assist,
            encounter_probability=encounter_probability,
        )
        command.heading_command = True
        command.ranges.heading = (-pi, pi) if random_headings else (0.0, 0.0)
        command.heading_control_stiffness = 2.0
        command.rel_standing_envs = 0.0
        command.rel_forward_envs = 0.0
        command.rel_world_envs = 0.0
        command.init_velocity_prob = 0.0
        command.resampling_time_range = (interval, interval)
        set_fixed_twist(command, twist)
        cfg.commands[name] = command
    for name in ("head_pose", "body_pose"):
        command = cfg.commands[name]
        command.ranges = ((0.0, 0.0),) * len(command.ranges)

    cfg.events = {
        name: cfg.events[name]
        for name in ("expand_bam_friction_fields", "reset_base", "reset_robot_joints")
    }
    for entity, source, offset in (("robot", cfg, 0.3), ("qmini", qmini, -0.3)):
        event_suffix = "" if entity == "robot" else "_qmini"
        base = source.events["reset_base"]
        z_min, z_max = base.params["pose_range"]["z"]
        z = (z_min + z_max) / 2
        base.params.update(
            asset_cfg=SceneEntityCfg(entity),
            pose_range={"y": (offset, offset), "z": (z, z)},
            velocity_range={},
        )
        joints = source.events["reset_robot_joints"]
        joints.params["asset_cfg"].name = entity
        cfg.events[f"reset_base{event_suffix}"] = base
        cfg.events[f"reset_robot_joints{event_suffix}"] = joints

    for name in ("fell_over", "nan_state"):
        term = qmini.terminations[name]
        term.params["asset_cfg"] = SceneEntityCfg("qmini")
        cfg.terminations[f"qmini_{name}"] = term
    cfg.terminations["nan_state"].params.pop("sensor_names", None)
    cfg.terminations["qmini_nan_state"].params.pop("sensor_names", None)
    cfg.curriculum.clear()
    cfg.rewards.clear()
    cfg.metrics.clear()
    return cfg
