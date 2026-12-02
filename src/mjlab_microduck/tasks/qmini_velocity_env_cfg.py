"""Flat-ground QMini velocity tracking via the shared mjlab velocity template."""

from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers import RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RingPatternCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from mjlab_microduck.robot.qmini_constants import (
    QMINI_BASE,
    QMINI_FOOT_GEOMS,
    QMINI_FOOT_SITES,
    QMINI_ROBOT_CFG,
)

from . import mdp as microduck_mdp
from .microduck_velocity_env_cfg import MicroduckRlCfg


# Measured on flat ground after settling at the QMini reference joint targets.
STAND_HEIGHT = 0.43
SWING_HEIGHT = 0.05


def make_qmini_velocity_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_velocity_env_cfg()
    cfg.scene.entities = {"robot": QMINI_ROBOT_CFG}
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.viewer.body_name = QMINI_BASE

    _, foot_height_scan = cfg.scene.sensors
    foot_height_scan.frame = tuple(
        ObjRef(type="site", name=site, entity="robot") for site in QMINI_FOOT_SITES
    )
    foot_height_scan.pattern = RingPatternCfg.single_ring(radius=0.04, num_samples=2)
    cfg.scene.sensors = (
        foot_height_scan,
        ContactSensorCfg(
            name="feet_ground_contact",
            primary=ContactMatch(
                mode="geom", pattern=QMINI_FOOT_GEOMS, entity="robot"
            ),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
            track_air_time=True,
        ),
    )

    for group in cfg.observations.values():
        group.terms.pop("height_scan")
        for name, func in (
            ("base_lin_vel", mdp.base_lin_vel),
            ("base_ang_vel", mdp.base_ang_vel),
        ):
            group.terms[name] = replace(group.terms[name], func=func, params={})
    cfg.observations["critic"].terms["foot_contact_forces"].func = (
        microduck_mdp.foot_contact_forces_safe
    )
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan,
        params={"sensor_names": ("feet_ground_contact",)},
    )

    cfg.actions["joint_pos"].scale = 0.25
    twist = cfg.commands["twist"]
    twist.resampling_time_range = (5.0, 5.0)
    twist.heading_command = False
    twist.rel_heading_envs = 0.0
    twist.ranges.heading = None
    twist.ranges.lin_vel_x = (-0.3, 0.7)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (-1.0, 1.0)
    cfg.curriculum.clear()

    base = SceneEntityCfg("robot", body_names=(QMINI_BASE,))
    feet = SceneEntityCfg("robot", site_names=QMINI_FOOT_SITES)
    cfg.events["base_com"].params["asset_cfg"] = base
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.01)
    cfg.events["foot_friction"].params["asset_cfg"] = SceneEntityCfg(
        "robot", geom_names=QMINI_FOOT_GEOMS
    )
    cfg.events["foot_friction"].params["ranges"] = (0.2, 1.5)
    # BIRL-inspired weights and targets using mjlab's velocity and contact terms.
    # With position targets we use measured foot air time in place of gait phase.
    rewards = cfg.rewards
    rewards["track_linear_velocity"].weight = 2.3
    rewards["track_angular_velocity"].weight = 2.5
    rewards["upright"].weight = 1.5
    rewards["upright"].params.update(asset_cfg=base, std=0.3)
    rewards["height"] = RewardTermCfg(
        func=microduck_mdp.height_target_gaussian,
        weight=1.0,
        params={"target_height": STAND_HEIGHT, "std": 70**-0.5},
    )
    rewards["tilt"] = RewardTermCfg(func=mdp.flat_orientation_l2, weight=-2.5)
    rewards["pose"].weight = 0.45
    rewards["pose"].params.update(
        std_standing={".*": 0.15}, std_walking={".*": 0.4}, std_running={".*": 0.4}
    )
    rewards["air_time"].func = microduck_mdp.feet_air_time_upright
    rewards["air_time"].weight = 0.25
    rewards["air_time"].params.update(
        threshold_min=0.08, threshold_max=0.35, command_threshold=0.12
    )
    rewards["supported_swing_clearance"] = RewardTermCfg(
        func=microduck_mdp.biped_swing_clearance,
        weight=1.7,
        params={
            "sensor_name": "feet_ground_contact",
            "height_sensor_name": "foot_height_scan",
            "target_height": SWING_HEIGHT,
        },
    )
    for name in ("foot_clearance", "foot_slip"):
        rewards[name].params["asset_cfg"] = feet
    for name in ("foot_clearance", "foot_swing_height"):
        rewards[name].params["target_height"] = SWING_HEIGHT
    rewards["foot_slip"].weight = -0.5
    rewards["soft_landing"].weight = -0.001
    rewards["action_rate_l2"].weight = -0.025
    rewards["action_acceleration"] = RewardTermCfg(func=mdp.action_acc_l2, weight=-0.01)
    rewards["joint_velocity"] = RewardTermCfg(func=mdp.joint_vel_l2, weight=-0.0012)

    cfg.episode_length_s = 10.0
    cfg.sim.mujoco.timestep = 0.001
    cfg.decimation = 20

    if play:
        cfg.observations["actor"].enable_corruption = False
        for name in ("push_robot", "base_com", "foot_friction", "encoder_bias"):
            cfg.events.pop(name)

    return cfg


QMiniRlCfg = replace(
    MicroduckRlCfg,
    algorithm=replace(MicroduckRlCfg.algorithm, symmetry_cfg=None),
    experiment_name="qmini_velocity",
    run_name="qmini_velocity",
)
