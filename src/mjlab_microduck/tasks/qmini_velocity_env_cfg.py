"""Flat-ground QMini velocity tracking via the shared mjlab velocity template."""

from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers import SceneEntityCfg, TerminationTermCfg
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
    cfg.rewards["upright"].params["asset_cfg"] = base
    cfg.rewards["pose"].params.update(
        std_standing={".*": 0.15}, std_walking={".*": 0.4}, std_running={".*": 0.4}
    )
    for name in ("foot_clearance", "foot_slip"):
        cfg.rewards[name].params["asset_cfg"] = feet
    for name in ("foot_clearance", "foot_swing_height"):
        cfg.rewards[name].params["target_height"] = 0.06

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
