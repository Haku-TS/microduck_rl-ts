"""Commanded left or right side swing with a planted support foot."""

from dataclasses import replace
from math import radians

from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers import RewardTermCfg, SceneEntityCfg

from mjlab_microduck.robot.qmini_constants import QMINI_FOOT_SITES

from . import mdp as microduck_mdp
from .qmini_velocity_env_cfg import QMiniRlCfg, make_qmini_velocity_env_cfg

SWING_DURATION = 4.0
COMMAND_PERIOD = 5.5
LIFT_TARGET = 0.055
OUTWARD_TARGET = 0.080
SUPPORT_SENSOR = "feet_ground_contact"
STAND_HEIGHT = 0.438
STAND_JOINT_POS = {
    "hip_yaw_l": 0.4,
    "hip_roll_l": -0.1 + radians(10.0),
    "hip_pitch_l": -1.5,
    "knee_pitch_l": 0.92,
    "ankle_pitch_l": -1.26,
    "hip_yaw_r": -0.4,
    "hip_roll_r": 0.1 - radians(10.0),
    "hip_pitch_r": 1.5,
    "knee_pitch_r": -0.92,
    "ankle_pitch_r": 1.26,
}


def make_qmini_side_swing_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_qmini_velocity_env_cfg(play=play)
    if play:
        cfg.decimation = round(0.015 / cfg.sim.mujoco.timestep)
    robot = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = replace(
        robot,
        init_state=replace(
            robot.init_state,
            pos=(0.0, 0.0, STAND_HEIGHT),
            joint_pos=STAND_JOINT_POS.copy(),
        ),
    )
    cfg.commands["twist"] = microduck_mdp.QMiniSwingCommandCfg(
        ranges=((-1.0, 1.0), (0.0, 1.0), (0.0, 0.0)),
        resampling_time_range=(COMMAND_PERIOD, COMMAND_PERIOD),
        swing_duration=SWING_DURATION,
        play=play,
    )
    cfg.scene.sensors = tuple(
        replace(sensor, history_length=cfg.decimation)
        if sensor.name == SUPPORT_SENSOR else sensor
        for sensor in cfg.scene.sensors
    )
    for name in ("push_robot", "base_com", "encoder_bias"):
        cfg.events.pop(name, None)
    if not play:
        cfg.events["foot_friction"].params["ranges"] = (0.8, 1.2)
    cfg.events["reset_base"].params["pose_range"] = {"z": (0.0, 0.003)}
    cfg.terminations["fell_over"].params["limit_angle"] = radians(50.0)
    cfg.rewards = {
        "side_swing": RewardTermCfg(
            func=microduck_mdp.qmini_side_swing_reward,
            weight=2.0,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", site_names=QMINI_FOOT_SITES,
                    joint_names=("hip_roll_l", "hip_roll_r", "knee_pitch_l", "knee_pitch_r"),
                    preserve_order=True,
                ),
                "sensor_name": SUPPORT_SENSOR,
                "command_name": "twist",
                "lift_target": LIFT_TARGET,
                "outward_target": OUTWARD_TARGET,
                "spread_target": 0.19,
                "hip_roll_target": radians(12.0),
            },
        ),
        "height": replace(cfg.rewards["height"], weight=0.6),
        "tilt": replace(cfg.rewards["tilt"], weight=-0.65),
        "pose": replace(cfg.rewards["pose"], weight=0.2),
        "joint_limits": cfg.rewards["dof_pos_limits"],
        "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.015),
        "action_acceleration": RewardTermCfg(func=mdp.action_acc_l2, weight=-0.005),
    }
    cfg.episode_length_s = 22.0
    return cfg


QMiniSideSwingRlCfg = replace(
    QMiniRlCfg,
    actor=replace(
        QMiniRlCfg.actor,
        distribution_cfg={**QMiniRlCfg.actor.distribution_cfg, "init_std": 0.45},
    ),
    experiment_name="qmini_side_swing",
    run_name="side_swing",
)
