"""Slewed trunk orientation with both QMini feet planted."""

from dataclasses import replace
from math import radians

from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers import CurriculumTermCfg, RewardTermCfg, SceneEntityCfg

from mjlab_microduck.robot.qmini_constants import QMINI_FOOT_SITES

from . import mdp as microduck_mdp
from .qmini_velocity_env_cfg import QMiniRlCfg, make_qmini_velocity_env_cfg

LOOK_ANGLE = radians(25.0)
INITIAL_LOOK_ANGLE = radians(14.0)
LOOK_PITCH = radians(30.0)
NEUTRAL_PITCH_UP = radians(-2.09)
SUPPORT_SENSOR = "feet_ground_contact"
# Fixed-foot IK fit at the nine combinations of yaw and pitch, allowing sole
# rotation around the contact patch. Columns are pitch-up, yaw, and their product.
DIAGONAL_GAINS = {
    "hip_yaw_l": (-0.09839, 0.51589, 0.02132),
    "hip_yaw_r": (0.09838, 0.51589, 0.02132),
    "hip_roll_l": (0.00232, -0.06133, -0.20475),
    "hip_roll_r": (-0.00232, -0.06133, -0.20475),
    "hip_pitch_l": (1.18387, -0.32849, 0.41111),
    "hip_pitch_r": (-1.18387, -0.32850, 0.41112),
    "knee_pitch_l": (-0.39341, 0.05825, 0.64683),
    "knee_pitch_r": (0.39341, 0.05825, 0.64686),
    "ankle_pitch_l": (-0.56707, 0.38642, 0.24179),
    "ankle_pitch_r": (0.56706, 0.38643, 0.24180),
}


REFERENCE_JOINTS = tuple(DIAGONAL_GAINS)


def _look_ranges(yaw: float, pitch: float) -> tuple[tuple[float, float], ...]:
    return ((0.0, 0.0), (-pitch, pitch), (-yaw, yaw))


def make_qmini_look_diagonal_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_qmini_velocity_env_cfg(play=play)
    if play:
        cfg.decimation = round(0.015 / cfg.sim.mujoco.timestep)
    pitch = LOOK_PITCH
    play_sequence = (
        (0.0, 0.0), (0.0, LOOK_ANGLE), (0.0, -LOOK_ANGLE),
        (pitch, 0.0), (-pitch, 0.0),
        (pitch, LOOK_ANGLE), (-pitch, LOOK_ANGLE),
        (pitch, -LOOK_ANGLE), (-pitch, -LOOK_ANGLE),
    )
    feet = SceneEntityCfg("robot", site_names=QMINI_FOOT_SITES)
    cfg.scene.sensors = tuple(
        replace(sensor, history_length=cfg.decimation)
        if sensor.name == SUPPORT_SENSOR else sensor
        for sensor in cfg.scene.sensors
    )
    play_duration = 4.4
    cfg.commands["twist"] = microduck_mdp.QMiniLookCommandCfg(
        ranges=_look_ranges(LOOK_ANGLE, pitch) if play else _look_ranges(INITIAL_LOOK_ANGLE, pitch / 2),
        resampling_time_range=(play_duration, play_duration) if play else (3.0, 4.5),
        zero_command_prob=0.2,
        rate=radians(32.0 if play else 12.0),
        pitch_rate=radians(16.0 if play else 6.0),
        play_sequence=play_sequence if play else (),
        level_pitch_prob=1.0 / 3,
    )
    cfg.actions["joint_pos"].scale = 0.15
    for name in ("push_robot", "base_com", "encoder_bias"):
        cfg.events.pop(name, None)
    if not play:
        cfg.events["foot_friction"].params["ranges"] = (0.75, 1.25)
        steps_per_iter = QMiniRlCfg.num_steps_per_env
        cfg.curriculum["look_angle"] = CurriculumTermCfg(
            func=microduck_mdp.pose_command_range_curriculum,
            params={
                "command_name": "twist",
                "range_stages": [
                    {"step": 0, "ranges": _look_ranges(INITIAL_LOOK_ANGLE, pitch / 2)},
                    {"step": 20 * steps_per_iter, "ranges": _look_ranges(radians(20.0), pitch * 0.8)},
                    {"step": 50 * steps_per_iter, "ranges": _look_ranges(LOOK_ANGLE, pitch)},
                ],
            },
        )
    cfg.events["reset_base"].params["pose_range"] = {"z": (0.0, 0.003)}

    cfg.rewards = {
        "look_yaw": RewardTermCfg(
            func=microduck_mdp.qmini_yaw_tracking,
            weight=5.0,
            params={
                "command_name": "twist",
                "sensor_name": SUPPORT_SENSOR,
                "std": radians(6),
                "pitch_std": radians(4),
                "neutral_pitch_up": NEUTRAL_PITCH_UP,
            },
        ),
        "missing_support": RewardTermCfg(
            func=microduck_mdp.qmini_missing_support,
            weight=-6.0,
            params={"sensor_name": SUPPORT_SENSOR},
        ),
        "foot_anchor": RewardTermCfg(
            func=microduck_mdp.qmini_foot_anchor_cost,
            weight=-0.35,
            params={"asset_cfg": feet, "position_scale": 0.025, "yaw_scale": radians(18.0)},
        ),
        "yaw_reference_pose": RewardTermCfg(
            func=microduck_mdp.qmini_look_reference_pose,
            weight=0.35,
            params={
                "command_name": "twist",
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=REFERENCE_JOINTS, preserve_order=True,
                ),
                "gains": tuple(DIAGONAL_GAINS.values()),
            },
        ),
        "height": cfg.rewards["height"],
        "tilt": cfg.rewards["tilt"],
        "joint_limits": cfg.rewards["dof_pos_limits"],
        "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.04),
        "action_acceleration": RewardTermCfg(func=mdp.action_acc_l2, weight=-0.01),
    }
    cfg.episode_length_s = 42.0 if play else 38.0
    return cfg


QMiniDiagonalLookRlCfg = replace(
    QMiniRlCfg,
    actor=replace(
        QMiniRlCfg.actor,
        distribution_cfg={**QMiniRlCfg.actor.distribution_cfg, "init_std": 0.25},
    ),
    experiment_name="qmini_look_diagonal",
    run_name="six_directions",
)
