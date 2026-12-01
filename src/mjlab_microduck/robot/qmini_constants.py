"""QMini assets and joint position control parameters."""

from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

QMINI_XML = Path(__file__).with_name("qmini") / "robot.xml"
QMINI_BASE = "base_link"
QMINI_FOOT_SITES = ("foot_l", "foot_r")
QMINI_FOOT_GEOMS = ("foot_collision_l", "foot_collision_r")


def get_qmini_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(QMINI_XML))


QMINI_ROBOT_CFG = EntityCfg(
    spec_fn=get_qmini_spec,
    init_state=EntityCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.435),
        joint_pos={
            "hip_yaw_l": 0.4,
            "hip_roll_l": -0.1,
            "hip_pitch_l": -1.5,
            "knee_pitch_l": 1.0,
            "ankle_pitch_l": -1.2,
            "hip_yaw_r": -0.4,
            "hip_roll_r": 0.1,
            "hip_pitch_r": 1.5,
            "knee_pitch_r": -1.0,
            "ankle_pitch_r": 1.2,
        },
        joint_vel={".*": 0.0},
    ),
    articulation=EntityArticulationInfoCfg(
        actuators=tuple(
            BuiltinPositionActuatorCfg(
                target_names_expr=(f"{joint}_[lr]",),
                stiffness=kp,
                damping=kd,
                effort_limit=effort,
            )
            for joint, kp, kd, effort in (
                ("hip_yaw", 55.0, 0.3, 20.0),
                ("hip_roll", 105.0, 2.5, 60.0),
                ("hip_pitch", 75.0, 0.3, 20.0),
                ("knee_pitch", 45.0, 0.5, 20.0),
                ("ankle_pitch", 30.0, 0.25, 20.0),
            )
        ),
    ),
)
