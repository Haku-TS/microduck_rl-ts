"""Original QMini BIRL training torque law, evaluated at each physics step."""

from dataclasses import dataclass

import torch
from mjlab.actuator.actuator import Actuator, ActuatorCfg, ActuatorCmd, CommandField
from mjlab.utils.spec import create_motor_actuator

from mjlab_microduck.robot.qmini_constants import QMINI_JOINT_GAINS


@dataclass(kw_only=True)
class QMiniBirlActuatorCfg(ActuatorCfg):
    def build(self, entity, target_ids, target_names):
        return QMiniBirlActuator(self, entity, target_ids, target_names)


class QMiniBirlActuator(Actuator[QMiniBirlActuatorCfg]):
    @property
    def command_field(self) -> CommandField:
        return "position"

    def edit_spec(self, spec, target_names) -> None:
        for name in target_names:
            joint, _ = name.rsplit("_", 1)
            _, _, effort_limit = QMINI_JOINT_GAINS[joint]
            self._mjs_actuators.append(
                create_motor_actuator(spec, name, effort_limit=effort_limit)
            )

    def initialize(self, mj_model, model, data, device) -> None:
        super().initialize(mj_model, model, data, device)
        joint_and_side = [name.rsplit("_", 1) for name in self.target_names]
        gains = torch.tensor(
            [QMINI_JOINT_GAINS[joint] for joint, _ in joint_and_side],
            dtype=torch.float32,
            device=device,
        )
        self.kp, self.kd, self.effort_limit = gains.unbind(dim=1)
        offset = {"hip_yaw": 0.6, "hip_roll": 1.0, "knee_pitch": 0.7}
        self.torque_offset = gains.new_tensor([
            offset.get(joint, 0.) * (1. if side == "l" else -1.)
            for joint, side in joint_and_side
        ])
        self.hip_roll_drag = gains.new_tensor([
            3.5 if joint == "hip_roll" else 0. for joint, _ in joint_and_side
        ])
        self.motor_scales = gains.new_ones(3, data.nworld, len(self.target_names))

    def randomize_response(self, env_ids: torch.Tensor | None) -> None:
        if env_ids is None:
            self.motor_scales.uniform_(0.8, 1.2)
        else:
            shape = (3, len(env_ids), len(self.target_names))
            self.motor_scales[:, env_ids] = self.motor_scales.new_empty(shape).uniform_(0.8, 1.2)

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        motor_scale, kp_scale, velocity_scale = self.motor_scales.unbind()
        pos_error = cmd.position_target - cmd.pos
        # Match the training source, including the standalone +kd term.
        torque = (
            self.kp * kp_scale * pos_error
            + self.kd
            - velocity_scale * cmd.vel
            + self.torque_offset
            - self.hip_roll_drag * cmd.vel.sign()
        )
        torque = torque.clamp(-self.effort_limit, self.effort_limit)
        return (torque * motor_scale).clamp(-self.effort_limit, self.effort_limit)
