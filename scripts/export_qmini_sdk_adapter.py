"""Wrap existing QMini gesture checkpoints for the unmodified RoboTamer SDK."""

import argparse
from dataclasses import asdict
from math import radians
from pathlib import Path

import onnx
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from torch import nn

from play_qmini_keyboard import LOOK_MODEL, LOOK_TASK, SWING_MODEL, SWING_TASK
from play_qmini_sdk_onnx import CONTROL_DT, JOINT_NAMES, REFERENCE, ROOT
from mjlab_microduck.tasks.qmini_look_diagonal_env_cfg import NEUTRAL_PITCH_UP

GESTURES = {"look": (LOOK_TASK, LOOK_MODEL), "swing": (SWING_TASK, SWING_MODEL)}


class SdkGestureAdapter(nn.Module):
    """Decode SDK state, run the original actor, then encode target increments."""

    def __init__(self, actor, kind, env):
        super().__init__()
        self.actor = actor
        self.kind = kind
        robot = env.scene["robot"]
        action = env.action_manager.get_term("joint_pos")
        command = env.command_manager.get_term("twist").cfg
        self.register_buffer("reference", torch.tensor(REFERENCE, dtype=torch.float32))
        self.register_buffer("stance", robot.data.default_joint_pos[0].cpu().clone())
        self.register_buffer("sdk_stance", robot.data.default_joint_pos[0, [
            robot.joint_names.index(j) for j in JOINT_NAMES
        ]].cpu().clone())
        self.register_buffer("rest_velocity", robot.data.default_joint_vel[0].cpu().clone())
        self.register_buffer("joint_order", torch.tensor([JOINT_NAMES.index(j) for j in robot.joint_names]))
        self.register_buffer("action_order", torch.tensor([robot.joint_names.index(j) for j in action.target_names]))
        self.register_buffer("sdk_output_order", torch.tensor([action.target_names.index(j) for j in JOINT_NAMES]))
        self.scale = env.cfg.actions["joint_pos"].scale
        if kind == "look":
            self.register_buffer("look_limits", torch.tensor([command.ranges[1][1], command.ranges[2][1]]))
            self.register_buffer("look_step", torch.tensor([command.pitch_rate, command.rate]) * CONTROL_DT)
        else:
            self.duration = command.resampling_time_range[1]
            self.settle_time = command.settle_time
            self.swing_duration = command.swing_duration

    def look_command(self, frame, frequency, idle):
        vx, yaw = frame[:, :1], frame[:, 1:2]
        active = vx.square() + yaw.square() >= 0.15 ** 2
        desired_pitch = torch.where(vx >= 0, vx / 0.5, vx / 0.3)
        desired = torch.cat((desired_pitch, yaw), dim=1).clamp(-1, 1) * self.look_limits
        # Keep full-stick pitch within the range with room to recover.
        desired = torch.cat((desired[:, :1].clamp(-radians(25), radians(25)), desired[:, 1:2]), dim=1)
        # The SDK returns the last two frequency outputs while the stick is
        # active. Reserve 0.5 Hz for idle, outside the encoded command range.
        valid = active & (frequency >= 0.6).all(dim=1, keepdim=True) & (frequency <= 3.4).all(dim=1, keepdim=True)
        previous = torch.where(valid, ((frequency - 2) / 1.35) * self.look_limits, 0.0)
        target = previous + (desired - previous).clamp(-self.look_step, self.look_step)
        pitch_up = -NEUTRAL_PITCH_UP - frame[:, 3:4]
        target = torch.where(active, target, 0.0)
        feedback = torch.where(active, 2 + 1.35 * target / self.look_limits, idle)
        returning = ~active & (pitch_up.abs() > radians(8))
        return torch.cat((torch.zeros_like(vx), target), dim=1), feedback, returning

    def swing_command(self, frame, frequency, idle):
        yaw = frame[:, 1:2]
        active = yaw.abs() >= 0.25
        first, second = frequency.split(1, dim=1)
        started = active & ((second - 0.9).abs().minimum((second - 2.6).abs()) < 0.05)
        side = torch.where(started, torch.where(second > 1.5, 1.0, -1.0), torch.where(yaw > 0, -1.0, 1.0))
        elapsed = torch.where(started, ((first - 0.6) / 2.4).clamp(0, 1) * self.duration, 0.0)
        progress = ((elapsed - self.settle_time) / self.swing_duration).clamp(0, 1)
        progress = torch.where(active, progress, 1.0)
        timer = 0.6 + (elapsed + CONTROL_DT).clamp(max=self.duration) * (2.4 / self.duration)
        side_marker = torch.where(side < 0, 0.9, 2.6)
        feedback = torch.where(active, torch.cat((timer, side_marker), dim=1), idle)
        return torch.cat((side, progress, torch.zeros_like(yaw)), dim=1), feedback

    def forward(self, observation):
        frame = observation[:, -43:]
        roll, pitch = frame[:, 2:4].split(1, dim=1)
        gravity = torch.cat((pitch.sin(), -roll.sin() * pitch.cos(), -roll.cos() * pitch.cos()), dim=1)
        position = self.reference + frame[:, 7:17]
        target = position + frame[:, 27:37]
        target_relative = target[:, self.joint_order] - self.stance
        last_action = target_relative[:, self.action_order] / self.scale
        frequency = (frame[:, 41:43] + 1) / 0.3
        idle = torch.full_like(frequency, 0.5)
        if self.kind == "look":
            command, feedback, returning = self.look_command(frame, frequency, idle)
            rate_limit = 0.8
        else:
            command, feedback = self.swing_command(frame, frequency, idle)
            rate_limit = 3.0
        # The SDK does not supply base linear velocity. Approximate it by
        # zero for these standing gestures. All available fields are decoded.
        actor_obs = torch.cat((
            torch.zeros_like(gravity), 2 * frame[:, 4:7], gravity,
            position[:, self.joint_order] - self.stance,
            10 * frame[:, 17:27][:, self.joint_order] - self.rest_velocity,
            last_action, command,
        ), dim=1)
        goal = self.sdk_stance + self.scale * self.actor(actor_obs)[:, self.sdk_output_order]
        velocity = (goal - target) / CONTROL_DT
        limited = velocity.clamp(-rate_limit, rate_limit)
        if self.kind == "look":
            # Coordinated return preserves the joint displacement ratios.
            coordinated = velocity * (0.30 / velocity.abs().amax(dim=1, keepdim=True).clamp(min=0.30))
            limited = torch.where(returning, coordinated, limited)
        return torch.cat(((feedback - 2) / 1.5, limited / 15), dim=1)


def export(kind, checkpoint, output):
    task, _ = GESTURES[kind]
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg, device="cpu")
    wrapper = RslRlVecEnvWrapper(env)
    try:
        runner = MjlabOnPolicyRunner(wrapper, asdict(load_rl_cfg(task)), device="cpu")
        runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location="cpu")
        actor = runner.alg.get_policy().as_onnx(verbose=False).cpu().eval()
        if actor.input_size != 42 or env.action_manager.total_action_dim != 10:
            raise ValueError("Expected a 42-input, 10-output QMini gesture actor")
        model = SdkGestureAdapter(actor, kind, env).eval()
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(model, torch.zeros(1, 129), str(output), input_names=["input"],
                          output_names=["output"], opset_version=13, dynamo=False)
        onnx.checker.check_model(str(output))
        print(f"Exported {output} from {checkpoint}", flush=True)
    finally:
        wrapper.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=(*GESTURES, "both"), nargs="?", default="both")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "policies")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for kind in GESTURES if args.kind == "both" else (args.kind,):
        export(kind, GESTURES[kind][1], args.output_dir / f"qmini_sdk_{kind}_adapted.onnx")


if __name__ == "__main__":
    main()
