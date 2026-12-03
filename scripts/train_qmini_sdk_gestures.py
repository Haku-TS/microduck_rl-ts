"""Distill QMini gesture actors into drop-in RoboTamer SDK ONNX files."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from play_qmini_sdk_onnx import CONTROL_DT, JOINT_NAMES, REFERENCE, ROOT
from mjlab.tasks.registry import load_env_cfg

TASKS = {"look": "Mjlab-Look-Diagonal-Flat-QMini", "swing": "Mjlab-SideSwing-Flat-QMini"}
TEACHERS = {"look": "qmini_look_pitch30.onnx", "swing": "qmini_side_swing.onnx"}


class SdkGesture(nn.Module):
    def __init__(self, student: nn.Module, kind: str, neutral: torch.Tensor, decode_pose: nn.Module | None):
        super().__init__()
        self.student = student
        self.decode_pose = decode_pose
        self.kind = kind
        self.duration = 5.5
        self.register_buffer("sdk_reference", torch.tensor(REFERENCE, dtype=torch.float32))
        self.register_buffer("neutral_pose", neutral)

    def forward(self, observation):
        latest = observation[:, -43:]
        vx, yaw = latest[:, 0:1], latest[:, 1:2]
        current_target = self.sdk_reference + latest[:, 7:17] + latest[:, 27:37]
        idle = torch.full_like(vx, 0.5)
        previous = (latest[:, 41:43] + 1.0) / 0.3
        if self.kind == "look":
            pitch = torch.where(vx >= 0, vx / 0.5, vx / 0.3).clamp(-1, 1)
            desired = torch.cat((pitch, yaw.clamp(-1, 1)), dim=-1)
            observed = (latest[:, 37:41].abs().sum(dim=-1, keepdim=True) > 0.5)
            pose_error = current_target - self.neutral_pose
            estimated = self.decode_pose(pose_error).clamp(-1, 1)
            command = torch.where(observed, ((previous - 2.0) / 1.5).clamp(-1, 1), estimated)
            step = observation.new_tensor([16.0 / 30.0, 32.0 / 25.0]) * CONTROL_DT
            desired = torch.where(observed, desired, 0.0)
            command = command + (desired - command).clamp(-step, step)
            # The SDK masks gait state when the joystick is centred. Return
            # along the learned pose path, except when already near neutral.
            on_path = (self.student(estimated) - current_target).abs().amax(dim=-1, keepdim=True) < 0.025
            returning = on_path & (estimated.abs().amax(dim=-1, keepdim=True) > 0.08)
            goal = torch.where(observed | returning, self.student(command), self.neutral_pose)
            command = torch.where(observed, command, 0.0)
            rate_limit = 0.8
            first, second = (command * 1.5 + 2.0).split(1, dim=-1)
        else:
            active = yaw.abs() >= 0.25
            started = (previous[:, 1:2] > 0.7) & (previous[:, 1:2] < 3.0)
            side = torch.where(started, torch.where(previous[:, 1:2] > 1.5, 1.0, -1.0), -torch.sign(yaw))
            elapsed = torch.where(started, (previous[:, :1] - 0.5) * self.duration / 2.5, 0.0)
            elapsed = elapsed.clamp(0.0, self.duration)
            phase = ((elapsed - 0.7) / 4.0).clamp(0, 1)
            phase = torch.where(active, phase, 1.0)
            goal = self.student(torch.cat((torch.where(side < 0, -1.0, 1.0), phase), dim=-1))
            first = torch.where(active, 0.5 + (elapsed + CONTROL_DT).clamp(max=self.duration) * (2.5 / self.duration), idle)
            second = torch.where(active, torch.where(side < 0, 0.9, 2.6), idle)
            rate_limit = 3.0
        # The SDK integrates rad/s and clamps against its configured joint limits.
        velocity = ((goal - current_target) / CONTROL_DT).clamp(-rate_limit, rate_limit)
        frequencies = torch.cat((first, second), dim=-1)
        return torch.cat(((frequencies - 2.0) / 1.5, velocity / 15.0), dim=-1)


def imitation_data(kind: str, teacher_path: Path):
    cfg = load_env_cfg(TASKS[kind], play=True)
    joints = cfg.scene.entities["robot"].init_state.joint_pos
    stance = np.array([joints[name] for name in JOINT_NAMES], dtype=np.float32)
    robot = cfg.scene.entities["robot"].build()
    _, action_names = robot.find_joints_by_actuator_names(cfg.actions["joint_pos"].actuator_names)
    order = [action_names.index(name) for name in JOINT_NAMES]
    if kind == "look":
        pitch, yaw = np.meshgrid(np.linspace(-1, 1, 91), np.linspace(-1, 1, 81))
        inputs = np.stack((pitch.ravel(), yaw.ravel()), axis=-1).astype(np.float32)
        commands = np.column_stack((np.zeros(len(inputs)), inputs[:, 0] * np.pi / 6, inputs[:, 1] * np.deg2rad(25)))
    else:
        phase = np.linspace(0, 1, 1600)
        inputs = np.column_stack((np.repeat([-1, 1], len(phase)), np.tile(phase, 2))).astype(np.float32)
        commands = np.column_stack((inputs, np.zeros(len(inputs))))

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(teacher_path), options, providers=["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    obs = np.zeros((len(inputs), 42), dtype=np.float32)
    obs[:, -3:] = commands
    if isinstance(model_input.shape[0], int) and model_input.shape[0] == 1:
        output = np.concatenate([session.run(None, {model_input.name: row[None]})[0] for row in obs])
    else:
        output = session.run(None, {model_input.name: obs})[0]
    targets = stance + cfg.actions["joint_pos"].scale * output[:, order]
    return torch.from_numpy(inputs), torch.from_numpy(targets)


def train(kind: str, teacher_path: Path, output: Path, device: str):
    inputs, targets = imitation_data(kind, teacher_path)
    inputs, targets = inputs.to(device), targets.to(device)
    student = nn.Sequential(
        nn.Linear(2, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
        nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 10),
    ).to(device)
    optimizer = torch.optim.Adam(student.parameters(), lr=0.001)
    steps = 42000 if kind == "swing" else 12000
    for step in range(steps):
        if step in (steps // 2, steps * 3 // 4):
            for group in optimizer.param_groups:
                group["lr"] *= 0.3
        batch = torch.randint(len(inputs), (768,), device=device)
        error = student(inputs[batch]) - targets[batch]
        loss = error.square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        error = (student(inputs) - targets).abs()
        print(f"{kind}: mean target error {error.mean().item():.5f} rad, max {error.max().item():.5f} rad", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    student.eval()
    with torch.no_grad():
        neutral = student(torch.zeros(1, 2, device=device))
        poses = student(inputs) - neutral
    decode_pose = None
    if kind == "look":
        decode_pose = nn.Sequential(
            nn.Linear(10, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 2)
        ).to(device)
        decoder_opt = torch.optim.Adam(decode_pose.parameters(), lr=0.001)
        for step in range(12000):
            if step == 8000:
                decoder_opt.param_groups[0]["lr"] *= 0.25
            batch = torch.randint(len(inputs), (768,), device=device)
            loss = (decode_pose(poses[batch]) - inputs[batch]).square().mean()
            decoder_opt.zero_grad()
            loss.backward()
            decoder_opt.step()
        decode_pose.cpu().eval()
    policy = SdkGesture(student.cpu(), kind, neutral.cpu(), decode_pose).eval()
    torch.onnx.export(policy, torch.zeros(1, 129), str(output), input_names=["input"],
                      output_names=["output"], opset_version=13, dynamo=False)
    onnx.checker.check_model(str(output))
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=(*TASKS, "both"), default="both")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    for kind in TASKS if args.kind == "both" else (args.kind,):
        train(kind, ROOT / "policies" / TEACHERS[kind], ROOT / "policies" / f"qmini_sdk_{kind}.onnx", args.device)


if __name__ == "__main__":
    main()
