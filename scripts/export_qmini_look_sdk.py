"""Export QMini V10 for the walking SDK or V11 for the LookPlanner SDK."""
import argparse
import hashlib
import io
from math import atan2, radians
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from play_qmini_sdk_onnx import WALK_MODEL, load_birl_actor
from train_qmini_birl_look import DeploymentPolicy, PITCH_LIMIT, YAW_LIMIT


def ankle_heading(frame):
    # Forward axis of each ankle in the yaw-neutral world frame. Fixed
    # joint rotations from qmini/robot.xml, combined with SDK reference angles.
    roll, pitch = frame[..., 2], frame[..., 3]
    yaw0 = 2 * atan2(.198669, .980067) - .4
    tilt0 = 2 * (atan2(.681639, .731689) + atan2(.501213, .865324)
                 + atan2(.572867, .819648)) - 3.8
    axes = []
    for i, side in ((7, 1), (12, -1)):
        yaw = side * yaw0 - frame[..., i]
        hip = frame[..., i+1] - side * .1
        tilt = tilt0 + side * (frame[..., i+2] - frame[..., i+3] + frame[..., i+4])
        x, y, z = tilt.cos(), hip.sin() * tilt.sin(), -hip.cos() * tilt.sin()
        x, y = yaw.cos()*x - yaw.sin()*y, yaw.sin()*x + yaw.cos()*y
        y, z = roll.cos()*y - roll.sin()*z, roll.sin()*y + roll.cos()*z
        x = pitch.cos()*x + pitch.sin()*z
        norm = (x*x + y*y).clamp_min(1e-12).sqrt()
        axes.append((x / norm, y / norm))
    x, y = (a + b for a, b in zip(*axes))
    return torch.atan2(y, torch.where(x == 0, torch.full_like(x, 1e-8), x))


class SdkLook(torch.nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.policy = DeploymentPolicy(actor)

    def forward(self, obs):
        f = obs.reshape(1, 3, 43)
        vx, yr = f[..., 0], f[..., 1]
        # Forward looks down, backward looks up. Positive turn looks left.
        target = torch.where(vx >= 0, -vx * radians(25) / .5, -vx * PITCH_LIMIT / .3)
        pitch = (target + f[..., 3]) / PITCH_LIMIT
        delta = yr * YAW_LIMIT + ankle_heading(f)
        yaw = torch.atan2(delta.sin(), delta.cos()) / YAW_LIMIT
        commands = torch.stack((yaw, pitch), -1).clamp(-3, 3)
        return self.policy(torch.cat((commands, f[..., 2:]), -1)).clamp(-1, 1)


class SdkGrid(torch.nn.Module):
    """SDK supplies per-frame plans. Rebuild yaw feedback from encoder positions."""
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def frames(self, obs):
        f = obs.reshape(1, 3, 43)
        delta = f[..., 37] * YAW_LIMIT + ankle_heading(f)
        yaw = torch.atan2(delta.sin(), delta.cos()) / YAW_LIMIT
        pitch = (f[..., 38] * YAW_LIMIT + f[..., 3]) / PITCH_LIMIT
        errors = torch.stack((yaw, pitch), -1).clamp(-3, 3)
        return torch.cat((errors, f[..., 2:]), -1)

    def forward(self, obs):
        action = self.actor(self.frames(obs).flatten(1))
        return torch.cat((torch.zeros_like(action[:, :2]), action[:, 2:]), 1).clamp(-1, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--v11", action="store_true")
    args = parser.parse_args()
    actor = load_birl_actor(args.checkpoint)
    policy = (SdkGrid(actor) if args.v11 else SdkLook(actor)).eval()
    path = args.checkpoint.parent / "sdk" / "policy.onnx"
    path.parent.mkdir(exist_ok=True)
    buffer = io.BytesIO()
    torch.onnx.export(policy, torch.zeros(1, 129), buffer, opset_version=12,
        input_names=["input"], output_names=["output"], dynamo=False)
    model = onnx.load_model_from_string(buffer.getvalue())
    walk = onnx.load(WALK_MODEL)
    assert model.ir_version == walk.ir_version and model.opset_import == walk.opset_import
    for a, b in zip((model.graph.input, model.graph.output), (walk.graph.input, walk.graph.output)):
        assert len(a) == len(b) == 1 and a[0].name == b[0].name and a[0].type == b[0].type
    onnx.helper.set_model_props(model, {
        "task": "qmini_look_v11_sdk" if args.v11 else "qmini_birl_look_v10_sdk", "checkpoint": args.checkpoint.name,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "command": ("Requires LookPlanner SDK; slots 37:43 angle, rate, target in units of 15 deg"
                    if args.v11 else "SDK vx [-0.3,0.5] -> pitch up [+30,-25] deg, yr [-1,1] -> yaw left [-15,15] deg"),
    })
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    with torch.inference_mode():
        for i in range(128):
            obs = rng.uniform(-.5, .5, (1, 129)).astype('f') if i else np.zeros((1,129),'f')
            result = session.run(None, {"input": obs})[0]
            assert np.isfinite(result).all() and abs(result).max() <= 1
            np.testing.assert_allclose(result, policy(torch.from_numpy(obs)).numpy(), atol=2e-5)
    onnx.save(model, path)
    print(path)


if __name__ == "__main__":
    main()
