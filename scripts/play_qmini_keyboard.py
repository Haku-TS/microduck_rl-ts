"""Control QMini's three trained behaviors from one MuJoCo window."""

import argparse
from contextlib import contextmanager
import ctypes
from dataclasses import asdict
import os
from pathlib import Path
import re
import select
import sys
import termios
from time import monotonic
import tty

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import MetricsTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.viewer import NativeMujocoViewer

from play_qmini_sdk_onnx import CONTROL_DT, JOINT_NAMES, REFERENCE, ROOT, WALK_MODEL, SdkWalkingPolicy
from train_qmini_birl import euler
from train_qmini_birl_look import LookImuHistory, wrap_angle

LOOK_TASK = "Mjlab-Look-Diagonal-Flat-QMini"
SWING_TASK = "Mjlab-SideSwing-Flat-QMini"
LOOK_MODEL = ROOT / "logs/rsl_rl/qmini_look_diagonal/2026-12-02_pitch30_stable/model_imitation.pt"
SWING_MODEL = ROOT / "logs/rsl_rl/qmini_side_swing/2026-12-02_higher_foot_nearer_stance/model_imitation.pt"
SDK_LOOK_MODEL = ROOT / "policies/qmini_sdk_look_adapted.onnx"
SDK_SWING_MODEL = ROOT / "policies/qmini_sdk_swing_adapted.onnx"
MODE_NAMES = {"1": "走路", "2": "转头", "3": "侧摆"}
CONTROL_KEYS = "123WASDX"
INITIAL_KEY_TIMEOUT = 0.6
REPEAT_KEY_TIMEOUT = 0.18
SETTLE_TIME = 0.6
HANDOFF_TIME = 1.0
ARROWS = {"A": "W", "B": "S", "C": "D", "D": "A"}


class DesktopKeys:
    """Read simultaneous keys while the terminal that sent input has focus."""

    def __init__(self):
        self.display = None
        self.terminal_window = None
        if not os.environ.get("DISPLAY"):
            return
        try:
            self.x11 = ctypes.CDLL("libX11.so.6")
        except OSError:
            return
        display_type = ctypes.c_void_p
        self.x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        self.x11.XOpenDisplay.restype = display_type
        self.x11.XCloseDisplay.argtypes = [display_type]
        self.x11.XGetInputFocus.argtypes = [
            display_type, ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_int)
        ]
        self.x11.XKeysymToKeycode.argtypes = [display_type, ctypes.c_ulong]
        self.x11.XKeysymToKeycode.restype = ctypes.c_ubyte
        self.x11.XQueryKeymap.argtypes = [display_type, ctypes.POINTER(ctypes.c_ubyte)]
        self.display = self.x11.XOpenDisplay(None)
        if self.display:
            keysyms = {"W": (ord("w"), 0xFF52), "A": (ord("a"), 0xFF51),
                       "S": (ord("s"), 0xFF54), "D": (ord("d"), 0xFF53)}
            self.keycodes = {
                key: [self.x11.XKeysymToKeycode(self.display, symbol) for symbol in symbols]
                for key, symbols in keysyms.items()
            }

    def focus(self):
        window = ctypes.c_ulong()
        revert = ctypes.c_int()
        self.x11.XGetInputFocus(self.display, ctypes.byref(window), ctypes.byref(revert))
        return window.value

    def observe_terminal_input(self):
        if self.display:
            window = self.focus()
            if window > 1:
                self.terminal_window = window

    def pressed(self, fallback):
        if not self.display:
            return fallback
        if self.terminal_window is None or self.focus() != self.terminal_window:
            return set()
        keymap = (ctypes.c_ubyte * 32)()
        self.x11.XQueryKeymap(self.display, keymap)
        return {
            key for key, codes in self.keycodes.items()
            if any(code and keymap[code // 8] & (1 << (code % 8)) for code in codes)
        }

    def close(self):
        if self.display:
            self.x11.XCloseDisplay(self.display)
            self.display = None


@contextmanager
def terminal_input():
    fd = sys.stdin.fileno()
    settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield fd
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, settings)


def add_look_imu(cfg):
    cfg.metrics["sdk_sensors"] = MetricsTermCfg(func=LookImuHistory, per_substep=True)


class BirlKeyboardLookPolicy(SdkWalkingPolicy):
    """Supply the continuous look command and relative IMU heading."""

    def __init__(self, env, model_path: Path):
        if model_path.suffix != ".onnx":
            raise ValueError("--birl-look-model expects an exported QMini BIRL look ONNX")
        super().__init__(env, model_path)
        metadata = self.session.get_modelmeta().custom_metadata_map
        if metadata.get("task") != "qmini_birl_look":
            raise ValueError("--birl-look-model expects an exported QMini BIRL look ONNX")
        limits = np.array([float(metadata[f"{axis}_limit_deg"]) for axis in ("pitch", "yaw")])
        rates = np.array([float(metadata[f"{axis}_rate_deg_s"]) for axis in ("pitch", "yaw")])
        self.command_step = rates * env.step_dt / limits
        self.command = np.zeros(2)
        self.sensors = env.qmini_sdk_sensors
        self.heading_origin = 0.
        print(f"摆头模型 · {model_path} ({metadata['checkpoint']})", flush=True)

    def reset(self, target: torch.Tensor | None = None) -> None:
        super().reset(target)
        self.frequency.fill(0.)
        self.command.fill(0.)
        self.heading_origin = euler(self.sensors.quaternion())[0, 2].item()

    def decode_frequency(self, action: np.ndarray) -> np.ndarray:
        return np.zeros_like(action[:2])

    def observation(self, command: np.ndarray) -> np.ndarray:
        self.command += np.clip(command - self.command, -self.command_step, self.command_step)
        # Use the midpoint of each of the training delay ranges.
        sensed = self.sensors.sample((35, 35, 25))[0].cpu().numpy()
        heading = self.sensors.sample_heading(35)[0].item()
        qpos = sensed[5:15]
        return np.concatenate((
            self.command, sensed[:2], 0.5 * sensed[2:5], qpos - self.reference,
            0.1 * sensed[15:], self.target - qpos,
            [wrap_angle(heading - self.heading_origin), 0., 0., 0., 0., 0.],
        )).clip(-3., 3.).astype(np.float32)


class KeyboardPolicy:
    def __init__(self, wrapper, walk_model: Path, look_model: Path, swing_model: Path, look_cfg, swing_cfg,
                 *, sdk_gestures: bool = False, birl_look_model: Path | None = None):
        self.wrapper = wrapper
        self.env = wrapper.unwrapped
        self.robot = self.env.scene["robot"]
        self.input_fd = None
        self.desktop_keys = None
        self.sdk_gestures = sdk_gestures
        self.walk = SdkWalkingPolicy(self.env, walk_model)
        self.sdk = {"1": self.walk}
        if sdk_gestures:
            sdk_look = (
                BirlKeyboardLookPolicy(self.env, birl_look_model)
                if birl_look_model is not None else SdkWalkingPolicy(self.env, look_model)
            )
            self.sdk.update({
                "2": sdk_look,
                "3": SdkWalkingPolicy(self.env, swing_model),
            })
        else:
            self.look = self.load_actor(LOOK_TASK, look_model)
            self.swing = self.load_actor(SWING_TASK, swing_model)

        action_names = self.env.action_manager.get_term("joint_pos").target_names
        action_ids = [self.robot.joint_names.index(name) for name in action_names]
        self.action_ids = action_ids
        walk_joints = dict(zip(JOINT_NAMES, REFERENCE.tolist(), strict=True))
        self.joint_stances = {
            "1": walk_joints,
            "2": look_cfg.scene.entities["robot"].init_state.joint_pos,
            "3": swing_cfg.scene.entities["robot"].init_state.joint_pos,
        }
        self.root_heights = {
            "1": self.robot.cfg.init_state.pos[2],
            "2": look_cfg.scene.entities["robot"].init_state.pos[2],
            "3": swing_cfg.scene.entities["robot"].init_state.pos[2],
        }
        if sdk_gestures:
            for mode in self.sdk:
                self.joint_stances[mode] = walk_joints
                self.root_heights[mode] = self.root_heights["1"]
        self.look_scale = look_cfg.actions["joint_pos"].scale
        self.swing_scale = swing_cfg.actions["joint_pos"].scale
        self.look_cfg = look_cfg.commands["twist"]
        self.swing_cfg = swing_cfg.commands["twist"]
        self.set_mode("1", announce=False)
        self.wrapper.reset()
        self.reset()
        print(f"模式 {self.mode} · {MODE_NAMES[self.mode]}", flush=True)

    def load_actor(self, task: str, model: Path):
        runner = MjlabOnPolicyRunner(self.wrapper, asdict(load_rl_cfg(task)), device=self.env.device)
        runner.load(str(model), load_cfg={"actor": True}, strict=True, map_location=self.env.device)
        return runner.get_inference_policy()

    def reset(self) -> None:
        for controller in self.sdk.values():
            controller.reset()
        self.held_until = {}
        self.cancel_held = False
        self.look_command = np.zeros(2)
        self.swing_side = 1.0
        self.swing_time = None
        self.swing_pending = None
        self.requested_mode = self.mode
        self.settle_time = 0.0
        self.handoff_time = HANDOFF_TIME
        self.last_target = None

    def set_mode(self, mode: str, announce: bool = True) -> None:
        self.mode = mode
        stance = self.joint_stances[mode]
        self.robot.data.default_joint_pos[0] = torch.tensor(
            [stance[name] for name in self.robot.joint_names], device=self.env.device
        )
        self.robot.data.default_root_state[0, 2] = self.root_heights[mode]
        if announce:
            print(f"模式 {mode} · {MODE_NAMES[mode]}", flush=True)

    def read_keys(self) -> None:
        now = monotonic()
        self.held_until = {key: deadline for key, deadline in self.held_until.items() if deadline > now}
        if self.input_fd is None or not select.select([self.input_fd], [], [], 0)[0]:
            return
        keys = os.read(self.input_fd, 128).decode("ascii", errors="ignore").upper()
        keys = re.sub(r"\x1b(?:\[|O)([A-D])", lambda match: ARROWS[match[1]], keys)
        if self.desktop_keys is not None and any(key in CONTROL_KEYS for key in keys):
            self.desktop_keys.observe_terminal_input()
        for key in keys:
            if key not in CONTROL_KEYS:
                continue
            if key in MODE_NAMES:
                if key != self.requested_mode:
                    self.requested_mode = key
                    self.settle_time = 0.0
                    self.held_until.clear()
                    self.swing_pending = None
            elif key == "X":
                self.held_until.clear()
                self.swing_pending = None
                self.cancel_held = True
            else:
                repeated = key in self.held_until
                self.held_until[key] = now + (REPEAT_KEY_TIMEOUT if repeated else INITIAL_KEY_TIMEOUT)
                opposite = {"W": "S", "S": "W", "A": "D", "D": "A"}[key]
                self.held_until.pop(opposite, None)
                if self.requested_mode == "3" and key in "AD" and not repeated and self.swing_time is None:
                    self.swing_pending = -1.0 if key == "A" else 1.0

    def __call__(self, obs):
        if self.env.episode_length_buf[0].item() == 0:
            self.reset()
        self.read_keys()
        dt = self.env.step_dt
        switching = self.requested_mode != self.mode
        if switching:
            idle = self.swing_time is None and not np.any(self.look_command)
            self.settle_time = self.settle_time + dt if idle else 0.0
            settle_duration = 1.5 if self.mode == "2" and self.mode in self.sdk else SETTLE_TIME
            if self.settle_time >= settle_duration and self.last_target is not None:
                self.handoff_from = self.last_target
                self.handoff_time = 0.0
                if self.sdk_gestures:
                    self.sdk[self.requested_mode].reset(self.last_target)
                else:
                    self.walk.reset()
                self.set_mode(self.requested_mode)
                switching = False

        in_handoff = self.handoff_time < HANDOFF_TIME
        active_keys = self.held_until if not switching and not in_handoff else {}
        if self.desktop_keys is not None and not switching and not in_handoff and self.mode != "3":
            active_keys = self.desktop_keys.pressed(active_keys)
            if self.cancel_held:
                self.cancel_held = bool(active_keys)
                active_keys = set()
        target = self.action_for(obs, active_keys, allow_swing=not switching and not in_handoff)
        if in_handoff:
            self.handoff_time = min(self.handoff_time + dt, HANDOFF_TIME)
            if not self.sdk_gestures:
                blend = self.handoff_time / HANDOFF_TIME
                target = torch.lerp(self.handoff_from, target, blend * blend * (3.0 - 2.0 * blend))
        self.last_target = target
        return target

    def action_for(self, obs, keys, *, allow_swing: bool):
        if self.mode == "1":
            command = np.array([0.25 * (("W" in keys) - ("S" in keys)),
                                0.5 * (("A" in keys) - ("D" in keys))])
            if command[0] == 0 and command[1] != 0:
                command[0] = 0.18
            return self.walk(command)

        dt = self.env.step_dt
        if self.mode == "2":
            if self.mode in self.sdk:
                command = np.array([0.5 * ("W" in keys) - 0.3 * ("S" in keys),
                                    float(("A" in keys) - ("D" in keys))])
                return self.sdk[self.mode](command)
            limits = np.array([self.look_cfg.pitch_rate, self.look_cfg.rate]) * dt
            goal = np.array([
                self.look_cfg.ranges[1][1] * (("W" in keys) - ("S" in keys)),
                self.look_cfg.ranges[2][1] * (("A" in keys) - ("D" in keys)),
            ])
            self.look_command += np.clip(goal - self.look_command, -limits, limits)
            actor_obs = obs["actor"].clone()
            actor_obs[0, -3:] = actor_obs.new_tensor([0.0, *self.look_command])
            obs["actor"] = actor_obs
            stance = self.robot.data.default_joint_pos[:, self.action_ids]
            return stance + self.look_scale * self.look(obs)

        if allow_swing and self.swing_pending is not None:
            self.swing_side = self.swing_pending
            self.swing_pending = None
            self.swing_time = 0.0
            print(f"侧摆 · {'左腿' if self.swing_side < 0 else '右腿'}", flush=True)
        active = self.swing_time is not None
        phase = 0.0 if active else 1.0
        if self.swing_time is not None:
            phase = min(1.0, max(0.0, (self.swing_time - self.swing_cfg.settle_time) / self.swing_cfg.swing_duration))
            self.swing_time += dt
            duration = self.swing_cfg.resampling_time_range[1] + (dt if self.mode in self.sdk else 0)
            if self.swing_time >= duration:
                self.swing_time = None
        if self.mode in self.sdk:
            return self.sdk[self.mode](np.array([0.0, -0.7 * self.swing_side if active else 0.0]))
        actor_obs = obs["actor"].clone()
        actor_obs[0, -3:] = actor_obs.new_tensor([self.swing_side, phase, 0.0])
        obs["actor"] = actor_obs
        stance = self.robot.data.default_joint_pos[:, self.action_ids]
        return stance + self.swing_scale * self.swing(obs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walk-model", type=Path, default=WALK_MODEL)
    parser.add_argument("--sdk-gestures", action="store_true", help="Use SDK ONNX policies for all modes.")
    parser.add_argument("--look-model", type=Path)
    parser.add_argument("--birl-look-model", type=Path, help="Use a BIRL look ONNX in mode 2 with --sdk-gestures.")
    parser.add_argument("--swing-model", type=Path)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.birl_look_model is not None and (not args.sdk_gestures or args.look_model is not None):
        parser.error("--birl-look-model requires --sdk-gestures and replaces --look-model")
    if not sys.stdin.isatty():
        parser.error("Run this command in an interactive terminal.")

    cfg = load_env_cfg("Mjlab-Velocity-Flat-QMini", play=True)
    cfg.scene.num_envs = 1
    cfg.decimation = round(CONTROL_DT / cfg.sim.mujoco.timestep)
    cfg.events["reset_base"].params["pose_range"] = {"z": (0.0, 0.003)}
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (0.0, 0.0)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)
    cfg.actions["joint_pos"].scale = 1.0
    cfg.actions["joint_pos"].use_default_offset = False
    cfg.terminations.pop("time_out")
    cfg.rewards.clear()
    if args.birl_look_model is not None:
        add_look_imu(cfg)
    look_cfg = load_env_cfg(LOOK_TASK, play=True)
    swing_cfg = load_env_cfg(SWING_TASK, play=True)
    env = ManagerBasedRlEnv(cfg, device=args.device)
    wrapper = RslRlVecEnvWrapper(env)
    try:
        look_model = args.look_model or (SDK_LOOK_MODEL if args.sdk_gestures else LOOK_MODEL)
        swing_model = args.swing_model or (SDK_SWING_MODEL if args.sdk_gestures else SWING_MODEL)
        policy = KeyboardPolicy(wrapper, args.walk_model, look_model, swing_model, look_cfg, swing_cfg,
                                sdk_gestures=args.sdk_gestures, birl_look_model=args.birl_look_model)
        print("在终端按键，无需回车。Ctrl+C 退出。", flush=True)
        print("1 走路 · W/S 前后、A/D 转向。2 转头 · WASD。3 侧摆 · A 左腿、D 右腿。X 停走或回正", flush=True)
        policy.desktop_keys = DesktopKeys()
        try:
            with terminal_input() as fd:
                policy.input_fd = fd
                NativeMujocoViewer(wrapper, policy).run()
        finally:
            policy.desktop_keys.close()
    finally:
        wrapper.close()


if __name__ == "__main__":
    main()
