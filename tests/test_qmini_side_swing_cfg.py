from math import radians
from types import SimpleNamespace

import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

TASK = "Mjlab-SideSwing-Flat-QMini"


def test_qmini_side_swing_preserves_robot_and_resolves_feet():
    cfg = load_env_cfg(TASK)
    walking = load_env_cfg("Mjlab-Velocity-Flat-QMini")
    robot_cfg = cfg.scene.entities["robot"]
    assert robot_cfg.spec_fn is walking.scene.entities["robot"].spec_fn
    joint_pos = robot_cfg.init_state.joint_pos
    walking_pos = walking.scene.entities["robot"].init_state.joint_pos
    assert joint_pos["hip_roll_l"] == walking_pos["hip_roll_l"] + radians(10)
    assert joint_pos["hip_roll_r"] == walking_pos["hip_roll_r"] - radians(10)
    model = robot_cfg.build().spec.compile()

    feet = cfg.rewards["side_swing"].params["asset_cfg"]
    assert feet.site_names == ("foot_l", "foot_r") and feet.preserve_order
    for name in feet.joint_names:
        assert model.joint(name).id >= 0
    assert feet.joint_names == ("hip_roll_l", "hip_roll_r", "knee_pitch_l", "knee_pitch_r")
    assert cfg.rewards["side_swing"].params["spread_target"] == 0.19
    assert model.site("foot_l").id != model.site("foot_r").id
    assert cfg.scene.terrain.terrain_type == "plane"
    assert "push_robot" not in cfg.events
    assert cfg.rewards["side_swing"].weight > 0
    assert cfg.rewards["action_rate"].weight < 0
    assert load_rl_cfg(TASK).experiment_name == "qmini_side_swing"


def test_qmini_side_swing_play_alternates_and_settles_between_moves():
    cfg = load_env_cfg(TASK, play=True).commands["twist"]
    env = SimpleNamespace(device="cpu", num_envs=1, step_dt=0.02)
    term = cfg.build(env)
    term.reset(torch.tensor([0]))
    assert term.command.tolist() == [[1.0, 0.0, 0.0]]

    for _ in range(250):
        term.compute(dt=env.step_dt)
    assert term.command.tolist() == [[1.0, 1.0, 0.0]]

    for _ in range(40):
        term.compute(dt=env.step_dt)
    assert term.command.tolist() == [[-1.0, 0.0, 0.0]]
