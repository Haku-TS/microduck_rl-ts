from types import SimpleNamespace

import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from mjlab_microduck.tasks.mdp import qmini_missing_support, qmini_yaw_tracking
from mjlab_microduck.tasks.qmini_look_diagonal_env_cfg import (
    INITIAL_LOOK_ANGLE,
    LOOK_ANGLE,
    LOOK_PITCH,
    REFERENCE_JOINTS,
)

DIAGONAL_TASK = "Mjlab-Look-Diagonal-Flat-QMini"


def test_qmini_look_keeps_model_and_penalizes_losing_support():
    cfg = load_env_cfg(DIAGONAL_TASK)
    walking = load_env_cfg("Mjlab-Velocity-Flat-QMini")

    assert cfg.scene.entities["robot"].spec_fn is walking.scene.entities["robot"].spec_fn
    assert cfg.scene.terrain.terrain_type == "plane"
    assert cfg.commands["twist"].ranges[2] == (-INITIAL_LOOK_ANGLE, INITIAL_LOOK_ANGLE)
    stages = cfg.curriculum["look_angle"].params["range_stages"]
    assert stages[-1]["ranges"][2] == (-LOOK_ANGLE, LOOK_ANGLE)
    assert load_env_cfg(DIAGONAL_TASK, play=True).commands["twist"].ranges[2] == (-LOOK_ANGLE, LOOK_ANGLE)
    assert cfg.rewards["look_yaw"].weight > 0
    assert cfg.rewards["missing_support"].weight < 0
    assert cfg.rewards["foot_anchor"].weight < 0
    assert "push_robot" not in cfg.events
    sensor = next(s for s in cfg.scene.sensors if s.name == "feet_ground_contact")
    assert sensor.history_length == cfg.decimation
    joints = cfg.rewards["yaw_reference_pose"].params["asset_cfg"]
    assert joints.joint_names == REFERENCE_JOINTS and joints.preserve_order
    assert load_rl_cfg(DIAGONAL_TASK).experiment_name == "qmini_look_diagonal"


def test_qmini_look_play_reverses_slewed_yaw():
    cfg = load_env_cfg(DIAGONAL_TASK, play=True).commands["twist"]
    env = SimpleNamespace(device="cpu", num_envs=1, step_dt=0.02)
    term = cfg.build(env)
    term.reset(torch.tensor([0]))
    angles = []
    for _ in range(780):
        term.compute(dt=env.step_dt)
        angles.append(term.command[0, 2].item())
    assert max(angles) > 0.99 * LOOK_ANGLE
    assert min(angles) < -0.99 * LOOK_ANGLE
    assert max(abs(b - a) for a, b in zip(angles, angles[1:])) <= cfg.rate * env.step_dt + 1e-7


def test_qmini_look_diagonal_cycles_six_directions():
    play = load_env_cfg(DIAGONAL_TASK, play=True)
    cfg = play.commands["twist"]
    assert cfg.play_sequence == (
        (0.0, 0.0), (0.0, LOOK_ANGLE), (0.0, -LOOK_ANGLE),
        (LOOK_PITCH, 0.0), (-LOOK_PITCH, 0.0),
        (LOOK_PITCH, LOOK_ANGLE), (-LOOK_PITCH, LOOK_ANGLE),
        (LOOK_PITCH, -LOOK_ANGLE), (-LOOK_PITCH, -LOOK_ANGLE),
    )
    assert play.episode_length_s > len(cfg.play_sequence) * cfg.resampling_time_range[1]
    assert load_env_cfg(DIAGONAL_TASK).rewards["look_yaw"].params["pitch_std"] > 0
    dt = play.sim.mujoco.timestep * play.decimation
    term = cfg.build(SimpleNamespace(device="cpu", num_envs=1, step_dt=dt))
    term.reset(torch.tensor([0]))
    reached = set()
    for _ in range(int(play.episode_length_s / dt)):
        previous = term.command[0, 1].item()
        term.compute(dt=dt)
        assert abs(term.command[0, 1].item() - previous) <= cfg.pitch_rate * dt + 1e-7
        if torch.allclose(term.command, term.target):
            reached.add(int(term.command_counter[0]) - 1)
    assert reached.issuperset(range(len(cfg.play_sequence)))


def test_qmini_look_has_no_tracking_reward_after_losing_one_foot_for_a_substep():
    history = torch.zeros((2, 2, 4, 3))
    history[..., 2] = 40.0
    history[1, 0, 2, 2] = 0.0
    sensor = SimpleNamespace(data=SimpleNamespace(force_history=history))
    robot = SimpleNamespace(data=SimpleNamespace(heading_w=torch.zeros(2)))
    env = SimpleNamespace(
        scene={"robot": robot, "feet": sensor},
        command_manager=SimpleNamespace(get_command=lambda name: torch.zeros(2, 3)),
        extras={"log": {}},
    )

    assert torch.equal(qmini_missing_support(env, "feet"), torch.tensor([0.0, 0.25]))
    assert torch.equal(qmini_yaw_tracking(env, "twist", "feet", 0.1), torch.tensor([1.0, 0.0]))
