from math import ceil, pi

import mujoco
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.tasks.dual_walk_env_cfg import (
    MICRODUCK_TASK,
    QMINI_TASK,
    make_dual_walk_env_cfg,
    set_fixed_twist,
)


def test_dual_walk_reuses_separate_policy_interfaces():
    cfg = make_dual_walk_env_cfg((0.15, 0.0, 0.2), (0.3, 0.0, -0.1))

    assert tuple(cfg.scene.entities) == ("robot", "qmini")
    assert cfg.scene.terrain.terrain_type == "plane"
    assert cfg.sim.mujoco.timestep * cfg.decimation == 0.02
    assert cfg.commands["twist"].ranges.lin_vel_x == (0.15, 0.15)
    assert cfg.commands["qmini_twist"].ranges.lin_vel_x == (0.3, 0.3)
    assert cfg.commands["qmini_twist"].ranges.ang_vel_z == (-0.1, -0.1)
    for group, task, action in (
        ("microduck_actor", MICRODUCK_TASK, "joint_pos"),
        ("qmini_actor", QMINI_TASK, "qmini_joint_pos"),
    ):
        terms = cfg.observations[group].terms
        standalone = load_env_cfg(task, play=True).observations["actor"].terms
        assert list(terms) == list(standalone)
        assert terms["actions"].params["action_name"] == action
    assert cfg.observations["qmini_actor"].terms["joint_pos"].params["asset_cfg"].name == "qmini"
    assert "expand_bam_friction_fields" in cfg.events


def test_dual_walk_heading_hold_only_when_travelling_straight():
    cmd = make_dual_walk_env_cfg(random_headings=False).commands["twist"]
    assert cmd.rel_heading_envs == 1.0
    assert cmd.ranges.heading == (0.0, 0.0)
    set_fixed_twist(cmd, (0.0, 0.0, 0.0))
    assert cmd.rel_heading_envs == 0.0
    assert cmd.ranges.ang_vel_z == (0.0, 0.0)


def test_dual_walk_resamples_headings_every_five_seconds():
    cfg = make_dual_walk_env_cfg()
    dt = cfg.sim.mujoco.timestep * cfg.decimation
    for name in ("twist", "qmini_twist"):
        cmd = cfg.commands[name]
        assert cmd.heading_command
        assert cmd.rel_heading_envs == 1.0
        assert cmd.ranges.heading == (-pi, pi)
        lower, upper = cmd.resampling_time_range
        assert lower == upper
        assert ceil(lower / dt) * dt == 5.0
    assert 0.0 < cfg.commands["twist"].encounter_probability < 1.0
    straight = make_dual_walk_env_cfg(random_headings=False)
    assert straight.commands["twist"].encounter_probability == 0.0


def test_dual_walk_geoms_can_collide_in_one_model():
    cfg = make_dual_walk_env_cfg()
    model = Scene(cfg.scene, device="cpu").compile()
    assert sum(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE) == 1
    assert model.nu == 24
    for axis, coordinate in (("x", 0), ("y", 1)):
        for side, offset in (("negative", -1.0), ("positive", 1.0)):
            line = model.geom(f"arena_boundary_{axis}_{side}")
            assert line.pos[coordinate] == offset
            assert line.contype[0] == line.conaffinity[0] == 0
            wall = model.geom(f"arena_wall_{axis}_{side}")
            assert abs(wall.pos[coordinate]) - wall.size[coordinate] == 1.0
            assert wall.conaffinity[0] == 1

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("init_state").id)
    duck_root = model.body("robot/trunk_base").jntadr[0]
    data.qpos[model.jnt_qposadr[duck_root] + 2] += 0.125
    mujoco.mj_forward(model, data)
    duck_foot = model.geom("robot/left_foot_collision").id
    qmini_foot = model.geom("qmini/foot_collision_l").id
    qmini_root = model.body("qmini/base_link").jntadr[0]
    addr = model.jnt_qposadr[qmini_root]
    data.qpos[addr : addr + 3] += data.geom_xpos[duck_foot] - data.geom_xpos[qmini_foot]
    data.qpos[addr : addr + 3] += (0.03, 0.0, 0.015)
    mujoco.mj_forward(model, data)
    assert any({*contact.geom} == {duck_foot, qmini_foot} for contact in data.contact)

    mujoco.mj_resetDataKeyframe(model, data, model.key("init_state").id)
    mujoco.mj_forward(model, data)
    data.qpos[addr] += 1.01 - data.geom_xpos[qmini_foot, 0]
    mujoco.mj_forward(model, data)
    wall = model.geom("arena_wall_x_positive").id
    assert any({*contact.geom} == {wall, qmini_foot} for contact in data.contact)

    mujoco.mj_resetDataKeyframe(model, data, model.key("init_state").id)
    data.qpos[model.jnt_qposadr[duck_root] + 2] += 0.125
    mujoco.mj_forward(model, data)
    duck_head = model.geom("robot/encounter_top_head_shell").id
    qmini_body = model.geom("qmini/encounter_body").id
    data.qpos[addr : addr + 3] += data.geom_xpos[duck_head] - data.geom_xpos[qmini_body]
    data.qpos[addr : addr + 3] += (0.12, 0.0, 0.0)
    mujoco.mj_forward(model, data)
    assert any({*contact.geom} == {duck_head, qmini_body} for contact in data.contact)
