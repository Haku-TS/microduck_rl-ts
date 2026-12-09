import mujoco
from mjlab.entity import Entity
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from mjlab_microduck.robot.qmini_constants import QMINI_ROBOT_CFG


TASK_ID = "Mjlab-Velocity-Flat-QMini"


def test_qmini_model_resolves_joints_and_feet():
    robot = Entity(QMINI_ROBOT_CFG)
    model = robot.spec.compile()

    assert model.nq == 17  # Floating base plus ten revolute joints.
    assert model.nu == 10
    for name, position in QMINI_ROBOT_CFG.init_state.joint_pos.items():
        lower, upper = model.joint(name).range
        assert lower <= position <= upper
    for side in ("l", "r"):
        foot = model.geom(f"foot_collision_{side}")
        assert foot.type[0] == mujoco.mjtGeom.mjGEOM_MESH
        assert model.mesh(int(foot.dataid[0])).name == f"ankle_pitch_{side}_collision"
        assert model.site(f"foot_{side}").bodyid[0] == model.body(f"ankle_pitch_{side}").id


def test_qmini_uses_default_runner_and_flat_velocity_config():
    train = load_env_cfg(TASK_ID)
    play = load_env_cfg(TASK_ID, play=True)

    assert load_runner_cls(TASK_ID) is None
    assert load_rl_cfg(TASK_ID).algorithm.symmetry_cfg is None
    assert train.scene.terrain.terrain_type == "plane"
    assert train.sim.mujoco.timestep * train.decimation == 0.02
    assert train.rewards["track_linear_velocity"].weight > 0
    assert train.rewards["track_angular_velocity"].weight > 0
    assert train.rewards["height"].params["target_height"] == 0.43
    assert train.rewards["air_time"].weight > 0
    assert train.rewards["supported_swing_clearance"].weight > 0
    assert train.rewards["foot_swing_height"].params["target_height"] == 0.05
    assert train.rewards["action_rate_l2"].weight < 0
    for term in ("tilt", "action_acceleration", "joint_velocity", "soft_landing"):
        assert train.rewards[term].weight < 0
    assert train.observations["actor"].enable_corruption
    assert not play.observations["actor"].enable_corruption
    assert "push_robot" in train.events and "push_robot" not in play.events
