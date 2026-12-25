"""Measure open-loop stability of the nine V11 IK targets without PPO."""
import mujoco as mj
import numpy as np

from train_qmini_birl_look import JOINT_NAMES, initial_pose_bank, rubber_spec
from mjlab_microduck.robot.qmini_constants import QMINI_JOINT_GAINS


def main():
    spec = rubber_spec()
    spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[0., 0., .1])
    model = spec.compile()
    model.opt.timestep = .001
    data = mj.MjData(model)
    poses, _ = initial_pose_bank()
    gains = [QMINI_JOINT_GAINS[name[:-2]] for name in JOINT_NAMES]
    kp, kd, limit = np.asarray(gains).T
    rng = np.random.default_rng(42)
    print("yaw pitch  held/5  max_tilt_deg  min_imu_cm")
    for yaw in (-15, 0, 15):
        for pitch in (-15, 0, 15):
            pose = poses[(6 + int(yaw / 2.5))*12 + 5 + pitch//5]
            held, worst, lowest = 0, 0., np.inf
            for trial in range(5):
                mj.mj_resetData(model, data)
                data.qpos[:] = pose
                if trial:
                    data.qpos[7:] += rng.uniform(-.005, .005, 10)
                for _ in range(3000):
                    torque = kp*(pose[7:] - data.qpos[7:]) - kd*data.qvel[6:]
                    data.qfrc_applied[6:] = np.clip(torque, -limit, limit)
                    mj.mj_step(model, data)
                    imu = data.body("imu_in_torso")
                    tilt = np.degrees(np.arccos(np.clip(imu.xmat[8], -1., 1.)))
                    worst = max(worst, tilt)
                    lowest = min(lowest, imu.xpos[2])
                    if tilt > 40 or imu.xpos[2] < .2:
                        break
                else:
                    held += 1
            print(f"{yaw:3} {pitch:4}    {held}/5       {worst:5.1f}       {100*lowest:5.1f}")


if __name__ == "__main__":
    main()
