"""Build the V8 fixed-ankle grid. Positive yaw is left, positive pitch is up."""
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def build():
    model = mj.MjModel.from_xml_path(str(ROOT / "src/mjlab_microduck/robot/qmini/robot.xml"))
    data = mj.MjData(model)
    neutral = np.loadtxt(ROOT / "previews/qmini_imu43_wide32.csv", delimiter=",")[0, 1:]
    data.qpos[:] = neutral
    mj.mj_forward(model, data)
    ids = [model.body("ankle_pitch_" + side).id for side in "lr"]
    feet = data.xpos[ids].copy()
    imu = model.body("imu_in_torso").id
    lo, hi = model.jnt_range[1:].T
    margin = np.deg2rad(1.)
    bounds = (np.r_[[-.14, -.1, .34], lo + margin], np.r_[[.14, .1, .48], hi - margin])
    grid = {}
    for yaw in np.arange(0., 15.1, 2.5):
        for pitch in range(-25, 31, 5):
            quat = Rotation.from_euler("ZY", [yaw, -pitch], degrees=True).as_quat()
            data.qpos[3:7] = np.roll(quat, 1)
            # Keep the approved neutral height and ease into a crouch when looking down.
            height = .430058 - .014 * (min(pitch, 0) / 25)**2 + .002 * (max(pitch, 0) / 30)**2

            def residual(x):
                data.qpos[:3], data.qpos[7:] = x[:3], x[3:]
                mj.mj_kinematics(model, data)
                mj.mj_comPos(model, data)
                # Foot forward axes point along world +X. Allow slight sole roll.
                return np.r_[(data.xpos[ids] - feet).ravel(), data.xmat[ids, 3],
                             data.xmat[ids, 6], data.xpos[imu, 2] - height,
                             .3 * (data.subtree_com[1, 0] + .00187),
                             .3 * data.xmat[ids, 7].mean()]

            seed = np.r_[neutral[:3], neutral[7:]]
            seed[[3, 8]] += np.deg2rad(yaw)
            sol = least_squares(residual, seed, bounds=bounds, gtol=1e-11)
            error = residual(sol.x)
            mj.mj_forward(model, data)
            if (not sol.success or abs(error[:11]).max() > .0001 or data.ncon
                    or abs(data.xmat[ids, 7]).max() > np.sin(np.deg2rad(2))
                    or abs(data.subtree_com[1, :2] - feet.mean(0)[:2]).max() > .02):
                raise ValueError((yaw, pitch, error, data.xmat[ids, 7], data.subtree_com[1]))
            q = data.qpos[7:].copy()
            h = data.xpos[imu, 2]
            grid[yaw, pitch] = np.r_[q, h]
            if yaw:
                grid[-yaw, pitch] = np.r_[-q[5:], -q[:5], h]
    return np.array([np.r_[key, grid[key]] for key in sorted(grid)])


if __name__ == "__main__":
    np.savetxt(Path(__file__).with_name("qmini_look_v8.csv"), build(), delimiter=",", fmt="%.10f",
               header="yaw_deg,pitch_up_deg,hip_yaw_l,hip_roll_l,hip_pitch_l,knee_l,ankle_l,"
                      "hip_yaw_r,hip_roll_r,hip_pitch_r,knee_r,ankle_r,imu_height_m")
