"""Build QMini's 5-degree look grid from the approved ideal-view trajectories."""

from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def preview(name):
    return np.loadtxt(ROOT / "previews" / f"qmini_{name}.csv", delimiter=",")[:, 1:]


def axis_curve(poses, axis, limit, neutral):
    angles = Rotation.from_quat(np.roll(poses[:, 3:7], -1, axis=1)).as_euler("ZYX", degrees=True)
    values = angles[:, axis] * (1 if axis == 0 else -1)
    # Merge the two passes of the pan and remove repeated hold frames.
    keys, indices = np.unique(values.round(6), return_index=True)
    curve = PchipInterpolator(keys, poses[indices], axis=0)

    def sample(angle):
        # The three clips start higher than the approved 43 cm neutral pose.
        # Blend out that correction smoothly towards each endpoint.
        t = abs(angle) / limit
        return curve(angle) + (1 - t*t*(3 - 2*t)) * (neutral - curve(0))

    return sample


def build():
    model = mj.MjModel.from_xml_path(str(ROOT / "src/mjlab_microduck/robot/qmini/robot.xml"))
    data = mj.MjData(model)
    neutral = preview("imu43_wide32")[0]
    # 4 s per excursion at 30 Hz. Select the outward half of each clip.
    loop = preview("look32_loop")
    up_clip, down_clip, left, right = (loop[1 + i*74:38 + i*74] for i in range(4))
    pan = axis_curve(np.vstack((right, left)), 0, 30, neutral)
    up = axis_curve(up_clip, 1, 25, neutral)
    down = axis_curve(down_clip, 1, 25, neutral)
    ankles = [model.body("ankle_pitch_" + s).id for s in "lr"]
    soles = []
    for side in "lr":
        geom = model.geom("foot_collision_" + side).id
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        soles.append((geom, model.mesh_vert[start:start + model.mesh_vertnum[mesh]]))

    def ground():
        return np.array([(vertices @ data.geom_xmat[g].reshape(3, 3)[2]).min()
                         + data.geom_xpos[g, 2] for g, vertices in soles])

    data.qpos[:] = neutral
    mj.mj_forward(model, data)
    xy = data.xpos[ankles, :2].copy()
    lo, hi = model.jnt_range[1:].T
    rows = []
    for yaw in range(-30, 31, 5):
        for pitch in range(-25, 26, 5):
            seed = pan(yaw) + (up if pitch >= 0 else down)(pitch) - neutral
            data.qpos[3:7] = np.roll(Rotation.from_euler("ZY", [yaw, -pitch], degrees=True).as_quat(), 1)

            def residual(x):
                data.qpos[:3], data.qpos[7:] = x[:3], x[3:]
                mj.mj_fwdPosition(model, data)
                feet = Rotation.from_matrix(data.xmat[ankles].reshape(2, 3, 3)).as_euler("ZYX")
                feet[:, 0] -= np.radians(0.48 * yaw)
                return np.r_[(data.xpos[ankles, :2] - xy).ravel(), ground(),
                             .14 * feet[:, :2].ravel(), .04 * (x[:3] - seed[:3]),
                             .001 * (x[3:] - seed[7:])]

            if yaw == 0 or pitch == 0:
                data.qpos[:] = seed
            else:
                bounds = (np.r_[-.1, -.1, .36, lo + .01], np.r_[.1, .1, .48, hi - .01])
                initial = np.clip(np.r_[seed[:3], seed[7:]], *bounds)
                sol = least_squares(residual, initial, bounds=bounds, max_nfev=80)
                if not sol.success:
                    raise ValueError((yaw, pitch, sol.message))
                residual(sol.x)
            mj.mj_fwdPosition(model, data)
            q = data.qpos[7:]
            if (np.any(q < lo) or np.any(q > hi) or np.abs(ground()).max() > .002
                    or np.abs(data.xpos[ankles, :2] - xy).max() > .002):
                raise ValueError((yaw, pitch, ground(), q))
            rows.append([yaw, pitch, *q, data.body("imu_in_torso").xpos[2]])
    return np.array(rows)


if __name__ == "__main__":
    path = Path(__file__).with_name("qmini_look_references.csv")
    np.savetxt(path, build(), delimiter=",", fmt="%.10f",
               header="yaw_deg,pitch_up_deg,hip_yaw_l,hip_roll_l,hip_pitch_l,knee_l,ankle_l,"
                      "hip_yaw_r,hip_roll_r,hip_pitch_r,knee_r,ankle_r,imu_height_m")
