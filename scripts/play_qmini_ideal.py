"""Loop prescribed QMini poses in MuJoCo without integrating dynamics."""

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]


def default_motion():
    poses = np.loadtxt(ROOT / "previews/qmini_angles.csv", delimiter=",")
    curves = [CubicSpline(np.linspace(-1, 1, 21), block) for block in np.split(poses, 3)]

    def sample(t):
        index, phase = divmod(t, 6.)
        segment, elapsed = divmod(phase, 1.5)
        u = min(elapsed / 1.08, 1.)
        blend = u**3 * (10 - 15*u + 6*u*u)
        a, b = (0, 1, 0, -1, 0)[int(segment):int(segment)+2]
        return curves[int(index) % 3](a + (b-a)*blend)

    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", type=Path, help="CSV rows of seconds followed by QMini qpos")
    parser.add_argument("--check", action="store_true", help="Validate without opening the viewer")
    parser.add_argument("--hold", action="store_true", help="Hold the final pose instead of looping")
    args = parser.parse_args()
    spec = mujoco.MjSpec.from_file(str(ROOT / "src/mjlab_microduck/robot/qmini/robot.xml"))
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.1],
                            rgba=[0.32, 0.43, 0.51, 1])
    model = spec.compile()
    data = mujoco.MjData(model)
    if args.motion:
        frames = np.loadtxt(args.motion, delimiter=",", ndmin=2)
        times, poses = frames[:, 0], frames[:, 1:]
        if (len(times) < 2 or times[0] != 0 or np.any(np.diff(times) <= 0)
                or poses.shape[1] != model.nq or not np.isfinite(frames).all()):
            parser.error("Expected increasing seconds from 0 and 17 finite qpos values per row")
        lo, hi = model.jnt_range[1:].T
        if np.any(poses[:, 7:] < lo) or np.any(poses[:, 7:] > hi):
            parser.error("Joint angle outside QMini limits")
        if not np.allclose(np.linalg.norm(poses[:, 3:7], axis=1), 1., atol=1e-5):
            parser.error("Root orientations must be unit quaternions (w,x,y,z)")
        for prev, curr in zip(poses, poses[1:]):
            if prev[3:7] @ curr[3:7] < 0:
                curr[3:7] *= -1
        from scipy.interpolate import PchipInterpolator
        sample = PchipInterpolator(times, poses)
        duration = times[-1]
    else:
        sample = default_motion()
        duration = 18.
    data.qpos[:] = sample(0.)
    if args.check:
        for t in np.linspace(0., duration, max(2, int(duration * 60) + 1)):
            data.qpos[:] = sample(t)
            mujoco.mj_normalizeQuat(model, data.qpos)
            mujoco.mj_kinematics(model, data)
            if not np.isfinite(data.xpos).all():
                raise ValueError(f"Invalid pose at {t}")
        print(f"Checked {duration:g} seconds of QMini poses")
        return
    mujoco.mj_kinematics(model, data)
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as view:
        with view.lock():
            view.cam.lookat[:] = [0, 0, 0.28]
            view.cam.distance = 1.12
            view.cam.azimuth = 180
            view.cam.elevation = -15
            view.opt.geomgroup[3] = 0
            view.opt.sitegroup[:] = 0
        start = time.monotonic()
        while view.is_running():
            now = time.monotonic()
            with view.lock():
                data.qpos[:] = sample(min(now - start, duration) if args.hold else (now - start) % duration)
                mujoco.mj_normalizeQuat(model, data.qpos)
                mujoco.mj_kinematics(model, data)
                mujoco.mj_fwdPosition(model, data)
            view.sync()
            time.sleep(max(0., 1/60 - (time.monotonic() - now)))


if __name__ == "__main__":
    main()
