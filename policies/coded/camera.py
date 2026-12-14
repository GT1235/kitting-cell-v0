"""Overhead RGB-D camera model for the coded baseline.

Two separate things live here, on purpose:

* `Calibration`: the camera's intrinsics and extrinsics as a station integrator would measure them once, at
  install time. They come from the *nominal* scene definition (`env.scene.build_model()`), never from the live
  env, so under the `lighting_camera` condition the policy keeps using the nominal calibration while the real
  camera has been bumped, exactly like a miscalibrated camera on a real cell.
* `DepthSensor`: the simulated depth channel of the overhead RGB-D camera. The env's observation only carries
  RGB, so this renders depth from the live scene through the *actual* (possibly jittered) camera, the same way a
  physical RGB-D sensor would measure it. It returns only a depth image; it never hands the policy object poses.
  If the env starts putting depth in the observation (`obs["overhead_depth"]`), the policy uses that instead.
"""
from __future__ import annotations

import mujoco
import numpy as np


class Calibration:
    """Pinhole model of the overhead camera. Pixel (u right, v down) <-> world point."""

    def __init__(self, model: mujoco.MjModel, cam: str = "overhead", image_size=(240, 320)):
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        cid = model.camera(cam).id
        self.H, self.W = image_size
        self.f = 0.5 * self.H / np.tan(np.deg2rad(model.cam_fovy[cid]) / 2)
        self.cx, self.cy = (self.W - 1) / 2, (self.H - 1) / 2
        self.pos = data.cam_xpos[cid].copy()
        self.R = data.cam_xmat[cid].reshape(3, 3).copy()   # columns: camera x (right), y (up), z (backwards)

    def deproject(self, u, v, depth) -> np.ndarray:
        """u, v, depth: arrays of equal shape (depth = distance along the optical axis, m) -> (..., 3) world."""
        u, v, depth = (np.asarray(a, float) for a in (u, v, depth))
        pc = np.stack([(u - self.cx) / self.f * depth, -(v - self.cy) / self.f * depth, -depth], axis=-1)
        return pc @ self.R.T + self.pos

    def project(self, pw) -> np.ndarray:
        """(..., 3) world -> (..., 2) pixel (u, v)."""
        pc = (np.asarray(pw, float) - self.pos) @ self.R
        d = -pc[..., 2]
        return np.stack([pc[..., 0] / d * self.f + self.cx, -pc[..., 1] / d * self.f + self.cy], axis=-1)

    def with_pose(self, R: np.ndarray, pos: np.ndarray) -> "Calibration":
        c = Calibration.__new__(Calibration)
        c.__dict__.update(self.__dict__)
        c.R, c.pos = np.asarray(R, float).copy(), np.asarray(pos, float).copy()
        return c

    def point_cloud(self, depth: np.ndarray) -> np.ndarray:
        """(H, W) depth -> (H, W, 3) world points."""
        v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
        return self.deproject(u, v, depth)


class DepthSensor:
    """Simulated depth channel of the overhead camera (see module docstring)."""

    def __init__(self, env, cam: str = "overhead", image_size=(240, 320)):
        self.env = env.unwrapped
        self.cam = cam
        self.H, self.W = image_size
        self._r = None

    def read(self) -> np.ndarray:
        if self._r is None:
            self._r = mujoco.Renderer(self.env.model, self.H, self.W)
            self._r.enable_depth_rendering()
        self._r.update_scene(self.env.data, camera=self.cam)
        return self._r.render().copy()

    def close(self):
        if self._r is not None:
            self._r.close()
            self._r = None


# ---------------------------------------------------------------------------------------------- self-calibration
ARM_Z = 0.045


def _rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector a to unit vector b."""
    v = np.cross(a, b)
    c = float(a @ b)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def fit_table_plane(calib: Calibration, depth: np.ndarray):
    """Robust plane fit z = a x + b y + c to the table, in the calibration's world frame."""
    P = calib.point_cloud(depth).reshape(-1, 3)
    m = np.abs(P[:, 2]) < 0.04
    for thr in (0.01, 0.004, 0.0015):
        A = np.column_stack([P[m, 0], P[m, 1], np.ones(m.sum())])
        coef, *_ = np.linalg.lstsq(A, P[m, 2], rcond=None)
        r = P[:, 2] - (P[:, 0] * coef[0] + P[:, 1] * coef[1] + coef[2])
        m = np.abs(r) < thr
    return coef, int(m.sum())


class ArmRenderer:
    """Renders the depth the overhead camera *should* see of the arm at a given joint state, using only the
    nominal model and nominal camera (the robot's CAD model + proprioception)."""

    def __init__(self, model: mujoco.MjModel, image_size, cam: str = "overhead"):
        self.model = model
        self.data = mujoco.MjData(model)
        self.cam = cam
        self.r = mujoco.Renderer(model, *image_size)
        self.r.enable_depth_rendering()
        self.qadr = np.array([model.jnt_qposadr[i] for i in range(6)])

    def depth(self, q6: np.ndarray) -> np.ndarray:
        self.data.qpos[self.qadr] = q6
        mujoco.mj_forward(self.model, self.data)
        self.r.update_scene(self.data, camera=self.cam)
        return self.r.render().copy()

    def close(self):
        self.r.close()


def self_calibrate(calib: Calibration, depth: np.ndarray, expected_arm_depth: np.ndarray, iters: int = 30):
    """Correct a bumped overhead camera from one RGB-D frame taken with the arm in view.

    1. Table plane fit -> camera tilt and height (the table is the plane z = 0).
    2. 2-D ICP (x, y, yaw) of the observed arm points onto the arm points expected from the robot model at the
       measured joint state -> the remaining in-plane camera offset.
    Returns (new_calibration, diagnostics dict).
    """
    coef, n_in = fit_table_plane(calib, depth)
    n = np.array([-coef[0], -coef[1], 1.0])
    n /= np.linalg.norm(n)
    Rc = _rot_between(n, np.array([0.0, 0.0, 1.0]))
    # plane height under the camera after rotating about the camera centre
    p0 = np.array([calib.pos[0], calib.pos[1], coef[0] * calib.pos[0] + coef[1] * calib.pos[1] + coef[2]])
    dz = -(Rc @ (p0 - calib.pos) + calib.pos)[2]
    c1 = calib.with_pose(Rc @ calib.R, calib.pos + np.array([0, 0, dz]))

    obs = c1.point_cloud(depth).reshape(-1, 3)
    obs = obs[obs[:, 2] > ARM_Z]
    exp = calib.point_cloud(expected_arm_depth).reshape(-1, 3)   # rendered through the nominal camera
    exp = exp[exp[:, 2] > ARM_Z]
    diag = dict(tilt_deg=float(np.rad2deg(np.arccos(n[2]))), dz=float(dz), table_inliers=n_in,
                arm_pts=(len(obs), len(exp)), dxy=(0.0, 0.0), dyaw_deg=0.0, icp_rms=None)
    if len(obs) < 200 or len(exp) < 200:
        return c1, diag
    from scipy.spatial import cKDTree
    tree = cKDTree(exp)
    sub = obs[:: max(1, len(obs) // 3000)]
    Rz, t = np.eye(3), np.zeros(3)
    for k in range(iters):
        cur = sub @ Rz.T + t
        d, j = tree.query(cur)
        thr = 0.02 if k < 10 else 0.008
        m = d < thr
        if m.sum() < 100:
            break
        A, B = cur[m, :2], exp[j[m], :2]
        ca, cb = A.mean(0), B.mean(0)
        H = (A - ca).T @ (B - cb)
        U, _, Vt = np.linalg.svd(H)
        R2 = Vt.T @ U.T
        if np.linalg.det(R2) < 0:
            Vt[1] *= -1
            R2 = Vt.T @ U.T
        dR = np.eye(3)
        dR[:2, :2] = R2
        dt = np.zeros(3)
        dt[:2] = cb - R2 @ ca
        Rz, t = dR @ Rz, dR @ t + dt
    d, _ = tree.query(sub @ Rz.T + t)
    diag.update(dxy=(float(t[0]), float(t[1])), dyaw_deg=float(np.rad2deg(np.arctan2(Rz[1, 0], Rz[0, 0]))),
                icp_rms=float(np.sqrt(np.mean(np.minimum(d, 0.01) ** 2))))
    return c1.with_pose(Rz @ c1.R, Rz @ c1.pos + t), diag
