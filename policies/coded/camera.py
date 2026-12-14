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
