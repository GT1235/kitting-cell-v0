"""Damped-least-squares IK for the SO-101 TCP. Shared by the scripted expert and the coded baseline.

Uses only the kinematic model (no sim state beyond what the caller passes in), so the coded baseline can use
it without privileged information.
"""
from __future__ import annotations

import mujoco
import numpy as np

ARM_DOF = 5  # shoulder_pan .. wrist_roll; index 5 is the gripper


def topdown_rotation(yaw: float) -> np.ndarray:
    """TCP orientation for a top-down grasp: approach (x) = -z_world, closing axis (z) horizontal at `yaw`."""
    z = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    x = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


class IKSolver:
    def __init__(self, model: mujoco.MjModel, site: str = "tcp"):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
        self.qadr = np.array([model.jnt_qposadr[i] for i in range(ARM_DOF)])
        self.dadr = np.array([model.jnt_dofadr[i] for i in range(ARM_DOF)])
        self.lo = model.jnt_range[:ARM_DOF, 0].copy()
        self.hi = model.jnt_range[:ARM_DOF, 1].copy()

    def fk(self, q5: np.ndarray):
        self.data.qpos[self.qadr] = q5
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return self.data.site_xpos[self.site_id].copy(), self.data.site_xmat[self.site_id].reshape(3, 3).copy()

    def solve(self, pos, rot, q_init, iters: int = 200, tol_pos: float = 1e-3, tol_rot: float = 2e-2,
              rot_weight: float = 0.3, damping: float = 1e-3):
        """Returns (q5, ok, pos_err, rot_err). Orientation is matched in a least-squares sense (5 DoF arm)."""
        q = np.clip(np.asarray(q_init, float)[:ARM_DOF].copy(), self.lo, self.hi)
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros((3, self.model.nv))
        best = (q.copy(), np.inf, np.inf)
        for _ in range(iters):
            p, R = self.fk(q)
            ep = pos - p
            # rotation error as axis-angle of rot * R^T
            Re = rot @ R.T
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, Re.flatten())
            er = np.zeros(3)
            mujoco.mju_quat2Vel(er, quat, 1.0)
            npos, nrot = np.linalg.norm(ep), np.linalg.norm(er)
            if npos + rot_weight * nrot < best[1] + rot_weight * best[2]:
                best = (q.copy(), npos, nrot)
            if npos < tol_pos and nrot < tol_rot:
                break
            mujoco.mj_jacSite(self.model, self.data, jp, jr, self.site_id)
            J = np.vstack([jp[:, self.dadr], rot_weight * jr[:, self.dadr]])
            e = np.concatenate([ep, rot_weight * er])
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        q, npos, nrot = best
        return q, (npos < 3 * tol_pos and nrot < 0.15), npos, nrot
