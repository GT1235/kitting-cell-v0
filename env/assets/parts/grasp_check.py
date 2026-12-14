"""Can the SO-101 actually pick, carry and seat each industrial part?  (done-when check for env/assets/parts/)

    python -m env.assets.parts.grasp_check --trials 20

For every part type of the "industrial" part set, each trial spawns that part alone at a seeded random position
and yaw in the source area, then runs a minimal scripted pick-and-place that uses only the per-part grasp
metadata in env/scene.py (INDUSTRIAL_PARTS[*].grasp): top-down pinch across `close_axis` at `offset`, pads at
`pad_z`, carry at 0.25 m/s, place into the part's fitted pocket at `pocket_yaw` (modulo `sym_deg`).

Reports per part: grasped (held after the lift), carried (still held over the slot), seated (in its pocket,
correct slot, gripper open). This is a check of the parts/contacts/pockets, not of expert/ (which the sim
thread adapts to the grasp metadata); it shares nothing with expert/ except env.kinematics.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from env import make_env
from env import scene as S
from env.kinematics import IKSolver, topdown_rotation
from env.kitting_env import CONTROL_HZ, HOME_QPOS

DT = 1.0 / CONTROL_HZ
PAD_BELOW_TCP = 0.022      # pad bottoms are this far below the TCP along the approach axis
FIXED_FACE = -0.0095       # fixed pad face along the closing axis, relative to the TCP
HOVER_Z, CARRY_Z = 0.065, 0.075
GRIP_OPEN, GRIP_CLOSED, GRIP_RELEASE = 0.5, -0.17, 0.45


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class MiniPicker:
    def __init__(self, env):
        self.e = env.unwrapped
        self.ik = IKSolver(self.e.model)
        self.q = HOME_QPOS[:5].copy()
        self.g = HOME_QPOS[5]

    # -- low level
    def tcp(self):
        e = self.e
        return e.data.site_xpos[e.tcp_site].copy(), e.data.site_xmat[e.tcp_site].reshape(3, 3).copy()

    def step(self):
        _, _, _, _, info = self.e.step(np.concatenate([self.q, [self.g]]).astype(np.float32))
        return info

    def move(self, target, yaw, speed=0.25, grip=None, max_steps=400):
        """Straight-line TCP move with a bounded step per control tick; ends when the real TCP is within 4 mm."""
        info = None
        for _ in range(max_steps):
            p, R = self.ik.fk(self.q)
            d = target - p
            n = np.linalg.norm(d)
            p_next = target if n <= speed * DT else p + d * (speed * DT / n)
            cur_yaw = np.arctan2(R[1, 2], R[0, 2])
            dy = _wrap(yaw - cur_yaw)
            y_next = cur_yaw + np.clip(dy, -2.5 * DT, 2.5 * DT)
            self.q, _, _, _ = self.ik.solve(p_next, topdown_rotation(y_next), self.q, iters=60)
            if grip is not None:
                self.g = grip if abs(grip - self.g) <= 0.12 else self.g + np.sign(grip - self.g) * 0.12
            info = self.step()
            if n <= speed * DT and abs(dy) < 0.03 and np.linalg.norm(self.tcp()[0] - target) < 0.004:
                break
        return info

    def gripper(self, target, hold=10):
        info = None
        while abs(self.g - target) > 1e-6:
            self.g = target if abs(target - self.g) <= 0.12 else self.g + np.sign(target - self.g) * 0.12
            info = self.step()
        for _ in range(hold):
            info = self.step()
        return info

    def reachable_yaw(self, pos, cands):
        best, cost = None, np.inf
        for c in cands:
            q, ok, _, _ = self.ik.solve(pos, topdown_rotation(c), self.q, iters=80)
            margin = min(q[4] - self.ik.lo[4], self.ik.hi[4] - q[4])
            k = abs(q[4] - self.q[4]) + (0 if ok and margin > 0.3 else 100)
            if k < cost:
                best, cost = c, k
        return float(best)


def yaw_candidates(base, sym_deg):
    if sym_deg == 0:
        return [base + k * np.pi / 6 for k in range(12)]
    return [base + k * np.radians(sym_deg) for k in range(int(round(360 / sym_deg)))]


def run_trial(env, part: int, seed: int) -> dict:
    e = env.unwrapped
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    pt = e.part_types[part]
    gr = pt.grasp
    # only this part on the table, at a random pose in the source area
    for j in range(len(e.part_names)):
        e._set_part_pose(j, S.PARK_POS + np.array([0.1 * j, 0, 0]))
    xy = S.SOURCE_CENTER + rng.uniform(-1, 1, 2) * S.SOURCE_HALF
    e._set_part_pose(part, [xy[0], xy[1], S.TABLE_TOP_Z + pt.size[-1 if pt.geom == "box" else 1] + 0.0005],
                     yaw=rng.uniform(-np.pi, np.pi))
    import mujoco
    mujoco.mj_forward(e.model, e.data)
    pk = MiniPicker(env)
    for _ in range(15):
        pk.step()
    body = e.part_body[part]
    pos, R = e.data.xpos[body].copy(), e.data.xmat[body].reshape(3, 3)
    rest_z = pos[2]
    part_yaw = np.arctan2(R[1, 0], R[0, 0])
    centre = pos[:2] + R[:2, :2] @ np.array(gr["offset"])
    if gr["close_axis"] == "any":
        base = np.arctan2(centre[1], centre[0]) + np.pi / 2
    else:
        ax = R[:, 0] if gr["close_axis"] == "x" else R[:, 1]
        base = np.arctan2(ax[1], ax[0])
    yaw = pk.reachable_yaw(np.array([centre[0], centre[1], HOVER_Z]), yaw_candidates(base, gr["sym_deg"]))
    z = np.array([np.cos(yaw), np.sin(yaw)])
    gxy = centre - z * (gr["width"] / 2 + 0.002 + FIXED_FACE)
    gz = S.TABLE_TOP_Z + gr["pad_z"] + PAD_BELOW_TCP
    name = e.part_names[part]

    pk.move(np.array([*gxy, HOVER_Z]), yaw, grip=GRIP_OPEN)
    pk.move(np.array([*gxy, gz]), yaw, speed=0.08, grip=GRIP_OPEN)
    pk.gripper(GRIP_CLOSED, hold=12)
    info = pk.move(np.array([*gxy, CARRY_Z]), yaw, speed=0.08)
    grasped = info["gripper_holding"] == name
    res = {"part": pt.name, "seed": seed, "grasped": grasped, "carried": False, "seated": False}
    if not grasped or pt.pocket is None:
        res["carried"] = grasped
        return res

    # in-hand pose
    tp, tR = pk.tcp()
    pp, pR = e.data.xpos[body].copy(), e.data.xmat[body].reshape(3, 3)
    off_local = tR.T @ (pp - tp)
    d_yaw = _wrap(np.arctan2(pR[1, 0], pR[0, 0]) - np.arctan2(tR[1, 2], tR[0, 2]))
    slot_idx = part                                   # row 0, column = part type
    slot = e.slot_positions[slot_idx]
    want = yaw_candidates(gr["pocket_yaw"], gr["sym_deg"])     # round parts (sym 0): any yaw fits the pocket
    place_yaw = pk.reachable_yaw(np.array([slot[0], slot[1], CARRY_Z]), [w - d_yaw for w in want])

    def tcp_for(part_target):
        return part_target - topdown_rotation(place_yaw) @ off_local

    pk.move(tcp_for(np.array([slot[0], slot[1], CARRY_Z + 0.0])), place_yaw, speed=0.25)
    info = pk.step()
    res["carried"] = info["gripper_holding"] == name
    if not res["carried"]:
        return res
    pk.move(tcp_for(np.array([slot[0], slot[1], slot[2] + rest_z + 0.001])), place_yaw, speed=0.06)
    pk.gripper(GRIP_RELEASE, hold=8)
    t = pk.tcp()[0]
    pk.move(np.array([t[0], t[1], HOVER_Z]), place_yaw, speed=0.08)
    for _ in range(30):
        info = pk.step()
    p = info["parts"][part]
    res["seated"] = bool(p["correct_slot"] and p["seated"] and not p["held"])
    res["slot_err_mm"] = float(np.linalg.norm(p["pos"][:2] - slot[:2]) * 1e3)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=500)
    ap.add_argument("--parts", default="all", help="comma-separated part indices (3 = distractor, grasp only)")
    args = ap.parse_args()
    env = make_env("nominal", part_set="industrial", render_cameras=False)
    e = env.unwrapped
    idx = range(len(e.part_names)) if args.parts == "all" else [int(x) for x in args.parts.split(",")]
    ok_all = True
    for i in idx:
        t0 = time.time()
        rs = [run_trial(env, i, args.seed0 + k) for k in range(args.trials)]
        g = sum(r["grasped"] for r in rs)
        c = sum(r["carried"] for r in rs)
        s = sum(r["seated"] for r in rs)
        has_pocket = e.part_types[i].pocket is not None
        fails = [r["seed"] for r in rs if not (r["seated"] if has_pocket else r["carried"])]
        print(f"{e.part_types[i].name:18s} grasped {g}/{len(rs)}  carried {c}/{len(rs)}  "
              + (f"seated {s}/{len(rs)}" if has_pocket else "(distractor: no pocket)")
              + f"  failed seeds {fails}  ({time.time() - t0:.0f}s)", flush=True)
        ok_all &= (s if has_pocket else c) >= 0.9 * len(rs)
    print("PASS" if ok_all else "FAIL (< 90% for some part)")


if __name__ == "__main__":
    main()
