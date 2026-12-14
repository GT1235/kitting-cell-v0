"""A tiny kinematic stand-in for env/, used only to test the eval harness.

It is NOT a physics sim and its numbers mean nothing about the real task. It
follows eval/contract.py exactly so the harness can be built and tested before
env/ lands, and it has realistic-looking failure modes (missed grasps, drops,
wrong slot, misalignment, collisions, unreachable parts) so every branch of the
failure taxonomy gets exercised.

Action: [x, y, z, grip] absolute gripper target in metres, grip > 0.5 = closed.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .contract import CONDITIONS, CONTROL_HZ
from .splits import all_conditions

DT = 1.0 / CONTROL_HZ
TABLE_X, TABLE_Y = (-0.30, 0.30), (-0.20, 0.20)
PART_TYPES = ("red_cube", "blue_cylinder", "green_block")
COLORS = {"red_cube": (220, 40, 40), "blue_cylinder": (40, 80, 230),
          "green_block": (40, 180, 60), "distractor": (230, 200, 30)}
SLOT_TYPES = ("red_cube", "red_cube", "blue_cylinder", "blue_cylinder", "green_block", "green_block")
TRAY_CENTER = np.array([0.15, 0.0])
SLOT_PITCH = 0.05
REACH = 0.27          # parts beyond |x| or radius this far out cannot be grasped
MAX_SPEED = 0.30      # m/s gripper speed
SLOT_RADIUS = 0.020   # release closer than this to a slot centre lands in it
SEAT_TOL = 0.008      # and closer than this is seated
GRASP_TOL = 0.012
DROP_PER_STEP = 4e-4
PX_PER_M = 400


def slot_offsets() -> np.ndarray:
    return np.array([[(c - 1) * SLOT_PITCH, (r - 0.5) * SLOT_PITCH] for r in range(2) for c in range(3)])


class StubKittingEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": CONTROL_HZ}

    def __init__(self, condition: str = "nominal", render_mode: str | None = "rgb_array",
                 max_sim_seconds: float = 60.0, images_in_obs: bool = False):
        # Held-out stress conditions (eval/splits.py) run as nominal here: the stub only tests plumbing.
        assert condition in CONDITIONS or condition in all_conditions(), condition
        self.condition = condition
        self.render_mode = render_mode
        self.images_in_obs = images_in_obs
        self.max_steps = int(max_sim_seconds * CONTROL_HZ)
        self.action_space = spaces.Box(np.array([-0.3, -0.2, 0.0, 0.0], np.float32),
                                       np.array([0.3, 0.2, 0.15, 1.0], np.float32))
        self.observation_space = spaces.Dict({"state": spaces.Box(-1, 1, (4,), np.float32)})
        self.rng = np.random.default_rng(0)
        self._next_id = 0

    # ---- scene ---------------------------------------------------------
    def _spawn_parts(self):
        lo, hi = ((-0.25, -0.15), (-0.05, 0.15))
        if self.condition == "new_positions":
            lo, hi = ((-0.29, -0.19), (0.0, 0.19))
        types = list(PART_TYPES) + (["distractor"] if self.condition == "distractor" else [])
        pts = []
        while len(pts) < len(types):
            p = self.rng.uniform(lo, hi)
            if all(np.linalg.norm(p - q) > 0.045 for q in pts):
                pts.append(p)
        self.parts = []
        for t, p in zip(types, pts):
            self.parts.append(dict(id=self._next_id, type=t, xy=p.copy(), z=0.0, held=False,
                                   slot=None, seated=False, on_table=True))
            self._next_id += 1

    def respawn_parts(self):
        """Long run: clear the tray and put a fresh set of parts in the source area."""
        self._spawn_parts()
        self.held = None
        return self._info(False)

    def slot_centers(self) -> np.ndarray:
        return self.tray_center + slot_offsets()

    # ---- gym API -------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.rng = np.random.default_rng(seed)
        self._next_id = 0
        self.t = 0
        self.tray_center = TRAY_CENTER.copy()
        if self.condition == "tray_offset":
            self.tray_center += self.rng.uniform(-0.03, 0.03, 2)
        self.light = self.rng.uniform(0.6, 1.3) if self.condition == "lighting_camera" else 1.0
        self.cam_shift = self.rng.integers(-6, 7, 2) if self.condition == "lighting_camera" else np.zeros(2, int)
        self.grip_pos = np.array([0.0, 0.0, 0.10])
        self.grip_closed = False
        self.held = None
        self.collision = False
        self._spawn_parts()
        return self._obs(), self._info(False)

    def step(self, action):
        a = np.asarray(action, dtype=float)
        target = np.clip(a[:3], self.action_space.low[:3], self.action_space.high[:3])
        d = target - self.grip_pos
        n = np.linalg.norm(d)
        step = MAX_SPEED * DT
        self.grip_pos = target if n <= step else self.grip_pos + d / n * step
        close = a[3] > 0.5
        grasp_attempted = close and not self.grip_closed
        if grasp_attempted and self.held is None:
            self._try_grasp()
        if not close and self.grip_closed and self.held is not None:
            self._release(self.held)
        self.grip_closed = close
        if self.held is not None:
            p = self.held
            p["xy"] = self.grip_pos[:2].copy()
            p["z"] = max(0.0, self.grip_pos[2] - 0.015)
            if self.rng.random() < DROP_PER_STEP:
                self._release(p)
        # Hitting the table, or sweeping low through a part that is not held.
        self.collision = bool(self.grip_pos[2] < 0.004 or any(
            q is not self.held and q["on_table"] and self.grip_pos[2] < 0.012
            and np.linalg.norm(q["xy"] - self.grip_pos[:2]) < 0.008 and not close for q in self.parts))
        self.t += 1
        info = self._info(grasp_attempted)
        targets = [p for p in self.parts if p["type"] != "distractor"]
        done = (all(p["slot"] is not None and SLOT_TYPES[p["slot"]] == p["type"] and p["seated"]
                    for p in targets) and self.held is None)
        truncated = self.t >= self.max_steps
        return self._obs(), float(done), done, truncated, info

    def _try_grasp(self):
        best, dist = None, 1e9
        for p in self.parts:
            if not p["on_table"] or p["slot"] is not None:
                continue
            e = np.linalg.norm(p["xy"] - self.grip_pos[:2])
            if e < dist:
                best, dist = p, e
        if best is None or self.grip_pos[2] > 0.03 or np.hypot(*best["xy"]) > REACH + 0.05 \
                or abs(best["xy"][0]) > REACH:
            return
        if dist < GRASP_TOL and self.rng.random() < 0.97 - 20 * dist:
            best["held"] = True
            self.held = best

    def _release(self, p):
        p["held"] = False
        self.held = None
        xy = p["xy"]
        p["z"] = 0.0
        if not (TABLE_X[0] < xy[0] < TABLE_X[1] and TABLE_Y[0] < xy[1] < TABLE_Y[1]):
            p["on_table"] = False
            return
        dists = np.linalg.norm(self.slot_centers() - xy, axis=1)
        i = int(np.argmin(dists))
        occupied = any(q is not p and q["slot"] == i for q in self.parts)
        if dists[i] < SLOT_RADIUS and not occupied:
            p["slot"], p["seated"] = i, bool(dists[i] < SEAT_TOL)
            p["xy"] = self.slot_centers()[i] + (xy - self.slot_centers()[i]) * 0.5
        else:
            p["slot"], p["seated"] = None, False
            if self.rng.random() < 0.3:  # tumbles a little when dropped mid-air
                p["xy"] = xy + self.rng.normal(0, 0.01, 2)

    def _info(self, grasp_attempted: bool) -> dict:
        return dict(
            sim_time=self.t * DT,
            parts=[dict(id=p["id"], type=p["type"], pos=(float(p["xy"][0]), float(p["xy"][1]), float(p["z"])),
                        held=p["held"], slot=p["slot"],
                        correct_slot=p["slot"] is not None and SLOT_TYPES[p["slot"]] == p["type"],
                        seated=p["seated"], on_table=p["on_table"],
                        is_distractor=p["type"] == "distractor") for p in self.parts],
            collision=self.collision,
            grasp_attempted=bool(grasp_attempted),
            gripper_pos=tuple(float(v) for v in self.grip_pos),
        )

    def _obs(self):
        obs = {"state": np.array([*self.grip_pos, float(self.grip_closed)], np.float32)}
        if self.images_in_obs:
            obs["overhead"] = self.render()
            obs["wrist"] = self.render_wrist()
        return obs

    # ---- rendering -----------------------------------------------------
    def _px(self, xy):
        x = int((xy[0] - TABLE_X[0]) * PX_PER_M) + int(self.cam_shift[0])
        y = int((TABLE_Y[1] - xy[1]) * PX_PER_M) + int(self.cam_shift[1])
        return x + 16, y + 16

    def render(self) -> np.ndarray:
        W = int((TABLE_X[1] - TABLE_X[0]) * PX_PER_M) + 32
        H = int((TABLE_Y[1] - TABLE_Y[0]) * PX_PER_M) + 32
        img = np.full((H, W, 3), 60, np.uint8)
        x0, y0 = self._px((TABLE_X[0], TABLE_Y[1]))
        x1, y1 = self._px((TABLE_X[1], TABLE_Y[0]))
        img[max(y0, 0):y1, max(x0, 0):x1] = (170, 150, 120)

        def box(xy, half, color):
            cx, cy = self._px(xy)
            img[max(cy - half, 0):max(cy + half, 0), max(cx - half, 0):max(cx + half, 0)] = color

        for i, c in enumerate(self.slot_centers()):
            box(c, 10, (90, 90, 100))
            box(c, 7, tuple(int(v * 0.5) for v in COLORS[SLOT_TYPES[i]]))
        for p in self.parts:
            if p["on_table"]:
                box(p["xy"], 6 if p["type"] != "green_block" else 4, COLORS[p["type"]])
        gx, gy = self._px(self.grip_pos[:2])
        col = (255, 255, 255) if not self.grip_closed else (0, 0, 0)
        img[max(gy - 1, 0):gy + 2, max(gx - 9, 0):gx + 10] = col
        img[max(gy - 9, 0):gy + 10, max(gx - 1, 0):gx + 2] = col
        return np.clip(img.astype(np.float32) * self.light, 0, 255).astype(np.uint8)

    def render_wrist(self, size: int = 96) -> np.ndarray:
        full = self.render()
        cx, cy = self._px(self.grip_pos[:2])
        half = int(24 + 120 * self.grip_pos[2])
        pad = np.pad(full, ((half, half), (half, half), (0, 0)))
        crop = pad[cy:cy + 2 * half, cx:cx + 2 * half]
        idx = np.linspace(0, crop.shape[0] - 1, size).astype(int)
        return crop[idx][:, idx]


class StubExpert:
    """Scripted pick-and-place for the stub env, reading true state plus a little
    condition-dependent 'perception' noise. Retries missed grasps and goes back
    for dropped parts, so recoveries happen."""

    NOISE = {"nominal": 0.003, "new_positions": 0.003, "distractor": 0.003,
             "lighting_camera": 0.0042, "tray_offset": 0.0037}

    def __init__(self, env):
        self.env = env

    def reset(self, seed=None):
        self.rng = np.random.default_rng(None if seed is None else seed + 7_919)
        self.plan = []
        self.closed = False
        self.wait = 0

    def on_respawn(self):
        self.plan = []

    def _new_plan(self):
        e = self.env.unwrapped
        sigma = self.NOISE.get(e.condition, self.NOISE["nominal"])
        todo = [p for p in e.parts if p["on_table"] and p["type"] != "distractor" and not p["held"]
                and not (p["slot"] is not None and SLOT_TYPES[p["slot"]] == p["type"])]
        if self.env.unwrapped.held is not None:
            todo = [e.held]
        if not todo:
            return [((0.0, 0.0, 0.10), 0)]
        p = min(todo, key=lambda q: np.linalg.norm(q["xy"] - e.grip_pos[:2]))
        free = [i for i, t in enumerate(SLOT_TYPES) if t == p["type"]
                and not any(q["slot"] == i for q in e.parts)]
        if not free:
            return [((0.0, 0.0, 0.10), 0)]
        if e.condition == "distractor" and self.rng.random() < 0.02:  # perception confusion
            p = next(q for q in e.parts if q["type"] == "distractor")
        sxy = e.slot_centers()[free[0]] + self.rng.normal(0, sigma, 2)
        plan = []
        if not p["held"]:
            pxy = p["xy"] + self.rng.normal(0, sigma, 2)
            plan += [((*pxy, 0.08), 0), ((*pxy, 0.015), 0), ((*pxy, 0.015), 1, 6), ((*pxy, 0.08), 1)]
        plan += [((*sxy, 0.08), 1), ((*sxy, 0.03), 1), ((*sxy, 0.03), 0, 6), ((*sxy, 0.08), 0)]
        return plan

    def act(self, obs, info=None):
        e = self.env.unwrapped
        if not self.plan:
            self.plan = self._new_plan()
        wp = self.plan[0]
        target, grip = np.array(wp[0]), wp[1]
        reached = np.linalg.norm(target - e.grip_pos) < 1e-4
        if reached:
            self.wait += 1
            if self.wait >= (wp[2] if len(wp) > 2 else 1):
                self.plan.pop(0)
                self.wait = 0
                # after lifting with the gripper closed, replan if nothing is in hand
                if grip == 1 and target[2] >= 0.08 and e.held is None:
                    self.plan = []
                # after dropping off, replan from the new state
                if not self.plan or (grip == 0 and target[2] >= 0.08 and len(self.plan) == 0):
                    self.plan = []
        return np.array([*target, float(grip)], np.float32)
