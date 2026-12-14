"""Coded (non-learned) kitting baseline: overhead RGB-D perception -> IK -> scripted pick and place.

In the spirit of Code as Policies / CoPa: a hand-written program over perception primitives. At test time it sees
only what a real cell would have: the observation (joint state + camera images), the overhead depth channel
(`camera.DepthSensor`), the nominal camera calibration and the station's layout config. No sim object poses.

Feedback signals, all available on hardware:
* overhead RGB-D: where the parts are, which slots are filled, where the tray is;
* gripper joint position: closed-on-a-part vs closed-on-nothing (missed grasp / drop detection);
* arm joint positions: forward kinematics for the TCP, settling checks.
"""
from __future__ import annotations

import numpy as np

from env import scene as S
from env.kinematics import IKSolver, topdown_rotation
from env.kitting_env import CONTROL_HZ, HOME_QPOS
from expert.scripted_expert import (CARRY_Z, FIXED_FACE, GRIP_CLOSED, GRIP_DEPTH, GRIP_OPEN, GRIP_RELEASE,
                                    HOVER_Z, PAD_BELOW_TCP, SETTLE_TOL, SPEED_FAST, SPEED_SLOW)

from .camera import ArmRenderer, Calibration, DepthSensor, self_calibrate
from .perception import Perception

DT = 1.0 / CONTROL_HZ
HOLD_THRESH = -0.10      # gripper joint (rad) above this while commanded closed = something is in the hand
MAX_ATTEMPTS = 4         # per part type, then give up on it
HOME_TOL = 0.05          # rad: arm counts as "at home" (clear view of the table)


def _wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


class CodedPolicy:
    """Policy interface (docs/STATUS.md): reset(seed=None), act(obs, info=None) -> float32[6]. Ignores info."""

    def __init__(self, env=None, depth_sensor=None, self_calib: bool = True, verbose: int = 0):
        self.model = S.build_model()            # nominal model: kinematics + factory calibration only
        self.ik = IKSolver(self.model)
        self.lo = self.model.actuator_ctrlrange[:, 0].astype(np.float32)
        self.hi = self.model.actuator_ctrlrange[:, 1].astype(np.float32)
        self._env = env
        self._depth = depth_sensor
        self.self_calib = self_calib
        self.nominal_calib = None
        self.arm_renderer = None
        self.calib = None
        self.perception = None
        self.verbose = verbose
        self.reset()

    # ------------------------------------------------------------------ public API
    def reset(self, seed: int | None = None):
        self.plan: list[dict] = []
        self.q_cmd = None
        self.grip_cmd = None
        self.q_prev = None
        self.qvel = np.zeros(6)
        self.tray_center = None
        self.attempts: dict[str, int] = {}
        self.active = None          # dict describing the part being handled
        self.done = False
        self.scene = None
        self.calibrated = False
        self.calib_diag = None
        self.log: list[str] = []

    def on_respawn(self):
        """Long run: new parts appeared; forget the 'all done' state (the tray stays where it is)."""
        self.plan = []
        self.attempts = {}
        self.active = None
        self.done = False

    def act(self, obs, info=None) -> np.ndarray:   # info is privileged and deliberately unused
        q = np.asarray(obs["state"], float)
        if self.q_prev is not None:
            self.qvel = (q - self.q_prev) / DT
        self.q_prev = q
        self.q = q
        if self.q_cmd is None:
            self.calib, self.perception = None, None
            self.q_cmd = q[:5].copy()
            self.grip_cmd = float(q[5])
        if self.nominal_calib is None:
            H, W = obs["overhead"].shape[:2]
            self.nominal_calib = Calibration(self.model, "overhead", (H, W))
            if self.self_calib:
                self.arm_renderer = ArmRenderer(self.model, (H, W))
            if self._depth is None and self._env is not None:
                self._depth = DepthSensor(self._env, "overhead", (H, W))
        self._monitor()
        if not self.plan:
            self._make_plan(obs)
        a = self._follow_plan()
        return np.clip(a, self.lo, self.hi).astype(np.float32)

    # ------------------------------------------------------------------ sensing
    def _sense(self, obs):
        depth = obs.get("overhead_depth")
        if depth is None:
            depth = self._depth.read()
        if self.calib is None:
            # once per episode, on the first frame (arm at home, in view): correct a bumped camera
            self.calib = self.nominal_calib
            if self.self_calib:
                self.calib, self.calib_diag = self_calibrate(self.nominal_calib, depth,
                                                             self.arm_renderer.depth(self.q))
                d = self.calib_diag
                self._say(f"self-calibration: tilt {d['tilt_deg']:.2f} deg, dz {d['dz'] * 1000:.1f} mm, "
                          f"dxy {np.round(np.array(d['dxy']) * 1000, 1)} mm, dyaw {d['dyaw_deg']:.2f} deg")
            self.perception = Perception(self.calib)
        self.scene = self.perception(obs["overhead"], depth, tray_center=self.tray_center)
        return self.scene

    def _tcp(self):
        return self.ik.fk(self.q[:5])

    def _holding(self) -> bool:
        return self.q[5] > HOLD_THRESH

    def _at_home(self) -> bool:
        return np.max(np.abs(self.q[:5] - HOME_QPOS[:5])) < HOME_TOL

    def _say(self, msg):
        self.log.append(msg)
        if self.verbose:
            print(msg)

    # ------------------------------------------------------------------ planning
    def _seg(self, **kw) -> dict:
        kw.setdefault("hold", 0)
        kw.setdefault("elapsed", 0)
        return kw

    def _go_home(self, hold=0):
        return [self._seg(pos=None, kind="lift_clear", grip=GRIP_OPEN, speed=SPEED_FAST),
                self._seg(joints=HOME_QPOS.copy(), speed=1.0, hold=hold)]

    def _monitor(self):
        """Missed grasp / drop: the hand is commanded closed but the gripper joint closed on nothing."""
        if not self.plan or self.active is None:
            return
        seg = self.plan[0]
        if seg.get("need_hold") and seg["elapsed"] > 3 and not self._holding():
            self._say(f"lost {self.active['type']} ({seg.get('kind', 'move')}): replanning")
            self.plan = [self._seg(kind="lift_clear", grip=GRIP_OPEN, speed=SPEED_FAST)]
            self.active = None

    def _make_plan(self, obs):
        sc = self._sense(obs)
        if self.tray_center is None:
            if sc.tray_center is not None and sc.tray_ok:
                self.tray_center = sc.tray_center
                self._say(f"tray at {np.round(self.tray_center, 4)}")
            elif not self._at_home():
                self.plan = self._go_home()
                return
            else:
                # can't see the tray from home: fall back to the calibrated nominal layout
                self.tray_center = S.TRAY_CENTER.copy()
                self._say("tray not found, using nominal layout")
        if sc.tray_center is None:
            sc.tray_center = self.tray_center

        todo, unsure = [], False
        for name, (k, pt) in ((pt.name, (k, pt)) for k, pt in enumerate(S.PART_TYPES)):
            po = sc.parts.get(name)
            if po is None:
                unsure = True          # hidden under the arm, in the hand, or gone
                continue
            if po.in_correct_slot and po.seated:
                continue
            if po.occluded:
                unsure = True
                continue
            if self.attempts.get(name, 0) >= MAX_ATTEMPTS:
                continue
            todo.append(po)

        if not todo:
            if unsure and not self._at_home():
                self.plan = self._go_home()       # look again with a clear view
                return
            if not self.done:
                self._say("nothing left to do")
            self.done = True
            self.plan = self._go_home(hold=1) if not self._at_home() else [
                self._seg(joints=HOME_QPOS.copy(), speed=1.0, hold=1)]
            return
        self.done = False
        tcp, _ = self._tcp()
        po = min(todo, key=lambda p: np.linalg.norm(p.pos[:2] - tcp[:2]))
        slot = self._free_slot(po, sc)
        if slot is None:
            self.attempts[po.type] = MAX_ATTEMPTS
            self.plan = [self._seg(joints=HOME_QPOS.copy(), speed=1.0)]
            return
        self.attempts[po.type] = self.attempts.get(po.type, 0) + 1
        self._plan_pick_place(po, slot, sc)

    def _free_slot(self, po, sc):
        taken = {p.slot for p in sc.parts.values() if p.slot is not None and p.type != po.type}
        if po.in_correct_slot and not po.seated:
            return po.slot
        for k in range(S.TRAY_ROWS * S.TRAY_COLS):
            if S.slot_type(k) == po.type_idx and k not in taken:
                return k
        return None

    def _pick_yaw(self, pos, cands, prefer=None, extra_cost=None) -> float:
        best, best_cost = cands[0], np.inf
        for c in cands:
            q, ok, _, _ = self.ik.solve(pos, topdown_rotation(c), self.q_cmd, iters=80)
            margin = min(q[4] - self.ik.lo[4], self.ik.hi[4] - q[4])
            cost = abs(q[4] - self.q_cmd[4]) + (0 if ok and margin > 0.3 else 100)
            if prefer is not None:
                cost += 0.5 * abs(_wrap(c - prefer))
            if extra_cost is not None:
                cost += extra_cost(c)
            if self.verbose > 1:
                print(f"   yaw cand {np.rad2deg(c):6.0f}: ik ok={ok} margin={margin:.2f} roll travel={abs(q[4] - self.q_cmd[4]):.2f}"
                      f" extra={extra_cost(c) if extra_cost else 0:.2f} total={cost:.2f}")
            if cost < best_cost:
                best, best_cost = c, cost
        return float(best)

    def _plan_pick_place(self, po, slot, sc):
        pt = S.PART_TYPES[po.type_idx]
        pos = po.pos
        nat = float(np.arctan2(pos[1], pos[0]) + np.pi / 2)
        base = nat if pt.geom == "cylinder" else po.yaw
        cands = [base + k * np.pi / 2 for k in range(4)]
        hw = pt.size[0]
        others = [p.pos[:2] for p in sc.parts.values() if p.type != po.type] + list(sc.obstacles)

        def clearance_cost(c):
            # Footprint of the open jaws around the grasp point, along the closing axis z: the moving pad sweeps
            # out to ~6 cm on +z, the fixed pad sits ~1-2 cm on -z. Keep every other object >= 2.5 cm clear of it.
            z = np.array([np.cos(c), np.sin(c)])
            g = pos[:2] - z * (hw + 0.002 + FIXED_FACE)
            pts = [g + z * d for d in np.linspace(0.015, 0.06, 7)] + [g - z * d for d in (0.01, 0.02)]
            dmin = min((np.linalg.norm(p - o) for p in pts for o in others), default=1.0)
            return 1000.0 * max(0.0, 0.025 - dmin)

        yaw = self._pick_yaw(np.array([pos[0], pos[1], HOVER_Z]), cands, prefer=nat, extra_cost=clearance_cost)
        R = topdown_rotation(yaw)
        zax = R[:, 2]
        hw = pt.size[0]
        grasp_xy = pos[:2] - zax[:2] * (hw + 0.002 + FIXED_FACE)
        top = po.top_z
        depth = min(GRIP_DEPTH, 0.6 * 2 * pt.half_height)
        grasp_z = max(top + PAD_BELOW_TCP - depth, PAD_BELOW_TCP + 0.003)
        T_grasp = np.array([grasp_xy[0], grasp_xy[1], grasp_z])
        # expected part centre in the TCP frame once the jaws close (pushed onto the fixed pad)
        off_local = R.T @ (pos - T_grasp)
        off_local[2] = FIXED_FACE + hw
        slot_pos = self.perception.slots(self.tray_center)[slot]
        self.active = dict(type=po.type, idx=po.type_idx, slot=slot, slot_pos=slot_pos, off_local=off_local,
                           place_yaw=None)
        self._say(f"pick {po.type} at {np.round(pos, 3)} yaw {np.rad2deg(yaw):.0f} -> slot {slot}")
        hover = np.array([grasp_xy[0], grasp_xy[1], HOVER_Z])
        self.plan = [
            self._seg(pos=hover, grip=GRIP_OPEN, speed=SPEED_FAST, yaw=yaw),
            self._seg(pos=T_grasp.copy(), grip=GRIP_OPEN, speed=SPEED_SLOW, yaw=yaw),
            self._seg(pos=T_grasp.copy(), grip=GRIP_CLOSED, speed=SPEED_SLOW, yaw=yaw, hold=12),
            self._seg(pos=np.array([grasp_xy[0], grasp_xy[1], CARRY_Z]), grip=GRIP_CLOSED, speed=SPEED_SLOW,
                      yaw=yaw, need_hold=True),
            self._seg(kind="carry", grip=GRIP_CLOSED, speed=SPEED_FAST, need_hold=True),
            self._seg(kind="lower", grip=GRIP_CLOSED, speed=SPEED_SLOW, need_hold=True, hold=3),
            self._seg(kind="release", grip=GRIP_RELEASE, hold=6),
            self._seg(kind="retreat", grip=GRIP_RELEASE, speed=SPEED_SLOW),
        ]

    def _place_target(self, z_mode: str):
        a = self.active
        slot = a["slot_pos"]
        if a["place_yaw"] is None:
            a["place_yaw"] = self._pick_yaw(np.array([slot[0], slot[1], CARRY_Z]),
                                            [k * np.pi / 2 for k in range(-2, 3)])
        yaw = a["place_yaw"]
        off_world = topdown_rotation(yaw) @ a["off_local"]
        target = np.array([slot[0], slot[1], 0.0])
        if z_mode == "carry":
            target[2] = CARRY_Z + off_world[2]
        else:
            target[2] = slot[2] + S.PART_TYPES[a["idx"]].half_height + 0.003
        return target - off_world, yaw

    # ------------------------------------------------------------------ execution
    def _follow_plan(self) -> np.ndarray:
        seg = self.plan[0]
        seg["elapsed"] += 1
        kind = seg.get("kind", "move")
        if "joints" in seg:
            target_q = seg["joints"][:5]
            step = seg["speed"] * DT
            dq = target_q - self.q_cmd
            n = np.max(np.abs(dq))
            self.q_cmd = target_q.copy() if n <= step else self.q_cmd + dq * (step / n)
            self.grip_cmd = self._approach(self.grip_cmd, seg["joints"][5], 0.08)
            reached = n <= step and np.max(np.abs(self.qvel[:5])) < 0.1
            return self._finish(seg, reached)
        if kind == "release":
            self.grip_cmd = self._approach(self.grip_cmd, seg["grip"], 0.12)
            return self._finish(seg, abs(self.grip_cmd - seg["grip"]) < 1e-6)
        if seg["elapsed"] == 1:
            cur_p, cur_R = self.ik.fk(self.q_cmd)
            cur_yaw = float(np.arctan2(cur_R[1, 2], cur_R[0, 2]))
            if kind == "carry":
                seg["pos"], seg["yaw"] = self._place_target("carry")
            elif kind in ("retreat", "lift_clear"):
                z = HOVER_Z if kind == "retreat" else max(HOVER_Z, cur_p[2])
                seg["pos"], seg["yaw"] = np.array([cur_p[0], cur_p[1], z]), cur_yaw
        if kind == "lower":
            seg["pos"], seg["yaw"] = self._place_target("lower")
        q_new, reached = self._servo_towards(seg["pos"], seg["yaw"], seg.get("speed", SPEED_SLOW))
        self.q_cmd = q_new
        self.grip_cmd = self._approach(self.grip_cmd, seg["grip"], 0.12)
        reached = reached and abs(self.grip_cmd - seg["grip"]) < 1e-6
        return self._finish(seg, reached)

    def _finish(self, seg, reached) -> np.ndarray:
        if reached:
            seg["hold"] -= 1
            if seg["hold"] < 0:
                self.plan.pop(0)
                if not self.plan:
                    self.active = None
        if seg["elapsed"] > 300:   # 10 s stuck on one segment: replan from a fresh look
            self._say("segment timeout: replanning")
            self.plan = []
            self.active = None
        return np.concatenate([self.q_cmd, [self.grip_cmd]]).astype(np.float32)

    @staticmethod
    def _approach(x, target, step):
        return target if abs(target - x) <= step else x + np.sign(target - x) * step

    def _servo_towards(self, target, yaw, speed):
        cur_p, cur_R = self.ik.fk(self.q_cmd)
        d = target - cur_p
        dist = np.linalg.norm(d)
        step = speed * DT
        reached_p = dist <= max(step, 1e-4)
        p_next = target if reached_p else cur_p + d * (step / dist)
        cur_yaw = float(np.arctan2(cur_R[1, 2], cur_R[0, 2]))
        dyaw = _wrap(yaw - cur_yaw)
        max_dyaw = 2.5 * DT
        reached_y = abs(dyaw) <= max_dyaw
        y_next = yaw if reached_y else cur_yaw + np.sign(dyaw) * max_dyaw
        q, _, _, _ = self.ik.solve(p_next, topdown_rotation(y_next), self.q_cmd, iters=60)
        meas_p, _ = self._tcp()
        settled = np.linalg.norm(meas_p - target) < SETTLE_TOL or np.max(np.abs(self.qvel[:5])) < 0.05
        return q, reached_p and reached_y and settled
