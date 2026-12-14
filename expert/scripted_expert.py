"""Scripted IK + waypoint expert. Reads true sim state (privileged); used as the upper bound, as the demo
generator, and as the DAgger relabeler.

Per part: hover above -> descend -> close -> lift -> carry at safe height -> lower into slot -> open -> retreat.
Closed-loop on sim state: if the grasp misses or the part drops, it replans from wherever the part is now.
"""
from __future__ import annotations

import numpy as np

from env import scene as S
from env.kinematics import IKSolver, topdown_rotation
from env.kitting_env import CONTROL_HZ, HOME_QPOS

DT = 1.0 / CONTROL_HZ
HOVER_Z = 0.065         # TCP height for approach / retreat
CARRY_Z = 0.075        # TCP height while carrying
PAD_BELOW_TCP = 0.022   # finger pads extend this far past the TCP along the approach axis
GRIP_DEPTH = 0.014      # how much of the part (from its top) the pads cover; keeps pads above tray walls
FIXED_FACE = -0.0095    # fixed-jaw pad face, along the TCP closing axis, relative to the TCP
GRIP_OPEN = 0.5
GRIP_RELEASE = 0.45
GRIP_CLOSED = -0.17
SPEED_FAST = 0.25       # m/s
MAX_ATTEMPTS = 5        # picks per part before the expert gives up on it
SETTLE_TOL = 0.006      # m; actual TCP must be this close to a waypoint before moving on
SPEED_SLOW = 0.08       # m/s near the part / slot


def _wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


class ScriptedExpert:
    """Policy interface: reset(seed=None), act(obs, info=None) -> float32[6].

    noise: std (m) of waypoint noise; action_noise: std (rad) of joint noise added to the *executed* action
    (the clean action is available as `self.last_clean_action` for DART-style data collection).
    recovery_prob: chance per grasp of a deliberate off-nominal event (offset grasp or mid-carry drop) so the
    demos contain recoveries.
    """

    def __init__(self, env, noise: float = 0.0, action_noise: float = 0.0, recovery_prob: float = 0.0,
                 seed: int | None = None):
        self.env = env.unwrapped
        self.ik = IKSolver(self.env.model)
        self.noise = noise
        self.action_noise = action_noise
        self.recovery_prob = recovery_prob
        self.rng = np.random.default_rng(seed)
        self.reset(seed)

    # ------------------------------------------------------------------ public API
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed + 1_000_003)
        self.plan: list[dict] = []
        self.q_cmd = None
        self.grip_cmd = None
        self.mode = "idle"
        self.active_part = None
        self.target_slot = None
        self.place_yaw = None
        self.sabotage = None
        self.last_clean_action = None
        self.recoveries = 0
        self.done = False
        self._noise_state = np.zeros(5)
        self._sab_pan = 0.0
        self._sab_drop_frames = 0
        self.attempts: dict[int, int] = {}       # pick attempts per part since it last moved a lot
        self._last_seen: dict[int, np.ndarray] = {}

    def act(self, obs, info=None) -> np.ndarray:
        e = self.env
        if self.q_cmd is None:
            self.q_cmd = e.data.qpos[e.joint_qadr][:5].copy()
            self.grip_cmd = float(e.data.qpos[e.joint_qadr][5])
        if info is None:
            info = e._get_info(grasp_attempted=False)
        self._monitor(info)
        if not self.plan:
            self._make_plan(info)
        action = self._follow_plan(info)
        self.last_clean_action = action.copy()
        # DART-style noise: temporally correlated, only during free-space moves (approach / carry), so the
        # executed trajectory wanders off-nominal but grasps and placements are not sabotaged by it.
        seg = self.plan[0] if self.plan else {}
        free_move = seg.get("speed", 0) == SPEED_FAST and "joints" not in seg
        self._noise_state = 0.8 * self._noise_state + 0.6 * self.rng.normal(0, self.action_noise, 5)
        if self.action_noise > 0 and free_move:
            action[:5] = action[:5] + self._noise_state.astype(np.float32)
        # Recovery perturbations act on the EXECUTED action only; the recorded label (last_clean_action) is
        # always the expert's own intent, so demos never teach the mistake, only the correction.
        if self.sabotage == "offset_grasp" and seg.get("grasp_phase"):
            action[0] += self._sab_pan               # ~1.5-2 cm sideways at the grasp -> likely miss
        if self._sab_drop_frames > 0:
            self._sab_drop_frames -= 1
            action[5] = GRIP_OPEN                    # gripper slips open mid-carry -> part drops
        return np.clip(action, e.ctrl_lo, e.ctrl_hi).astype(np.float32)

    # ------------------------------------------------------------------ state helpers
    def _tcp(self):
        e = self.env
        return e.data.site_xpos[e.tcp_site].copy(), e.data.site_xmat[e.tcp_site].reshape(3, 3).copy()

    def _tcp_yaw(self, R=None) -> float:
        R = self._tcp()[1] if R is None else R
        return float(np.arctan2(R[1, 2], R[0, 2]))

    def _part_pose(self, i):
        e = self.env
        return e.data.xpos[e.part_body[i]].copy(), e.data.xmat[e.part_body[i]].reshape(3, 3).copy()

    def _part_done(self, p: dict) -> bool:
        return p["correct_slot"] and p["seated"] and not p["held"]

    def _free_slot(self, part_idx: int, info: dict):
        taken = {p["slot"] for p in info["parts"] if p["slot"] is not None and p["id"] != part_idx}
        for s in info["slots"]:
            if S.slot_type(s["index"]) == part_idx and s["index"] not in taken:
                return s["index"]
        return None

    def _natural_yaw(self, xy) -> float:
        return float(np.arctan2(xy[1], xy[0]) + np.pi / 2)

    def _grasp_meta(self, i: int):
        return self.env.part_types[i].grasp

    def _grasp_centre(self, i: int, pos) -> np.ndarray:
        g = self._grasp_meta(i)
        if g is None:
            return pos[:2]
        _, R = self._part_pose(i)
        return pos[:2] + R[:2, :2] @ np.array(g["offset"])

    def _grasp_yaw(self, i: int, pos) -> float:
        g = self._grasp_meta(i)
        if g is not None:
            # industrial parts: close along the part axis given by the grasp metadata, modulo its symmetry
            nat = self._natural_yaw(pos[:2])
            _, R = self._part_pose(i)
            if g["close_axis"] == "any":
                base, step, n = nat, np.pi / 6, 12
            else:
                ax = R[:, 0] if g["close_axis"] == "x" else R[:, 1]
                base = float(np.arctan2(ax[1], ax[0]))
                step = np.radians(g["sym_deg"])
                n = int(round(2 * np.pi / step))
            cands = [base + k * step for k in range(n)]
            return self._pick_yaw(np.array([pos[0], pos[1], HOVER_Z]), cands, prefer=nat,
                                  extra_cost=self._clearance_cost_fn(i, pos))
        """Closing-axis yaw: for boxes, perpendicular to a face; any for cylinders. Among the 4 options, pick
        one the IK can reach (wrist_roll has limits) with the least wrist roll travel."""
        nat = self._natural_yaw(pos[:2])
        if self.env.part_shape(i) == "cylinder":
            _, R = self._part_pose(i)
            if abs(R[2, 2]) > 0.7:
                base = nat
            else:   # lying on its side: close across the cylinder, perpendicular to its axis
                base = float(np.arctan2(R[1, 2], R[0, 2]) + np.pi / 2)
        else:
            _, R = self._part_pose(i)
            ax = R[:, 0] if abs(R[2, 0]) < 0.7 else R[:, 1]
            base = np.arctan2(ax[1], ax[0])
        cands = [base + k * np.pi / 2 for k in range(4)]
        return self._pick_yaw(np.array([pos[0], pos[1], HOVER_Z]), cands, prefer=nat,
                              extra_cost=self._clearance_cost_fn(i, pos))

    def _clearance_cost_fn(self, i: int, pos):
        others = [self._part_pose(j)[0][:2] for j in range(len(self.env.part_names))
                  if j != i and self.env.data.xpos[self.env.part_body[j]][2] > -0.1]

        def clearance_cost(c):
            # the moving jaw swings out ~3.5 cm along +closing axis; keep that side clear of other parts
            z = np.array([np.cos(c), np.sin(c)])
            pts = [pos[:2] + z * d for d in (0.02, 0.035, 0.045)] + [pos[:2] - z * 0.02]
            dmin = min((np.linalg.norm(p - o) for p in pts for o in others), default=1.0)
            return 1000.0 * max(0.0, 0.04 - dmin)   # dominates wrist-roll travel (see WHAT_BROKE)
        return clearance_cost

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
            if cost < best_cost:
                best, best_cost = c, cost
        return float(best)

    def _vertical_half_extent(self, i: int) -> float:
        _, R = self._part_pose(i)
        if self.env.part_shape(i) == "cylinder":
            r, h = self.env.part_size(i)[0], self.env.part_size(i)[1]
            c = abs(R[2, 2])
            return h * c + r * np.sqrt(max(0.0, 1 - c * c))
        return float(np.abs(R[2]) @ self.env.part_size(i))

    def _half_width(self, i: int) -> float:
        return float(self.env.part_size(i)[0])

    # ------------------------------------------------------------------ planning
    def _monitor(self, info: dict):
        """Abort the current plan when reality diverges (missed grasp, drop)."""
        if not self.plan or self.active_part is None:
            return
        seg = self.plan[0]
        if self.sabotage == "offset_grasp" and seg.get("need_hold"):
            self.sabotage = None
        holding = info["gripper_holding"] == self.env.part_names[self.active_part]
        if seg.get("need_hold") and not holding and seg.get("elapsed", 0) > 3:
            self.recoveries += 1
            self.plan = [self._seg(pos=self._tcp()[0] + np.array([0, 0, 0.03]), z_abs=HOVER_Z, grip=GRIP_OPEN,
                                   speed=SPEED_FAST, yaw=self._tcp_yaw())]
            self.active_part = None

    def _seg(self, **kw) -> dict:
        kw.setdefault("hold", 0)
        kw.setdefault("elapsed", 0)
        return kw

    def _make_plan(self, info: dict):
        e = self.env
        for p in info["parts"]:
            last = self._last_seen.get(p["id"])
            if last is not None and np.linalg.norm(p["pos"][:2] - last[:2]) > 0.06 and not p["held"]:
                self.attempts[p["id"]] = 0           # part was respawned / moved far: fresh budget
            self._last_seen[p["id"]] = p["pos"].copy()
            if self._part_done(p):
                self.attempts[p["id"]] = 0
        # give up on a part after MAX_ATTEMPTS picks (e.g. a cylinder tipped onto its side can't be re-stood
        # with a top-down grasp): it stays as a failure instead of an endless retry loop
        todo = [p for p in info["parts"] if not p["is_distractor"] and not self._part_done(p) and p["on_table"]
                and self.attempts.get(p["id"], 0) < MAX_ATTEMPTS]
        if not todo:
            if not self.done:
                tcp, _ = self._tcp()
                self.plan = [self._seg(pos=np.array([tcp[0], tcp[1], HOVER_Z + 0.03]), grip=GRIP_OPEN,
                                       speed=SPEED_FAST, yaw=self._tcp_yaw()),
                             self._seg(joints=HOME_QPOS.copy(), speed=1.0)]
                self.done = True
            else:
                self.plan = [self._seg(joints=HOME_QPOS.copy(), speed=1.0, hold=1)]
            return
        self.done = False
        tcp, _ = self._tcp()
        # nearest unfinished part first
        p = min(todo, key=lambda q: np.linalg.norm(q["pos"][:2] - tcp[:2]))
        i = p["id"]
        slot = self._free_slot(i, info)
        if slot is None:
            self.plan = [self._seg(joints=HOME_QPOS.copy(), speed=1.0, hold=1)]
            return
        self.attempts[i] = self.attempts.get(i, 0) + 1
        self.active_part, self.target_slot = i, slot
        self.place_yaw = None
        pos, _ = self._part_pose(i)
        yaw = self._grasp_yaw(i, pos)
        z_axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        # put the fixed pad 2 mm off the part's near face so closing pushes the part onto the fixed pad
        g = self._grasp_meta(i)
        half_w = g["width"] / 2 if g is not None else self._half_width(i)
        grasp_xy = self._grasp_centre(i, pos) - z_axis[:2] * (half_w + 0.002 + FIXED_FACE)
        noise = self.rng.normal(0, self.noise, 2) if self.noise > 0 else np.zeros(2)
        self.sabotage = None
        if self.recovery_prob > 0 and self.rng.random() < self.recovery_prob:
            self.sabotage = str(self.rng.choice(["offset_grasp", "drop"]))
            self._sab_pan = float(self.rng.choice([-1, 1]) * self.rng.uniform(0.07, 0.09))
        gxy = grasp_xy + noise
        top = pos[2] + self._vertical_half_extent(i)
        depth = min(GRIP_DEPTH, 0.6 * 2 * self._vertical_half_extent(i))
        grasp_z = max(top + PAD_BELOW_TCP - depth, PAD_BELOW_TCP + 0.003)
        if g is not None:   # metadata parts: pads at pad_z above the surface the part rests on
            surface = pos[2] - g.get("rest_z", self.env.part_half_height(i))
            grasp_z = max(surface, S.TABLE_TOP_Z) + g["pad_z"] + PAD_BELOW_TCP
        hover = np.array([gxy[0], gxy[1], HOVER_Z])
        self.plan = [
            self._seg(pos=hover, grip=GRIP_OPEN, speed=SPEED_FAST, yaw=yaw),
            self._seg(pos=np.array([gxy[0], gxy[1], grasp_z]), grip=GRIP_OPEN, speed=SPEED_SLOW, yaw=yaw,
                      grasp_phase=True),
            self._seg(pos=np.array([gxy[0], gxy[1], grasp_z]), grip=GRIP_CLOSED, speed=SPEED_SLOW, yaw=yaw, hold=12,
                      grasp_phase=True),
            self._seg(pos=np.array([gxy[0], gxy[1], CARRY_Z]), grip=GRIP_CLOSED, speed=SPEED_SLOW, yaw=yaw,
                      need_hold=True),
            self._seg(kind="carry", grip=GRIP_CLOSED, speed=SPEED_FAST, need_hold=True),
            self._seg(kind="lower", grip=GRIP_CLOSED, speed=SPEED_SLOW, need_hold=True, hold=3),
            self._seg(kind="release", grip=GRIP_RELEASE, hold=6),
            self._seg(kind="retreat", grip=GRIP_RELEASE, speed=SPEED_SLOW),
        ]

    def _place_target(self, z_mode: str):
        """TCP target that puts the held part's centre over the slot (uses the measured in-hand offset)."""
        e = self.env
        tcp, R = self._tcp()
        ppos, _ = self._part_pose(self.active_part)
        off_local = R.T @ (ppos - tcp)
        g = self._grasp_meta(self.active_part)
        if self.place_yaw is None:
            slot = e.slot_positions[self.target_slot]
            if g is not None and g["sym_deg"]:
                # fitted pocket: the part's x axis must end at tray_yaw + pocket_yaw (mod its symmetry); the
                # in-hand part yaw relative to the TCP is measured now and kept fixed
                _, pR = self._part_pose(self.active_part)
                d_yaw = float(np.arctan2(pR[1, 0], pR[0, 0])) - self._tcp_yaw(R)
                step = np.radians(g["sym_deg"])
                want = e.tray_yaw + g["pocket_yaw"]
                cands = [want + k * step - d_yaw for k in range(-int(round(2 * np.pi / step)), int(round(2 * np.pi / step)) + 1)]
            else:
                # align box faces with the tray grid: closing yaw = tray yaw + a multiple of pi/2
                cands = [e.tray_yaw + k * np.pi / 2 for k in range(-2, 3)]
            self.place_yaw = self._pick_yaw(np.array([slot[0], slot[1], CARRY_Z]), cands)
        yaw = self.place_yaw
        Rt = topdown_rotation(yaw)
        slot = e.slot_positions[self.target_slot]
        off_world = Rt @ off_local
        target_part = np.array([slot[0], slot[1], 0.0])
        if z_mode == "carry":
            target_part[2] = CARRY_Z + off_world[2]
        else:
            if g is not None and "rest_z" in g:
                target_part[2] = slot[2] + g["rest_z"] + 0.001      # release ~1 mm above rest (bolt rolls)
            else:
                target_part[2] = slot[2] + e.part_half_height(self.active_part) + 0.003
        return target_part - off_world, yaw

    # ------------------------------------------------------------------ execution
    def _follow_plan(self, info: dict) -> np.ndarray:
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
            reached = n <= step
        else:
            if kind == "carry":
                if seg["elapsed"] == 1:
                    seg["pos"], seg["yaw"] = self._place_target("carry")
                    if self.sabotage == "drop":
                        seg["drop_at"] = self.rng.uniform(0.3, 0.7)
                        seg["start"] = self._tcp()[0]
            elif kind == "lower":
                seg["pos"], seg["yaw"] = self._place_target("lower")
            elif kind == "release" or seg.get("speed", 1) == 0.0:
                # hold the commanded arm pose, only move the gripper
                self.grip_cmd = self._approach(self.grip_cmd, seg["grip"], 0.12)
                # wait until the real jaw has actually opened (it lags the command), else the retreat drags the part
                e = self.env
                jaw = float(e.data.qpos[e.joint_qadr[5]])
                reached = abs(self.grip_cmd - seg["grip"]) < 1e-6 and (jaw > seg["grip"] - 0.06 or seg["elapsed"] > 45)
                return self._finish_step(seg, reached)
            elif kind == "retreat":
                if seg["elapsed"] == 1:
                    t = self._tcp()[0]
                    seg["pos"], seg["yaw"] = np.array([t[0], t[1], HOVER_Z]), self._tcp_yaw()
            target = seg["pos"]
            # deliberate drop for recovery demos
            if "drop_at" in seg:
                total = np.linalg.norm(target - seg["start"]) + 1e-6
                if np.linalg.norm(self._tcp()[0] - seg["start"]) / total > seg["drop_at"]:
                    seg.pop("drop_at")
                    self.sabotage = None
                    self._sab_drop_frames = 12   # execution-only; the plan (and label) keeps the gripper closed
            q_new, reached = self._servo_towards(target, seg["yaw"], seg.get("speed", SPEED_SLOW))
            self.q_cmd = q_new
            self.grip_cmd = self._approach(self.grip_cmd, seg["grip"], 0.12)
            reached = reached and abs(self.grip_cmd - seg["grip"]) < 1e-6
        return self._finish_step(seg, reached)

    def _finish_step(self, seg, reached) -> np.ndarray:
        if reached:
            seg["hold"] -= 1
            if seg["hold"] < 0:
                self.plan.pop(0)
                if not self.plan:
                    self.active_part = None
        if seg["elapsed"] > 300:  # 10 s on one segment: give up and replan
            self.plan = []
            self.active_part = None
        return np.concatenate([self.q_cmd, [self.grip_cmd]]).astype(np.float32)

    @staticmethod
    def _approach(x, target, step):
        return target if abs(target - x) <= step else x + np.sign(target - x) * step

    def _servo_towards(self, target, yaw, speed):
        """Move the commanded TCP pose a bounded step toward target; IK seeded from the last command."""
        cur_p, cur_R = self.ik.fk(self.q_cmd)
        d = target - cur_p
        dist = np.linalg.norm(d)
        step = speed * DT
        reached_p = dist <= max(step, 1e-4)
        p_next = target if reached_p else cur_p + d * (step / dist)
        cur_yaw = self._tcp_yaw(cur_R)
        dyaw = _wrap(yaw - cur_yaw)
        max_dyaw = 2.5 * DT
        reached_y = abs(dyaw) <= max_dyaw
        y_next = yaw if reached_y else cur_yaw + np.sign(dyaw) * max_dyaw
        q, ok, _, _ = self.ik.solve(p_next, topdown_rotation(y_next), self.q_cmd, iters=60)
        # also wait for the real arm (position servos lag the command) to get close to the target
        e = self.env
        arm_still = np.max(np.abs(e.data.qvel[e.model.jnt_dofadr[:5]])) < 0.05
        settled = np.linalg.norm(self._tcp()[0] - target) < SETTLE_TOL or arm_still
        return q, reached_p and reached_y and settled
