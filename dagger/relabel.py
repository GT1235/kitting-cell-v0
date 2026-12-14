"""Expert relabeling for states visited by another policy (the DAgger "teacher").

`ScriptedExpert` is stateful: it keeps a commanded joint vector (`q_cmd`, which leads the measured joints
because the position servos lag) and a waypoint plan. When ACT drives the arm, the expert's internal state
drifts away from the real arm. `RelabelingExpert` runs a *shadow* expert alongside the policy and keeps it
consistent with the real sim state before asking it for a label:

1. Arm resync: if the shadow's commanded joints are further than `resync_tol` from the measured joints, the
   shadow's command is reset to the measured joints. The tolerance is calibrated from the expert's own
   rollouts (command-vs-measured lag), so on expert-like states the shadow keeps its normal lead.
2. Phase repair (re-plan from the current state):
   - holding a target part but the plan is not a carry/place plan for that part -> new carry/place plan
     from where the part is now (a fresh plan would start by opening the gripper and dropping it);
   - holding the distractor -> release it and retreat;
   - not holding, plan still in the pick phase, and either the arm was resynced, the part has moved more
     than `moved_tol` since the plan was made, or the part is already done -> full re-plan;
   - (missed grasp / drop while a hold is required is handled by ScriptedExpert._monitor itself).

The label is the expert's *clean* action (no injected noise). Only privileged sim state is used, which is
fine: the relabeler is the teacher, never the student.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from expert import ScriptedExpert
from expert import scripted_expert as SE

# From `python -m dagger.check_relabel --only calibrate` (expert-driven nominal rollouts): the expert's own
# command-vs-measured lag is < 0.09 rad on 99% of steps (a one-off IK branch jump at the first move reaches
# 0.6 rad and just triggers one resync). See dagger/README.md.
DEFAULT_RESYNC_TOL = 0.15  # rad
DEFAULT_MOVED_TOL = 0.01   # m
STALL_STEPS = 30           # 1 s at 30 Hz


class RelabelingExpert:
    """Shadow expert. Call `reset(seed)` after env.reset, then `label(info)` once per env step, *before*
    stepping, with the info that came with the current observation. Returns float32[6]."""

    def __init__(self, env, resync_tol: float = DEFAULT_RESYNC_TOL, moved_tol: float = DEFAULT_MOVED_TOL,
                 seed: int | None = None):
        self.env = env.unwrapped
        self.x = ScriptedExpert(env, seed=seed)
        self.resync_tol = resync_tol
        self.moved_tol = moved_tol
        self.stats: Counter = Counter()
        self._plan_ref = None
        self._plan_part_xy = None
        self._tcp_hist: list[np.ndarray] = []

    def reset(self, seed: int | None = None) -> None:
        self.x.reset(seed)
        self.stats = Counter()
        self._plan_ref = None
        self._plan_part_xy = None
        self._tcp_hist = []

    # ------------------------------------------------------------------ main entry
    def label(self, info: dict) -> np.ndarray:
        e, x = self.env, self.x
        q = e.data.qpos[e.joint_qadr].astype(np.float64)
        resynced = False
        if x.q_cmd is not None and np.max(np.abs(x.q_cmd - q[:5])) > self.resync_tol:
            x.q_cmd = q[:5].copy()
            resynced = True
            self.stats["arm_resync"] += 1
        self._repair_phase(info, resynced)
        self._unstick(info)
        a = x.act(None, info)
        self._track_plan()
        self.stats["labels"] += 1
        return a

    # ------------------------------------------------------------------ helpers
    def _held_index(self, info: dict) -> int | None:
        name = info["gripper_holding"]
        return None if name is None else self.env.part_names.index(name)

    def _in_pick_phase(self) -> bool:
        """Current segment is one of hover / descend / close of a pick (before anything must be held)."""
        x = self.x
        if not x.plan or x.active_part is None:
            return False
        seg = x.plan[0]
        return seg.get("kind", "move") == "move" and "pos" in seg and not seg.get("need_hold")

    def _in_place_phase_for(self, i: int) -> bool:
        x = self.x
        if not x.plan or x.active_part != i:
            return False
        seg = x.plan[0]
        # the close segment (grip closed, no need_hold yet) counts: the part is being grasped right now
        return bool(seg.get("need_hold")) or seg.get("kind") in ("lower", "release", "retreat") \
            or seg.get("grip") == SE.GRIP_CLOSED

    def _repair_phase(self, info: dict, resynced: bool) -> None:
        x, e = self.x, self.env
        held = self._held_index(info)
        if held is not None:
            if info["parts"][held]["is_distractor"]:
                if not (x.plan and x.plan[0].get("kind") in ("release", "retreat") and x.active_part is None):
                    self.stats["release_distractor"] += 1
                    x.plan = [x._seg(kind="release", grip=SE.GRIP_OPEN, hold=10),
                              x._seg(kind="retreat", grip=SE.GRIP_OPEN, speed=SE.SPEED_SLOW)]
                    x.active_part = None
                    x.sabotage = None
                return
            if not self._in_place_phase_for(held):
                self._plan_carry(held, info)
            return
        # not holding anything
        if self._in_pick_phase():
            i = x.active_part
            p = info["parts"][i]
            moved = self._plan_part_xy is not None and \
                np.linalg.norm(np.asarray(p["pos"][:2]) - self._plan_part_xy) > self.moved_tol
            done = p["correct_slot"] and p["seated"]
            if resynced or moved or done or not p["on_table"]:
                self.stats["replan_pick"] += 1
                # a re-plan we force is not a real pick attempt: don't spend the expert's MAX_ATTEMPTS budget
                if hasattr(x, "attempts") and x.attempts.get(i, 0) > 0:
                    x.attempts[i] -= 1
                x.plan = []
                x.active_part = None
        elif resynced and x.plan and x.active_part is None and x.plan[0].get("kind") not in ("release", "retreat"):
            # e.g. heading home after the last part: just replan from here
            self.stats["replan_idle"] += 1
            x.plan = []

    def _unstick(self, info: dict) -> None:
        """Cartesian servoing (IK seeded from the last command) can stall in odd arm configurations a bad
        policy leaves behind: the TCP stops short of the waypoint and the expert would wait 10 s and retry the
        same thing. If the TCP has moved < 5 mm in 1 s while > 2 cm from its waypoint, go through joint space:
        holding a target part -> joint move to a pre-place pose; otherwise -> joint move home, then re-plan."""
        x, e = self.x, self.env
        tcp = e.data.site_xpos[e.tcp_site].copy()
        self._tcp_hist = (self._tcp_hist + [tcp])[-STALL_STEPS:]
        if not x.plan or len(self._tcp_hist) < STALL_STEPS:
            return
        seg = x.plan[0]
        if "joints" in seg or "pos" not in seg or seg.get("kind") == "release" or seg["elapsed"] < STALL_STEPS:
            return
        if np.linalg.norm(tcp - self._tcp_hist[0]) > 0.005 or np.linalg.norm(tcp - seg["pos"]) < 0.02:
            return
        self.stats["unstick"] += 1
        self._tcp_hist = []
        held = self._held_index(info)
        if held is not None and not info["parts"][held]["is_distractor"]:
            self._plan_carry(held, info, lift=False)
            return
        if x.active_part is not None and self._in_pick_phase() and x.attempts.get(x.active_part, 0) > 0:
            x.attempts[x.active_part] -= 1
        x.plan = [x._seg(joints=np.concatenate([SE.HOME_QPOS[:5], [SE.GRIP_OPEN]]), speed=1.0)]
        x.active_part = None

    def _plan_carry(self, i: int, info: dict, lift: bool = True) -> None:
        x = self.x
        self.stats["replan_carry"] += 1
        slot = x._free_slot(i, info)
        if slot is None:
            x.plan = [x._seg(kind="release", grip=SE.GRIP_OPEN, hold=10),
                      x._seg(kind="retreat", grip=SE.GRIP_OPEN, speed=SE.SPEED_SLOW)]
            x.active_part = None
            return
        tcp, _ = x._tcp()
        x.active_part, x.target_slot, x.place_yaw, x.sabotage = i, slot, None, None
        x.grip_cmd = SE.GRIP_CLOSED
        lift_z = max(tcp[2], SE.CARRY_Z)
        # Joint-space move to a pre-place pose above the slot (IK seeded from home). The Cartesian carry alone
        # can get stuck when a bad policy left the arm in an odd configuration (e.g. part lifted to 30 cm).
        sp = self.env.slot_positions[slot]
        yaw = x._pick_yaw(np.array([sp[0], sp[1], SE.CARRY_Z]), [k * np.pi / 2 for k in range(-2, 3)])
        q_pre, ok, _, _ = x.ik.solve(np.array([sp[0], sp[1], SE.CARRY_Z]), SE.topdown_rotation(yaw),
                                     SE.HOME_QPOS, iters=200)
        pre = [x._seg(joints=np.concatenate([q_pre[:5], [SE.GRIP_CLOSED]]), speed=1.0, need_hold=True)] if ok else []
        lift_yaw = x._pick_yaw(np.array([tcp[0], tcp[1], lift_z]), [x._tcp_yaw() + k * np.pi / 2 for k in range(4)],
                               prefer=x._tcp_yaw())
        lift_seg = [x._seg(pos=np.array([tcp[0], tcp[1], lift_z]), grip=SE.GRIP_CLOSED, speed=SE.SPEED_SLOW,
                           yaw=lift_yaw, need_hold=True, elapsed=4)] if lift else []
        x.plan = [
            *lift_seg,
            *pre,
            x._seg(kind="carry", grip=SE.GRIP_CLOSED, speed=SE.SPEED_FAST, need_hold=True),
            x._seg(kind="lower", grip=SE.GRIP_CLOSED, speed=SE.SPEED_SLOW, need_hold=True, hold=3),
            x._seg(kind="release", grip=SE.GRIP_RELEASE, hold=6),
            x._seg(kind="retreat", grip=SE.GRIP_RELEASE, speed=SE.SPEED_SLOW),
        ]

    def _track_plan(self) -> None:
        """Remember where the target part was when the current pick plan was made."""
        x, e = self.x, self.env
        if x.plan is not self._plan_ref:
            self._plan_ref = x.plan
            if x.active_part is not None:
                self._plan_part_xy = e.data.xpos[e.part_body[x.active_part]][:2].copy()
            else:
                self._plan_part_xy = None
