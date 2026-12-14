"""Episode bookkeeping, failure auto-labelling and statistics. Pure numpy, no env."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .contract import CONTROL_HZ, FAILURE_LABELS


def wilson_ci(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default)."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class _PartLog:
    type: str
    is_distractor: bool
    ever_held: bool = False
    missed_grasps: int = 0
    drops: int = 0
    placements: int = 0
    # failure events after which this part was later seated correctly
    recovered_events: int = 0
    open_failures: int = 0


@dataclass
class EpisodeTracker:
    """Feed it every info dict of an episode; it labels what happened.

    Events
      missed_grasp  gripper closed and no part became held within grasp_steps (1 s;
                    the real gripper takes ~0.6 s to close on a part)
      drop          a held part was let go and settle_steps (0.5 s) later is not in any
                    slot, or a part left the table
      wrong_slot / misaligned   a released part settles in a wrong slot / unseated
      collision     rising edge of info["collision"]
    Judged after release, not on slot entry: the env reports a slot while the part
    is still in the gripper above it.    Placement outcomes are read from the final state of each part.
    """

    settle_steps: int = int(0.5 * CONTROL_HZ)   # after a release, before judging where the part landed
    grasp_steps: int = int(1.0 * CONTROL_HZ)    # after a close command, before calling it a missed grasp
    parts: dict = field(default_factory=dict)
    events: dict = field(default_factory=lambda: {k: 0 for k in FAILURE_LABELS})
    step: int = 0
    sim_time: float = 0.0
    last_progress_time: float = 0.0
    n_correct: int = 0
    _prev: dict | None = None
    _pending_grasps: list = field(default_factory=list)   # step of close command
    _pending_release: dict = field(default_factory=dict)  # part id -> release step
    _prev_collision: bool = False
    _last_info: dict | None = None

    def reset_batch(self, info: dict) -> None:
        """Start a new set of parts (episode start or long-run respawn)."""
        self.parts = {p["id"]: _PartLog(p["type"], bool(p["is_distractor"])) for p in info["parts"]}
        self._prev = {p["id"]: p for p in info["parts"]}
        self._pending_grasps.clear()
        self._pending_release.clear()
        self.n_correct = self._count_correct(info)
        self.last_progress_time = info["sim_time"]
        self._last_info = info

    @staticmethod
    def _count_correct(info) -> int:
        return sum(1 for p in info["parts"] if not p["is_distractor"] and p["slot"] is not None
                   and p["correct_slot"] and p["seated"])

    def update(self, info: dict) -> list[tuple[str, int]]:
        """Process one step. Returns the new failure events as (label, part_id or -1)."""
        if self._prev is None:
            self.reset_batch(info)
            return []
        new: list[tuple[str, int]] = []
        self.step += 1
        self.sim_time = info["sim_time"]
        cur = {p["id"]: p for p in info["parts"]}
        for pid in cur:
            if pid not in self.parts:  # part appeared mid-batch; track it
                self.parts[pid] = _PartLog(cur[pid]["type"], bool(cur[pid]["is_distractor"]))

        if info["grasp_attempted"]:
            self._pending_grasps.append(self.step)

        for pid, p in cur.items():
            prev = self._prev.get(pid, p)
            log = self.parts[pid]
            if p["held"] and not prev["held"]:
                log.ever_held = True
                self._pending_grasps.clear()  # the pending close found a part
            if prev["held"] and not p["held"]:
                self._pending_release[pid] = self.step
            if prev["on_table"] and not p["on_table"]:
                self._pending_release.pop(pid, None)
                new.append(("drop", pid))
            if p["slot"] is not None and prev["slot"] is None:
                log.placements += 1

        for s in list(self._pending_grasps):
            if self.step - s >= self.grasp_steps:
                self._pending_grasps.remove(s)
                new.append(("missed_grasp", self._nearest_free_part(info)))

        for pid, s in list(self._pending_release.items()):
            if self.step - s >= self.settle_steps:
                del self._pending_release[pid]
                p = cur[pid]
                if p["held"] or not p["on_table"]:
                    continue  # regrasped, or already counted as off-table drop
                if p["slot"] is None:
                    new.append(("drop", pid))
                elif not p["correct_slot"] or p["is_distractor"]:
                    new.append(("wrong_slot", pid))
                elif not p["seated"]:
                    new.append(("misaligned", pid))

        if info["collision"] and not self._prev_collision:
            new.append(("collision", -1))
        self._prev_collision = bool(info["collision"])

        for label, pid in new:
            self.events[label] += 1
            if pid in self.parts:
                log = self.parts[pid]
                if label == "drop":
                    log.drops += 1
                elif label == "missed_grasp":
                    log.missed_grasps += 1
                log.open_failures += 1

        n_correct = self._count_correct(info)
        if n_correct > self.n_correct:
            self.last_progress_time = self.sim_time
            for pid, p in cur.items():
                log = self.parts[pid]
                if (p["slot"] is not None and p["correct_slot"] and p["seated"]
                        and not self._is_correct(self._prev.get(pid, p)) and log.open_failures):
                    log.recovered_events += log.open_failures
                    log.open_failures = 0
        self.n_correct = n_correct
        self._prev = cur
        self._last_info = info
        return new

    @staticmethod
    def _is_correct(p) -> bool:
        return p["slot"] is not None and p["correct_slot"] and p["seated"]

    def _nearest_free_part(self, info) -> int:
        # A missed grasp is charged to the free part nearest the gripper (optional
        # info["gripper_pos"]); without it, to the first free part. -1 if none.
        free = [p for p in info["parts"] if not p["held"] and p["slot"] is None and p["on_table"]]
        if not free:
            return -1
        g = info.get("gripper_pos")
        if g is None:
            return free[0]["id"]
        return min(free, key=lambda p: (p["pos"][0] - g[0]) ** 2 + (p["pos"][1] - g[1]) ** 2)["id"]

    # ---- results -------------------------------------------------------
    def part_outcomes(self, info: dict | None = None) -> dict[int, str]:
        """Final label per part: 'correct' or one of FAILURE_LABELS."""
        info = info or self._last_info
        out = {}
        for p in info["parts"]:
            log = self.parts.get(p["id"], _PartLog(p["type"], p["is_distractor"]))
            if p["is_distractor"]:
                if not p["on_table"]:
                    out[p["id"]] = "drop"
                elif p["slot"] is not None or p["held"]:
                    out[p["id"]] = "wrong_slot"
                else:
                    out[p["id"]] = "correct"  # left alone, as it should be
            elif not p["on_table"]:
                out[p["id"]] = "drop"
            elif p["held"]:
                out[p["id"]] = "timeout"
            elif p["slot"] is not None and not p["correct_slot"]:
                out[p["id"]] = "wrong_slot"
            elif p["slot"] is not None and not p["seated"]:
                out[p["id"]] = "misaligned"
            elif p["slot"] is not None:
                out[p["id"]] = "correct"
            elif log.drops:
                out[p["id"]] = "drop"
            elif log.missed_grasps:
                out[p["id"]] = "missed_grasp"
            else:
                out[p["id"]] = "timeout"
        return out

    def summary(self) -> dict:
        info = self._last_info
        outcomes = self.part_outcomes(info)
        targets = [p for p in info["parts"] if not p["is_distractor"]]
        n_target = len(targets)
        n_placed = sum(1 for p in targets if outcomes[p["id"]] == "correct")
        gripper_empty = not any(p["held"] for p in info["parts"])
        success = all(v == "correct" for v in outcomes.values()) and gripper_empty
        if success:
            label = "success"
        elif self.events["collision"]:
            label = "collision"
        else:
            bad = set(outcomes.values()) - {"correct"}
            label = next((l for l in FAILURE_LABELS if l in bad), "timeout")
        per_type = {}
        for p in targets:
            t = per_type.setdefault(p["type"], [0, 0])
            t[1] += 1
            t[0] += outcomes[p["id"]] == "correct"
        return dict(
            success=success, label=label, sim_time=self.sim_time, steps=self.step,
            n_target=n_target, n_placed=n_placed,
            per_type=per_type, outcomes=outcomes,
            events=dict(self.events),
            recoveries=sum(l.recovered_events for l in self.parts.values()),
        )
