"""The interface eval/ expects from env/ and from every policy.

Everything eval/ knows about the outside world goes through this file and
`eval/adapter.py`. When env/ or a policy changes its API, only the adapter
should need editing.

Env (gymnasium.Env)
-------------------
    env = make_env(condition: str, seed: int, render_mode="rgb_array")
    obs, info = env.reset(seed=seed)
    obs, reward, terminated, truncated, info = env.step(action)
    frame = env.render()                     # overhead RGB uint8 (H, W, 3)
    info = env.unwrapped.respawn_parts()     # long run only: new parts, arm keeps going;
                                             # returns a fresh info dict. The env must keep
                                             # stepping past max_sim_seconds when asked to.

obs is a dict; eval only reads the optional image keys "overhead" and "wrist"
(for videos). Control runs at CONTROL_HZ.

info (every reset and step) must contain:
    sim_time: float, seconds
    parts: list of dicts, one per part on the table, with
        id: int, type: str, pos: (x, y, z),
        held: bool            part is in the gripper
        slot: int | None      tray slot the part sits in (None if not in a slot)
        correct_slot: bool    slot is one assigned to this part type
        seated: bool          part is fully seated (aligned) in that slot
        on_table: bool        False once it has fallen off the table
        is_distractor: bool   distractors must NOT be placed
    collision: bool           arm touched something it should not this step
    grasp_attempted: bool     gripper started closing this step (rising edge)
    gripper_pos: (x, y, z)    optional, used to attribute missed grasps to a part

Policy
------
    policy.reset(seed: int | None = None) -> None
    policy.act(obs, info=None) -> np.ndarray action
    policy.on_respawn() -> None   (optional, long run)
Only the scripted expert is given info (and the env in its constructor);
eval/adapter.py withholds info from every other policy.
Authoritative version: docs/STATUS.md "Shared interface contract".
"""

CONTROL_HZ = 30

CONDITIONS = ("nominal", "new_positions", "distractor", "lighting_camera", "tray_offset")

# Order = priority when picking one primary label for a failed episode.
FAILURE_LABELS = ("collision", "drop", "wrong_slot", "misaligned", "missed_grasp", "timeout")

REQUIRED_PART_KEYS = ("id", "type", "pos", "held", "slot", "correct_slot", "seated", "on_table", "is_distractor")


def check_info(info: dict) -> None:
    """Raise a readable error if env info does not follow the contract."""
    missing = [k for k in ("sim_time", "parts", "collision", "grasp_attempted") if k not in info]
    if missing:
        raise KeyError(f"env info is missing {missing}; see eval/contract.py")
    for p in info["parts"]:
        miss = [k for k in REQUIRED_PART_KEYS if k not in p]
        if miss:
            raise KeyError(f"env info['parts'] entry is missing {miss}; see eval/contract.py")
