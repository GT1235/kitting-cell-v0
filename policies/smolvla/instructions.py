"""Language instructions for SmolVLA.

SmolVLA is conditioned on a task string. LeRobotDataset stores one per frame (via `task_index`), and the
policy must be given the *same* string at test time, so it lives here in one place.

- `TASKS["kit"]` is the string `expert/` writes (docs/STATUS.md dataset contract). This is the default.
- `TASKS["kit_detailed"]` names the parts and the goal. Use it with `relabel_task.py` to train on a more
  descriptive instruction (SmolVLA's base model was pretrained on community data with short, imperative
  instructions such as "pick the cube and place it in the box").
- `PROBES` are for a language ablation at eval time: does the fine-tuned policy actually read the
  instruction, or has it learned one behaviour regardless? Expect no change on a single-task dataset;
  that is itself a finding worth one line in the report.
"""

from __future__ import annotations

TASKS: dict[str, str] = {
    "kit": "kit the parts into the tray",
    "kit_detailed": (
        "pick up each part and place it in the tray slot that matches its color and shape: "
        "red cube, blue cylinder, green block"
    ),
}

DEFAULT_TASK_ID = "kit"

PROBES: dict[str, str] = {
    "empty": "",
    "unrelated": "stack the parts on the table",
    "partial": "put the red cube in the tray",
}


def instruction(task_id: str = DEFAULT_TASK_ID) -> str:
    if task_id not in TASKS:
        raise KeyError(f"unknown task id {task_id!r}; known: {sorted(TASKS)}")
    return TASKS[task_id]


def all_instructions() -> list[str]:
    return [*TASKS.values(), *PROBES.values()]
