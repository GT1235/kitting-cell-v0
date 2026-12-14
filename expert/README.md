# expert/ — scripted IK + waypoint expert (privileged sim state)

```bash
python -m expert.evaluate --episodes 50                  # done-when: prints success rate, must be >= 90%
python -m expert.generate --num-demos 200                 # writes datasets/kitting_expert_v0 (LeRobotDataset)
python -m expert.check_dataset                            # loads it back with LeRobot
```

`ScriptedExpert(env, noise=0, action_noise=0, recovery_prob=0)` implements `reset(seed)` / `act(obs, info)`.
Per part: hover → descend → close → lift → carry → lower into the slot → open → retreat, re-planning from the
true sim state whenever a grasp misses or a part drops.
