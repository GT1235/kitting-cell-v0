# policies/act: ACT training on Colab + CPU wrapper for eval/

Pinned to **LeRobot 0.7.1** (Python >= 3.12). Training CLI checked with `lerobot-train --help` on 0.7.1.

| File | What |
|---|---|
| `train_act_colab.ipynb` | Colab notebook: install LeRobot, load the expert dataset (Drive zip, HF Hub, or local), train ACT, check the checkpoint with the CPU wrapper, zip it for the laptop |
| `train_cmd.py` | Builds the `lerobot-train` command. Used by both the notebook and the smoke test, so the flags Colab runs are the ones tested here |
| `policy.py` | `ACTPolicyWrapper` (alias `policies.act.ACTPolicy`): `reset(seed=None)`, `act(obs, info=None) -> np.float32[6]`, `on_respawn()` |
| `make_dummy_dataset.py` | Tiny synthetic LeRobotDataset with the exact docs/STATUS.md schema (noise data, testing only) |
| `smoke_test.py` | Done-when command: dummy dataset -> 20 CPU training steps -> reload through the wrapper -> checks |

## Done when (CPU, about 30 s, no downloads)

```bash
pip install "lerobot[training]==0.7.1"     # [training] adds accelerate + trackio, which lerobot-train needs
python -m policies.act.smoke_test           # ends with SMOKE TEST PASSED
```

It checks that `act()` returns finite float32[6] across two episodes and both obs layouts (LeRobot keys and the
env's `state`/`overhead`/`wrist`), that the wrapper's output equals LeRobot's own preprocessor -> policy ->
postprocessor path exactly, and that actions are deterministic after `reset()`.

## Train on Colab

1. Zip the expert dataset on the laptop: `cd datasets && zip -r kitting_expert_v0.zip kitting_expert_v0`, and
   put it in Google Drive at `MyDrive/kitting-cell/kitting_expert_v0.zip` (or push it to the HF Hub and set
   `DATASET_SOURCE = "hub"`).
2. Open `policies/act/train_act_colab.ipynb` in Colab (File > Open notebook > GitHub), pick a GPU runtime, Run all.
3. Checkpoints go to `MyDrive/kitting-cell/runs/act_kitting_v0/`. After a disconnect set `RESUME = True` and Run all.
4. The last cell downloads `act_kitting_v0_pretrained_model.zip`. Unzip it into
   `policies/act/checkpoints/act_kitting_v0/` (gitignored).

The command the notebook runs on GPU (`python -m policies.act.train_cmd --dataset-root ... --output-dir ...` prints it):

```bash
lerobot-train --dataset.repo_id=local/kitting_expert_v0 --dataset.root=/content/datasets/kitting_expert_v0 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 --policy.use_amp=false \
  --output_dir=/content/drive/MyDrive/kitting-cell/runs/act_kitting_v0 --job_name=act_kitting_v0 \
  --steps=80000 --batch_size=8 --num_workers=2 --save_freq=10000 --log_freq=200 \
  --env_eval_freq=0 --seed=1000 --trackio.enable=false --trackio.push_to_hub=false
# resume:
lerobot-train --config_path=<output_dir>/checkpoints/last/pretrained_model/train_config.json --resume=true
```

LeRobot 0.7 differences from older tutorials: the entry point is `lerobot-train`; wandb was replaced by Trackio
(`--trackio.*`, there is no `--wandb.*`); `--policy.push_to_hub` defaults to true and then demands a `repo_id`, so
it is set false; `--env_eval_freq=0` because our env is not a LeRobot env (eval/ does evaluation).

The notebook itself was dry-run end to end on CPU here with `SMOKE = True` (synthetic data, tiny model). The GPU
path (real dataset, 80k steps) has not been run yet.

## Run a checkpoint in eval/

```bash
python -m eval.run --policy act --checkpoint policies/act/checkpoints/act_kitting_v0
```

```python
from policies.act import ACTPolicy
pol = ACTPolicy("policies/act/checkpoints/act_kitting_v0")   # output_dir, checkpoints/<step>, or pretrained_model
obs, info = env.reset(seed=s); pol.reset(seed=s)
action = pol.act(obs)                                         # float32[6], radians; info is ignored
```

- Images must be uint8 HxWx3 at the training size (240x320). A size mismatch raises instead of silently resizing.
- The wrapper sets `pretrained_backbone_weights=None` before building the model, so loading never downloads ResNet.
- Options: `n_action_steps=` (re-plan more often than the chunk) and `temporal_ensemble_coeff=0.01` (ACT paper's
  smoothing; forces re-planning every step).

### CPU latency (full-size ACT, 52M params, two 240x320 cameras, 4-core cloud CPU)

| Mode | per-step mean | slowest step |
|---|---|---|
| default (`n_action_steps=100`) | 1.4 ms | 77 ms (one inference per 100 steps) |
| `n_action_steps=50` | 2.5 ms | 104 ms |
| temporal ensembling | 72 ms | 104 ms |

At 30 Hz a step has 33 ms, so on CPU the chunk inference overruns one step every chunk, and temporal ensembling
cannot run in real time. In sim this does not matter unless eval/ models latency (`--latency-steps`); on hardware
use chunked execution, not temporal ensembling. Numbers will differ on the laptop.
