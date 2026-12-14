# policies/act: ACT training (Colab) + local CPU wrapper

| File | What |
|---|---|
| `train_colab.ipynb` | Colab notebook: install LeRobot 0.7.1, get the dataset (uploaded zip or HF Hub), train ACT with `lerobot-train`, zip/download or push the checkpoint |
| `policy.py` | `ACTPolicyWrapper(checkpoint_path, device="cpu")`: the shared Policy interface (`reset(seed=None)`, `act(obs, info=None) -> np.float32[6]`) |
| `smoke_test.py` | CPU end-to-end check: tiny synthetic dataset (exact STATUS.md schema) → 4 `lerobot-train` steps → reload via the wrapper → valid action |

## 1. Local smoke test (CPU, ~20-30 s)

```bash
source .venv/bin/activate          # Python 3.12+, lerobot 0.7.1 (+ accelerate, see below)
python -m policies.act.smoke_test  # prints PASS at the end; --keep leaves the temp dir for inspection
```

`lerobot-train` refuses to start without `accelerate` (`pip install "accelerate>=1.14,<2"`, or install
`lerobot[training]==0.7.1`, which also pulls Trackio).

## 2. Train on Colab

1. Locally, make the dataset available to Colab, one of:
   * **zip**: `cd datasets && zip -r kitting_expert_v0.zip kitting_expert_v0` (upload it when the notebook asks,
     or put it on Google Drive and set `ZIP_PATH`), or
   * **HF Hub** (private):
     ```python
     from lerobot.datasets import LeRobotDataset
     LeRobotDataset("<hf-user>/kitting_expert_v0", root="datasets/kitting_expert_v0").push_to_hub(private=True)
     ```
     then set `DATA_SOURCE="hub"`, `HF_DATASET_REPO_ID="<hf-user>/kitting_expert_v0"`.
2. Open `policies/act/train_colab.ipynb` in Colab (File → Upload notebook, or open it from GitHub), pick a GPU runtime.
3. Optional Colab secrets (key icon): `HF_TOKEN` (Hub dataset/model + Trackio), `GITHUB_TOKEN` (read access to
   `GT1235/kitting-cell-v0`, only used to clone the repo for the wrapper sanity check). Without secrets the notebook
   asks with a hidden prompt; leave blank to skip.
4. Set the cell-1 parameters (steps, batch size per GPU: see the hyperparameter table in the notebook), Run all.
5. Result: `<OUTPUT_ROOT>/export/<RUN_NAME>_step<N>_pretrained_model.zip` (downloaded automatically unless on
   Drive), and optionally pushed to `HF_MODEL_REPO_ID`.

The training command the notebook runs (GPU values):

```bash
lerobot-train \
  --dataset.repo_id=local/kitting_expert_v0 --dataset.root=/content/datasets/kitting_expert_v0 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=50 \
  --policy.optimizer_lr=1e-5 --policy.optimizer_lr_backbone=1e-5 \
  --output_dir=/content/outputs/train/act_kitting_v0 --job_name=act_kitting_v0 \
  --steps=80000 --batch_size=16 --num_workers=<vCPUs> --save_freq=10000 --log_freq=200 --seed=1000 \
  --trackio.enable=false            # or --trackio.enable=true --trackio.project=kitting-cell (needs HF token)
# resume after a disconnect:
lerobot-train --resume=true --config_path=<output_dir>/checkpoints/last/pretrained_model/train_config.json
```

Experiment tracking: LeRobot 0.7.1 replaced wandb with **Trackio** (`--trackio.*`); there is no `--wandb.*` flag.

The same command runs locally on CPU too (add `--policy.device=cpu`), but a full-size ACT step takes about 1 s at
batch 2 on this machine, so real training belongs on Colab.

## 3. Use a trained checkpoint

Unzip the exported zip anywhere, e.g. `outputs/act/act_kitting_v0/` (contains `config.json`, `model.safetensors`,
`policy_preprocessor*.{json,safetensors}`, `policy_postprocessor*.{json,safetensors}`, `train_config.json`).

`checkpoint_path` can be that `pretrained_model` folder, a `checkpoints/<step>` folder, or a whole training
`output_dir` (resolves `checkpoints/last/pretrained_model`).

```python
from policies.act.policy import ACTPolicyWrapper
pol = ACTPolicyWrapper("outputs/act/act_kitting_v0", device="cpu")
obs, info = env.reset(seed=123)
pol.reset(seed=123)                 # clears the action-chunk queue: call at every episode start
action = pol.act(obs)               # np.float32[6]; `info` is ignored (privileged)
```

The eval harness calls it as:

```bash
python -m eval.run --policy act --checkpoint outputs/act/act_kitting_v0
```

Notes:
* Normalization stats live in the saved processor files, not in the model; the wrapper loads them with
  `lerobot.policies.make_pre_post_processors(..., pretrained_path=...)` and forces the device processor to the
  wrapper's device, so a checkpoint trained on `cuda` loads on CPU.
* The wrapper sets `pretrained_backbone_weights=None` before building the model (the saved weights replace the
  backbone anyway), so loading never downloads ResNet weights.
* ACT runs one forward pass every `n_action_steps` calls and serves the rest from its queue, so per-step cost on
  CPU is uneven (one slow step, then fast ones).
