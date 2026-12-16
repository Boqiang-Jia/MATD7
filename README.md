# MATD7 for Multi-Agent MuJoCo

MATD7 is an off-policy multi-agent actor–critic method that adds state–action representation learning (SALE) to centralized training with decentralized execution (CTDE). This repository contains the MuJoCo training implementation and its training-curve figure.

## MuJoCo results

![MATD7 MuJoCo training returns](figures/mujoco_training_returns.png)

The figure reports one seed (seed 1) and 5 million environment steps for each task. Training returns use the experiment's non-overlapping 100-episode means. HalfCheetah and Hopper use the MATD7-TARGET variant; Ant uses the original MATD7 variant. The figure shows training returns, not evaluation returns.

In the current MuJoCo experiments, MATD7 does not match TD7 performance. One possible explanation is that the current representation and critic design do not yet model inter-agent coordination sufficiently; this remains a hypothesis that requires targeted ablations. In prior comparisons with commonly used multi-agent baselines, MATD7 was competitive and achieved higher returns than most methods included in those comparisons. 

Earlier experiments also showed promising results on selected MPE tasks and Bi-DexHands. Bi-DexHands training exhibited substantial oscillation. These observations come from the available runs and do not establish across-seed statistical significance. Readers are welcome to reproduce and extend these experiments.

## Method structure

- **Local actor representations:** each actor has an agent-specific observation encoder. At execution, the actor receives only its own observation and representation.
- **Joint-action-conditioned local prediction:** during training, the local SALE predictor conditions on the agent's local embedding and the full joint action to predict its next local embedding.
- **Centralized critic representations:** critics share the centralized SALE representation built from centralized state and joint action; each agent retains two Q heads.
- **Representation targets:** separate state-encoder targets are updated by exponential moving average (EMA), with \(\tau=0.01\) in the recorded configuration.
- **TD7-derived components:** loss-adjusted prioritized replay (LAP), delayed actor updates, target-policy smoothing, and episode-based checkpoint selection.

## MuJoCo tasks

| Environment | Agents | Gymnasium ID | Reported run |
|---|---:|---|---|
| HalfCheetah | 6 | `HalfCheetah-v4` | 5M steps, seed 1 |
| Hopper | 3 | `Hopper-v4` | 5M steps, seed 1 |
| Ant | 6 | `Ant-v4` | 5M steps, seed 1 |
| Walker2d | 6 | `Walker2d-v4` | Training entry point included; available run was incomplete and is not reported as a completed result |

Each agent controls one scalar actuator. Agents share the environment reward; MuJoCo rewards are not multiplied or otherwise rescaled.

## Installation

The recorded runs used Python 3.11, PyTorch 2.7.0, Gymnasium 1.2.3, and MuJoCo 3.3.7. Install dependencies in a clean virtual environment:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For GPU training, install the PyTorch build that matches your CUDA driver. The CPU build works but trains more slowly.

## Train

Run one environment per process and use a separate output directory for each run:

```bash
python train.py --env HalfCheetah --seed 1 --steps 5000000 --device cuda --output runs/HalfCheetah/seed_1
python train.py --env Hopper --seed 1 --steps 5000000 --device cuda --output runs/Hopper/seed_1
python train.py --env Ant --seed 1 --steps 5000000 --device cuda --output runs/Ant/seed_1
```

Resume a complete checkpoint with `--resume`, keeping the same configuration and source files:

```bash
python train.py --env HalfCheetah --seed 1 --steps 5000000 --device cuda --output runs/HalfCheetah/seed_1 --resume
```

`train_walker2d.py` contains the Walker2d-specific agent-to-actuator mapping. The optional launcher provides `start`, `stop`, `status`, and `monitor` actions:

```bash
python suite.py status --env all
python suite.py start --env HalfCheetah
python suite.py stop --env HalfCheetah
```

Check available memory and disk space before launching multiple environments. Checkpoints and replay buffers can require substantial storage.

## Training configuration

Defaults match the recorded MuJoCo runs unless overridden.

| Parameter | Value |
|---|---:|
| Environment steps | 5,000,000 |
| Random seed | 1 |
| Replay capacity | 1,000,000 transitions |
| Warm-up | 25,000 steps |
| Batch size | 256 |
| Hidden width / latent width | 256 / 256 |
| Discount \(\gamma\) | 0.99 |
| Adam learning rate | 0.0003 |
| Actor update interval | Every 2 critic updates |
| Control target synchronization | Every 250 gradient updates |
| SALE target EMA rate \(\tau\) | 0.01 per encoder update |
| Target action noise / clipping | 0.2 / 0.5 |
| Exploration noise standard deviation | 0.1 |
| Evaluation interval / episodes | 100,000 steps / 10 episodes |
| Episode limit | 1,000 steps |
| Checkpoint schedule | Starts after 750,000 updates; 20-episode window |
| LAP priority exponent \(\alpha\) | 0.4 |

See all command-line options with `python train.py --help`. Configuration and run metadata are saved with each run's logs.

## Reproduce the figure

Training data are included under `results/data/`. This script writes PNG, PDF, and SVG versions:

```bash
python scripts/plot_mujoco_results.py
```

The plotted data come from the completed run logs. No across-seed error bars are shown because only one training seed is available per task.

## Repository contents

- `train.py`, `matd7_target.py`, `environment.py`, `replay.py`: MuJoCo training implementation.
- `train_walker2d.py`, `walker2d_environment.py`: Walker2d-specific actuator mapping.
- `vendor/`: MAT observation builder and TD7 components used by this implementation; see the included upstream license.
- `results/data/`, `figures/`, `scripts/`: plotted data, figure outputs, and reproducible plotting code.

## References

- Fujimoto, S., Chang, W.-D., Smith, E., & Gu, S. S. (2023). *For SALE: State-action representation learning for deep reinforcement learning*. Advances in Neural Information Processing Systems, 36. This work introduces the TD7 algorithm and SALE components used here.

The vendored TD7 code retains its original MIT license and copyright notice. The top-level MIT license applies to the MATD7 integration and accompanying materials; third-party files retain their own notices.
