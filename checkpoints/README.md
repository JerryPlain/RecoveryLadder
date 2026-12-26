# Checkpoints

The first rung's weights, one folder per task: `t0`, `t3`, `t5`, `t9`. They are assets of the release
[`weights-v1.0`](https://github.com/JerryPlain/RecoveryLadder/releases/tag/weights-v1.0), not repository files:

    bash setup/fetch_weights.sh          # all four, 0.6 GB, checked against SHA256SUMS
    bash setup/fetch_weights.sh t9       # one of them

| File, in every folder | What it is | Size |
|---|---|---|
| `value_0.pt` … `value_4.pt` | the five value networks | 7 MB each |
| `world_model.pt` | the world model, with its standardization | 118 MB |
| `action_basis.npz` | the 13 directions of a correction, and how far recorded actions vary along each | 7 KB |

The `.json` beside each network is tracked here: the data and settings it was trained with, and its last losses. All of them were trained on 200 episodes of
π0.5 per task, from the training split of the askew setting. None has seen a swapped scene.
