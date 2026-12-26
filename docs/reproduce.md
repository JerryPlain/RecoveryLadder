# Reproduction

Every number in the README, from the command that made its episodes. Jobs are written for Slurm and NVIDIA A40s; without Slurm, replace
`sbatch slurm/simulate.sbatch` by `"$LIBERO_PYTHON"` and `sbatch slurm/models.sbatch` by `"$MODELS_PYTHON"` after `source setup/env.sh`.

A run writes one folder, `runs/<setting>/<experiment>/<date>_<tag>/`, with its configuration, the code version, tables, videos, and every state and
action. `--debug` writes to `runs_debug/` instead.

## 0 · Install

```bash
bash setup/install.sh            # openpi 215abfb, LIBERO f78abd6, LIBERO-PRO's scenes, π0.5, SigLIP 2
bash setup/fetch_weights.sh      # or train them: section 5
bash setup/check.sh
```

`LADDER_EXTERNAL` moves everything that is installed out of the repository. Two checks need no episode: `pytest` (no GPU, no weights), and
`scripts/check_models.py`, which measures the value and the world model on episodes that they were not trained on.

**Render on a GPU** (`MUJOCO_GL=egl`, the default). Software rendering draws slightly different pictures. The simulation stays the same bit for bit, but the
value of a step can move by several tenths, enough for the alarm to ring at another step. It is fine for `let_go.py` and the video, which only replay.

## 1 · The policy alone, corrections, corrections that stop

```bash
for t in 0 3 5 9; do
  sbatch slurm/simulate.sbatch scripts/evaluate.py --setting askew --split val --tasks $t --tag t${t}_policy
  sbatch slurm/simulate.sbatch scripts/evaluate.py --setting askew --split val --tasks $t --tag t${t}_correct --correct checkpoints --never-stop
  sbatch slurm/simulate.sbatch scripts/evaluate.py --setting askew --split val --tasks $t --tag t${t}_ladder --correct checkpoints
done
```

300 episodes per run. With `--paired-with <run>` every episode is also checked against another run: bit for bit the same until the first correction,
or until the stop. The swapped setting is the same with `--setting swapped --split dev`, 20 episodes per task.

## 2 · After the stop

```bash
sbatch slurm/simulate.sbatch scripts/hand_over.py --source runs/swapped/evaluate/<t0> <t5> <t9> --to policy  --draw 20 --tag policy
sbatch slurm/simulate.sbatch scripts/hand_over.py --source runs/swapped/evaluate/<t0> <t5> <t9> --to restart --draw 20 --tag restart
sbatch slurm/simulate.sbatch scripts/hand_over.py --source runs/askew/evaluate/<t0> <t3> <t5> <t9> --to restart --draw 10 --tag restart
```

`--draw` takes that many of each run's stopped failures, always the same ones.

**The agent** needs three GPUs of one node: Fast-RUA's 27-billion-parameter model on two, the segmentation model and the simulator on the third.

```bash
bash setup/install.sh agent                                 # then fetch the two models that it names
export AGENT_MODEL=<folder of Fast-RUA-27B-RL> VLLM_PYTHON=<python with vLLM 0.26>
SCRIPT=scripts/agent_check.py sbatch --gres=gpu:a40:1 slurm/agent.sbatch --source <run> --draw 1 --tag check --debug
sbatch slurm/agent.sbatch --source runs/swapped/evaluate/<t9> --draw 20 --tag t9_agent
"$LIBERO_PYTHON" scripts/let_go.py --source runs/swapped/hand_over/<t9_agent> --tag t9_agent       # does it still count? no GPU
```

The first `sbatch` plays a fixed script through the whole chain without a language model. The untrained agent of the comparison is the same command with
another model: `AGENT_MODEL` its folder, `AGENT_NAME` its name.

## 3 · Tables and figures

```bash
pip install -e ".[report]"
python scripts/report/tables.py
python scripts/report/figures.py
```

These read the ledgers in [`results/`](../results), so they need none of the above.

## 4 · The video and the demo page

```bash
python scripts/report/moments.py t9_s18 --first <run> --ending policy=<run> restart=<run> agent=<run> correct=<run>     # one episode, collected
python scripts/report/moments.py t9_val260 --at 64 --first <run> --ending policy=<run> correct=<run>                   # the video's first act
python scripts/report/moments.py t0_val241 --at 54 --first <run> --ending policy=<run> correct=<run>                   # the page's comparison, too:
python scripts/report/moments.py t5_val058 --at 60 --first <run> --ending policy=<run> correct=<run>                   # failures that one correction
python scripts/report/moments.py t3_val181 --at 16 --first <run> --ending policy=<run> correct=<run>                   # rescues
for k in $(seq 0 23); do MUJOCO_GL=osmesa "$LIBERO_PYTHON" scripts/report/render_moment.py --out frames --part $k 24 & done; wait
"$MODELS_PYTHON" scripts/report/hero.py --frames frames                 # docs/assets/hero.mp4: side by side, explained
for k in $(seq 0 39); do MUJOCO_GL=osmesa "$LIBERO_PYTHON" scripts/report/clip.py --out clip --part $k 40 & done; wait
"$LIBERO_PYTHON" scripts/report/clip.py --out clip --encode             # docs/assets/clip.mp4: one shot, no words
MUJOCO_GL=osmesa "$LIBERO_PYTHON" scripts/report/render_stills.py t5_val277 --out stills
"$MODELS_PYTHON" scripts/report/figures.py --scenes stills              # with the two figures that show scenes
"$MODELS_PYTHON" scripts/report/pipeline.py --scenes stills             # the figure of the method
"$MODELS_PYTHON" scripts/report/harness.py                              # the figure of the agent
MUJOCO_GL=osmesa "$LIBERO_PYTHON" scripts/report/imagine.py t0_s17 t9_s18 t5_s18 --draw seen     # where the world model saw the hand go:
"$MODELS_PYTHON" scripts/report/imagine.py t0_s17 t9_s18 t5_s18 --from seen                      # results/moments/<episode>_imagined.npz
MUJOCO_GL=osmesa "$LIBERO_PYTHON" scripts/report/export_demo.py t0_s17 t9_s18 t5_s18     # docs/demo/data
python -m http.server -d docs                                           # the page, at localhost:8000
```

The seven episodes are in [`results/moments`](../results/moments), so all but the first five lines work without any run.

## 5 · Train the first rung

For task 0; about eight hours of an A40 in all.

```bash
sbatch slurm/simulate.sbatch scripts/evaluate.py --setting askew --split train --tasks 0 --tag t0_train      # 200 episodes of π0.5
sbatch slurm/simulate.sbatch scripts/replay.py --source runs/askew/evaluate/<run> --tag t0_train             # what it saw at every step
sbatch slurm/models.sbatch scripts/encode.py runs/askew/inputs/<run>
MEMBERS=1 sbatch --export=MEMBERS slurm/models.sbatch scripts/train_value.py --features runs/askew/inputs/<run> --out checkpoints/t0
sbatch slurm/models.sbatch scripts/train_world_model.py --features runs/askew/inputs/<run> --out checkpoints/t0
```

The value takes some 4.5 hours with its five networks side by side, the world model 3.2.
