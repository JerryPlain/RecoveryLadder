<div align="center">

# RecoveryLadder

**Rescuing Failing VLA Policies with World Models and Robot-Use Agents**

[![Python](https://img.shields.io/badge/python-3.8%20%C2%B7%203.11-3776AB?logo=python&logoColor=white)](#1--install)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Policy](https://img.shields.io/badge/policy-%CF%800.5%2C%20frozen-6f42c1)](https://github.com/Physical-Intelligence/openpi)
[![Benchmark](https://img.shields.io/badge/benchmark-LIBERO%20%C2%B7%20LIBERO--PRO-2a9d8f)](#two-ways-to-fail)
[![Tests](https://github.com/JerryPlain/RecoveryLadder/actions/workflows/ci.yml/badge.svg)](https://github.com/JerryPlain/RecoveryLadder/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<a href="docs/assets/clip.mp4"><img src="docs/assets/clip.webp" width="100%" alt="A robot arm reaches for a bottle. Its red shadow, the policy alone, pushes the bottle over; the arm, lit in gold while it is corrected, grasps it and lays it on the rack. Then rack and cabinet trade places: the gold shadow, corrected again and again, never picks the bottle up, while the arm, lit in blue, takes it to the rack where that stands now."/></a>

<sub>Two recorded episodes. The arm lights up in <b>gold</b> while a small correction guides it, and in <b>blue</b> when the agent takes it. The shadow is
what would have happened otherwise: the policy alone in <b>red</b>, more and more small corrections in <b>gold</b>.</sub>

**[Interactive demo](https://jerryplain.github.io/RecoveryLadder/)** · **[Weights](https://github.com/JerryPlain/RecoveryLadder/releases/tag/weights-v1.0)** ·
**[Explained video](https://jerryplain.github.io/RecoveryLadder/#video)**

[Method](#method) · [Two ways to fail](#two-ways-to-fail) · [Results](#results) · [Limits](#what-it-does-not-show) · [Related work](#related-work) · [Getting started](#getting-started) · [Citation](#citation)

</div>

**How much help does a failing robot policy need?** Sometimes a small correction is enough, and sometimes it takes an agent. RecoveryLadder starts with the
small help: a few corrected steps, then the policy goes on. When that stops working, it notices, and hands the arm to an agent. The policy itself is never changed.

<p align="center"><img src="docs/assets/takeaway.png" width="100%" alt="When the arm is a little off, small corrections rescue 263 of 550 failures. When things have moved, they rescue 0 of 60, and an agent that takes over after two broken promises rescues 40 of 60."/></p>

- **The arm is a little off: a small correction can be enough.** What the task needs is where π0.5 expects it, but the hand comes in a few
  centimetres beside it. Bringing it back, a few steps at a time, rescues 263 of its 550 failures, 128 of them with one or two corrections.
- **Things have moved: it takes an agent.** A correction shifts the hand by centimetres, and the drawer now stands 30 cm away. Up to 55
  corrections in an episode rescue none of 60. An agent that looks again rescues **40 of 60**.
- **Broken promises tell when small corrections will not do.** Every correction promises a drop of the distance to success. If two in a row deliver
  less than a quarter of it, the robot stops correcting. That alone lifts success from 61.8 % to **66.3 %** (π0.5 alone: 54.2 %), with **81 %
  fewer** corrections.
- **The same moment for everyone.** A stopped episode is played back bit for bit, so that any number of helpers start from exactly the state,
  controller and gripper that the policy left behind.
- **The first rung, in the open.** An independent reimplementation of [Back on Track](https://arxiv.org/abs/2610.19579): value ensemble, world
  model and planner, with trained weights for four tasks.

## Method

<p align="center"><img src="docs/assets/pipeline.png" width="100%" alt="The pipeline in four parts. Watch: the policy acts, and the value V reads how far the state is from success. Correct: the world model imagines 256 changed action sequences, V scores them, the best one is executed. Judge: the drop of V that was promised against the drop that came. Hand over: to an agent; for comparison, the policy goes on or starts afresh."/></p>

Two small networks are learned for each task, both from 200 of the policy's own episodes:

| | reads | answers |
|---|---|---|
| **Value** $V$ | a state $s_t$ | how far is this from success? |
| **World model** $\varphi$ | a state $s_t$ and an action $a_t$ | what will the next state $\hat{s}_{t+1}$ be? |

**a · Watch.** [π0.5](https://github.com/Physical-Intelligence/openpi) acts with its released LIBERO weights; nothing here ever trains it. $V$, the mean of
five networks, reads every state. The alarm rings when it rises above a threshold that falls with time.

**b · Correct.** A planner, the cross-entropy method, searches for the change of the policy's next ten actions, a few centimetres in all, that brings $V$
down the most. It tries each candidate in $\varphi$, not on the robot. Five steps of the best one are executed, then the policy goes on.

**c · Judge.** A correction comes with a promise: the drop of the value that the world model imagined. Five steps later the real drop is known.

$$\text{share delivered} = \frac{V(s_t) - V(s_{t+5})}{V(s_t) - V(\hat{s}_{t+5})}$$

If two in a row deliver **less than a quarter**, small corrections are over for this episode. It is the ratio test of trust-region methods,
asked not of the size of a step but of a kind of help. It needs nothing that the corrections do not already compute.

<p align="center"><img src="docs/assets/stop_rule.png" width="100%" alt="The value over one episode, its threshold, three corrections with what they promised and delivered, and the stop"/></p>

<sub>The second episode of the [recorded runs](docs/assets/hero.mp4). The first correction delivers what it promised. The next two do not, and the rule stops them at step 82.</sub>

**d · Hand over.** From the step of the stop, an agent has the arm: [Fast-RUA](https://github.com/roboterax/Fast-RUA) looks through both cameras,
measures objects, writes code and runs it, for some two minutes on two GPUs. To know what the agent itself adds, the same stopped episodes are also played to the end
without it:

| for comparison | what it does | what it tells |
|---|---|---|
| **π0.5 goes on** | the same policy, left alone | would it have recovered anyway? |
| **Fresh start** | lets go, returns to the home pose, and the policy tries again | had it only strayed, or does it not know the way? |

### Inside the agent

<p align="center"><img src="docs/assets/harness.png" width="100%" alt="The agent's loop. Observation: the rules, the task, the pictures and what its last action brought back. Reasoning: a language model. Action: a piece of Python that uses tools to look, measure and move. Below, the stopped episode stands in for Fast-RUA's own simulator."/></p>

The agent works as in [ReAct](https://arxiv.org/abs/2210.03629): observation, reasoning, action, and what the action brings back is the next
observation. An action is a piece of code, as in [CodeAct](https://arxiv.org/abs/2402.01030): the model writes it whole, then it runs and uses several tools in
turn: go there, and only if the hand arrives, close it. The reasoning is not written down here, because the agent runs as its authors evaluate it, with
thinking switched off.

It is [Fast-RUA](https://github.com/roboterax/Fast-RUA) as released, and not only its weights: its instructions, its Python session, its robot
functions, its segmentation model and its motions are used unchanged. Ours is the blue box. It stands in for Fast-RUA's own simulator, so that the
agent wakes up in the middle of a failing episode and not at the start of a fresh one. The pictures, the code and the output are from the
second episode above, reply 12 of 16. The **[interactive demo](https://jerryplain.github.io/RecoveryLadder/)** plays no help, small corrections and
the agent side by side from the same moment, on four tasks, and then three rescues step by step: how $V$, the planner and the world model feed each other in each
small correction, with its own numbers and the hand where the world model saw it go next to where it went, and the agent's observation, reasoning and action in
every round, with each tool it uses and what comes back.

Every formula and setting, and each choice that the Back on Track paper leaves open: [`docs/architecture.md`](docs/architecture.md).

## Two ways to fail

<p align="center"><img src="docs/assets/settings.png" width="100%" alt="The usual scene, the askew start, and the swapped scene"/></p>

| Setting | What changes | Episodes per task | Tasks |
|---|---|---|---|
| **Askew** | Back on Track's perturbation: the arm's joints start twisted, objects are up to 4 cm off | 200 train · 300 validation · 300 test | t0, t3, t5, t9 |
| **Swapped** | [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO)'s position swap: same instruction, but what it needs stands elsewhere | 20 (seeds 0 to 19) | t0, t3, t5, t9 |

An episode is defined by its task, split and index alone, down to the policy's sampling noise. Run on its own, it comes out the same.

## Results

All numbers are on **validation** episodes and recomputed from the ledgers in [`results/`](results) by one script.

### Small corrections, and when to stop them

<p align="center"><img src="docs/assets/results.png" width="100%" alt="Success per task for the policy alone, with corrections, and with corrections that stop; and the number of corrections"/></p>

| askew, 300 episodes per task | π0.5 alone | + corrections | + corrections that stop |
|---|:---:|:---:|:---:|
| t0 · open the middle drawer | 57.7 | **90.0** | 86.0 |
| t3 · open the top drawer, put the bowl inside | **46.7** | 40.0 | 44.7 |
| t5 · push the plate to the stove | 60.3 | 49.7 | **63.0** |
| t9 · put the wine bottle on the rack | 52.0 | 67.3 | **71.3** |
| **mean success (%)** ↑ | 54.2 | 61.8 | **66.3** |
| corrections made ↓ | 0 | 21,432 | **4,074** |

- **Stopping beats never stopping** by 4.5 points (95 % interval 2.9 to 6.2) and the policy alone by 12.1 (9.0 to 15.1), paired by episode.
- **Corrections can hurt.** Without the rule they make two of the four tasks worse than no help at all. The rule wins back most of the loss
  on t3 and all of it on t5, for four points on t0.
- **It is not free of harm.** Against the policy alone, 263 of 550 failures became successes and 118 of 650 successes became failures.

### After the stop

| stopped failures rescued | askew (t0, t3, t5, t9) | swapped (t0, t5, t9) |
|---|:---:|:---:|
| *for comparison:* π0.5 goes on | 2 / 40 | 0 / 60 |
| *for comparison:* fresh start, π0.5 again | 28 / 40 | 0 / 60 |
| agent, general model not trained for robots | – | 1 / 60 |
| agent, Fast-RUA | – | **40 / 60** |

- **Askew, the policy mostly needs a better start.** Put back in its usual start pose, it succeeds in 28 of 40. How an agent does here
  has not been measured: the two open cells.
- **Swapped, what it learned to do no longer fits.** Alone it fails all 60 of these episodes, and the first rung stops itself in all 60. On t0 the
  hand goes to where the drawers used to be, in all 20. On t5 and t9 it gets near the plate or the bottle and does not do the task. It
  takes someone who looks again.
- **Tools are not enough.** The same tools in the hands of a general 27-billion-parameter model rescue one episode of 60.

Per task, with intervals and times: [`results/tables.md`](results/tables.md).

## What it does not show

- **A rescue counts when LIBERO says so**, which can be before the hand has let go. Asked again after the hand has opened and risen, **18 of the 40**
  still count: 9 of 11 plates, 4 of 12 bottles and 5 of 17 drawers. All 17 drawers stay open, but 12 slip back below LIBERO's mark (`scripts/let_go.py`).
- **The rule knows when, not whom.** It tells that small corrections will not do. Whether it then takes an agent, or π0.5 would manage from a
  fresh start, it does not tell yet: which of the two settings an episode comes from is known to us, not to the robot.
- **The agent has practised.** Fast-RUA's training data contains these swapped tasks, at seeds between 0 and 9. It rescues 20 of 30 there and 20 of 30 on
  seeds 10 to 19, but that is still "an agent that knows such scenes", not "any agent".
- **On swapped t3 the policy needs no help**: it succeeds in 20 of 20, in 14 with corrections, and in 18 with corrections that stop.
- **Counting does almost as well.** Simply giving up after the eighth correction tells failures from successes about as reliably as the rule. The
  rule knows some 16 steps earlier.
- **The numbers come from the research code** that this repository was distilled from. The policy, the corrections and the stop rule have
  been run from here on ten askew t9 episodes: all 1,571 steps and 17 corrections equal the recordings bit for bit. The agent has not.
- **Validation, simulation, four tasks.** "Two in a row" was chosen on earlier runs of the same validation episodes; stopping after one shortfall does
  equally well on average (66.5 %). Only the first rung without the rule has been run on test episodes, for t0: 58.7 % to 92.0 %. That split was used
  twice; an earlier value network gave 90.0 %.

## Related work

Neither correcting a frozen policy nor calling an agent when it fails is our idea.

- **Small corrections.** [Back on Track](https://arxiv.org/abs/2610.19579) steers a frozen policy with a value and a world model; it is our first rung.
  [ProbeAct](https://arxiv.org/abs/2606.09740) needs no training: it notices a failed try and keeps the policy from repeating it at the same place.
- **An agent beside a frozen policy.** [PICA](https://arxiv.org/abs/2610.14117) learns from the policy's own features when to call one.
  [RoboVerify](https://arxiv.org/abs/2611.40769) lets one take over after a failure and check its own work, so that cheaper models can rescue too.
  [PLAMI](https://arxiv.org/abs/2612.19034) has one plan, watch and step in, and [Agent on Guard](https://arxiv.org/abs/2611.30101) learns when to
  step in and when to hand back.
- **When to hand over.** [AEGIS](https://arxiv.org/abs/2606.06660) calls a stronger policy when a probe in the weaker one says so.
  [Boundary-Aware Policy Learning](https://arxiv.org/abs/2611.32238) trains the policy for the handover.
  [RESCUE](https://arxiv.org/abs/2610.13516) replays alarms with and without help, and finds that what can be rescued depends on the help as much as on the state.

What RecoveryLadder adds is small: it tells that small corrections have run out **from what they delivered against what they promised**, with one
rule for all tasks and no language model asked, and it compares what can follow from exactly the same moment.

## Getting started

Step 1 needs no GPU and step 4 no installation beyond this package. The others were run on NVIDIA A40s under Slurm; every job is a plain Python
script that runs without it too.

#### 1 · Install

```bash
git clone https://github.com/JerryPlain/RecoveryLadder.git && cd RecoveryLadder
bash setup/install.sh                 # openpi, LIBERO, LIBERO-PRO's scenes and π0.5, into external/
bash setup/fetch_weights.sh           # the first rung for four tasks, 0.6 GB
bash setup/check.sh                   # is everything in place?
source setup/env.sh
```

The simulator needs Python 3.8 (`$LIBERO_PYTHON`), the models 3.11 (`$MODELS_PYTHON`). The scripts start the servers they need by themselves.

#### 2 · Climb the first rungs

```bash
# the policy alone, then with corrections that stop: twenty episodes each
"$LIBERO_PYTHON" scripts/evaluate.py --setting askew --split val --tasks 9 --limit 20 --tag t9_policy
"$LIBERO_PYTHON" scripts/evaluate.py --setting askew --split val --tasks 9 --limit 20 --tag t9_ladder \
    --correct checkpoints
```

Each run writes one folder under `runs/`, with videos, tables, and every state and action. Add `--never-stop` for Back on Track as it is.

#### 3 · Hand over

```bash
"$LIBERO_PYTHON" scripts/evaluate.py --setting swapped --split dev --tasks 9 --tag t9_ladder \
    --correct checkpoints
"$LIBERO_PYTHON" scripts/hand_over.py --source runs/swapped/evaluate/*_t9_ladder \
    --to restart --draw 20 --tag t9_restart

bash setup/install.sh agent           # Fast-RUA; it says which models to fetch by hand
sbatch slurm/agent.sbatch --source runs/swapped/evaluate/*_t9_ladder --draw 20 --tag t9_agent
```

#### 4 · Regenerate the tables and figures (CPU, seconds)

```bash
pip install -e ".[report]"
python scripts/report/tables.py       # results/tables.md, from the per-episode ledgers
python scripts/report/figures.py      # docs/assets
```

#### 5 · Train the first rung for another task

Play 200 training episodes, encode them, train five value networks and a world model: under a day on one A40. Every command is in
[`docs/reproduce.md`](docs/reproduce.md).

## Repository structure

```
RecoveryLadder/
├── src/recoveryladder/
│   ├── correct/        value, world model, planner, alarm: the first rung
│   ├── stop.py         the rule that ends it
│   ├── handover/       an episode taken over where it stands; the adapter to Fast-RUA
│   └── loop.py         one episode, step for step as openpi's own client runs it
├── scripts/            evaluate, hand over, train; report/ makes every table, figure and the video
├── results/            per-episode ledgers, the tables, five recorded episodes
├── checkpoints/        how the released weights were made, and their checksums
├── setup/  slurm/      pinned installation; the jobs
├── docs/               architecture, reproduction, the demo page
└── tests/              no GPU, data or weights needed
```

## What comes next

- **All ten tasks** of LIBERO-Goal, and the test episodes, once every rule is fixed.
- **From rescue to skill**: keep what an agent did once, and use it without the agent the next time.
- **A real robot**: a Franka arm.

## Citation

```bibtex
@software{zhou2026recoveryladder,
  author = {Zhou, Shijie},
  title  = {{RecoveryLadder}: Rescuing Failing VLA Policies with World Models and Robot-Use Agents},
  url    = {https://github.com/JerryPlain/RecoveryLadder},
  year   = {2026},
}
```

If you cite it, a ⭐ on the repository would be much appreciated. Issues and pull requests are welcome.

## Acknowledgements and license

Built on [openpi](https://github.com/Physical-Intelligence/openpi) and its π0.5, [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO),
[LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO), [Fast-RUA](https://github.com/roboterax/Fast-RUA),
[SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) and [DINO-WM](https://github.com/gaoyuezhou/dino_wm). The first rung
follows [Back on Track](https://arxiv.org/abs/2610.19579); this reimplementation is independent of its authors, and so are its mistakes. Code and
weights under the [MIT License](LICENSE); what comes from others is listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
