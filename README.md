<div align="center">

# RecoveryLadder

**Rescuing Failing VLA Policies with World Models and Robot-Use Agents**

[![Python](https://img.shields.io/badge/python-3.8%20%C2%B7%203.11-3776AB?logo=python&logoColor=white)](#1--install)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Policy](https://img.shields.io/badge/policy-%CF%800.5%2C%20frozen-6f42c1)](https://github.com/Physical-Intelligence/openpi)
[![Benchmark](https://img.shields.io/badge/benchmark-LIBERO%20%C2%B7%20LIBERO--PRO-2a9d8f)](#experimental-setup)
[![Tests](https://github.com/JerryPlain/RecoveryLadder/actions/workflows/ci.yml/badge.svg)](https://github.com/JerryPlain/RecoveryLadder/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<a href="docs/assets/clip.mp4"><img src="docs/assets/clip.webp" width="100%" alt="Animation of two episodes. In the first, a robot arm reaches for a bottle. A red transparent arm, the policy alone, pushes the bottle over, while the corrected arm in gold grasps it and lays it on the rack. In the second, the rack and the cabinet have swapped places. A gold transparent arm, which is corrected again and again, never picks the bottle up, while the arm that the agent controls puts it on the rack in its new place."/></a>

<sub>Two recorded episodes in simulation. The arm turns <b>gold</b> while it is corrected and <b>blue</b> when the agent takes over. The transparent
arm shows the same episode without this help, in <b>red</b> with the policy alone and in <b>gold</b> with more and more small corrections.</sub>

**[Interactive demo](https://jerryplain.github.io/RecoveryLadder/)** · **[Weights](https://github.com/JerryPlain/RecoveryLadder/releases/tag/weights-v1.0)** ·
**[Explained video](https://jerryplain.github.io/RecoveryLadder/#video)**

[Motivation](#motivation) · [Method](#method) · [Results](#results) · [Limitations](#limitations) · [Getting started](#getting-started) · [Related work](#related-work) · [Citation](#citation)

</div>

A robot policy that was trained on demonstrations often fails when the scene differs from what it has seen, for example because the arm starts in an
unusual pose or a cabinet stands in another place. The usual remedy is to collect more data and to train the policy again. RecoveryLadder leaves the
policy unchanged and helps it while it is acting.

The help comes in two stages:

1. **Small corrections.** The robot changes the next few movements of the policy by a few centimetres. This is cheap, but it can only repair small errors.
2. **A robot-use agent.** When the corrections no longer help, a language model takes over the arm. It looks at the camera images and writes code to move
   the robot. It can deal with a changed scene, but it needs about two minutes for one attempt.

We tested this in simulation on four tasks of the [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) benchmark with
[π0.5](https://github.com/Physical-Intelligence/openpi), a published vision-language-action model (VLA):

- When the arm starts in a twisted pose, π0.5 alone succeeds in 54.2 % of the episodes. Small corrections raise this to 61.8 %, and to 66.3 % if they are
  stopped as soon as they no longer help.
- When objects have swapped places, small corrections rescue none of 60 failed episodes. The agent rescues 40 of them, although only 18 of these rescues
  still count [after the hand has let go](#limitations).

The small corrections follow the paper [Back on Track](https://arxiv.org/abs/2610.19579), which we reimplemented independently of its authors, and the
agent is the released [Fast-RUA](https://github.com/roboterax/Fast-RUA). Our own part is the rule that stops the corrections, and a comparison in
which every kind of help starts from exactly the same state.

## Motivation

Small corrections are enough if the hand arrives a few centimetres beside a drawer handle, but not if the cabinet has been moved and the drawer is now
30 cm away. Without a rule that stops it, the robot continues to correct until the episode is over. One could call an agent in every case, but its
language model occupies two GPUs and needs minutes, which is expensive for a small error.

It is therefore useful to begin with small corrections and to detect during the episode that they are no longer enough. The corrections themselves
provide the information for this. They are computed with a *world model*, a network that predicts where an action will lead. Each correction is chosen
because this model predicts an improvement, and a few steps later the actual improvement can be measured. If it is repeatedly much smaller than
predicted, more corrections will probably not help either.

## Method

<p align="center"><img src="docs/assets/pipeline.png" width="100%" alt="Pipeline in five parts. a: the frozen policy proposes ten actions, and a value estimates from images and arm state how far the robot is from success; an alarm rings at step 56. b: a world model predicts the outcome of 256 changed action sequences, and the best one is executed. c: the measured fall of the value is compared with the predicted one, and after two disappointments the corrections stop. d: from the stop, the policy goes on, makes a fresh start, or the agent takes over; only the agent succeeds. e: the agent Fast-RUA writes Python that looks, measures and moves."></p>

<sub>A value function watches the policy (a). When an alarm rings, small corrections are searched in a world model (b). If they do not keep what was predicted, they stop (c), and somebody else continues from there (d), for example an agent that writes code (e).</sub>

<details>
<summary>What each part of the figure shows</summary>
<br>

- **(a)** The frozen policy π<sub>0.5</sub> proposes ten actions, of which five are executed. A value V estimates from the camera images and the arm state how many steps the robot still needs. It is the mean of five networks, trained on 200 episodes of the policy per task that are only labelled as success or failure (ℓ = −1 for the last state of a success, +1 for all others at the start). When the mean of the last three values rises above the threshold, an alarm starts a correction, here at step 56.
- **(b)** A correction adds a small change to the policy's actions, along the 13 directions in which recorded actions vary most. The world model φ predicts ten steps for each of 256 candidates, V scores the predicted states, and the best 26 set the next round. The picture shows the predicted paths of the hand in the first round.
- **(c)** After five steps, ρ compares how much the value has fallen with how much the world model had predicted. Two corrections in a row with ρ below one quarter end the corrections.
- **(d)** From the stop, the episode is continued in several ways that start from exactly the same state: the policy goes on, the arm returns home and the policy starts again, or an agent takes over.
- **(e)** The agent is the released <a href="https://github.com/roboterax/Fast-RUA">Fast-RUA</a> with 27 billion parameters, which we use unchanged. In each round, its language model reads the printed results and pictures of the last round and answers with a short piece of Python. The code calls functions that take pictures, measure objects with SAM 3 and the depth image, or move the arm. Three of its 16 replies are shown, without the print calls and one picture call. In reply 12 it uses the grip angle from reply 10 and a position that it read from the picture in reply 11 (blue). For comparison, the same functions are given to Qwen3.8, the general language model from which Fast-RUA was trained.

</details>

We explain the five parts with one recorded episode (the second one in [this video](docs/assets/hero.mp4)). The instruction is "put the wine bottle on the
rack", but the rack has swapped places with the cabinet, and the bottle with the bowl. All formulas and settings are listed in
[`docs/architecture.md`](docs/architecture.md), and the [interactive demo](https://jerryplain.github.io/RecoveryLadder/) shows three rescues step by step.

### (a) Watching the policy

π0.5 receives two camera images, the pose of the arm and the instruction, and returns the next ten actions. The robot executes five of them and then
asks again. The policy does not report when something goes wrong, so the robot needs another signal.

This signal is the *value function* $V$, a small network that estimates at every step how far the robot is from success, between −1 (the task is done) and
+1 (it will never be done). It is trained for each task on 200 episodes of the policy, and one only needs to know whether each of them succeeded.

A correction starts when $V$ rises above a threshold. The threshold falls during the episode, because a robot that is still far from success after 100
steps has probably run into a problem. In the example, the alarm rings at step 56, while the hand is reaching for the bottle.

### (b) Searching for a correction

The robot now needs a better movement than the one that the policy proposes. Trying several movements on the robot itself could do harm, so they are
tried in a *world model* $\varphi$, a second network that predicts the next state from the current state and an action.

The search uses the *cross-entropy method*. It draws 256 small random changes of the ten proposed actions, and the world model predicts the next ten states
for each of them. The changes are ranked by the sum of $V$ over these states, and the next 256 are drawn around the best 26. After five rounds, the robot
executes the first five actions of the best sequence, and then π0.5 goes on.

### (c) Stopping the corrections

The world model can be wrong, and a movement that looks good in the prediction may change nothing or even do harm. Our rule therefore compares each
prediction with the outcome. Before a correction, the world model predicts the value after five steps, $`V(\hat{s}_{t+5})`$. Five steps later, the
actual value $`V(s_{t+5})`$ is known, and the ratio

$$\rho = \frac{V(s_t) - V(s_{t+5})}{V(s_t) - V(\hat{s}_{t+5})}$$

says how much of the predicted decrease has been reached. If it is **below one quarter in two corrections in a row**, the robot makes no more
corrections in this episode. The same ratio is used in *trust-region methods* in optimization, where it decides how large the next step may be. The
rule needs no additional network.

In the example, the first correction works as predicted ($`\rho = 1.04`$). During the second one the value rises, and the third one has no effect, so the
corrections are stopped at step 82.

### (d) Continuing from the stop

An agent now takes over the arm. To see how much it contributes, we also continued the stopped episodes without it. Either the policy goes on without any
help, or it makes a *fresh start*, for which the gripper opens, the arm returns to its home pose and the policy tries again.

All continuations start from exactly the same state, including the controller and the gripper. To reach it, the episode is replayed with the recorded
actions, and the replay has to match the recording bit for bit.

### (e) The agent

If the objects stand in other places, the robot has to look again and find out where everything is. For this we use Fast-RUA, a language model with 27
billion parameters that its authors trained to control robots. It works in rounds, as in [ReAct](https://arxiv.org/abs/2210.03629). In each round it
receives the results of its last action, decides what to do next, and answers with a short piece of Python, as in
[CodeAct](https://arxiv.org/abs/2402.01030). The code calls functions of three kinds:

| Functions | What they do |
|---|---|
| `look`, `state` | take a camera image, with a grid of pixel coordinates if wanted, and read the pose of the arm |
| `find`, `measure`, `to_world` | outline an object with the segmentation model SAM 3, and compute its place and size with the depth image |
| `goto`, `gripper`, `home` | move the hand on a straight line, open or close the gripper, return to the home pose |

In the example, the agent measures the bottle in its tenth reply and learns that the hand has to turn by −24&deg;. In the next reply it reads the position
of a point on the bottle from the image. In the twelfth, it moves the hand there and closes the gripper, but only if the hand has arrived.

We use Fast-RUA unchanged, except that our stopped episode replaces its simulator. For comparison, the same functions are given to Qwen3.8, the general
language model from which Fast-RUA was trained.

## Experimental setup

<p align="center"><img src="docs/assets/settings.png" width="100%" alt="Three pictures of the same table. On the left the usual scene of LIBERO-Goal, in the middle the askew setting with a twisted arm, and on the right the swapped setting, in which the rack and the cabinet have swapped places."/></p>

We use four tasks of LIBERO-Goal, which keep their numbers from the benchmark (t0, t3, t5 and t9), in two settings:

| Setting | What is different | Episodes per task | Tasks |
|---|---|---|---|
| **Askew** | The joints of the arm start twisted, and objects are shifted by up to 4 cm, as in Back on Track | 200 train · 300 validation · 300 test | t0, t3, t5, t9 |
| **Swapped** | Objects that the task needs have swapped places with others, as in [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO). The instruction stays the same | 20 (seeds 0 to 19) | t0, t3, t5, t9 |

A single episode can be repeated with the same result, because all its random numbers depend only on the task, the split and the index of the episode.

## Results

<p align="center"><img src="docs/assets/results.png" width="100%" alt="Results in six parts. a: value over the steps of 300 episodes. b: success rates on four tasks, on average 54 per cent for the policy alone, 62 with corrections and 66 with corrections that stop. c: number of corrections, 21,432 without and 4,074 with the rule. d: rescued and lost episodes per task. e: differences with confidence intervals. f: stopped failures that were rescued; when objects have swapped places, the agent rescues 40 of 60 and the policy none."></p>

<sub>The value function (a), corrections with and without the stop rule (b to e), and what happens after the stop (f).</sub>

<details>
<summary>What each part of the figure shows</summary>
<br>

- **(a)** The value in 300 episodes of the policy on the bottle task, averaged over three steps. The alarm rings in 142 of 144 failures, but also in 95 of 156 successes.
- **(b)** Success rates when the arm starts twisted, with 95 % confidence intervals. Without the stop rule, corrections lower the success rate on t3 and t5.
- **(c)** The number of corrections in each of the 1,200 episodes. The rule avoids 81 % of them.
- **(d)** Episodes whose outcome differs from that of the policy alone.
- **(e)** Differences of the mean success rate, with 95 % confidence intervals, paired by episode.
- **(f)** Each cell is one stopped failure, continued from the same state. When the arm was only twisted, a fresh start rescues 28 of 40 episodes. When objects have swapped places, the policy rescues none, and the agent Fast-RUA rescues 40 of 60. White dots mark the 18 rescues that still count after the gripper has opened and the hand has risen.

</details>

All numbers are from **validation** episodes. One script computes them from the files in [`results/`](results), which contain one row for each
episode. An episode is *rescued* if the policy alone fails in it but succeeds with the help.

### Small corrections with and without the stop rule

| askew, 300 episodes per task | π0.5 alone | + corrections | + corrections that stop |
|---|:---:|:---:|:---:|
| t0 · open the middle drawer | 57.7 | **90.0** | 86.0 |
| t3 · open the top drawer, put the bowl inside | **46.7** | 40.0 | 44.7 |
| t5 · push the plate to the stove | 60.3 | 49.7 | **63.0** |
| t9 · put the wine bottle on the rack | 52.0 | 67.3 | **71.3** |
| **mean success rate (%)** ↑ | 54.2 | 61.8 | **66.3** |
| corrections made ↓ | 0 | 21,432 | **4,074** |

<sub>95 % confidence intervals, paired by episode: corrections that stop are 4.5 points better than corrections without the rule (2.9 to 6.2) and 12.1
points better than the policy alone (9.0 to 15.1).</sub>

With the stop rule, the robot makes 81 % fewer corrections, and the success rate is higher. The reason is that corrections can also do harm. Without the
rule, t3 and t5 end up below the policy alone. With the rule, t3 recovers most of this loss and t5 all of it, but t0 loses four points.

Compared with the policy alone, 263 of its 550 failures are now rescued, and 128 of these needed only one or two corrections. On the other hand, 118 of
its 650 successes are lost.

### After the corrections have been stopped

| stopped failures that were rescued | askew (t0, t3, t5, t9) | swapped (t0, t5, t9) |
|---|:---:|:---:|
| *for comparison:* π0.5 goes on | 2 / 40 | 0 / 60 |
| *for comparison:* fresh start of π0.5 | 28 / 40 | 0 / 60 |
| agent with a general language model, not trained for robots | not measured | 1 / 60 |
| agent Fast-RUA | not measured | **40 / 60** |

When the arm starts twisted, the policy mostly needs a better starting position. After a fresh start, it succeeds in 28 of 40 stopped episodes.

When objects have swapped places, the policy alone fails in all 60 episodes. Without the rule, the robot makes up to 55 corrections in one episode and still
rescues none. In the drawer task, for example, the hand always goes to the place where the drawers used to be. A fresh start does not change this, whereas
the agent rescues 40 episodes. The functions for looking, measuring and moving are not sufficient for this, because the general language model
can call the same ones and rescued only one episode.

The results for each task, with confidence intervals and times, are in [`results/tables.md`](results/tables.md).

## Limitations

An episode counts as rescued as soon as LIBERO reports success, which can be before the hand has let go of the object. We therefore repeated the
rescues of the agent, opened the gripper and raised the hand at the end, and checked again (`scripts/let_go.py`). Only 18 of the 40 rescues still
counted. All 17 drawers stayed open, but 12 of them slipped back below the opening that LIBERO requires.

| rescued by the agent | drawer (t0) | plate (t5) | bottle (t9) | together |
|---|:---:|:---:|:---:|:---:|
| when LIBERO first reports success | 17 | 11 | 12 | 40 |
| after the gripper has opened and the hand has risen | 5 | 9 | 4 | 18 |

There are further limitations:

- The rule says when to stop the corrections, but not whether an agent or only a fresh start is needed afterwards. In these experiments we know from
  which setting an episode comes, but the robot does not.
- The training data of Fast-RUA contains the swapped tasks, with seeds between 0 and 9. It rescued 20 of 30 episodes with these seeds, and also 20 of
  the 30 episodes with the seeds 10 to 19. The result still holds only for an agent that has practised such scenes.
- On the swapped version of t3, the policy needs no help. It succeeds in all 20 episodes alone, in 14 with corrections, and in 18 with corrections
  that stop.
- A simpler rule, which gives up after the eighth correction, separates failures from successes about as reliably as ours. Our rule decides about 16
  steps earlier.
- The numbers come from the research code on which this repository is based. With this repository, we repeated ten askew episodes of t9 with
  corrections and the stop rule, and all 1,571 steps and 17 corrections match the recordings bit for bit. The agent has not been repeated in this way.
- The results are from simulation, four tasks and validation episodes. The condition "two in a row" was chosen on earlier runs of the same validation
  episodes, and stopping after a single failed correction works equally well on average (66.5 %). On test episodes, we have only run corrections
  without the rule on t0, where the success rate rose from 58.7 to 92.0 %. These episodes were used twice, the first time with an earlier value
  function, which reached 90.0 %.

## Getting started

Step 1 needs no GPU, and step 4 needs only this package. The other steps were run on NVIDIA A40 GPUs under Slurm, but every job is a plain Python
script that also runs without it.

#### 1 · Install

```bash
git clone https://github.com/JerryPlain/RecoveryLadder.git && cd RecoveryLadder
bash setup/install.sh                 # openpi, LIBERO, LIBERO-PRO's scenes and π0.5, into external/
bash setup/fetch_weights.sh           # value functions and world models for four tasks, 0.6 GB
bash setup/check.sh                   # checks the installation
source setup/env.sh
```

The simulator runs with Python 3.8 (`$LIBERO_PYTHON`) and the models with Python 3.11 (`$MODELS_PYTHON`). The scripts start the servers that they
need.

#### 2 · Run the policy with small corrections

```bash
# twenty episodes with the policy alone, then twenty with corrections and the stop rule
"$LIBERO_PYTHON" scripts/evaluate.py --setting askew --split val --tasks 9 --limit 20 --tag t9_policy
"$LIBERO_PYTHON" scripts/evaluate.py --setting askew --split val --tasks 9 --limit 20 --tag t9_ladder \
    --correct checkpoints
```

Each run writes a folder under `runs/` with videos, tables, and every state and action. With `--never-stop`, the corrections run without the stop
rule, as in Back on Track.

#### 3 · Continue the stopped episodes

```bash
"$LIBERO_PYTHON" scripts/evaluate.py --setting swapped --split dev --tasks 9 --tag t9_ladder \
    --correct checkpoints
"$LIBERO_PYTHON" scripts/hand_over.py --source runs/swapped/evaluate/*_t9_ladder \
    --to restart --draw 20 --tag t9_restart

bash setup/install.sh agent           # Fast-RUA; the script lists the models that have to be downloaded by hand
sbatch slurm/agent.sbatch --source runs/swapped/evaluate/*_t9_ladder --draw 20 --tag t9_agent
```

#### 4 · Regenerate the tables and figures (CPU, seconds)

```bash
pip install -e ".[report]"
python scripts/report/tables.py       # results/tables.md, from the files with one row per episode
python scripts/paper_figures/draw.py  # the two large figures above, needs lualatex and PyMuPDF
```

#### 5 · Train the networks for another task

Record 200 training episodes, encode them, and train five value networks and one world model. This takes less than a day on one A40, and all commands
are in [`docs/reproduce.md`](docs/reproduce.md).

## Repository structure

```
RecoveryLadder/
├── src/recoveryladder/
│   ├── correct/        small corrections: value function, world model, planner, alarm
│   ├── stop.py         the rule that stops them
│   ├── handover/       continues a stopped episode; the adapter to Fast-RUA
│   └── loop.py         one episode, step for step as openpi's own client runs it
├── scripts/            evaluation, handover and training; report/ makes every table, figure and the video
├── results/            one row per episode, the tables, seven recorded episodes
├── checkpoints/        how the released weights were made, and their checksums
├── setup/  slurm/      pinned installation; the jobs
├── docs/               architecture, reproduction, the demo page
└── tests/              no GPU, data or weights needed
```

## Related work

Correcting a frozen policy and calling an agent when it fails are both ideas from earlier work. [Back on Track](https://arxiv.org/abs/2610.19579)
steers a frozen policy with a value function and a world model, and our first stage follows it. [ProbeAct](https://arxiv.org/abs/2606.09740) needs no
training. It notices a failed attempt and keeps the policy from repeating it at the same place.

Several papers combine a frozen policy with an agent. [PICA](https://arxiv.org/abs/2610.14117) learns from the features of the policy when to call
one. In [RoboVerify](https://arxiv.org/abs/2611.40769), the agent takes over after a failure and checks its own work, so that cheaper models can
rescue as well. In [PLAMI](https://arxiv.org/abs/2612.19034), it plans, monitors and intervenes, and
[Agent on Guard](https://arxiv.org/abs/2611.30101) learns when to step in and when to hand back.

Others study the handover itself. [AEGIS](https://arxiv.org/abs/2606.06660) calls a stronger policy when a probe in the weaker one indicates it, and
[Boundary-Aware Policy Learning](https://arxiv.org/abs/2611.32238) trains the policy for the handover. [RESCUE](https://arxiv.org/abs/2610.13516)
replays alarms with and without help and finds that what can be rescued depends on the help as much as on the state.

RecoveryLadder adds a rule for the point at which small corrections no longer help. It compares their predicted effect with their actual effect, is the
same for all tasks and needs no language model. We also compare several ways to continue from exactly the same state.

## Future work

We plan to run all ten tasks of LIBERO-Goal, and the test episodes once every rule is fixed. We would also like to store what an agent did in a rescue
as a skill that the robot can use without the agent the next time, and to test the method on a real Franka arm.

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

This project builds on [openpi](https://github.com/Physical-Intelligence/openpi) and its policy π0.5,
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO),
[Fast-RUA](https://github.com/roboterax/Fast-RUA), [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) and
[DINO-WM](https://github.com/gaoyuezhou/dino_wm). The small corrections follow [Back on Track](https://arxiv.org/abs/2610.19579), and any mistakes in
our reimplementation are our own. Code and weights are released under the [MIT License](LICENSE), and what comes from others is listed in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
