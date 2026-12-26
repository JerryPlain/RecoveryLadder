# Architecture

How the ladder is built, with every setting, and which choices are ours because the paper it follows is silent.
The code is short; each part names its file.

<p align="center"><img src="assets/pipeline.png" width="100%" alt="The pipeline in four parts. Watch: the policy acts, and the value V reads how far the state is from success. Correct: the world model imagines 256 changed action sequences, V scores them, the best one is executed. Judge: the drop of V that was promised against the drop that came. Hand over: to an agent; for comparison, the policy goes on or starts afresh."/></p>

| In the figure | Code |
|---|---|
| **a** Watch: the state, the value, the alarm | `correct/features.py`, `correct/value.py`, `correct/alarm.py` |
| **b** Correct: the search, the world model | `correct/planner.py`, `correct/world_model.py` |
| **c** Judge: the rule | `stop.py` |
| **d** Hand over | `handover/takeover.py`, `handover/agent.py` |
| The loop around them | `loop.py` |

Three processes take part. LIBERO's environment (Python 3.8) runs the episode; it starts a server for the policy (`scripts/policy_server.py`, JAX)
and one for the corrections (`scripts/correction_server.py`, PyTorch), both speaking openpi's websocket protocol.

## The episode

`loop.py` is openpi's own LIBERO client, step for step: 256 × 256 rendering, both images turned by 180° and resized to 224 × 224, ten
settling steps, a new chunk of actions every five steps, 300 steps at most. With no help and no perturbation it gives that client's
episodes bit for bit.

**Repeatable.** Which start state, where the fixtures stand, the perturbation and the policy's sampling noise each have their own seed, drawn
from (task, split, index). The policy's noise at a step comes from (episode seed, step), and so do the planner's random numbers. An episode does not
depend on those played before it. This needs deterministic GPU operations in JAX (`setup/env.sh`), at 0.23 s instead of 0.14 s per query.

## The first rung: small corrections

It follows Back on Track ([arXiv 2610.19579](https://arxiv.org/abs/2610.19579)), in the variant without extra play data.

### What it sees

One state is 1,544 numbers: the pooled [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) embeddings of the two camera images (768 each) and the
policy's own 8-number state (`correct/features.py`).

### The value: how far from success

`correct/value.py`. $V = 1 - 2\gamma^k$ when the policy, left alone, needs $k$ more steps: −1 is success, +1 is never, $\gamma = 0.993$. It is learned from
the policy's own episodes, labelled by nothing but whether they succeeded, with the liveness value's two stages
([arXiv 2605.11479](https://arxiv.org/abs/2605.11479)):

1. The last state of a success is labelled −1, every other state +1.
2. Labels come from the first network, clamped by what happened: a success is never rated closer than it was, a failure never closer than the
   steps it had left.

Both regress on $(1-\gamma) + \gamma \min\{\text{label},\, V(\text{next})\}$. Five networks of 1.85 M parameters, each with its own seed; the value is their mean.

| Setting | Value |
|---|---|
| Data | 200 episodes of π0.5 per task, askew, training split |
| Epochs per stage | 5,000 |
| Optimizer | AdamW, learning rate 1e-5 falling to 5e-6, weight decay 1e-4, batches of 512 |
| Replay buffer | 10,000 rows, prioritized with exponent 0.6, two updates per batch fed |

### The alarm

`correct/alarm.py`. It rings when the mean of the last three values exceeds $1 / (1 + e^{(t - 60)/10})$: at the start nothing is suspicious, and by
step 100 the policy should be close.

### The world model

`correct/world_model.py`. From a state and an action it predicts the next state. A four-layer transformer after [DINO-WM](https://arxiv.org/abs/2411.04983), 29.6 M
parameters, four tokens per step. It is trained on its own predictions: the squared errors of κ-step rollouts are summed, and κ grows over
1, 2, 4, 8, 16, with 20,000 updates each (AdamW, 3e-4 falling to 3e-5 within each stage, batches of 256).

### The planner

`correct/planner.py`. Corrections are drawn along the 13 directions in which recorded ten-step chunks vary most, so that a correction moves the way the
policy moves. The world model imagines ten steps for every candidate, the summed value scores them, and the cross-entropy method refits the draws. Five steps
of the best candidate are executed. The gripper is left to the policy.

### Choices that the paper leaves open

These are ours. Another reading of the paper may differ in any of them.

| Where | Choice |
|---|---|
| Encoder | SigLIP 2 base, patch 16, 224 px, pooled embedding |
| Value | the smoothing window at the start of an episode is shorter; stage 2 starts again from the same first weights |
| World model | one token per camera, one for the policy's state, one for the action; width 768, 12 heads; predicts the change of the state; states and actions standardized |
| World model | rollout lengths 1, 2, 4, 8, 16 with equal numbers of updates |
| Planner | 256 candidates, 26 elites, 5 rounds; mean and deviation refitted per direction; the best candidate of all rounds is executed |
| Planner | arm actions clipped to [−1, 1], as the controller does |
| Perturbation | an object pushed more than 1 mm into another body is drawn again |

## The rule: when to climb

`stop.py`, 28 lines. A correction at step $t$ promises the drop $V(s_t) - V(\hat s_{t+5})$ that the world model imagined. Five steps later the real drop is
known, and

$$\rho = \frac{V(s_t) - V(s_{t+5})}{V(s_t) - V(\hat s_{t+5})}.$$

A correction with $\rho < 1/4$ has fallen short. Two in a row end the corrections for this episode; the value is still computed, but nothing acts on it.
A promise below 0.01 cannot be judged and ends the row.

**Where the two numbers come from.** 1/4 is the usual constant of trust-region methods and was not tuned. "Two in a row" was chosen after looking at earlier
runs without the rule on the same validation episodes, where a single reading proved as noisy as the promises themselves: a light form of tuning, fixed
before the rule's own runs. Stopping after one shortfall was then run as a comparison. Its mean success is the same, 66.5 % against 66.3 % (difference +0.2, 95 %
interval −1.7 to +2.2).

## The second rung: hand over

`handover/takeover.py`. A stopped episode is **played back** from its start with its recorded actions, up to the step of the stop, and must match its
record bit for bit. Setting the recorded state would not do: the controller's goal and the gripper's command are not part of the simulator's
state. From there, whoever takes over steps the same simulator, for as many steps as were left plus 300.

- **The policy goes on**, asked for a new chunk at once.
- **A fresh start.** The hand opens (10 steps), rises to the height of the home pose, and the arm turns back joint by joint. Every step counts. Then the
  policy acts.
- **An agent.** [Fast-RUA](https://github.com/roboterax/Fast-RUA) ([arXiv 2612.06021](https://arxiv.org/abs/2612.06021)), unchanged and with the settings of its own LIBERO evaluation.
  Its language model writes Python against a small robot interface; its segmentation model measures the objects it names. `handover/agent.py`
  answers in the place of its simulator, so that the agent starts from the true moment and every step is recorded. Only what differs between two versions of
  robosuite is adapted there.

<p align="center"><img src="assets/harness.png" width="100%" alt="The agent's loop. Observation: the rules, the task, the pictures and what its last action brought back. Reasoning: a language model. Action: a piece of Python that uses tools to look, measure and move. Below, the stopped episode stands in for Fast-RUA's own simulator."/></p>

| In the figure | Whose | Where |
|---|---|---|
| **1** Read: the rules, the robot's functions, the task | Fast-RUA | its prompts, given word for word |
| The language model | Fast-RUA | its released weights; for the comparison, those of Qwen3.8, from which they were trained |
| **2** Write: the closed Python session | Fast-RUA | its sandbox; up to 60 replies in 30 minutes |
| **3** Act: look, measure, move | Fast-RUA | its robot functions, with SAM 3 for the outlines |
| The episode, from the very step of the stop | ours | `handover/agent.py` in the place of its simulator, `scripts/hand_over.py` around it |
