# Third-party notices

RecoveryLadder's own code and weights are under the [MIT License](LICENSE). This file lists what comes from others.

## Contained in this repository

| What | Where | From | License |
|---|---|---|---|
| The episode loop, a port of openpi's LIBERO client, and the policy server built on its serving code | `src/recoveryladder/loop.py`, `scripts/policy_server.py` | [openpi](https://github.com/Physical-Intelligence/openpi), `examples/libero/main.py` at 215abfb | Apache 2.0 |
| The adapter that follows Fast-RUA's interfaces, with its message encoder rewritten for Python 3.8 | `src/recoveryladder/handover/agent.py` | [Fast-RUA](https://github.com/roboterax/Fast-RUA) at 2f4056a | Apache 2.0 |
| Pictures and simplified meshes of the robot, its gripper and mount | `docs/assets`, `docs/demo/data` | [robosuite](https://github.com/ARISE-Initiative/robosuite) 1.4.1; the Panda's meshes originally from [franka_ros](https://github.com/frankaemika/franka_ros) | MIT; Apache 2.0 |
| Pictures and simplified meshes of the table's objects | `docs/assets`, `docs/demo/data` | [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) at f78abd6 | MIT, as distributed with LIBERO |
| Source Serif 4 | `style/fonts` | [Adobe](https://github.com/adobe-fonts/source-serif) | SIL Open Font License 1.1 (`style/fonts/OFL.txt`) |

A copy of the Apache License 2.0 is at <https://www.apache.org/licenses/LICENSE-2.0>. Changes to the files listed under it are described at the top of each file.

## Downloaded by the setup scripts, not contained here

| What | License |
|---|---|
| π0.5's weights for LIBERO, from openpi | Apache 2.0; built on PaliGemma, under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) |
| LIBERO-PRO's swapped scenes ([data set](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro)) | CC BY 4.0 |
| [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224), base, patch 16, 224 px | Apache 2.0 |
| Fast-RUA and its model | Apache 2.0; see its repository for the model |
| [SAM 3](https://huggingface.co/facebook/sam3), used by Fast-RUA | SAM License, to be accepted by hand |

## Methods reimplemented here, without their code

- **Back on Track** ([arXiv 2610.19579](https://arxiv.org/abs/2610.19579)): the first rung. Written from the paper, independently of its authors.
- **Liveness value functions** ([arXiv 2605.11479](https://arxiv.org/abs/2605.11479)): the value's two-stage training.
- **DINO-WM** ([arXiv 2411.04983](https://arxiv.org/abs/2411.04983)): the world model's form.
