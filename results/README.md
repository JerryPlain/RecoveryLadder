# Results

One row per episode, and everything the README reports is computed from these files:

    python scripts/report/tables.py       writes tables.md
    python scripts/paper_figures/draw.py  draws the two large figures of the README

| File | Episodes | Columns |
|---|---|---|
| `askew_val.csv` | 1,200: tasks 0, 3, 5, 9 of the askew setting, validation | for each of `policy` (π0.5 alone), `correct` (corrections to the end) and `ladder` (corrections that stop): success, steps, corrections; `ladder_first` and `ladder_stopped` are the steps of the first correction and of the stop |
| `askew_test_t0.csv` | 300: task 0, test | `policy` and `correct` only |
| `swapped_dev.csv` | 80: tasks 0, 3, 5, 9 of the swapped setting, seeds 0 to 19 | as `askew_val.csv` |
| `after_the_stop.csv` | 320: stopped failures, once per helper | `to` (who took over), `success`, `stop` (the step), `steps` and `turns` taken after it, `seconds`; `holds` (rescues of the agent): does it still count after the hand has let go? |
| `moments/` | 7 of them, step by step | the simulator's states, values and corrections up to the step where the endings part and in each of them, the actions sent to the arm, and the exchange between the agent and its environment, turn by turn: what the video and the demo page replay; `<episode>_pictures/` is what the agent saw, `<episode>_imagined.npz` where the world model saw the hand go in each correction |

**How to read `holds`.** LIBERO ends an episode as soon as its rule is met. `scripts/let_go.py` plays each rescue again to that step, opens the
hand for 15 steps, raises it for 25, waits for 20, and asks the rule again. The bottle (t9) falls if it was still being held. The drawer (t0) counts as
open from 14 cm; raising the hand pulls it back a little, so that only 5 of 17 still count although all 17 stay open by 9 to 16 cm.

**The seven recorded episodes are not typical ones.** The three swapped ones (`t0_s17`, `t5_s18`, `t9_s18`) were chosen among the agent's rescues that still
count after the hand has let go, at seeds outside its training data. The four askew ones (`t0_val241`, `t3_val181`, `t5_val058`, `t9_val260`) were chosen
among the failures of their tasks that a single correction turns into a success, because the difference is easy to see there.
