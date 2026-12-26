# Tables

Written by `scripts/report/tables.py` from the ledgers in this folder. Intervals are 95 % Wilson intervals.

## Askew scenes, validation

| task | episodes | pi0.5 alone | + corrections | + corrections, stop rule |
|---|---:|---:|---:|---:|
| t0, open the middle drawer of the cabinet | 300 | 57.7 % (52 to 63) | 90.0 % (86 to 93) | 86.0 % (82 to 89) |
| t3, open the top drawer and put the bowl inside | 300 | 46.7 % (41 to 52) | 40.0 % (35 to 46) | 44.7 % (39 to 50) |
| t5, push the plate to the front of the stove | 300 | 60.3 % (55 to 66) | 49.7 % (44 to 55) | 63.0 % (57 to 68) |
| t9, put the wine bottle on the rack | 300 | 52.0 % (46 to 58) | 67.3 % (62 to 72) | 71.3 % (66 to 76) |
| **mean** | 1200 | **54.2 %** | **61.8 %** | **66.3 %** |

- + corrections against pi0.5 alone: +7.6 points (95 % interval +4.6 to +10.6); 241 of 550 failures turned into successes, 150 of 650 successes into failures
- + corrections, stop rule against + corrections: +4.5 points (95 % interval +2.9 to +6.2); 80 of 459 failures turned into successes, 26 of 741 successes into failures
- + corrections, stop rule against pi0.5 alone: +12.1 points (95 % interval +9.0 to +15.1); 263 of 550 failures turned into successes, 118 of 650 successes into failures
- corrections made: 21,432 without the rule, 4,074 with it (-81 %)
- stopped: 469 of 1200 episodes, of which 101 still succeeded

## Askew scenes, test split (t0 only, corrections without the rule)

| task | episodes | pi0.5 alone | + corrections |
|---|---:|---:|---:|
| t0, open the middle drawer of the cabinet | 300 | 58.7 % (53 to 64) | 92.0 % (88 to 95) |

## Swapped scenes, seeds 0 to 19

| task | episodes | pi0.5 alone | + corrections | + corrections, stop rule |
|---|---:|---:|---:|---:|
| t0, open the middle drawer of the cabinet | 20 | 0.0 % (0 to 16) | 0.0 % (0 to 16) | 0.0 % (0 to 16) |
| t3, open the top drawer and put the bowl inside | 20 | 100.0 % (84 to 100) | 70.0 % (48 to 85) | 90.0 % (70 to 97) |
| t5, push the plate to the front of the stove | 20 | 0.0 % (0 to 16) | 0.0 % (0 to 16) | 0.0 % (0 to 16) |
| t9, put the wine bottle on the rack | 20 | 0.0 % (0 to 16) | 0.0 % (0 to 16) | 0.0 % (0 to 16) |
| **mean** | 80 | **25.0 %** | **17.5 %** | **22.5 %** |

- t0: 20 of 20 stopped, at step 80 in the median
- t3: 5 of 20 stopped, at step 123 in the median
- t5: 20 of 20 stopped, at step 64 in the median
- t9: 20 of 20 stopped, at step 88 in the median

## After the stop, askew: 10 stopped failures per task

| who takes over | t0 | t3 | t5 | t9 | together | seconds per episode |
|---|---:|---:|---:|---:|---:|---:|
| pi0.5 goes on | 0 / 10 | 0 / 10 | 2 / 10 | 0 / 10 | 2 / 40, 5.0 % (1 to 17) | 47 |
| back home, pi0.5 again | 6 / 10 | 9 / 10 | 5 / 10 | 8 / 10 | 28 / 40, 70.0 % (55 to 82) | 26 |

## After the stop, swapped: all 60 stopped failures of t0, t5, t9

| who takes over | t0 | t5 | t9 | together | seconds per episode |
|---|---:|---:|---:|---:|---:|
| pi0.5 goes on | 0 / 20 | 0 / 20 | 0 / 20 | 0 / 60, 0.0 % (0 to 6) | 48 |
| back home, pi0.5 again | 0 / 20 | 0 / 20 | 0 / 20 | 0 / 60, 0.0 % (0 to 6) | 45 |
| agent, untrained model | 0 / 20 | 0 / 20 | 1 / 20 | 1 / 60, 1.7 % (0 to 9) | 350 |
| agent (Fast-RUA) | 17 / 20 | 11 / 20 | 12 / 20 | 40 / 60, 66.7 % (54 to 77) | 125 |

- Fast-RUA on seeds 0 to 9, the range of its training data: 20 / 30; on seeds 10 to 19: 20 / 30
- its rescues that still count after the hand has opened, risen and waited: 18 / 40 (t0 5 / 17, t5 9 / 11, t9 4 / 12)
