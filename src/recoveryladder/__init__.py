"""RecoveryLadder: how much help does a failing robot policy need?

A frozen policy (pi0.5) acts. When it is about to fail, help comes in rungs, each used only if the one below was not enough:

    correct    an alarm, and small corrections found by planning in a learned world model
    stop       the rule that says a correction has stopped helping, so that it is time to climb
    handover   the episode taken over where it stands by someone else: a robot-use agent, or the policy starting again

    episodes, perturb    the episodes, in two settings: the arm starts askew; objects have changed places
    loop                 one episode, step for step as openpi's own client runs it, with the ladder in it
    runs, stats          one directory per run; intervals for success rates
"""

__version__ = "0.1.0"
