"""The first rung: Back on Track (arXiv 2610.19579), written here from the paper.

    features       what the value and the world model see: SigLIP2 embeddings of both cameras, and the policy's own state
    value          how far the policy is from success, learned from its own episodes; high means trouble
    alarm          rings when the value is too high for this moment of the episode
    world_model    the next state from the state and an action
    planner        small corrections of the policy's actions, searched in the world model for the lowest value
    checkpoint     the three together, for one task

The choices the paper leaves open are listed in docs/architecture.md.
"""
