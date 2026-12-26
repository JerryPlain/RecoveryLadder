# Code that stands in for the agent's language model in a check of everything else (slurm/agent.sbatch with SCRIPT=scripts/agent_check.py):
# pictures, outlines, measuring, moving and the gripper, through Fast-RUA's own calls, on task 3.
# %%
print(robot.task); print(robot.state()); robot.look('all', tile=True)
# %%
for what in ('black bowl', 'plate', 'wine bottle', 'top drawer handle'):
    thing = robot.measure(what); print(thing)
# %%
bowl = robot.measure('black bowl')
print(robot.goto((bowl.center[0], bowl.center[1], bowl.top + 0.15), pitch=90, grip='open'))
robot.look('all', tile=True, marks=[('world', tuple(bowl.center), 'bowl')])
# %%
bowl = robot.measure(bowl); print(bowl)
print(robot.gripper('close')); print(robot.gripper('open')); print(robot.home()); print(robot.state())
