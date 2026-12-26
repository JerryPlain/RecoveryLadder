"""The askew setting: Back on Track's perturbation of LIBERO-Goal (arXiv 2610.19579, Sec. V-A and Table I).

    "we construct a perturbed evaluation setting by varying the initial manipulator configuration, which also reorients the
    wrist camera, and the initial x, y locations of objects in the scene. We tune the perturbation magnitudes by task
    difficulty: up to +-0.1 chi radians on joints 4 and 5, +-0.2 pi chi radians on the wrist roll joint, and
    [x +- upsilon, y +- upsilon] meters for object locations."

Every quantity is drawn independently and uniformly over its range, after LIBERO's official initial state is set and ten
settling steps have run; ten more settling steps follow. All movable objects are shifted, the fixtures stay.

Ours: a shift that pushes an object into another body is drawn again, as LIBERO's own placement does, because the two
would otherwise fly apart. The overlap is read from the simulator's contacts.
"""
import numpy as np

# Table I: (chi, upsilon) for LIBERO-Goal's tasks 0 to 9
MAGNITUDES = {0: (1.15, 0.02), 1: (2.00, 0.10), 2: (1.40, 0.04), 3: (1.15, 0.00), 4: (2.00, 0.10),
              5: (1.40, 0.04), 6: (1.40, 0.04), 7: (2.00, 0.10), 8: (1.85, 0.10), 9: (1.10, 0.02)}
ARM = (("robot0_joint4", 0.1), ("robot0_joint5", 0.1), ("robot0_joint7", 0.2 * np.pi))      # range = factor * chi
OVERLAP_MM = 1.0                                   # pushed deeper than this into another body is an overlap
MAX_DRAWS = 100


def sample(seed, chi, upsilon, objects, rejected=0):
    """One episode's perturbation: ({joint: radians}, {object: (dx, dy) in metres}). With ``rejected`` = k the offsets of
    the objects are those drawn after k rejected draws; the arm's stay the same."""
    rng = np.random.default_rng(seed)
    arm = {joint: float(rng.uniform(-f * chi, f * chi)) for joint, f in ARM}
    for _ in range(rejected + 1):
        shifts = {name: (float(rng.uniform(-upsilon, upsilon)), float(rng.uniform(-upsilon, upsilon)))
                  for name in sorted(objects)}
    return arm, shifts


def apply_episode(env, seed, chi, upsilon):
    """Apply an episode's perturbation, drawing the objects' offsets again while one overlaps another body. Returns the
    offsets applied and how many draws were rejected."""
    saved = env.sim.get_state().flatten()
    for rejected in range(MAX_DRAWS):
        arm, shifts = sample(seed, chi, upsilon, objects(env), rejected)
        if apply(env, arm, shifts) <= OVERLAP_MM:
            return arm, shifts, rejected
        env.sim.set_state_from_flattened(saved)
        env.sim.forward()
    raise RuntimeError(f"every one of {MAX_DRAWS} draws overlaps")


def objects(env):
    """The movable objects of a LIBERO task."""
    return sorted(env.env.objects_dict)


def apply(env, arm, shifts):
    """Add the offsets to the current state: joint angles and object positions only. Returns how much deeper (mm) an
    object is now pushed into another body than before."""
    before, sim = penetrations(env), env.sim
    for joint, delta in arm.items():
        sim.data.qpos[sim.model.get_joint_qpos_addr(joint)] += delta
    for name, (dx, dy) in shifts.items():
        start, _ = sim.model.get_joint_qpos_addr(env.env.objects_dict[name].joints[0])        # x, y, z, orientation
        sim.data.qpos[start] += dx
        sim.data.qpos[start + 1] += dy
    sim.forward()
    return new_overlap(before, penetrations(env)) * 1000


def penetrations(env):
    """From the current contacts: how deep (m) each pair of bodies with a movable object in it interpenetrates."""
    model, data = env.sim.model, env.sim.data
    movable = {obj.root_body for obj in env.env.objects_dict.values()}
    depth = {}
    for c in data.contact[:data.ncon]:
        pair = tuple(sorted((top(model, model.geom_bodyid[c.geom1]), top(model, model.geom_bodyid[c.geom2]))))
        if pair[0] != pair[1] and movable & set(pair):
            depth[pair] = max(depth.get(pair, 0.0), -c.dist)
    return depth


def new_overlap(before, after):
    """How much deeper (m) the pair that went deepest interpenetrates after than before; 0 if none did."""
    return max([d - before.get(pair, 0.0) for pair, d in after.items()] + [0.0])


def top(model, body):
    """The name of the top-level body that a body belongs to."""
    while model.body_parentid[body] != 0:
        body = model.body_parentid[body]
    return model.body_id2name(body)
