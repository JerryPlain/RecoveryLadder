"""Write what the demo page (docs/index.html) replays: the scene's meshes and textures once, where every body was at every recorded step, and
what whoever had the arm was shown, asked for and was told.

    python scripts/report/export_demo.py t0_s17 t9_s18 t5_s18          reads results/moments, writes docs/demo/data

    scene.json, scene.bin.gz      meshes in their body's frame, merged by material: int16 positions, int8 normals, uint16 texture coordinates
    <texture>.jpg
    compare.json                  the two episodes of ROWS, each played on in several ways from the step where they part; and where the arrays lie in
    compare.bin.gz                poses (int16) and the hand's path (float32)
    episodes.json                 per episode its turns: the policy's, the corrections, the agent's (agent_log.py); and where its arrays lie in
    motion.bin.gz                 poses (int16), actions and the value (float32); and the hand where the world model saw it go (imagine.py)
    <episode>_policy.webp         the two pictures of each of the policy's turns, one turn below the other
    <episode>/<n>.webp            the agent's pictures

captions.json says of each turn of the agent why it does what it does, read off its code, and what comes of it; those lines are ours. Runs with LIBERO's Python (MUJOCO_GL=osmesa without a GPU).
"""
import argparse
import gzip
import json

import imageio
import mujoco
import numpy as np
from PIL import Image

import storyboard
from recoveryladder import loop
from recoveryladder.correct.alarm import smoothed, threshold
from recoveryladder.runs import REPO
from render_moment import Scene

OUT = REPO / "docs" / "demo" / "data"
CAPTIONS = REPO / "scripts" / "report" / "captions.json"
METRES = 4.0                                              # int16 positions span -4 to 4 m, 0.12 mm apart
PARTS = ("first", "agent")
HAND = ("gripper0_right_gripper", "gripper0_leftfinger", "gripper0_rightfinger")
# the comparison, task by task: a failure that one correction rescues, and one after two things have traded places, with the agent's turn in which it
# measured what it then took. The bowl (t3) has no second: there the policy still succeeds by itself.
COMPARED = {"t0": {"t0_val241": None, "t0_s17": 2}, "t9": {"t9_val260": None, "t9_s18": 4}, "t5": {"t5_val058": None, "t5_s18": 2}, "t3": {"t3_val181": None}}
VISUAL, MESH, BOX, CYLINDER = 1, 7, 6, 5                  # robosuite's group of visual geometry, and MuJoCo's types


class Blob:
    """Arrays one after the other in a file, each at a multiple of four bytes."""

    def __init__(self):
        self.data = bytearray()

    def add(self, array):
        self.data += b"\0" * (-len(self.data) % 4)
        at = len(self.data)
        self.data += np.ascontiguousarray(array).tobytes()
        return at

    def save(self, path):
        with open(path, "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, compresslevel=9, mtime=0) as z:
            z.write(bytes(self.data))


def name(model, kind, i):
    return mujoco.mj_id2name(model, getattr(mujoco.mjtObj, f"mjOBJ_{kind}"), int(i))


def corners(model, geom):
    """A geometry's triangles as (3 n) corners in its body's frame: positions, normals, texture coordinates."""
    kind, size = model.geom_type[geom], model.geom_size[geom]
    if kind == MESH:
        mesh = model.geom_dataid[geom]
        faces = slice(model.mesh_faceadr[mesh], model.mesh_faceadr[mesh] + model.mesh_facenum[mesh])
        p = model.mesh_vert[model.mesh_vertadr[mesh] + model.mesh_face[faces].ravel()]
        n = model.mesh_normal[model.mesh_normaladr[mesh] + model.mesh_facenormal[faces].ravel()]
        has = model.mesh_texcoordadr[mesh] >= 0
        t = model.mesh_texcoord[model.mesh_texcoordadr[mesh] + model.mesh_facetexcoord[faces].ravel()] if has else np.zeros((len(p), 2))
    elif kind == BOX:
        p, n, t = [], [], []
        for axis in range(3):
            for side in (-1, 1):
                u, v = (axis + 1) % 3, (axis + 2) % 3
                for a, b in ((-1, -1), (side, -side), (1, 1), (-1, -1), (1, 1), (-side, side)):
                    corner = np.zeros(3)
                    corner[axis], corner[u], corner[v] = side, a, b
                    p.append(corner * size)
                    n.append(np.eye(3)[axis] * side)
                    t.append(((a + 1) / 2, (b + 1) / 2))
        p, n, t = map(np.array, (p, n, t))
    elif kind == CYLINDER:
        angle = np.linspace(0, 2 * np.pi, 33)
        ring = np.stack([np.cos(angle), np.sin(angle), 0 * angle], 1)
        p, n = [], []
        for a, b in zip(ring, ring[1:]):
            for r, z in ((a, -1), (b, -1), (b, 1), (a, -1), (b, 1), (a, 1)):
                p.append(r * size[0] + np.array([0, 0, z * size[1]]))
                n.append(r)
        p, n = np.array(p), np.array(n)
        t = np.zeros((len(p), 2))
    else:
        raise ValueError(f"geometry of type {kind}")
    turn = np.zeros(9)
    mujoco.mju_quat2Mat(turn, model.geom_quat[geom])
    turn = turn.reshape(3, 3)
    return p @ turn.T + model.geom_pos[geom], n @ turn.T, t


def look(model, geom, textures):
    """A geometry's colour, texture and shine."""
    material = model.geom_matid[geom]
    if material < 0:
        return {"rgb": model.geom_rgba[geom, :3].round(3).tolist(), "shine": 0.4}
    texture = int(np.max(model.mat_texid[material]))
    found = {"rgb": model.mat_rgba[material, :3].round(3).tolist(), "shine": round(float(model.mat_shininess[material]), 2)}
    if model.mat_rgba[material, 3] < 1:
        found["alpha"] = round(float(model.mat_rgba[material, 3]), 2)
    if texture >= 0 and model.tex_type[texture] == 0:                     # a flat picture; the cubes are plain colours here
        found["map"] = textures.setdefault(texture, name(model, "TEXTURE", texture).split("/")[-1])
    return found


def export_scene(scene):
    """The model's visible bodies; returns their ids, the moving ones first."""
    model, blob, textures, meshes = scene.model, Blob(), {}, {}
    for geom in range(model.ngeom):
        body = model.geom_bodyid[geom]
        if model.geom_group[geom] == VISUAL and body != 0:                 # the room (body 0) stays out: the page has its own floor
            how = look(model, geom, textures)
            meshes.setdefault((int(body), json.dumps(how)), []).append(corners(model, geom))
    parts = []
    for (body, how), found in meshes.items():
        p, n, t = (np.concatenate(x) for x in zip(*found))
        centre, reach = (p.max(0) + p.min(0)) / 2, float(np.abs(p - (p.max(0) + p.min(0)) / 2).max())
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        packed = np.concatenate([np.round((p - centre) / reach * 32767), np.round(n * 127), np.round(np.mod(t, 1.00001) * 65535)], 1).astype(np.int32)
        unique, index = np.unique(packed, axis=0, return_inverse=True)
        index = index.reshape(-1, 3)
        index = index[(index[:, 0] != index[:, 1]) & (index[:, 1] != index[:, 2]) & (index[:, 0] != index[:, 2])]
        wide = len(unique) > 65535
        parts.append({"body": body, **json.loads(how), "n": len(unique), "f": len(index), "o": centre.round(6).tolist(), "s": reach,
                      "p": blob.add(unique[:, :3].astype(np.int16)), "k": blob.add(unique[:, 3:6].astype(np.int8)),
                      "t": blob.add(unique[:, 6:].astype(np.uint16)) if "map" in json.loads(how) else None,
                      "i": blob.add(index.astype(np.uint32 if wide else np.uint16)), "w": 4 if wide else 2})
    for texture, file in textures.items():
        at, w, h = model.tex_adr[texture], model.tex_width[texture], model.tex_height[texture]
        channels = model.tex_nchannel[texture]
        pixels = model.tex_data[at:at + w * h * channels].reshape(h, w, channels)[..., :3]
        step = max(1, int(np.ceil(max(w, h) / 1024)))
        imageio.imwrite(OUT / f"{file}.jpg", pixels[::step, ::step], quality=86)
    bodies = sorted({p["body"] for p in parts}, key=lambda b: (model.body_weldid[b] == 0, b))
    for p in parts:
        p["body"] = bodies.index(p["body"])
    blob.save(OUT / "scene.bin.gz")
    (OUT / "scene.json").write_text(json.dumps({"metres": METRES, "parts": parts, "bodies": [name(model, "BODY", b) for b in bodies],
                                                "moving": sum(model.body_weldid[b] != 0 for b in bodies)}, default=int))
    print(f"{sum(p['f'] for p in parts):,} triangles, {len(parts)} parts, {len(blob.data) / 1e6:.1f} MB, textures {list(textures.values())}")
    return [name(model, "BODY", b) for b in bodies]


def poses(scene, states, bodies):
    """Where the bodies are in every state, (states, bodies, 7), and the point between the fingers, (states, 3)."""
    ids = [mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies]
    out, hand = np.empty((len(states), len(bodies), 7)), np.empty((len(states), 3))
    for k in range(len(states)):
        scene.put(states, k)
        out[k] = np.concatenate([scene.data.xpos[ids], scene.data.xquat[ids]], 1)
        hand[k] = scene.sim.data.get_site_xpos("gripper0_grip_site")
    return out, hand


def before(data, stop):
    """The turns until the stop: the policy is asked every five steps, and once more whenever a correction begins or ends."""
    values, fixes = data["values"], {int(c[0]): c for c in data["corrections"]}
    turns, at = [], 0
    while at < stop:
        end = min([at + loop.CHUNK, stop] + [s for s in fixes if s > at])
        turn = {"who": "correction" if at in fixes else "policy", "from": at, "to": end}
        if at in fixes:
            _, expected, found, share, _ = fixes[at]                       # the value before it, after it in the world model, and in truth
            turn.update(v=[round(float(x), 3) for x in (values[at], expected, found)], share=round(float(share), 2), kept=bool(share >= 0.25))
        turns.append(turn)
        at = end
    return turns


def policy_pictures(scene, states, turns):
    """What the policy was shown when it was asked, as it was shown it: turned by 180 degrees, which leaves the table mirrored."""
    rows = []
    for turn in turns:
        scene.put(states, turn["from"])
        rows.append(np.concatenate(loop.preprocess(scene.env.env._get_observations(force_update=True))[:2], 1))
    return np.concatenate(rows)


def replay(scene, states, bodies, blob):
    """A stretch of states as the page reads it: how many, and where the poses of the moving bodies and the hand's path lie in ``blob``."""
    where, hand = poses(scene, states, bodies)
    packed = np.concatenate([where[..., :3] / METRES, where[..., 3:]], -1)[:, :len(moving(scene, bodies))]
    return {"n": len(where), "poses": blob.add(np.round(packed * 32767).astype(np.int16)), "hand": blob.add(hand.astype(np.float32))}


def imagined(scene, states, episode, blob):
    """The hand where a correction began, and where the world model saw it after each of the five steps, for every correction."""
    found = np.load(storyboard.REPO / "results" / "moments" / f"{episode}_imagined.npz")
    ids, wrist = [body(scene, b) for b in HAND], body(scene, "robot0_right_hand")
    poses, path = [], []
    for step, ahead in zip(found["step"], found["hand"].astype(np.float64)):
        for eight in (None, *ahead):
            scene.put(states, step)
            turn, at = np.eye(3), np.array(scene.sim.data.get_site_xpos("gripper0_grip_site"))
            grip = at
            if eight is not None:
                for joint, opening in zip(("gripper0_finger_joint1", "gripper0_finger_joint2"), eight[6:]):
                    scene.sim.data.set_joint_qpos(joint, opening)
                scene.sim.forward()
                turn, at = rotation(eight[3:6]) @ scene.data.xmat[wrist].reshape(3, 3).T, eight[:3]
            for b in ids:
                quat = np.zeros(4)
                mujoco.mju_mat2Quat(quat, (turn @ scene.data.xmat[b].reshape(3, 3)).ravel())
                poses.append(np.concatenate([(at + turn @ (scene.data.xpos[b] - grip)) / METRES, quat]))
            path.append(at)
    return {"poses": blob.add(np.round(np.array(poses) * 32767).astype(np.int16)), "hand": blob.add(np.array(path, np.float32))}


def rotation(vector):
    """The matrix of an axis-angle vector."""
    angle, quat, out = np.linalg.norm(vector), np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(quat, vector / angle, angle)
    mujoco.mju_quat2Mat(out, quat)
    return out.reshape(3, 3)


def body(scene, name):
    return mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, name)


def moving(scene, bodies):
    return [b for b in bodies if scene.model.body_weldid[body(scene, b)] != 0]


def room(scene, bodies):
    """What stands still in this episode, and the point that the agent measures from."""
    still = [body(scene, b) for b in bodies[len(moving(scene, bodies)):]]
    return {"still": np.concatenate([scene.data.xpos[still], scene.data.xquat[still]], 1).round(5).tolist(),
            "base": scene.data.xpos[body(scene, "robot0_base")].round(4).tolist()}


def measured(about, number):
    """The box that the agent measured in this turn, and the step at which it did."""
    turn = about["turns"][number - 1]
    step = about["stop"] + turn["from"]
    for call in turn["calls"]:
        if "box" in call:
            return {"box": call["box"], "from": step}
        step += call["steps"]


def compare(bodies):
    """The failures that are played on in several ways, one file of motion for each task."""
    tasks = []
    for task, episodes in COMPARED.items():
        blob, rows = Blob(), []
        for episode, turn in episodes.items():
            data, about = storyboard.moment(episode)
            scene = Scene(episode)
            row = {"episode": episode, "part": about["stop"], "first": replay(scene, data["first"], bodies, blob), "ways": {}, **room(scene, bodies)}
            for way in ("policy", "correct", "agent"):
                if way in about["endings"]:
                    row["ways"][way] = {**replay(scene, data[way], bodies, blob), **about["endings"][way]}
            row["ways"]["correct"]["corrections"] = sorted({int(c[0]) for c in data["corrections"]} | set(row["ways"]["correct"]["corrections"]))
            if turn:
                row["ways"]["agent"]["seen"] = measured(about, turn)
            rows.append(row)
            print(episode, "parts at step", row["part"], {way: (w["success"], w["n"]) for way, w in row["ways"].items()})
        blob.save(OUT / f"compare_{task}.bin.gz")
        tasks.append({"task": task, "rows": rows})
    (OUT / "compare.json").write_text(json.dumps(tasks, separators=(",", ":")))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("episodes", nargs="+")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    captions = json.loads(CAPTIONS.read_text())
    motion, about_all, bodies = Blob(), [], None
    for episode in args.episodes:
        data, about = storyboard.moment(episode)
        scene = Scene(episode)
        bodies = bodies or export_scene(scene)
        entry = {"episode": episode, "task": scene.env.language_instruction, "stop": about["stop"], "steps": about["endings"]["agent"]["steps"], "parts": {}}
        for part in PARTS:
            entry["parts"][part] = {**replay(scene, data[part], bodies, motion), "actions": motion.add(data[f"{part}_actions"].astype(np.float32))}
        entry.update(room(scene, bodies))
        entry["value"] = motion.add(smoothed(data["values"]).astype(np.float32))
        entry["threshold"] = motion.add(threshold(np.arange(about["stop"] + 1)).astype(np.float32))
        entry["proposed"] = motion.add(data["proposed"].astype(np.float32))
        entry["imagined"] = imagined(scene, data["first"], episode, motion)

        turns = before(data, about["stop"])
        Image.fromarray(policy_pictures(scene, data["first"], turns)).save(OUT / f"{episode}_policy.webp", quality=84, method=6)
        (OUT / episode).mkdir(exist_ok=True)
        for file in sorted((storyboard.REPO / "results" / "moments" / f"{episode}_pictures").iterdir()):
            Image.open(file).save(OUT / episode / f"{int(file.name[:3])}.webp", quality=84, method=6)
        assert len(captions[episode]) == len(about["turns"])
        entry["turns"] = turns + [{"who": "agent", **ours, **numbered(turn)} for ours, turn in zip(captions[episode], about["turns"])]
        about_all.append(entry)
        print(episode, len(turns), "turns before the stop,", len(about["turns"]), "of the agent")
    compare(bodies)
    motion.save(OUT / "motion.bin.gz")
    (OUT / "episodes.json").write_text(json.dumps(about_all, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def numbered(turn):
    """The agent's turn with its pictures by number, and without what the page does not show."""
    calls = [{k: int(v[:3]) if k == "picture" else v for k, v in call.items() if k != "args"} for call in turn["calls"]]
    return {**turn, "calls": calls, "read": {**turn["read"], "pictures": [int(p[:3]) for p in turn["read"]["pictures"]]}}


if __name__ == "__main__":
    main()
