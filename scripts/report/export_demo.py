"""Write what the demo page (docs/index.html) replays: the scene's meshes and textures once, and where every body was at every recorded step.

    python scripts/report/export_demo.py t9_s18 t0_s17 t5_s18          reads results/moments, writes docs/demo/data

    scene.json, scene.bin.gz      meshes in their body's frame, merged by material: int16 positions, int8 normals, uint16 texture coordinates
    <texture>.jpg
    episodes.json                 per episode: the corrections, the endings, the agent's code; and where its arrays lie in
    motion.bin.gz                 poses (int16) and the curves (float32)

Runs with LIBERO's Python; draws nothing.
"""
import argparse
import gzip
import json

import imageio
import mujoco
import numpy as np

import storyboard
from recoveryladder.correct.alarm import smoothed, threshold
from recoveryladder.runs import REPO
from render_moment import Scene

OUT = REPO / "docs" / "demo" / "data"
METRES = 4.0                                              # int16 positions span -4 to 4 m, 0.12 mm apart
PARTS = ("first", "policy", "restart", "agent")
VISUAL, MESH, BOX, CYLINDER = 1, 7, 6, 5                  # robosuite's group of visual geometry, and MuJoCo's types
GOAL = {0: ("drawer opened", "cm", None), 5: ("plate to the stove's front", "cm", "main_table_stove_front_region"),
        9: ("bottle to the rack", "cm", "wine_rack_1_top_region")}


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
    (OUT / "scene.json").write_text(json.dumps({"parts": parts, "bodies": [name(model, "BODY", b) for b in bodies],
                                                "moving": sum(model.body_weldid[b] != 0 for b in bodies)}, default=int))
    print(f"{sum(p['f'] for p in parts):,} triangles, {len(parts)} parts, {len(blob.data) / 1e6:.1f} MB, textures {list(textures.values())}")
    return [name(model, "BODY", b) for b in bodies]


def poses(scene, states, bodies):
    """Where the bodies are in every state: (states, bodies, 7), and how far the task is from done, in centimetres."""
    model, data, task = scene.model, scene.data, int(scene.name[1])
    site, ids = GOAL[task][2], [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies]
    out, left = np.empty((len(states), len(bodies), 7)), []
    for k, state in enumerate(states):
        scene.put(states, k)
        out[k] = np.concatenate([data.xpos[ids], data.xquat[ids]], 1)
        if task == 0:
            drawer = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "wooden_cabinet_1_middle_level")
            left.append(abs(data.qpos[model.jnt_qposadr[drawer]]))
        else:
            thing = {5: "plate_1_main", 9: "wine_bottle_1_main"}[task]
            goal = data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)]
            at = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, thing)]
            left.append(np.linalg.norm((at - goal)[:2 if task == 5 else 3]))
    return out, 100 * np.array(left, np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("episodes", nargs="+")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    motion, about_all, bodies = Blob(), [], None
    for episode in args.episodes:
        data, about = storyboard.moment(episode)
        scene = Scene(episode)
        bodies = bodies or export_scene(scene)
        moving = [b for b in bodies if scene.model.body_weldid[mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, b)] != 0]
        measure = GOAL[int(episode[1])]
        entry = {**about, "task": scene.env.language_instruction, "measure": measure[:2], "home": int(data["home"]), "parts": {},
                 "endings": {name: how for name, how in about["endings"].items() if name in PARTS}}
        for part in PARTS:
            where, left = poses(scene, data[part], bodies)
            packed = np.concatenate([where[..., :3] / METRES, where[..., 3:]], -1)
            entry["parts"][part] = {"n": len(where), "poses": motion.add(np.round(packed[:, :len(moving)] * 32767).astype(np.int16)),
                                    "left": motion.add(left)}
        entry["still"] = where[0, len(moving):].round(5).tolist()
        entry["value"] = motion.add(smoothed(data["values"]).astype(np.float32))
        entry["threshold"] = motion.add(threshold(np.arange(about["stop"] + 1)).astype(np.float32))
        values = data["values"]
        entry["corrections"] = [{"step": int(c[0]), "promised": round(float(values[int(c[0])] - c[1]), 3),
                                 "delivered": round(float(values[int(c[0])] - c[2]), 3), "short": bool(c[3] < 0.25)} for c in data["corrections"]]
        about_all.append(entry)
        print(episode, entry["measure"], [round(float(poses(scene, data[p][-1:], bodies)[1][0]), 1) for p in PARTS])
    motion.save(OUT / "motion.bin.gz")
    (OUT / "episodes.json").write_text(json.dumps({"metres": METRES, "episodes": about_all}, indent=1))


if __name__ == "__main__":
    main()
