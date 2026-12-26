"""The clip without words: one shot, two failures, and what it takes to get out of each.

    for k in $(seq 0 23); do python scripts/report/clip.py --out <folder> --part $k 24 & done; wait
    python scripts/report/clip.py --out <folder> --encode          writes docs/assets/clip.mp4, clip-small.mp4, clip.webp and clip.jpg

The arm that acts is solid; what would have happened without the help is a tinted shadow of it. Red is the policy alone, gold small corrections,
blue the agent. The arm itself lights up in gold while it is being corrected, and in blue when the agent takes it. All motion is recorded (results/moments); only two things are staged: time runs back between the two episodes, and the furniture
is seen to trade places. A picture is the mean of several, each with the light, the moment and the pixel grid moved a little, which gives soft
shadows, motion blur and smooth edges. Runs with LIBERO's Python.
"""
import argparse
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator

import storyboard
from recoveryladder.runs import REPO
from render_moment import Scene

W, H, FPS, SAMPLES = 1472, 920, 25, 16
RED, GOLD, BLUE = (1.0, 0.22, 0.26), (1.0, 0.58, 0.12), (0.22, 0.60, 1.0)
TARGET = np.array([-0.16, -0.10, 0.95])                                          # what the lights point at
KEY, SKY = np.array([1.25, 1.75, 3.5]), 4.0                                      # where the key light hangs; how far away the sky is
MOVABLE = ("wine_rack_1_main", "wooden_cabinet_1_base")


def halton(i, base):
    f, r = 1.0, 0.0
    while i:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def stage(scene):
    """The episode's model on a dark checkered floor, without walls, under a key light and a sky that both cast shadows."""
    root = ET.fromstring(scene.env.env.model.get_xml())
    asset, world, visual = root.find("asset"), root.find("worldbody"), root.find("visual")
    for texture in asset.findall("texture"):
        if texture.get("type") == "skybox":
            texture.attrib.update(rgb1="0.016 0.022 0.034", rgb2="0.010 0.014 0.022")
    ET.SubElement(asset, "texture", name="checker", type="2d", builtin="checker", width="512", height="512", rgb1="0.135 0.205 0.31", rgb2="0.195 0.285 0.41")
    changes = {"floorplane": dict(texture="checker", texrepeat="1.6 1.6", texuniform="true", reflectance="0.06", specular="0.2", shininess="0.3"),
               "table_texture": dict(rgba="0.235 0.25 0.275 1", specular="0.2", shininess="0.3"), "table_legs": dict(rgba="0.10 0.11 0.13 1", reflectance="0")}
    for material in asset.findall("material"):
        if material.get("name") in changes:
            material.attrib.pop("texture", None)
            material.attrib.update(changes[material.get("name")])
        if "wine_bottle_red_main" in material.get("name"):
            material.attrib.pop("texture", None)                # dark green on a dark table would not be seen
            material.attrib.update(rgba="0.07 0.30 0.16 1", specular="1", shininess="0.8")
    for thing in list(world):
        if (thing.tag == "geom" and "wall" in thing.get("name", "")) or thing.tag == "light":
            world.remove(thing)
        elif thing.get("name") == "floor":
            thing.set("size", "30 30 .125")
    still = dict(dir="0 0 -1", directional="false", ambient="0 0 0", attenuation="1 0 0")
    for light in (dict(still, name="key", pos="0 0 3", castshadow="true", cutoff="40", exponent="3", diffuse="0.86 0.82 0.75", specular="0.45 0.45 0.45"),
                  dict(still, name="sky", pos="0 0 3", castshadow="true", cutoff="60", exponent="0", diffuse="0.30 0.35 0.43", specular="0 0 0"),
                  dict(still, name="rim", pos="-2.6 1.6 2.6", dir="2.4 -1.7 -1.6", castshadow="false", cutoff="50", exponent="0", diffuse="0.20 0.25 0.34",
                       specular="0.5 0.5 0.6")):
        ET.SubElement(world, "light", light)
    ET.SubElement(visual, "headlight", ambient="0.10 0.11 0.13", diffuse="0.08 0.08 0.08", specular="0 0 0")
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="0")
    ET.SubElement(visual, "global", offwidth=str(W), offheight=str(H), fovy="30")
    ET.SubElement(visual, "rgba", fog="0.013 0.018 0.028 1")
    visual.find("map").attrib.update(znear="0.02", fogstart="2.5", fogend="8")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert (model.nq, model.nbody) == (scene.model.nq, scene.model.nbody)
    model.body_pos[:], model.body_quat[:] = scene.model.body_pos, scene.model.body_quat          # where this episode's fixtures stand
    return model


class Camera:
    """One pose of the picture: what it looks at, how far away, from where."""

    def __init__(self, pose, fovy):
        *self.at, self.distance, self.azimuth, self.elevation = map(float, pose)
        a, e = np.radians(self.azimuth), np.radians(self.elevation)
        self.ahead = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        self.right = np.cross(self.ahead, (0, 0, 1)) / np.cos(e)
        self.up, self.f = np.cross(self.right, self.ahead), H / 2 / np.tan(np.radians(fovy) / 2)
        self.eye = np.array(self.at) - self.distance * self.ahead

    def project(self, points):
        rays = np.asarray(points) - self.eye
        depth = rays @ self.ahead
        return np.c_[W / 2 + self.f * (rays @ self.right) / depth, H / 2 - self.f * (rays @ self.up) / depth], depth


class Film:
    """Draws the stage into arrays."""

    def __init__(self, model):
        self.model, self.data = model, mujoco.MjData(model)
        self.gl = mujoco.GLContext(W, H)
        self.gl.make_current()
        self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        self.scene, self.option = mujoco.MjvScene(model, maxgeom=2000), mujoco.MjvOption()
        self.option.geomgroup[:], self.option.sitegroup[:] = 0, 0
        self.option.geomgroup[1] = 1
        self.key, self.sky = (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, n) for n in ("key", "sky"))
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in model.geom_bodyid]
        self.robot = np.array([n.startswith(("robot0", "gripper0")) for n in names])
        self.shadow = self.robot | np.array([n.startswith("wine_bottle") for n in names])              # what a shadow is made of
        self.site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")

    def pose(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_normalizeQuat(self.model, self.data.qpos)
        mujoco.mj_forward(self.model, self.data)

    def hand(self, qpos):
        self.pose(qpos)
        return self.data.site_xpos[self.site].copy()

    def lights(self, i):
        """Move the lights to the i-th of their places: the key within a disc, the sky over the half sphere."""
        r, a = 0.16 * np.sqrt(halton(i + 1, 2)), 2 * np.pi * halton(i + 1, 3)
        self.model.light_pos[self.key] = KEY + (r * np.cos(a), r * np.sin(a), 0)
        up, b = np.sqrt(0.12 + 0.88 * halton(i + 1, 5)), 2 * np.pi * ((i * 0.618034) % 1)
        flat = np.sqrt(1 - up * up)
        self.model.light_pos[self.sky] = TARGET + SKY * np.array([flat * np.cos(b), flat * np.sin(b), up])
        for light in (self.key, self.sky):
            way = TARGET - self.model.light_pos[light]
            self.model.light_dir[light] = way / np.linalg.norm(way)

    def draw(self, camera, shift, only=None):
        """(picture, depth) of the current pose; or how bright and how far away ``only`` these geoms are, all white."""
        view = mujoco.MjvCamera()
        view.lookat[:], view.distance, view.azimuth, view.elevation = camera.at, camera.distance, camera.azimuth, camera.elevation
        mujoco.mjv_updateScene(self.model, self.data, self.option, mujoco.MjvPerturb(), view, mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        self.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = only is None
        self.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = only is None
        self.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = only is None
        self.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = only is None
        for eye in self.scene.camera:                            # both of the stereo pair; the grid of pixels moves by a part of one
            unit = (eye.frustum_top - eye.frustum_bottom) / H
            eye.frustum_center += shift[0] * unit
            eye.frustum_top += shift[1] * unit
            eye.frustum_bottom += shift[1] * unit
        near, far = self.scene.camera[0].frustum_near, self.scene.camera[0].frustum_far
        if only is not None:
            keep = 0
            for k in range(self.scene.ngeom):
                geom = self.scene.geoms[k]
                if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and only[geom.objid]:
                    geom.matid, geom.rgba[:], geom.emission, geom.specular = -1, (0.7, 0.7, 0.7, 1), 0.1, 0.3
                    keep += 1
                else:
                    geom.rgba[3] = 0
            assert keep
        box = mujoco.MjrRect(0, 0, W, H)
        mujoco.mjr_render(box, self.scene, self.context)
        picture, depth = np.empty((H, W, 3), np.uint8), np.empty((H, W), np.float32)
        mujoco.mjr_readPixels(picture, depth, box, self.context)
        picture = picture[::-1].astype(np.float32) / 255
        return picture if only is None else picture.mean(-1, keepdims=True), near * far / (far - depth[::-1] * (far - near))


# When what happens, in seconds. Steps are those of the recordings; between the times they run smoothly.
FIRST, SECOND = "t9_val260", "t9_s18"
STEPS_1 = ((0, 14), (2.3, 57), (3.0, 64), (3.9, 64), (6.3, 95), (7.9, 127), (8.4, 127), (9.5, 0))         # one correction; then time runs back
STEPS_2 = ((11.1, 0), (13.3, 52), (15.2, 82), (15.8, 82), (22.8, 416), (24.2, 416))                       # corrections until the stop; the agent
SHADOW_1 = ((3.9, 64), (6.3, 95), (7.2, 101))                                                             # the policy alone
SHADOW_2 = ((15.8, 82), (22.8, 299))                                                                      # corrections that never stop
CORRECTED = (56, 72, 77)                                                                                  # when the second one's corrections begin
MOVE = (9.6, 11.0)                                                                                        # the furniture trades places
LENGTH, LOOP = 24.2, 0.6                                                                                  # the last moments melt into the first
SHOTS = ((0.0, -0.22, -0.06, 1.10, 2.20, 217, -16), (2.4, -0.20, -0.06, 1.03, 1.50, 223, -12), (3.4, -0.21, -0.06, 1.01, 1.12, 226, -9),
         (6.0, -0.21, -0.09, 1.04, 1.20, 233, -9), (7.9, -0.20, -0.13, 1.09, 1.75, 237, -13), (9.5, -0.20, -0.09, 1.12, 2.25, 227, -17),
         (11.1, -0.20, -0.09, 1.12, 2.25, 221, -17), (13.5, -0.14, -0.06, 1.04, 1.65, 217, -14), (15.3, -0.12, -0.05, 1.01, 1.22, 215, -10),
         (15.9, -0.12, -0.05, 1.01, 1.22, 215, -10), (18.2, -0.10, -0.09, 1.06, 1.80, 211, -14), (22.8, -0.05, -0.12, 1.11, 1.75, 203, -13),
         (24.2, -0.05, -0.12, 1.11, 1.85, 202, -13))


def along(keys, t):
    keys = np.array(keys, float)
    return PchipInterpolator(keys[:, 0], keys[:, 1:])(np.clip(t, keys[0, 0], keys[-1, 0])).squeeze()


def between(a, b, x):
    return a + (b - a) * x


def dyed(bright, colour):
    """White things in coloured light."""
    return np.array(colour, np.float32) * (0.34 + 0.80 * bright) + 0.35 * bright ** 4


class Story:
    """What there is to see at every moment."""

    def __init__(self):
        scenes = [Scene(FIRST), Scene(SECOND)]
        self.film = Film(stage(scenes[0]))
        model = self.film.model
        self.bodies = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in MOVABLE]
        self.places = [scene.model.body_pos.copy() for scene in scenes]
        self.turns = [scene.model.body_quat.copy() for scene in scenes]
        load = [storyboard.moment(e)[0] for e in (FIRST, SECOND)]

        def poses(data, ending):
            return storyboard.states(data, ending)[:, 1:1 + model.nq].astype(np.float64)

        self.first, self.alone = poses(load[0], "correct"), poses(load[0], "policy")
        self.second, self.never = poses(load[1], "agent"), poses(load[1], "correct")
        self.free = [model.jnt_qposadr[j] for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.bottle = model.jnt_qposadr[model.body_jntadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wine_bottle_1_main")]]
        self.hands = {name: np.array([self.film.hand(q) for q in states]) for name, states in
                      (("first", self.first), ("alone", self.alone[:140]), ("second", self.second), ("never", self.never))}

    def furnish(self, t):
        """The rack hops over the cabinet, which slides to where the rack was; the small things follow."""
        x, model = ease((t - MOVE[0]) / (MOVE[1] - MOVE[0])), self.film.model
        model.body_pos[:], model.body_quat[:] = between(*self.places, x), between(*self.turns, x)
        model.body_pos[self.bodies[0], 2] += 0.36 * np.sin(np.pi * x)
        model.body_quat[:] /= np.linalg.norm(model.body_quat, axis=1, keepdims=True)
        return x

    def pose(self, t):
        """(what the robot and the things do, the shadow of what would have been, its colour, how clearly it shows)"""
        x = self.furnish(t)
        if t <= MOVE[0]:
            shadow, show = at(self.alone, along(SHADOW_1, t)), ease((t - 3.9) / 0.3) * ease((7.1 - t) / 0.7)
            return at(self.first, along(STEPS_1, t)), shadow, RED, show
        if t >= MOVE[1]:
            shadow, show = at(self.never, along(SHADOW_2, t)), ease((t - 15.8) / 0.3) * ease((22.5 - t) / 0.8)
            return at(self.second, along(STEPS_2, t)), shadow, GOLD, show
        a, b = self.first[0].copy(), self.second[0].copy()
        for joint in self.free:                                  # a turn has two signs; take the near one
            b[joint + 3:joint + 7] *= np.sign(a[joint + 3:joint + 7] @ b[joint + 3:joint + 7]) or 1
        q = between(a, b, x)
        q[self.bottle + 1] += 0.11 * np.sin(np.pi * x)           # around the bowl, which comes the other way
        return q, None, RED, 0.0

    def lit(self, t):
        """(how strongly the arm is lit, in which colour): while it is corrected, and when the agent takes it."""
        if 3.9 <= t < 8:
            step = along(STEPS_1, t)
            return ease((step - 64) / 0.6) * ease((75 - step) / 6), GOLD
        if MOVE[1] < t < 15.8:
            step = along(STEPS_2, t)
            return max(ease((step - c) / 1.0) * ease((c + 7.5 - step) / 3.5) for c in CORRECTED), GOLD
        return (ease((t - 15.75) / 0.2) * ease((17.4 - t) / 1.2), BLUE) if t >= 15.8 else (0.0, GOLD)

    def trails(self, t):
        """Lines of light: (points, how bright each is, colour)."""
        lines = []

        def line(points, first, last, colour, bright, tail=None):
            """The way from one step to another; with a tail it grows dim over so many steps."""
            if last - first < 0.5 or bright <= 0:
                return
            steps = np.linspace(first, last, max(2, int(4 * (last - first))))
            glow = np.full(len(steps), bright, float)
            if tail:
                glow *= 0.10 + 0.90 * np.exp(-(last - steps) / tail)
            lines.append((np.array([at(points, s) for s in steps]), glow, colour))

        out = ease((7.4 - t) / 0.9)
        if 3.0 < t < 7.4:                                        # both ways on, drawn while time stands still
            line(self.hands["alone"], 64, between(64, 92, ease((t - 3.0) / 0.6)), RED, 0.75 * out)
            line(self.hands["first"], 64, between(64, 95, ease((t - 3.35) / 0.6)), GOLD, out)
        if t > 13.4:
            now, end = along(STEPS_2, t), ease((23.7 - t) / 0.9)
            line(self.hands["second"], 56, min(now, 82), GOLD, 0.95 * end * ease((19.5 - t) / 2))
            line(self.hands["never"], 82, along(SHADOW_2, t), GOLD, 0.8 * ease((22.8 - t) / 0.9), tail=70)
            line(self.hands["second"], 82, now, BLUE, end, tail=150)
        return lines


def at(track, step):
    i = int(np.clip(step, 0, len(track) - 1))
    j = min(i + 1, len(track) - 1)
    return between(track[i], track[j], step - i if j > i else 0)


def light(picture, depth, camera, lines):
    """Draw the lines of light into a picture; what stands before them dims them."""
    big, layer = 2, np.zeros((2 * H, 2 * W, 3), np.float32)
    for points, bright, colour in lines:
        pixels, far = camera.project(points)
        inside = (far > 0.05) & (pixels >= 0).all(1) & (pixels[:, 0] < W - 1) & (pixels[:, 1] < H - 1)
        spots = np.clip(pixels, 0, (W - 1, H - 1)).astype(int)
        seen = np.where(inside, depth[spots[:, 1], spots[:, 0]] > far - 0.012, 1).astype(float)
        seen = np.convolve(np.pad(seen, 6, mode="edge"), np.ones(13) / 13, mode="valid")
        bright = bright * (0.34 + 0.66 * seen)
        own = np.zeros(layer.shape[:2], np.float32)
        for k in np.argsort(bright[:-1]):
            thick = max(1, int(round(big * 0.0042 * camera.f / far[k])))
            cv2.line(own, tuple(int(v * big * 8) for v in pixels[k]), tuple(int(v * big * 8) for v in pixels[k + 1]), float(bright[k]), thick, cv2.LINE_AA, 3)
        layer = np.maximum(layer, own[..., None] * np.array(colour, np.float32))
    layer = cv2.resize(layer, (W, H), interpolation=cv2.INTER_AREA)
    glow = 0.9 * layer + 0.55 * layer.max(-1, keepdims=True) ** 2 * layer.max(-1, keepdims=True)
    for size, share in ((4, 0.55), (13, 0.50), (40, 0.45)):
        glow = glow + share * cv2.GaussianBlur(layer, (0, 0), size)
    return 1 - (1 - np.clip(picture, 0, 1)) * (1 - np.clip(glow, 0, 1))


def frame(story, t):
    film, total, front = story.film, 0, None
    camera = Camera(along(SHOTS, t), film.model.vis.global_.fovy)
    for i in range(SAMPLES):
        moment = t + (i + 0.5 - SAMPLES / 2) / SAMPLES * 0.45 / FPS                                  # the shutter is open for half a frame
        q, shadow, tint, show = story.pose(np.clip(moment, 0, LENGTH))
        shift = (halton(i + 1, 2) - 0.5, halton(i + 1, 3) - 0.5)
        film.lights(i)
        film.pose(q)
        picture, depth = film.draw(camera, shift)
        front = depth if front is None else front
        strong, colour = story.lit(moment)
        if strong > 0.01:
            bright, near = film.draw(camera, shift, film.robot)
            picture = np.where(np.abs(near - depth)[..., None] < 0.003, between(picture, dyed(bright, colour), 0.50 * strong), picture)
        if show > 0.01:
            hand = film.data.site_xpos[film.site].copy()
            film.pose(shadow)
            apart = np.linalg.norm(film.data.site_xpos[film.site] - hand)
            share = (0.52 if tint == RED else 0.44) * show * ease(apart / 0.035)
            if share > 0.01:
                bright, near = film.draw(camera, shift, film.shadow)
                picture = np.where(((near < depth - 0.002) & (near < 6))[..., None], between(picture, dyed(bright, tint), share), picture)
        total = total + picture
    picture = light(total / SAMPLES, front, camera, story.trails(t))
    y, x = np.mgrid[-1:1:H * 1j, -1:1:W * 1j]
    picture = picture * (1 - 0.20 * np.clip(x * x + y * y - 0.35, 0, None))[..., None]
    return (255 * np.clip(picture, 0, 1) ** 0.94 + 0.5).astype(np.uint8)


def encode(folder):
    """The loop, large and small, and its poster, in the sizes of the project pages."""
    assets, ffmpeg = REPO / "docs" / "assets", imageio_ffmpeg.get_ffmpeg_exe()
    names, melt = sorted(folder.glob("clip_*.png")), round(LOOP * FPS)
    assert len(names) == round(LENGTH * FPS), len(names)
    raw = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
    flags = ["-c:v", "libx264", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an"]
    process = subprocess.Popen([*raw, *flags, "-crf", "19", str(assets / "clip.mp4")], stdin=subprocess.PIPE)
    for i in range(len(names) - melt):
        picture = cv2.imread(str(names[i]))[..., ::-1].astype(np.float32)
        if i < melt:
            picture = between(cv2.imread(str(names[len(names) - melt + i]))[..., ::-1].astype(np.float32), picture, ease((i + 1) / (melt + 1)))
        process.stdin.write((picture + 0.5).astype(np.uint8).tobytes())
    process.stdin.close()
    assert process.wait() == 0
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(assets / "clip.mp4"), "-vf", "scale=960:600:flags=lanczos", *flags, "-crf", "23",
                    str(assets / "clip-small.mp4")], check=True)
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(assets / "clip.mp4"), "-vf", "fps=12,scale=880:-1:flags=lanczos",
                    "-c:v", "libwebp_anim", "-q:v", "88", "-loop", "0", str(assets / "clip.webp")], check=True)      # for the README, which plays no video
    cv2.imwrite(str(assets / "clip.jpg"), cv2.resize(cv2.imread(str(names[round(21.1 * FPS)])), (960, 600), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("K", "N"), help="only every N-th picture, from the K-th")
    parser.add_argument("--at", type=float, nargs="*", help="only the pictures at these seconds")
    parser.add_argument("--encode", action="store_true", help="put the pictures together")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.encode:
        encode(args.out)
        return
    numbers = [round(t * FPS) for t in args.at] if args.at else range(round(LENGTH * FPS))
    story = Story()
    for n in list(numbers)[args.part[0]::args.part[1]]:
        cv2.imwrite(str(args.out / f"clip_{n:04d}.png"), frame(story, n / FPS)[..., ::-1])


if __name__ == "__main__":
    main()
