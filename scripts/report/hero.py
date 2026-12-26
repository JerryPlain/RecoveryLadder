"""The video at the top of the README: when a small correction is enough, and when it takes an agent.

    python scripts/report/hero.py --frames <folder of render_moment.py>          writes docs/assets/hero.mp4 and hero.gif

Two acts of the same task (storyboard.py), then the counts. In each act both pictures are the same episode until one of them gets the help that it
needs. Every scene, value and line of code is from the recordings in results/moments, every count from results. Runs with the models' Python.
"""
import argparse
import subprocess
from pathlib import Path

import imageio_ffmpeg
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import storyboard as story
from recoveryladder.runs import REPO
from tables import ledger

W, H = 1280, 720
PW, PH, TOP, X = 624, 476, 92, {"left": 12, "right": 644}                          # the two pictures
CARD_SECONDS, FADE = 4.4, 0.4
BG, CARD, RULE = (14, 20, 28), (22, 31, 43), (44, 55, 70)
INK, TEXT, MUTED = (238, 241, 245), (172, 180, 191), (118, 128, 141)
BLUE, RED, GOLD, GREEN = (111, 171, 236), (240, 131, 148), (236, 186, 85), (131, 201, 143)
SERIF = {k: str(REPO / "style" / "fonts" / f"SourceSerif4-{k}.ttf") for k in ("Regular", "Semibold", "Bold", "It")}
MONO = str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSansMono.ttf")
FONTS = {}


def font(size, kind="Regular"):
    if (size, kind) not in FONTS:
        FONTS[size, kind] = ImageFont.truetype(SERIF.get(kind, MONO), size)
    return FONTS[size, kind]


def write(d, xy, text, size=20, colour=TEXT, kind="Regular", anchor="la"):
    d.text(xy, text, font=font(size, kind), fill=colour, anchor=anchor)
    return d.textlength(text, font=font(size, kind))


def blend(colour, over, share):
    return tuple(round(a * share + b * (1 - share)) for a, b in zip(colour, over))


def scene(folder, act, side, i):
    """A rendered picture; while the scene stands still, the last one."""
    while not (path := folder / f"act{act}_{side}_{i:04d}.jpg").exists():
        i -= 1
    return Image.open(path).convert("RGB").resize((PW, PH), Image.LANCZOS)


def rounded(image, picture, xy, radius=14):
    mask = Image.new("L", (picture.width * 2, picture.height * 2), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, mask.width - 1, mask.height - 1), radius * 2, fill=255)
    image.paste(picture, xy, mask.resize(picture.size, Image.LANCZOS))


def paths(image, folder, act, side, share):
    """The hand's next steps, drawn over the close picture where the two part: the policy's, and on the right the corrected ones."""
    plan = np.load(folder / f"act{act}.npz")
    at, distance, azimuth, elevation = plan["camera"][:3], plan["camera"][3], *np.radians(plan["camera"][4:])
    ahead = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    right = np.cross(ahead, (0, 0, 1)) / np.linalg.norm(np.cross(ahead, (0, 0, 1)))
    up, f, k = np.cross(right, ahead), PH / 2 / np.tan(np.radians(plan["fovy"]) / 2), 3

    def project(points):
        rays = points - (at - distance * ahead)
        return np.c_[PW / 2 + f * (rays @ right) / (rays @ ahead), PH / 2 - f * (rays @ up) / (rays @ ahead)] * k

    layer = Image.new("RGBA", (PW * k, PH * k), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for name, colour, alpha in (("left", RED, 255 if side == "left" else 110), ("right", GOLD, 255))[:1 if side == "left" else 2]:
        line = project(plan[name])
        line = line[:max(2, round(share * len(line)))]
        for width, shade in ((9 * k, (14, 20, 28, alpha // 3)), (5 * k, (*colour, alpha))):
            d.line([tuple(p) for p in line], fill=shade, width=width, joint="curve")
        way = line[-1] - line[max(0, len(line) - 4)]
        way = way / (np.linalg.norm(way) + 1e-6)
        across = np.array([-way[1], way[0]])
        d.polygon([tuple(line[-1] + 13 * k * way), tuple(line[-1] + 8 * k * across), tuple(line[-1] - 8 * k * across)], fill=(*colour, alpha))
    image.alpha_composite(layer.resize((PW, PH), Image.LANCZOS))


def chip(d, x, y, text, colour, size=20):
    """A label on a picture."""
    wide = d.textlength(text, font=font(size, "Semibold"))
    d.rounded_rectangle((x, y, x + wide + 28, y + size + 18), 9, fill=(*BG, 225))
    d.rectangle((x + 11, y + 10, x + 14, y + size + 8), fill=colour)
    write(d, (x + 21, y + 6), text, size, INK, "Semibold")


def promise(d, x, y, about, colour_of, wide=250):
    """One correction: two bars, what it promised and what it delivered."""
    step, promised, delivered = about
    write(d, (x, y), f"step {step}: drop of the value", 16, MUTED)
    for k, (name, value, colour) in enumerate((("promised", promised, MUTED), ("delivered", delivered, colour_of))):
        low = y + 25 + 25 * k
        write(d, (x, low - 1), name, 17, TEXT)
        if value is None:
            continue
        d.rounded_rectangle((x + 78, low + 5, x + 78 + max(3, wide * max(value, 0)), low + 17), 3, fill=colour)
        write(d, (x + 86 + max(3, wide * max(value, 0)), low - 1), f"{value:.2f}".replace("-", "\u2212"), 17, INK, "Semibold")


def played(folder, act, i, plan, data, about, frames):
    """Frame ``i`` of an act."""
    left, right, close = frames[i]
    steps, part, ends = {"left": left, "right": right}, about["stop"], {s: about["endings"][plan[s]] for s in ("left", "right")}
    image = Image.new("RGBA", (W, H), (*BG, 255))
    d = ImageDraw.Draw(image, "RGBA")
    title, line = TITLES[act]
    d.ellipse((20, 24, 62, 66), fill=GOLD if act == 1 else BLUE)
    write(d, (41, 44), str(act), 23, BG, "Bold", "mm")
    write(d, (78, 14), title, 30, INK, "Semibold")
    write(d, (79, 52), line, 19, TEXT)
    write(d, (W - 22, 18), "\u201cPut the wine bottle on the rack\u201d", 20, TEXT, "It", "ra")
    parted = left > part or right > part
    waiting = next(k for k, f in enumerate(frames) if f[0] >= part)                                  # the pause where the two part
    for side in ("left", "right"):
        shown = scene(folder, act, side, i).convert("RGBA")
        if act == 1 and not parted and i >= waiting:
            paths(shown, folder, act, side, min(1, (i - waiting) / 18))
        if act == 2 and side == "right" and not parted and i >= waiting + 6:
            shown = Image.alpha_composite(shown, Image.new("RGBA", shown.size, (*BG, 120)))
        rounded(image, shown, (X[side], TOP))
        x, over = X[side], steps[side] >= part + ends[side]["steps"] - 1.5
        name, colour = NAMES[act][side]
        if not parted and not (act == 1 and i >= waiting):
            name, colour = SAME[act]
        chip(d, x + 12, TOP + 12, name, colour)
        write(d, (x + PW - 14, TOP + PH - 12), f"step {int(steps[side])}", 17, INK, "Semibold", "rs")
        if act == 2 and side == "right" and not parted and i >= waiting + 6:
            write(d, (x + PW / 2, TOP + PH / 2 - 12), "Stop", 64, RED, "Bold", "mm")
            write(d, (x + PW / 2, TOP + PH / 2 + 38), "small corrections will not do", 23, INK, "Semibold", "mm")
        if over:
            good = ends[side]["success"]
            d.rounded_rectangle((x, TOP, x + PW - 1, TOP + PH - 1), 14, outline=GREEN if good else RED, width=5)
            word = "on the rack" if good else "failed"
            wide = d.textlength(word, font=font(26, "Bold"))
            d.rounded_rectangle((x + PW - wide - 48, TOP + 12, x + PW - 12, TOP + 54), 10, fill=GREEN if good else RED)
            write(d, (x + PW - 30, TOP + 32), word, 26, BG, "Bold", "rm")
    below(d, act, i, steps, part, parted, waiting, data, about)
    return image.convert("RGB")


TITLES = {1: ("The arm starts askew", "\u03c00.5 knows the way. It only starts off it."), 2: ("The rack has moved", "\u03c00.5 goes on to where the rack used to be.")}
SAME = {1: ("the same start, the same policy", MUTED), 2: ("small corrections", GOLD)}
NAMES = {1: {"left": ("\u03c00.5 alone", RED), "right": ("one small correction", GOLD)},
         2: {"left": ("more small corrections", GOLD), "right": ("an agent takes over", BLUE)}}


def below(d, act, i, steps, part, parted, waiting, data, about):
    """What is said under the pictures."""
    y, left, right = TOP + PH + 14, X["left"] + 4, X["right"] + 4
    drops = [(int(c[0]), float(data["values"][int(c[0])] - c[1]), float(data["values"][int(c[0])] - c[2])) for c in data["corrections"]]
    if act == 1:
        if i < waiting:
            write(d, (left, y), "Two copies of one episode. Watch the bottle.", 22, TEXT, "Semibold")
            return
        write(d, (left, y), "The hand goes too low" if parted else "The way it is about to go", 22, INK if parted else RED, "Semibold")
        if parted:
            write(d, (left, y + 30), "and pushes the bottle over." if steps["left"] < 298 else "and pushes the bottle over. In the end it drops it.", 22, INK, "Semibold")
        step, promised, delivered = drops[0]
        write(d, (right, y), "Only five steps corrected, and it can grasp" if parted else "The corrected way: 5 cm higher", 22, INK if parted else GOLD, "Semibold")
        promise(d, right, y + 38, (step, promised, delivered if steps["right"] >= part + 5 else None), GREEN)
        if steps["right"] >= part + 12:
            write(d, (right + 372, y + 64), "Promise kept.", 24, GREEN, "Semibold")
        return
    now = steps["left"]
    if now < drops[0][0]:
        write(d, (left, y), "Two copies of one episode, both with small corrections.", 22, TEXT, "Semibold")
    if not parted:
        for k, (step, promised, delivered) in enumerate(drops):
            if now >= step:
                come = now >= step + 5
                promise(d, left + 330 * k, y, (step, promised, delivered if come else None), GREEN if delivered >= promised / 4 else RED, wide=120)
                if come:
                    kept = delivered >= promised / 4
                    write(d, (left + 330 * k + 78, y + 78), "kept" if kept else "broken", 20, GREEN if kept else RED, "Semibold")
        if i >= waiting + 6:
            write(d, (W - 22, y + 24), "Two broken promises", 24, RED, "Semibold", "ra")
            write(d, (W - 22, y + 56), "in a row", 24, RED, "Semibold", "ra")
        return
    made = sum(now >= c for c in about["endings"]["correct"]["corrections"])
    write(d, (left, y + 2), str(made), 50, GOLD, "Bold")
    write(d, (left + 72, y + 8), "small corrections. They mend the way", 22, INK, "Semibold")
    write(d, (left + 72, y + 38), "to where the rack used to be.", 22, INK, "Semibold")
    turn = [t for t in about["turns"] if t["from"] <= max(0, steps["right"] - part)][-1]
    code(d, (right - 4, y - 4, right + PW - 4, H - 10), turn["code"])


def code(d, box, text):
    """The code that runs right now."""
    x0, y0, x1, y1 = box
    d.rounded_rectangle(box, 10, fill=CARD)
    for k, line in enumerate([part for part in text.split("\n") if part.strip()][:6]):
        write(d, (x0 + 14, y0 + 11 + 17.5 * k), line if len(line) <= 79 else line[:78] + "\u2026", 12.5, TEXT, "Mono")


def counts():
    """What the last picture reports, from the ledgers: failures that small corrections rescue, how many of these need only one or two, failures that
    the agent rescues, and what small corrections make of those."""
    def share(rows, column):
        return f"{sum(int(r[column]) for r in rows)} of {len(rows)}"

    askew, swapped = ([r for r in ledger(name) if not int(r["policy"])] for name in ("askew_val", "swapped_dev"))
    agent = [r for r in ledger("after_the_stop") if (r["setting"], r["to"]) == ("swapped", "agent")]
    few = sum(int(r["ladder"]) and int(r["ladder_corrections"]) <= 2 for r in askew)
    return share(askew, "ladder"), str(few), share(agent, "success"), share(swapped, "ladder")


def takeaway(folder, frames):
    """The last picture: the two acts, and how often it went like that."""
    image = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(image)
    corrected, few, agent, moved = counts()
    write(d, (W / 2, 24), "How much help does it take?", 38, INK, "Semibold", "ma")
    parts = (("It only lost its way", "A small correction can be enough.", GOLD, (corrected, "failures, by small corrections"), (few, "of them with only one or two")),
             ("The world has changed", "It takes an agent that looks again.", BLUE, (agent, "failures, by an agent"), (moved, "by small corrections")))
    for k, (what, answer, colour, count, other) in enumerate(parts):
        x = X["left" if k == 0 else "right"]
        d.rounded_rectangle((x, 92, x + PW, 610), 16, fill=CARD)
        shown = scene(folder, k + 1, "right", len(frames[k]) - 1)
        rounded(image, shown.crop((0, 100, PW, 100 + 250)), (x, 92), 16)
        d.rectangle((x, 338, x + PW, 344), fill=colour)
        write(d, (x + 26, 362), what, 24, TEXT)
        write(d, (x + 26, 394), answer, 30, INK, "Semibold")
        write(d, (x + 26, 456), count[0], 50, colour, "Bold")
        write(d, (x + 26, 522), count[1], 20, TEXT)
        write(d, (x + 340, 474), other[0], 32, TEXT, "Semibold")
        write(d, (x + 340, 522), other[1], 20, MUTED)
        write(d, (x + 26, 568), ("rescued, four tasks, arm askew, validation episodes", "rescued, three tasks, furniture swapped, development episodes")[k], 16, MUTED, "It")
    write(d, (W / 2, 640), "The robot can tell when small corrections will not do: they no longer deliver what they promise.", 24, INK, "Semibold", "ma")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--stills", type=int, nargs="+", help="only these frames, as docs/assets would never keep them: into --frames/stills")
    args = parser.parse_args()
    moments, frames = [story.moment(a["episode"]) for a in story.ACTS], [story.timeline(a) for a in story.ACTS]
    last = takeaway(args.frames, frames)
    lengths, fade = [*map(len, frames), round(CARD_SECONDS * story.FPS)], round(FADE * story.FPS)

    def part(k, i):
        return last if k == 2 else played(args.frames, k + 1, i, story.ACTS[k], *moments[k], frames[k])

    def frame(n):
        k = 0
        while n >= lengths[k]:
            n, k = n - lengths[k], k + 1
        return Image.blend(part(k - 1, lengths[k - 1] - 1), part(k, n), (n + 1) / fade) if k and n < fade else part(k, n)

    if args.stills:
        (args.frames / "stills").mkdir(exist_ok=True)
        for n in args.stills:
            frame(n).save(args.frames / "stills" / f"still_{n:04d}.png")
        return
    assets, ffmpeg = REPO / "docs" / "assets", imageio_ffmpeg.get_ffmpeg_exe()
    raw = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(story.FPS), "-i", "-"]
    process = subprocess.Popen([*raw, "-c:v", "libx264", "-crf", "20", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                str(assets / "hero.mp4")], stdin=subprocess.PIPE)
    for n in range(sum(lengths)):
        process.stdin.write(frame(n).tobytes())
    process.stdin.close()
    assert process.wait() == 0
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(assets / "hero.mp4"), "-vf",                 # still walls keep it small
                    "hqdn3d=4:3:9:9,fps=7,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=224:stats_mode=full[p];"
                    "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", str(assets / "hero.gif")], check=True)


if __name__ == "__main__":
    main()
