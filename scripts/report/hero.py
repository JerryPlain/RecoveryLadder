"""The video at the top of the README: one failing episode, the rule that ends the small corrections, and three helpers from that moment.

    python scripts/report/hero.py --frames <folder of render_moment.py>          writes docs/assets/hero.mp4 and hero.gif

Every scene, value and line of code is from the recording in results/moments. Runs with the models' Python.
"""
import argparse
import subprocess
from pathlib import Path

import imageio_ffmpeg
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import storyboard as story
from recoveryladder.correct.alarm import smoothed, threshold
from recoveryladder.runs import REPO

W, H = 1280, 720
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


def picture(folder, name, i, size):
    """A rendered scene; while an ending stands still, its last one."""
    path = folder / f"{name}_{i:04d}.jpg"
    while not path.exists():
        i -= 1
        path = folder / f"{name}_{i:04d}.jpg"
    return Image.open(path).convert("RGB").resize(size, Image.LANCZOS)


def rounded(image, picture, xy, radius=14):
    mask = Image.new("L", (picture.width * 2, picture.height * 2), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, mask.width - 1, mask.height - 1), radius * 2, fill=255)
    image.paste(picture, xy, mask.resize(picture.size, Image.LANCZOS))


def curve(image, box, values, corrections, step, stop):
    """The value until ``step`` against the alarm's threshold, with the five steps of every correction shaded."""
    x0, y0, x1, y1 = box
    scale = 3                                                                              # drawn larger, for smooth lines
    layer = Image.new("RGB", ((x1 - x0) * scale, (y1 - y0) * scale), CARD)
    d = ImageDraw.Draw(layer)

    def at(t, v):
        return (t / stop * (x1 - x0 - 12) * scale, (1.12 - v) / 1.5 * (y1 - y0) * scale)

    for t, *_ in corrections:
        if step >= t:
            left, right = at(t, 0)[0], at(min(t + 5, step), 0)[0]
            d.rectangle((left, 0, max(right, left + 3), layer.height), fill=blend(GOLD, CARD, 0.24))
    d.line([at(0, 0), at(stop, 0)], fill=RULE, width=scale)
    ts = np.linspace(0, stop, 120)
    for a, b in list(zip(ts, ts[1:]))[::2]:
        d.line([at(a, threshold(a)), at(b, threshold(b))], fill=MUTED, width=int(1.6 * scale))
    whole = int(step)
    line = [at(t, values[t]) for t in range(whole + 1)]
    if whole + 1 < len(values):
        line.append(at(step, values[whole] + (step - whole) * (values[whole + 1] - values[whole])))
    if len(line) > 1:
        d.line(line, fill=BLUE, width=int(2.6 * scale), joint="curve")
    x, y = line[-1]
    d.ellipse((x - 5 * scale, y - 5 * scale, x + 5 * scale, y + 5 * scale), fill=BLUE)
    image.paste(layer.resize((x1 - x0, y1 - y0), Image.LANCZOS), (x0, y0))


def before(folder, i, step, data, about):
    """The policy fails; two rungs watch. ``i`` is the frame, ``step`` the episode's step."""
    image, stop, values = Image.new("RGB", (W, H), BG), about["stop"], smoothed(data["values"])
    image.paste(picture(folder, "first", i, (860, 720)), (0, 0))
    d = ImageDraw.Draw(image)
    d.rectangle((860, 0, W, H), fill=CARD)
    x, right = 890, W - 30
    write(d, (x, 32), "Put the wine bottle on the rack", 26, INK, "Semibold")
    write(d, (x, 70), "The rack and the cabinet have traded places.", 17, MUTED, "It")

    y, made, begun = 118, [c for c in data["corrections"] if step >= c[0] + 5], [c for c in data["corrections"] if step >= c[0]]
    acting = not begun or len(made) == len(begun) and step < stop
    rung(d, x, y, "1", "\u03c00.5 acts", "a frozen policy, trained on the usual layout", acting)
    y += 70
    rung(d, x, y, "2", "Small corrections", "when the value gets too high; about 1 cm each", len(begun) > len(made))
    y += 66
    write(d, (x + 48, y), "drop of the value", 15, MUTED)
    write(d, (right - 92, y), "promised", 15, MUTED, anchor="ra")
    write(d, (right, y), "delivered", 15, MUTED, anchor="ra")
    y += 24
    for k, (at, promised, found, share, _) in enumerate(data["corrections"]):
        if step < at:
            break
        now = float(data["values"][int(at)])                                  # both drops are measured from the correction's own step
        write(d, (x + 48, y), f"step {int(at)}", 18, TEXT)
        write(d, (right - 92, y), f"{now - promised:.2f}", 18, TEXT, anchor="ra")
        if step >= at + 5:
            write(d, (right, y), f"{now - found:+.2f}".replace("-", "\u2212"), 18, GREEN if share >= 0.25 else RED, "Semibold", "ra")
        else:
            write(d, (right, y), "\u2026", 18, MUTED, anchor="ra")
        y += 27
    y = 372
    rung(d, x, y, "3", "Stop", "two in a row fell short: this needs other help", step >= stop, RED)
    write(d, (x, 462), "value: how far from success", 16, BLUE)
    write(d, (right, 462), "alarm threshold", 16, MUTED, anchor="ra")
    curve(image, (x, 490, right + 12, 672), values, data["corrections"], step, stop)
    write(d, (right, 682), f"step {int(step)}", 16, MUTED, anchor="ra")
    return image


def rung(d, x, y, number, title, line, on, colour=GOLD):
    d.ellipse((x, y + 2, x + 32, y + 34), fill=colour if on else None, outline=colour if on else RULE, width=2)
    write(d, (x + 16, y + 18), number, 17, BG if on else MUTED, "Semibold", "mm")
    write(d, (x + 48, y - 2), title, 21, INK if on else TEXT, "Semibold")
    write(d, (x + 48, y + 26), line, 15.5, TEXT if on else MUTED)


def after(folder, i, steps, about):
    """Three helpers from the same moment."""
    image = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(image)
    write(d, (W / 2, 26), "The same moment, handed to three helpers", 30, INK, "Semibold", "ma")
    over = all(steps[e][i] >= about["endings"][e]["steps"] for e in story.ENDINGS)
    titles = {"policy": "\u03c00.5 goes on", "restart": "Back to the start, \u03c00.5 again", "agent": "An agent writes code"}
    total = {"policy": "0 of 60", "restart": "0 of 60", "agent": "40 of 60"}
    side, gap = 408, 14
    for k, e in enumerate(story.ENDINGS):
        x, y, step, end = 14 + k * (side + gap), 82, steps[e][i], about["endings"][e]
        done, colour = step >= end["steps"], GREEN if end["success"] else RED
        rounded(image, picture(folder, e, i, (side, side)), (x, y))
        if done:
            d.rounded_rectangle((x, y, x + side - 1, y + side - 1), 14, outline=colour, width=4)
        write(d, (x + 4, y + side + 12), titles[e], 23, BLUE if e == "agent" else INK, "Semibold")
        said = (("on the rack" if end["success"] else "out of steps") if done else f"+{int(step)} steps")
        write(d, (x + side - 4, y + side + 15), said, 19, colour if done else MUTED, "Semibold" if done else "Regular", "ra")
        if over:
            write(d, (x + 4, y + side + 50), total[e], 44, colour, "Semibold")
            write(d, (x + 4, y + side + 104), "stopped failures rescued", 18, TEXT)
        elif e == "agent":
            turn = [t for t in about["turns"] if t["from"] <= step][-1]
            code(d, (x, y + side + 48, x + side, H - 18), turn["code"])
        else:
            what = {"policy": "the same policy, left alone", "restart": "lets go, returns to the start pose, tries again"}[e]
            write(d, (x + 4, y + side + 46), what, 17, MUTED, "It")
            write(d, (x + 4, y + side + 92), "steps left", 15, MUTED)
            write(d, (x + side - 4, y + side + 92), str(int(end["steps"] - step)), 15, TEXT, anchor="ra")
            d.rounded_rectangle((x + 4, y + side + 118, x + side - 4, y + side + 124), 3, fill=CARD)
            if end["steps"] - step > 8:
                d.rounded_rectangle((x + 4, y + side + 118, x + 4 + (side - 8) * (1 - step / end["steps"]), y + side + 124), 3, fill=MUTED)
    return image


def code(d, box, text):
    """The code that runs right now."""
    x0, y0, x1, y1 = box
    d.rounded_rectangle(box, 10, fill=CARD)
    for k, line in enumerate([part for part in text.split("\n") if part.strip()][:7]):
        write(d, (x0 + 14, y0 + 11 + 17.5 * k), line if len(line) <= 51 else line[:50] + "\u2026", 12.5, TEXT, "Mono")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--stills", type=Path, help="only a few pictures, into this folder")
    args = parser.parse_args()
    data, about = story.moment()
    first, second = story.first_part(data, about), story.second_part(about)
    n, total, fade = len(first), len(first) + len(second["agent"]), round(story.FADE * story.FPS)

    def frame(i):
        if i < n:
            return before(args.frames, i, first[i], data, about)
        image = after(args.frames, i - n, second, about)
        return Image.blend(before(args.frames, n - 1, first[-1], data, about), image, (i - n + 1) / fade) if i - n < fade else image

    if args.stills:
        args.stills.mkdir(parents=True, exist_ok=True)
        for i in (30, 95, n - 5, n + 90, n + 150, total - 5):
            frame(i).save(args.stills / f"still_{i:04d}.png")
        return
    assets, ffmpeg = REPO / "docs" / "assets", imageio_ffmpeg.get_ffmpeg_exe()
    raw = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(story.FPS), "-i", "-"]
    process = subprocess.Popen([*raw, "-c:v", "libx264", "-crf", "20", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                str(assets / "hero.mp4")], stdin=subprocess.PIPE)
    for i in range(total):
        process.stdin.write(frame(i).tobytes())
    process.stdin.close()
    assert process.wait() == 0
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(assets / "hero.mp4"), "-vf",                 # still walls keep it small
                    "hqdn3d=3:2:8:8,fps=8,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=224:stats_mode=full[p];"
                    "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", str(assets / "hero.gif")], check=True)


if __name__ == "__main__":
    main()
