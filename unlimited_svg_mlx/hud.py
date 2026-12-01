"""Side-by-side recording of a trace: the photo, the drawing, and the rate.

    python -m unlimited_svg_mlx.hud photo.jpg out.mp4 --weights DIR

The left panel is the image the model was given, the right panel is the SVG as
it is written, and the top right shows the decoding rate and the number of
tokens produced so far, both taken from the run that produced the video.
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
from PIL import Image, ImageDraw, ImageFont

from .budget import set_memory_budget
from .trace import SIZE, load, prepare, to_svg, trace

SVG_OPEN = re.compile(r"<svg\b[^>]*>", re.DOTALL)
TAG_NAME = re.compile(r"<([\w:]+)")
NOT_DRAWN = {"defs", "style", "title", "desc", "metadata"}
MONO = "/System/Library/Fonts/SFNSMono.ttf"


def parse(body):
    root = []
    stack, i = [root], 0
    while i < len(body):
        if body[i] != "<":
            j = body.find("<", i)
            j = len(body) if j < 0 else j
            text = body[i:j].strip()
            if text:
                stack[-1].append(text)
            i = j
            continue
        if body.startswith("<!--", i):
            i = body.index("-->", i) + 3
            continue
        j = body.index(">", i) + 1
        tag = body[i:j]
        if tag.startswith("</"):
            stack.pop()
        elif tag.endswith("/>"):
            stack[-1].append(tag)
        else:
            node = [tag, []]
            stack[-1].append(node)
            stack.append(node[1])
        i = j
    return root


def serialize(nodes):
    out = []
    for node in nodes:
        if isinstance(node, str):
            out.append(node)
        else:
            tag, children = node
            name = TAG_NAME.match(tag).group(1)
            out.append(tag if tag.endswith("/>") else tag + "".join(serialize(children)) + f"</{name}>")
    return out


def flatten(svg):
    """Head, the definitions, and the drawable elements in document order."""
    m = SVG_OPEN.search(svg)
    head, body = svg[: m.end()], svg[m.end() :]
    if body.rstrip().endswith("</svg>"):
        body = body.rstrip()[: -len("</svg>")]
    defs, leaves = [], []

    def walk(nodes, ancestors):
        for node in nodes:
            if isinstance(node, str):
                if ancestors:
                    leaves.append((list(ancestors), node))
                continue
            tag, children = node
            name = TAG_NAME.match(tag).group(1)
            if name in NOT_DRAWN:
                defs.append(tag + "".join(serialize(children)) + f"</{name}>")
            elif name == "g":
                walk(children, ancestors + [tag])
            else:
                leaves.append((list(ancestors), tag + "".join(serialize(children)) + f"</{name}>"))

    walk(parse(body), [])
    return head, defs, leaves


def draw(head, defs, leaves, k):
    parts = [head, "".join(defs)]
    for ancestors, element in leaves[:k]:
        parts.extend(ancestors)
        parts.append(element)
        parts.extend(f"</{TAG_NAME.match(t).group(1)}>" for t in reversed(ancestors))
    parts.append("</svg>")
    return "".join(parts)


def render_svg(text, size, path, background="rgb(127,127,127)"):
    svg_path = path.with_suffix(".svg")
    svg_path.write_text(text)
    if shutil.which("rsvg-convert"):
        subprocess.run(
            [
                "rsvg-convert", "-w", str(size), "-h", str(size),
                "-b", background, str(svg_path), "-o", str(path),
            ],
            check=True,
        )
    else:
        import cairosvg

        cairosvg.svg2png(url=str(svg_path), write_to=str(path), output_width=size, output_height=size)
    return Image.open(path).convert("RGB")


def hud_layer(width, height, rate, count, progress):
    """Transparent overlay with the live rate, the token count and a progress bar."""
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    big = ImageFont.truetype(MONO, 30)
    small = ImageFont.truetype(MONO, 19)
    right = width - 60
    d.text((right, 26), "DECODING", font=small, fill=(150, 150, 150, 255), anchor="ra")
    d.text((right, 50), f"{rate:,.0f} tok/s", font=big, fill=(255, 255, 255, 255), anchor="ra")
    d.text((right, 100), "OUTPUT", font=small, fill=(150, 150, 150, 255), anchor="ra")
    d.text((right, 124), f"{count:,} tokens", font=big, fill=(255, 255, 255, 255), anchor="ra")
    bar_w = 260
    d.rectangle([right - bar_w, 158, right, 163], fill=(70, 70, 70, 255))
    d.rectangle([right - bar_w, 158, right - bar_w + int(bar_w * progress), 163], fill=(235, 235, 235, 255))
    return layer


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--panel", type=int, default=840)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--speed", type=float, default=10.0, help="playback speedup over real time")
    ap.add_argument("--duration", type=float, default=12.0, help="video length in seconds, 0 uses --speed")
    ap.add_argument("--hold", type=float, default=3.0, help="seconds the finished trace stays on screen")
    ap.add_argument("--max-tokens", type=int, default=30000)
    ap.add_argument("--image-size", type=int, default=SIZE)
    ap.add_argument("--memory-gb", type=float, default=32.0)
    ap.add_argument("--svg", help="also write the traced SVG here")
    args = ap.parse_args(argv)

    set_memory_budget(args.memory_gb)
    model, processor = load(args.weights)
    image = prepare(args.image, args.image_size)
    print(f"loaded, image {image.size}", file=sys.stderr)

    t0 = time.perf_counter()
    ids, marks = trace(model, processor, image, max_tokens=args.max_tokens, size=args.image_size)
    wall = time.perf_counter() - t0
    text = processor.tokenizer.decode(ids)
    svg = to_svg(text)
    if svg is None:
        raise SystemExit("no complete <svg> in the output")
    if args.svg:
        Path(args.svg).write_text(svg)
    rate = len(ids) / wall
    print(f"{len(ids)} tokens in {wall:.1f}s = {rate:.1f} tok/s", file=sys.stderr)

    head, defs, leaves = flatten(svg)
    print(f"{len(leaves)} drawable elements", file=sys.stderr)

    panel = args.panel
    gutter, top = 60, 180
    width = gutter * 3 + panel * 2
    height = top + panel + gutter
    photo = image.resize((panel, panel), Image.Resampling.LANCZOS)

    tmp = Path(tempfile.mkdtemp())
    video_s = args.duration if args.duration > 0 else wall / args.speed
    n_frames = max(1, int(video_s * args.fps))
    print(f"{n_frames} frames at {args.fps} fps", file=sys.stderr)

    def frame_token(i):
        """How many tokens have been written at frame i."""
        if args.duration <= 0:
            t_real = i / args.fps * args.speed
            return sum(1 for _, s in marks if s <= t_real)
        return round(len(ids) * i / max(1, n_frames - 1))

    frame_dir = tmp / "frames"
    frame_dir.mkdir()
    rendered = {}
    for i in range(n_frames):
        count = frame_token(i)
        t_real = marks[count - 1][1] if count else 0.0
        k = 0
        if count:
            prefix = processor.tokenizer.decode(ids[:count])
            k = sum(1 for _, el in leaves if el in prefix)
        canvas = Image.new("RGB", (width, height), (16, 16, 16))
        canvas.paste(photo, (gutter, top))
        if k:
            if k not in rendered:
                rendered[k] = render_svg(draw(head, defs, leaves, k), panel, tmp / f"s{k}.png")
            canvas.paste(rendered[k], (gutter * 2 + panel, top))
        else:
            canvas.paste(Image.new("RGB", (panel, panel), (127, 127, 127)), (gutter * 2 + panel, top))
        recent = [(s, n) for n, s in marks if t_real - 1.5 <= s <= t_real]
        live = (recent[-1][1] - recent[0][1]) / (recent[-1][0] - recent[0][0]) if len(recent) > 1 else 0.0
        canvas = canvas.convert("RGBA")
        canvas.alpha_composite(hud_layer(width, height, live, count, count / max(1, len(ids))))
        canvas.convert("RGB").save(frame_dir / f"{i:05d}.png")

    # Hold the finished trace so it can be read before the clip ends.
    hold_frames = int(args.hold * args.fps)
    for j in range(hold_frames):
        shutil.copyfile(frame_dir / f"{n_frames - 1:05d}.png", frame_dir / f"{n_frames + j:05d}.png")
    n_frames += hold_frames

    out = Path(args.out)
    if out.suffix == ".mp4" and shutil.which("ffmpeg"):
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", str(args.fps),
                "-i", str(frame_dir / "%05d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                "-movflags", "+faststart", str(out),
            ],
            check=True,
        )
    else:
        frames = [Image.open(frame_dir / f"{i:05d}.png") for i in range(n_frames)]
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps), loop=0)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)", file=sys.stderr)


if __name__ == "__main__":
    main()
