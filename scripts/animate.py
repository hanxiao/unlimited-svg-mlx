"""Animate a trace: the photo, then the SVG drawn element by element.

    python scripts/animate.py photo.png trace.svg out.gif

Renders with rsvg-convert when it is on PATH, otherwise with cairosvg.
"""

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

SVG_OPEN = re.compile(r"<svg\b[^>]*>", re.DOTALL)
TAG_NAME = re.compile(r"<([\w:]+)")
NOT_DRAWN = {"defs", "style", "title", "desc", "metadata"}


def parse(body):
    """Body text -> nested list of [open_tag, children] and leaf strings."""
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


def flatten(svg):
    """Return (head, defs, leaves) where each leaf is (ancestors, element)."""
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
                continue
            if name == "g":
                walk(children, ancestors + [tag])
            else:
                leaves.append((list(ancestors), tag + "".join(serialize(children)) + f"</{name}>"))

    def serialize(nodes):
        out = []
        for node in nodes:
            if isinstance(node, str):
                out.append(node)
            else:
                tag, children = node
                name = TAG_NAME.match(tag).group(1)
                if tag.endswith("/>"):
                    out.append(tag)
                else:
                    out.append(tag + "".join(serialize(children)) + f"</{name}>")
        return out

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


def render(svg_text, size, path):
    svg_path = path.with_suffix(".svg")
    svg_path.write_text(svg_text)
    if shutil.which("rsvg-convert"):
        subprocess.run(
            ["rsvg-convert", "-w", str(size), "-h", str(size), str(svg_path), "-o", str(path)],
            check=True,
        )
    else:
        try:
            import cairosvg
        except ImportError:
            raise SystemExit("need rsvg-convert or cairosvg to render frames")
        cairosvg.svg2png(url=str(svg_path), write_to=str(path), output_width=size, output_height=size)
    return Image.open(path).convert("RGB")


def photo_frame(image_path, size):
    with Image.open(image_path) as image:
        return ImageOps.pad(
            ImageOps.exif_transpose(image).convert("RGB"),
            (size, size),
            method=Image.Resampling.BICUBIC,
            color=(127, 127, 127),
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("svg")
    ap.add_argument("out")
    ap.add_argument("--size", type=int, default=520)
    ap.add_argument("--frames", type=int, default=44)
    ap.add_argument("--hold", type=int, default=1100, help="ms on the photo and on the final frame")
    args = ap.parse_args()

    head, defs, leaves = flatten(Path(args.svg).read_text())
    print(f"{len(leaves)} drawable elements")

    tmp = Path(tempfile.mkdtemp())
    frames = [photo_frame(args.image, args.size)]
    durations = [args.hold]

    stops = sorted({round(len(leaves) * (k + 1) / args.frames) for k in range(args.frames)})
    for k in stops:
        frames.append(render(draw(head, defs, leaves, k), args.size, tmp / f"f{k}.png"))
        durations.append(70)

    final = frames[-1]
    for _ in range(3):
        frames.append(final)
        durations.append(args.hold // 3)

    out = Path(args.out)
    frames[0].save(
        out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True
    )
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
