"""Animate several traces side by side, each drawing as it was generated.

    python scripts/sheet.py images/*.jpg --out sheet.mp4 --weights DIR

Every image is traced once, then the frames are built by compositing the elements
the model has written up to that point. Each element is rasterised once, not once
per frame. The grid advances by fraction of total output, so all the drawings
finish together; the rate in the corner is the aggregate over the whole run.
"""

import argparse
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import mlx.core as mx
from PIL import Image, ImageDraw, ImageFont

from unlimited_svg_mlx.budget import set_memory_budget
from unlimited_svg_mlx.draw import Painter
from unlimited_svg_mlx.hud import hud_layer
from unlimited_svg_mlx.trace import SIZE, load, prepare, to_svg, trace

WEIGHTS = os.environ.get("UNLIMITED_SVG_WEIGHTS", "unlimited-svg-mlx-weights")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--cell", type=int, default=300)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--hold", type=float, default=3.0)
    ap.add_argument("--image-size", type=int, default=SIZE)
    ap.add_argument("--memory-gb", type=float, default=32.0)
    ap.add_argument("--svg-dir", help="write each traced SVG here")
    args = ap.parse_args(argv)

    set_memory_budget(args.memory_gb)
    model, processor = load(args.weights)
    tmp = Path(tempfile.mkdtemp())

    runs = []
    total_tokens = 0
    total_decode = 0.0
    for path in args.images:
        image = prepare(path, args.image_size)
        ids, marks = trace(model, processor, image, max_tokens=32000, size=args.image_size)
        svg = to_svg(processor.tokenizer.decode(ids))
        if svg is None:
            raise SystemExit(f"{path}: no closed SVG after {len(ids)} tokens")
        if args.svg_dir:
            Path(args.svg_dir).mkdir(parents=True, exist_ok=True)
            (Path(args.svg_dir) / (Path(path).stem + ".svg")).write_text(svg)
        runs.append((ids, marks, Painter(svg, args.cell, tmp)))
        total_tokens += len(ids)
        total_decode += marks[-1][1] if marks else 0.0
        print(f"{path}: {len(ids)} tokens", flush=True)
    rate = total_tokens / total_decode if total_decode else 0.0

    rows = (len(runs) + args.cols - 1) // args.cols
    gap, top = 12, 170
    width = args.cols * args.cell + (args.cols + 1) * gap
    height = top + rows * args.cell + (rows - 1) * gap + gap
    grey = Image.new("RGB", (args.cell, args.cell), (127, 127, 127))

    n_frames = max(1, int(args.duration * args.fps))
    frame_dir = tmp / "frames"
    frame_dir.mkdir()
    drawn_tokens = 0
    for f in range(n_frames + int(args.hold * args.fps)):
        p = min(1.0, f / max(1, n_frames - 1))
        canvas = Image.new("RGB", (width, height), (16, 16, 16))
        shown = 0
        for i, (ids, _, painter) in enumerate(runs):
            n = round(p * len(ids))
            k = painter.count_in(processor.tokenizer.decode(ids[:n])) if n else 0
            tile = painter.advance(k)
            r, c = divmod(i, args.cols)
            x = gap + c * (args.cell + gap)
            y = top + r * (args.cell + gap)
            canvas.paste(grey, (x, y))
            canvas.paste(tile, (x, y), tile)
            shown += n
        drawn_tokens = shown
        canvas = canvas.convert("RGBA")
        canvas.alpha_composite(hud_layer(width, height, rate, drawn_tokens, p))
        canvas.convert("RGB").save(frame_dir / f"{f:05d}.png")

    out = Path(args.out)
    if out.suffix == ".mp4" and shutil.which("ffmpeg"):
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps),
             "-i", str(frame_dir / "%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-crf", "18", "-movflags", "+faststart", str(out)],
            check=True,
        )
    else:
        frames = [Image.open(frame_dir / f"{i:05d}.png") for i in range(n_frames)]
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps), loop=0)
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB), {total_tokens} tokens at {rate:.0f} tok/s", flush=True)


if __name__ == "__main__":
    main()
