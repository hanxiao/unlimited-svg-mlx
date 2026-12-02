"""Animate several traces in a grid, each photo beside its drawing.

    python scripts/sheet.py images/*.jpg --out sheet.mp4 --weights DIR

Every image is traced once, then the frames are built by compositing the elements
the model has written up to that point. Each element is rasterised once, not once
per frame. The grid advances by fraction of total output, so all the drawings
finish together; the rate in the corner is the aggregate over the whole run.

The run is cached next to the output, so changing the layout does not trace the
images again.
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import mlx.core as mx
from PIL import Image

from unlimited_svg_mlx.budget import set_memory_budget
from unlimited_svg_mlx.draw import Painter
from unlimited_svg_mlx.hud import hud_layer
from unlimited_svg_mlx.trace import SIZE, load, prepare, to_svg, trace

WEIGHTS = os.environ.get("UNLIMITED_SVG_WEIGHTS", "unlimited-svg-mlx-weights")


def trace_all(images, weights, image_size, memory_gb, svg_dir):
    set_memory_budget(memory_gb)
    model, processor = load(weights)
    runs = []
    for path in images:
        image = prepare(path, image_size)
        ids, marks = trace(model, processor, image, max_tokens=32000, size=image_size)
        svg = to_svg(processor.tokenizer.decode(ids))
        if svg is None:
            raise SystemExit(f"{path}: no closed SVG after {len(ids)} tokens")
        if svg_dir:
            Path(svg_dir).mkdir(parents=True, exist_ok=True)
            (Path(svg_dir) / (Path(path).stem + ".svg")).write_text(svg)
        runs.append({"image": str(path), "ids": ids, "marks": marks, "svg": svg})
        print(f"{path}: {len(ids)} tokens", flush=True)
    return runs, processor


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--half", type=int, default=250, help="size of the photo and of the drawing")
    ap.add_argument("--inner", type=int, default=8, help="gap between photo and drawing")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--hold", type=float, default=5.0)
    ap.add_argument("--image-size", type=int, default=SIZE)
    ap.add_argument("--memory-gb", type=float, default=32.0)
    ap.add_argument("--svg-dir")
    ap.add_argument("--cache", help="reuse a previous run instead of tracing again")
    args = ap.parse_args(argv)

    out = Path(args.out)
    cache = Path(args.cache) if args.cache else out.with_suffix(".runs.json")
    if cache.exists():
        runs = json.loads(cache.read_text())
        from mlx_vlm import load as vlm_load

        _, processor = vlm_load(args.weights)
        print(f"reusing {cache}", flush=True)
    else:
        runs, processor = trace_all(args.images, args.weights, args.image_size, args.memory_gb, args.svg_dir)
        cache.write_text(json.dumps(runs))

    total_tokens = sum(len(r["ids"]) for r in runs)
    total_decode = sum(r["marks"][-1][1] for r in runs if r["marks"])
    rate = total_tokens / total_decode if total_decode else 0.0

    tmp = Path(tempfile.mkdtemp())
    cells = []
    for r in runs:
        photo = prepare(r["image"], args.image_size).resize((args.half, args.half), Image.Resampling.LANCZOS)
        cells.append((r["ids"], Painter(r["svg"], args.half, tmp), photo))

    rows = (len(cells) + args.cols - 1) // args.cols
    cell_w = args.half * 2 + args.inner
    gap, top = 12, 170
    width = args.cols * cell_w + (args.cols + 1) * gap
    height = top + rows * args.half + (rows + 1) * gap
    grey = Image.new("RGB", (args.half, args.half), (127, 127, 127))

    n_frames = max(1, int(args.duration * args.fps))
    hold_frames = int(args.hold * args.fps)
    frame_dir = tmp / "frames"
    frame_dir.mkdir()
    for f in range(n_frames + hold_frames):
        p = min(1.0, f / max(1, n_frames - 1))
        canvas = Image.new("RGB", (width, height), (16, 16, 16))
        shown = 0
        for i, (ids, painter, photo) in enumerate(cells):
            n = round(p * len(ids))
            k = painter.count_in(processor.tokenizer.decode(ids[:n])) if n else 0
            tile = painter.advance(k)
            r, c = divmod(i, args.cols)
            x = gap + c * (cell_w + gap)
            y = top + gap + r * (args.half + gap)
            canvas.paste(photo, (x, y))
            canvas.paste(grey, (x + args.half + args.inner, y))
            canvas.paste(tile, (x + args.half + args.inner, y), tile)
            shown += n
        canvas = canvas.convert("RGBA")
        canvas.alpha_composite(hud_layer(width, height, rate, shown, p))
        canvas.convert("RGB").save(frame_dir / f"{f:05d}.png")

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
