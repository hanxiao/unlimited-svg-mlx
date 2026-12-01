"""Trace one image to SVG.

    python -m unlimited_svg_mlx.cli photo.jpg out.svg --weights DIR
"""

import argparse
import os
import sys
import time
from pathlib import Path

import mlx.core as mx

from .budget import DEFAULT_BUDGET_GB, set_memory_budget
from .trace import SIZE, load, prepare, to_svg, trace


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("output", nargs="?", default="output.svg")
    ap.add_argument("--weights", default=os.environ.get("UNLIMITED_SVG_WEIGHTS", "unlimited-svg-mlx-weights"))
    ap.add_argument("--image-size", type=int, default=SIZE)
    ap.add_argument("--max-tokens", type=int, default=30000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--memory-gb", type=float, default=DEFAULT_BUDGET_GB)
    ap.add_argument("--raw", help="also write the raw model output here")
    args = ap.parse_args(argv)

    set_memory_budget(args.memory_gb)
    t0 = time.perf_counter()
    model, processor = load(args.weights)
    print(f"loaded in {time.perf_counter() - t0:.1f}s", file=sys.stderr)

    image = prepare(args.image, args.image_size)
    t0 = time.perf_counter()
    ids, marks = trace(
        model, processor, image, max_tokens=args.max_tokens, size=args.image_size, temperature=args.temperature
    )
    wall = time.perf_counter() - t0
    text = processor.tokenizer.decode(ids)
    if args.raw:
        Path(args.raw).write_text(text)
    svg = to_svg(text)
    if svg is None:
        raise SystemExit(f"no complete <svg> in the output; {len(ids)} tokens written")
    Path(args.output).write_text(svg)
    decode = marks[-1][1] if marks else wall
    print(f"{len(ids)} tokens in {wall:.1f}s ({len(ids) / decode:.1f} tok/s decoding)", file=sys.stderr)
    print(f"peak {mx.get_peak_memory() / 1024**3:.1f} GB", file=sys.stderr)
    print(f"wrote {args.output} ({len(svg)} bytes)", file=sys.stderr)


if __name__ == "__main__":
    main()
