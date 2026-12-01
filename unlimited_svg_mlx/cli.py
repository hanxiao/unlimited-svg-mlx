"""Trace an image to SVG.

    python -m unlimited_svg_mlx.cli photo.jpg out.svg
"""

import argparse
import os
import sys
import time
from pathlib import Path

import mlx.core as mx

from .generate import trace
from .model import UnlimitedSVG
from .runtime import DEFAULT_BUDGET_GB, set_memory_budget
from .tokenizer import SVFTokenizer


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("output", nargs="?", default="output.svg")
    ap.add_argument("--weights", default=os.environ.get("UNLIMITED_SVG_WEIGHTS", "unlimited-svg-mlx-weights"))
    ap.add_argument("--max-new-tokens", type=int, default=30000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--image-size", type=int, default=2048)
    ap.add_argument("--draft-len", type=int, default=6, help="tokens per speculative pass, 0 disables")
    ap.add_argument("--memory-gb", type=float, default=DEFAULT_BUDGET_GB)
    args = ap.parse_args(argv)

    set_memory_budget(args.memory_gb)
    t0 = time.perf_counter()
    model = UnlimitedSVG.from_pretrained(args.weights)
    tokenizer = SVFTokenizer(args.weights)
    print(f"loaded in {time.perf_counter() - t0:.1f}s", file=sys.stderr)

    t0 = time.perf_counter()
    svg, n, _ = trace(
        model,
        tokenizer,
        args.image,
        partial=str(Path(args.output).with_suffix(".part.svg")),
        image_size=args.image_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        draft_len=args.draft_len,
    )
    elapsed = time.perf_counter() - t0
    print(f"{n} tokens in {elapsed:.1f}s ({n / max(elapsed, 1e-9):.1f} tok/s)", file=sys.stderr)
    print(f"peak {mx.get_peak_memory() / 1024**3:.1f} GB", file=sys.stderr)
    if svg is None:
        raise SystemExit("no complete <svg> in the output")
    Path(args.output).write_text(svg)
    print(f"wrote {args.output} ({len(svg)} bytes)", file=sys.stderr)


if __name__ == "__main__":
    main()
