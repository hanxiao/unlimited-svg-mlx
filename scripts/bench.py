"""Timing and memory for one image.

    python scripts/bench.py examples/porsche-911.png --size 2048 --tokens 2000
    python scripts/bench.py examples/porsche-911.png --draft-len 0
"""

import argparse
import os
import time

import mlx.core as mx

from unlimited_svg_mlx.generate import generate
from unlimited_svg_mlx.image import load_image
from unlimited_svg_mlx.model import UnlimitedSVG
from unlimited_svg_mlx.runtime import set_memory_budget
from unlimited_svg_mlx.tokenizer import SVFTokenizer

WEIGHTS = os.environ.get("UNLIMITED_SVG_WEIGHTS", "unlimited-svg-mlx-weights")


def gb(x):
    return x / 1024**3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--tokens", type=int, default=2000)
    ap.add_argument("--memory-gb", type=float, default=32.0)
    ap.add_argument("--weights", default=WEIGHTS)
    args = ap.parse_args()

    set_memory_budget(args.memory_gb)
    model = UnlimitedSVG.from_pretrained(args.weights)
    tok = SVFTokenizer(args.weights)

    pixels, _ = load_image(args.image, args.size)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    image_embeds = model.encode_image(pixels, args.size)
    mx.eval(image_embeds)
    enc = time.perf_counter() - t0

    t0 = time.perf_counter()
    tokens = generate(
        model,
        tok,
        pixels,
        image_size=args.size,
        max_new_tokens=args.tokens,
        image_embeds=image_embeds,
    )
    dt = time.perf_counter() - t0
    print(f"encoder {enc:.2f}s")
    print(
        f"decode {len(tokens)} tokens in {dt:.1f}s = {len(tokens) / dt:.1f} tok/s, "
        f"peak {gb(mx.get_peak_memory()):.2f} GB"
    )


if __name__ == "__main__":
    main()
