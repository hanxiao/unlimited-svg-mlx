"""Timing and memory for one image: prefill, then N decode steps.

    python scripts/bench.py ../shots/p1.jpg --size 2048 --tokens 1000
"""

import argparse
import os
import time

import mlx.core as mx

from unlimited_svg_mlx.generate import _pick
from unlimited_svg_mlx.image import build_prompt, load_image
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
    ap.add_argument("--tokens", type=int, default=1000)
    ap.add_argument("--memory-gb", type=float, default=32.0)
    ap.add_argument("--weights", default=WEIGHTS)
    args = ap.parse_args()

    set_memory_budget(args.memory_gb)
    model = UnlimitedSVG.from_pretrained(args.weights)
    tok = SVFTokenizer(args.weights)
    print(f"weights loaded: active {gb(mx.get_active_memory()):.2f} GB")

    pixels, _ = load_image(args.image, args.size)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    ids, mask = build_prompt(tok, " SVG:", args.size)
    embeds = model.embed_tokens(ids, model.encode_image(pixels, args.size), mask)
    logits, cache = model.logits(embeds)
    mx.eval(logits)
    print(f"prefill: {time.perf_counter() - t0:.2f}s  peak {gb(mx.get_peak_memory()):.2f} GB")

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    n = 0
    for _ in range(args.tokens):
        nxt = _pick(logits[:, -1], 0.0)
        logits, cache = model.logits(model.embed_tokens([nxt]), cache)
        mx.eval(logits)
        n += 1
        if n % 250 == 0:
            rate = n / (time.perf_counter() - t0)
            print(f"  {n:5d} tok  {rate:5.1f} tok/s  peak {gb(mx.get_peak_memory()):.2f} GB")
    dt = time.perf_counter() - t0
    print(f"decode: {n} tokens in {dt:.1f}s = {n / dt:.1f} tok/s")
    print(f"peak memory {gb(mx.get_peak_memory()):.2f} GB, allocator cache {gb(mx.get_cache_memory()):.2f} GB")


if __name__ == "__main__":
    main()
