"""Where a decode step spends its time, and how much memory it holds.

    python scripts/bench.py examples/porsche-911-gt3-rs.jpg --size 2048

Reports the step at several context lengths, the sustained rate, and the peak
footprint. This is the tool that showed the fp32 leak: a step that costs 32 ms
at 1000 tokens of context instead of 4.
"""

import argparse
import os
import time

import mlx.core as mx

from unlimited_svg_mlx.budget import set_memory_budget
from unlimited_svg_mlx.trace import load, prepare, prefill, trace

WEIGHTS = os.environ.get("UNLIMITED_SVG_WEIGHTS", "unlimited-svg-mlx-weights")


def gb(x):
    return x / 1024**3


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--tokens", type=int, default=2000)
    ap.add_argument("--contexts", default="1000,3000,6000")
    ap.add_argument("--memory-gb", type=float, default=32.0)
    args = ap.parse_args()

    set_memory_budget(args.memory_gb)
    model, processor = load(args.weights)
    image = prepare(args.image, args.size)

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    logits, cache = prefill(model, processor, image, args.size)
    mx.eval(logits)
    print(f"prefill: {time.perf_counter() - t0:.2f}s, peak {gb(mx.get_peak_memory()):.2f} GB")

    token = mx.argmax(logits, axis=-1)
    mx.eval(token)

    def step():
        out = model.language_model(token[None], cache=cache).logits[:, -1]
        mx.eval(out)

    def best(rounds=6, reps=3):
        best_ms = 1e9
        for _ in range(rounds):
            t0 = time.perf_counter()
            for _ in range(reps):
                step()
            best_ms = min(best_ms, (time.perf_counter() - t0) / reps * 1e3)
        return best_ms

    for target in (int(x) for x in args.contexts.split(",")):
        while cache[0].offset < target:
            step()
        for _ in range(5):
            step()  # warm the shapes before timing them
        ms = best()
        print(f"step at {cache[0].offset:5d} tokens of context: {ms:6.2f} ms  ({1000 / ms:5.0f} tok/s)")

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    ids, marks = trace(model, processor, image, max_tokens=args.tokens, size=args.size)
    wall = time.perf_counter() - t0
    decode = marks[-1][1] if marks else wall
    print(
        f"trace {len(ids)} tokens in {wall:.1f}s ({len(ids) / decode:.1f} tok/s decoding), "
        f"peak {gb(mx.get_peak_memory()):.2f} GB"
    )


if __name__ == "__main__":
    main()
