"""Why a decode step costs what it costs: kernel latency, not arithmetic.

    python scripts/latency_probe.py --t 1500

A step is a serial chain of about 700 kernels at batch size 1. On this GPU the
chain, not the arithmetic, sets the cost: the parts measured alone come to a
fraction of what the whole step takes, and a pass carrying eight tokens costs
barely more than a pass carrying one.
"""

import argparse
import time

import mlx.core as mx
import mlx.nn as nn

from unlimited_svg_mlx.image import build_prompt, load_image
from unlimited_svg_mlx.model import UnlimitedSVG
from unlimited_svg_mlx.runtime import set_memory_budget
from unlimited_svg_mlx.tokenizer import SVFTokenizer

WEIGHTS = "/Volumes/han2tb/models/Unlimited-SVG-mlx"
REPS = 20


def best(fn, rounds=5):
    fn()
    mx.eval()
    out = 1e9
    for _ in range(rounds):
        t0 = time.perf_counter()
        mx.eval(fn())
        out = min(out, time.perf_counter() - t0)
    return out / REPS * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=int, default=1500)
    args = ap.parse_args()
    set_memory_budget(32)
    model = UnlimitedSVG.from_pretrained(WEIGHTS)
    tok = SVFTokenizer(WEIGHTS)
    lm = model.language_model
    ids, mask = build_prompt(tok, " SVG:", 512)
    pixels, _ = load_image("examples/porsche-911.png", 512)
    embeds = model.embed_tokens(ids, model.encode_image(pixels, 512), mask)
    logits, cache = model.logits(embeds)
    mx.eval(logits)
    while cache[0].offset < args.t:
        logits, cache = model.logits(model.embed_tokens([128000]), cache)
        mx.eval(logits)
    print(f"cache at {cache[0].offset} tokens")

    x0 = model.embed_tokens([128000])
    layer = lm.layers[-1]

    def attn(x):
        return x + layer.self_attn(layer.input_layernorm(x), None, cache[-1])

    def moe(x):
        return x + layer.mlp(layer.post_attention_layernorm(x))

    def chain(fn):
        def f():
            x = x0
            for _ in range(REPS):
                x = fn(x)
            return x

        return f

    print(f"attention, dependent     {best(chain(attn)):6.3f} ms/layer")
    print(f"moe, dependent           {best(chain(moe)):6.3f} ms/layer")
    print(f"attention + moe, dep     {best(chain(lambda x: moe(attn(x)))):6.3f} ms/layer")

    for m in (1, 2, 4, 8, 16):
        xb = model.embed_tokens([128000] * m)
        model.logits(xb, cache)
        mx.eval()

        def f(xb=xb):
            out = model.logits(xb, cache)[0]
            mx.eval(out)

        t0 = time.perf_counter()
        for _ in range(5):
            f()
        dt = (time.perf_counter() - t0) / 5 * 1e3
        print(f"step with {m:2d} tokens      {dt:6.2f} ms  ({m / dt * 1e3:6.0f} tok/s of capacity)")


if __name__ == "__main__":
    main()
