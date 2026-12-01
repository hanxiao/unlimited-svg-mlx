"""What actually moves the trace: resolution, preprocessing, prompt, test-time compute.

    python scripts/ablate.py examples/mission-s.jpg

Every row traces the same photo, renders the SVG and scores it against the padded
input the model was given. MAE is the mean absolute pixel error and corr the
correlation of the two images, both at 512 px. Lower MAE and higher corr are
better; the printed table is what the README carries.
"""

import argparse
import os
import tempfile
import time
from pathlib import Path

import mlx.core as mx

from unlimited_svg_mlx.budget import set_memory_budget
from unlimited_svg_mlx.trace import PROMPT, load, prepare, to_svg, trace
from scripts.prompt_probe import score

WEIGHTS = os.environ.get("UNLIMITED_SVG_WEIGHTS", "unlimited-svg-mlx-weights")
GREY = (127, 127, 127)


def configs():
    return [
        ("512 px, grey pad, ` SVG:`", dict(size=512)),
        ("1024 px, grey pad, ` SVG:`", dict(size=1024)),
        ("2048 px, grey pad, ` SVG:`", dict(size=2048)),
        ("1024 px, white pad, ` SVG:`", dict(size=1024, pad=(255, 255, 255))),
        ("1024 px, black pad, ` SVG:`", dict(size=1024, pad=(0, 0, 0))),
        ("1024 px, ` SVG, detailed:`", dict(size=1024, prompt="<image> SVG, detailed:")),
        ("1024 px, ` Vectorize the image as SVG:`", dict(size=1024, prompt="<image> Vectorize the image as SVG:")),
        ("1024 px, ` SVG:`, capped at 4000 tokens", dict(size=1024, max_tokens=4000)),
        ("1024 px, ` SVG:`, best of 3 at t=0.7", dict(size=1024, temperature=0.7, samples=3)),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--memory-gb", type=float, default=32.0)
    args = ap.parse_args()

    set_memory_budget(args.memory_gb)
    model, processor = load(args.weights)
    tmp = tempfile.mkdtemp()

    print("| config | output tok | wall | MAE | corr |")
    print("| --- | --- | --- | --- | --- |")
    for label, cfg in configs():
        samples = cfg.get("samples", 1)
        size = cfg["size"]
        image = prepare(args.image, size, cfg.get("pad", GREY))
        best = None
        tokens = wall = 0
        for s in range(samples):
            t0 = time.perf_counter()
            ids, marks = trace(
                model,
                processor,
                image,
                max_tokens=cfg.get("max_tokens", 30000),
                size=size,
                prompt=cfg.get("prompt", PROMPT),
                temperature=cfg.get("temperature", 0.0),
            )
            wall += time.perf_counter() - t0
            tokens = len(ids)
            svg = to_svg(processor.tokenizer.decode(ids))
            if svg is None:
                best = None if best is None else best
                continue
            mae, corr = score(svg, image, tmp=tmp)
            if best is None or mae < best[0]:
                best = (mae, corr, len(ids))
        if best is None:
            print(f"| {label} | {tokens} | {wall:.0f} s | no closed SVG | |")
        else:
            note = f"{tokens}" if samples == 1 else f"{best[2]} of {tokens}"
            print(f"| {label} | {note} | {wall:.0f} s | {best[0]:.2f} | {best[1]:.4f} |")


if __name__ == "__main__":
    main()
