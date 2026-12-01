"""Does more compute, or a different prompt, trace better?

    python scripts/prompt_probe.py examples/mission-s.jpg

Each configuration traces the same photo, renders the SVG and scores it against
the padded input the model was given: mean absolute pixel error and the
correlation of the two images. More compute means more image tokens
(--image-size) or a longer output (--max-tokens); there is no reasoning mode.
"""

import argparse
import os
import subprocess
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

from unlimited_svg_mlx.budget import set_memory_budget
from unlimited_svg_mlx.trace import PROMPT, load, prepare, to_svg, trace

WEIGHTS = os.environ.get("UNLIMITED_SVG_WEIGHTS", "unlimited-svg-mlx-weights")


def score(svg, image, size=512, tmp=None):
    svg_path = Path(tmp) / "s.svg"
    png_path = Path(tmp) / "s.png"
    svg_path.write_text(svg)
    subprocess.run(
        ["rsvg-convert", "-w", str(size), "-h", str(size), "-b", "rgb(127,127,127)",
         str(svg_path), "-o", str(png_path)],
        check=True,
    )
    got = np.asarray(Image.open(png_path).convert("RGB").resize((size, size)), dtype=np.float32)
    want = np.asarray(image.resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32)
    mae = np.abs(got - want).mean()
    corr = np.corrcoef(got.ravel(), want.ravel())[0, 1]
    return mae, corr


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--memory-gb", type=float, default=32.0)
    args = ap.parse_args()

    set_memory_budget(args.memory_gb)
    model, processor = load(args.weights)
    tmp = tempfile.mkdtemp()

    configs = [
        ("1024 px, ' SVG:'", 1024, 30000, PROMPT),
        ("2048 px, ' SVG:'", 2048, 30000, PROMPT),
        ("1024 px, ' SVG, detailed:'", 1024, 30000, "<image> SVG, detailed:"),
        ("1024 px, ' Vectorize the image as SVG:'", 1024, 30000, "<image> Vectorize the image as SVG:"),
    ]
    for label, size, max_tokens, prompt in configs:
        image = prepare(args.image, size)
        t0 = time.perf_counter()
        ids, marks = trace(model, processor, image, max_tokens=max_tokens, size=size, prompt=prompt)
        wall = time.perf_counter() - t0
        svg = to_svg(processor.tokenizer.decode(ids))
        if svg is None:
            print(f"{label:34s} no complete svg ({len(ids)} tokens)")
            continue
        mae, corr = score(svg, image, tmp=tmp)
        rate = len(ids) / marks[-1][1] if marks else 0
        print(
            f"{label:34s} {len(ids):6d} tokens  {wall:5.1f}s  {rate:5.0f} tok/s  "
            f"MAE {mae:5.2f}  corr {corr:.4f}"
        )


if __name__ == "__main__":
    main()
