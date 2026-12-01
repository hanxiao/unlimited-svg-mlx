"""Does the MLX run produce what the released checkpoint produces?

    python scripts/reference.py examples/porsche-crest.jpg ref.npz --size 512 --tokens 24
    python scripts/check.py examples/porsche-crest.jpg ref.npz --size 512

`reference.py` runs the checkpoint in PyTorch on the CPU and dumps the prompt
tokens, the prefill logits and the first greedy tokens. This compares the MLX
run against that dump. Greedy tokens matching one for one is the check that
matters: a port can be close in the logits and still drift a token later.
"""

import argparse
import os

import mlx.core as mx
import numpy as np

from unlimited_svg_mlx.budget import set_memory_budget
from unlimited_svg_mlx.trace import PROMPT, load, prepare, prefill

WEIGHTS = os.environ.get("UNLIMITED_SVG_WEIGHTS", "unlimited-svg-mlx-weights")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("reference")
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--memory-gb", type=float, default=32.0)
    args = ap.parse_args()

    set_memory_budget(args.memory_gb)
    ref = np.load(args.reference)
    model, processor = load(args.weights)
    image = prepare(args.image, args.size)

    inputs = processor(
        text=PROMPT,
        images=[image],
        inference_mode=False,
        image_size=args.size,
        base_size=args.size,
        cropping=False,
    )
    ids = np.array(inputs["input_ids"]).ravel()
    same_ids = np.array_equal(ids, ref["input_ids"])
    print(f"prompt tokens: {len(ids)} {'identical' if same_ids else 'DIFFERENT'}")

    logits, cache = prefill(model, processor, image, args.size)
    mx.eval(logits)
    got = np.array(logits[0].astype(mx.float32))
    want = ref["logits0"]
    print(f"prefill logits: max abs diff {np.abs(got - want).max():.4f}")
    print(f"  reference top5 {np.argsort(-want)[:5].tolist()}")
    print(f"  mlx       top5 {np.argsort(-got)[:5].tolist()}")

    produced = []
    token = mx.argmax(logits, axis=-1)
    for _ in range(len(ref["tokens"])):
        mx.eval(token)
        tok = int(token.item())
        produced.append(tok)
        logits = model.language_model(token[None], cache=cache).logits[:, -1]
        token = mx.argmax(logits, axis=-1)

    expected = ref["tokens"].tolist()
    print(f"greedy tokens: mlx {produced}")
    print(f"               ref {expected}")
    ok = produced == expected
    print("MATCH" if ok and same_ids else "MISMATCH")
    raise SystemExit(0 if ok and same_ids else 1)


if __name__ == "__main__":
    main()
