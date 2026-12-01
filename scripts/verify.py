"""Compare the MLX port against the PyTorch reference dump.

    python scripts/reference.py IMAGE ref.npz --size 512
    python scripts/verify.py IMAGE ref.npz --weights DIR --size 512
"""

import argparse
import os

import mlx.core as mx
import numpy as np

from unlimited_svg_mlx.generate import _pick
from unlimited_svg_mlx.image import build_prompt, load_image
from unlimited_svg_mlx.model import UnlimitedSVG
from unlimited_svg_mlx.tokenizer import SVFTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("reference")
    ap.add_argument("--weights", default=os.environ.get("UNLIMITED_SVG_WEIGHTS", "unlimited-svg-mlx-weights"))
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()

    ref = np.load(args.reference)
    model = UnlimitedSVG.from_pretrained(args.weights)
    tok = SVFTokenizer(args.weights)

    pixels, _ = load_image(args.image, args.size)
    feats = model.image_features(pixels, args.size)
    mx.eval(feats)
    got = np.array(feats.astype(mx.float32))
    want = ref["feats"]
    print(f"encoder feats: mlx {got.shape} ref {want.shape}")
    scale = np.abs(want).mean()
    print(
        f"  max abs diff {np.abs(got - want).max():.5f} "
        f"(mean |ref| {scale:.4f}), cosine {_cos(got, want):.6f}"
    )

    ids, mask = build_prompt(tok, " SVG:", args.size)
    assert np.array_equal(np.array(ids), ref["input_ids"]), "prompt tokens differ"
    embeds = model.embed_tokens(ids, model._layout(feats), mask)
    logits, cache = model.logits(embeds)
    mx.eval(logits, cache)
    lg = np.array(logits[0, -1].astype(mx.float32))
    lr = ref["logits0"]
    top = np.argsort(-lr)[:5]
    print(f"prefill logits: max abs diff {np.abs(lg - lr).max():.4f}")
    print(f"  ref top5 {top.tolist()} -> mlx top5 {np.argsort(-lg)[:5].tolist()}")

    produced = []
    for _ in range(len(ref["tokens"])):
        nxt = _pick(logits[:, -1], 0.0)
        produced.append(nxt)
        logits, cache = model.logits(model.embed_tokens([nxt]), cache)
        mx.eval(logits)
    want_tokens = ref["tokens"].tolist()
    print(f"greedy tokens: mlx {produced}")
    print(f"               ref {want_tokens}")
    print("MATCH" if produced == want_tokens else "MISMATCH")


def _cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


if __name__ == "__main__":
    main()
