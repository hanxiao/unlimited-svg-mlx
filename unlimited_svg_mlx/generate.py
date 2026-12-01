"""Greedy / sampled decoding over the MLX model."""

import re
from pathlib import Path

import mlx.core as mx

from .image import build_prompt, load_image

SVG_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL)


def generate(
    model,
    tokenizer,
    pixels,
    image_size=2048,
    max_new_tokens=30000,
    temperature=0.0,
    prompt=" SVG:",
    on_token=None,
    image_embeds=None,
):
    """Prefill the image and text prompt, then decode until EOS."""
    if image_embeds is None:
        image_embeds = model.encode_image(pixels, image_size)
    ids, mask = build_prompt(tokenizer, prompt, image_size)
    embeds = model.embed_tokens(ids, image_embeds, mask)

    logits, cache = model.logits(embeds)
    tokens = []
    for _ in range(max_new_tokens):
        # The argmax is the only value that has to reach the CPU, so it is also
        # what evaluates the step. Materialising the logits first would add a
        # second round trip per token.
        tok = _pick(logits[:, -1], temperature)
        if tok == tokenizer.eos_id:
            break
        tokens.append(tok)
        if on_token is not None:
            on_token(tokens)
        logits, cache = model.logits(model.embed_tokens([tok]), cache)
    return tokens


def _pick(logits, temperature):
    if temperature <= 0:
        return int(mx.argmax(logits[0]))
    probs = mx.softmax(logits[0].astype(mx.float32) / temperature)
    return int(mx.random.categorical(probs))


def trace(model, tokenizer, image_path, image_size=2048, partial=None, every=256, **kwargs):
    """Run the model on one image and return (svg, token count, seconds).

    `partial` is a path to rewrite every `every` tokens, so a run that is
    interrupted or killed does not lose its SVG.
    """
    import time

    pixels, _ = load_image(image_path, image_size)
    written = [0]

    def on_token(tokens):
        if partial is None or len(tokens) - written[0] < every:
            return
        written[0] = len(tokens)
        text = tokenizer.decode(tokens)
        match = SVG_RE.search(text)
        Path(partial).write_text(match.group() if match else text)

    t0 = time.perf_counter()
    tokens = generate(model, tokenizer, pixels, image_size=image_size, on_token=on_token, **kwargs)
    elapsed = time.perf_counter() - t0
    text = tokenizer.decode(tokens)
    match = SVG_RE.search(text)
    return (match.group() if match else None), len(tokens), elapsed
