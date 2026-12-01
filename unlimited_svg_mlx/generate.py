"""Greedy / sampled decoding over the MLX model.

One token at a time leaves the GPU idle: a decode step is a serial chain of about
700 kernels, each of which costs tens of microseconds of latency that does not
grow with the batch. So a step carrying eight tokens costs almost the same as a
step carrying one, and the way to go faster is to put more tokens in each pass.

Speculative decoding does that without touching the output. A draft is proposed
from the tokens already written (an n-gram that occurred earlier), the model
verifies the whole draft in one pass, and only the tokens the model itself would
have picked are kept. Greedy output is unchanged by construction, which
`--draft-len 0` vs the default is checked against in tests.
"""

import re
from pathlib import Path

import mlx.core as mx

from .image import build_prompt, load_image

SVG_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL)


class LookupDrafter:
    """Proposes the tokens that followed the last occurrence of the current n-gram."""

    def __init__(self, n=2):
        self.n = n
        self.tokens = []
        self.index = {}

    def observe(self, ids):
        for tok in ids:
            if len(self.tokens) >= self.n:
                self.index[tuple(self.tokens[-self.n :])] = len(self.tokens)
            self.tokens.append(tok)

    def draft(self, k):
        if k <= 0 or len(self.tokens) < self.n:
            return []
        start = self.index.get(tuple(self.tokens[-self.n :]))
        if start is None:
            return []
        return self.tokens[start : start + k]


def generate(
    model,
    tokenizer,
    pixels,
    image_size=2048,
    max_new_tokens=30000,
    temperature=0.0,
    prompt=" SVG:",
    on_token=None,
    draft_len=6,
):
    """Prefill the image and text prompt, then decode until EOS."""
    image_embeds = model.encode_image(pixels, image_size)
    ids, mask = build_prompt(tokenizer, prompt, image_size)
    embeds = model.embed_tokens(ids, image_embeds, mask)

    logits, cache = model.logits(embeds)
    mx.eval(logits)
    tokens = []
    drafter = LookupDrafter() if draft_len > 0 else None

    while len(tokens) < max_new_tokens:
        tok = _pick(logits[:, -1], temperature)
        if tok == tokenizer.eos_id:
            break
        tokens.append(tok)
        if on_token is not None:
            on_token(tokens)
        if drafter is None:
            drafter_ids = []
        else:
            drafter.observe([tok])
            drafter_ids = drafter.draft(draft_len)

        if not drafter_ids:
            logits, cache = model.logits(model.embed_tokens([tok]), cache)
            mx.eval(logits)
            continue

        # One pass over the whole draft. `draft[0]` is the token just accepted, so
        # it is always right; the rest are kept only where the model agrees.
        draft = [tok] + drafter_ids
        base = cache[0].offset
        logits_v, cache = model.logits(model.embed_tokens(draft), cache)
        mx.eval(logits_v)
        preds = [int(mx.argmax(logits_v[0, i])) for i in range(len(draft))]
        accept = 1
        while accept < len(draft) and draft[accept] == preds[accept - 1]:
            accept += 1

        kept = draft[1:accept]
        if kept:
            tokens.extend(kept)
            if on_token is not None:
                on_token(tokens)
            if drafter is not None:
                drafter.observe(kept)
        # The cache holds the whole draft. Drop the rejected tail; the logits at
        # the last accepted position already predict the next token, which the
        # next pass feeds as its first draft token, so no extra pass is needed.
        for c in cache:
            c.truncate(base + accept)
        logits = logits_v[:, accept - 1 : accept]
        if len(tokens) >= max_new_tokens:
            del tokens[max_new_tokens:]
            break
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
