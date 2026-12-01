"""Tracing loop on top of mlx-vlm.

The model itself comes from `mlx-vlm`; this module only prepares the image the
way the released model expects, runs one token at a time, and reports progress.
"""

import re
import time

import mlx.core as mx
import numpy as np
from PIL import Image, ImageOps

SIZE = 2048
PROMPT = "<image> SVG:"
EOS = 1
SVG_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL)


def load(path, float32_vision=True):
    """Load the weights and put the vision tower in float32, as the release runs it."""
    from mlx.utils import tree_map
    from mlx_vlm import load as vlm_load

    model, processor = vlm_load(path)
    if float32_vision:
        for part in (model.sam_model, model.vision_model, model.projector):
            part.update(tree_map(lambda p: p.astype(mx.float32), part.parameters()))
    return model, processor


def prepare(path, size=SIZE, pad=(127, 127, 127)):
    """Composite on white, EXIF-transpose, pad to a square on `pad`."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, (255, 255, 255))
            image.paste(rgba, mask=rgba.getchannel("A"))
        else:
            image = image.convert("RGB")
        return ImageOps.pad(image, (size, size), method=Image.Resampling.BICUBIC, color=pad)


def prefill(model, processor, image, size=SIZE, prompt=PROMPT):
    """Run the image and the prompt; return the next-token logits and the cache."""
    from mlx_vlm.models.cache import KVCache

    inputs = processor(
        text=prompt,
        images=[image],
        inference_mode=False,
        image_size=size,
        base_size=size,
        cropping=False,
    )
    pixels = mx.array(np.asarray(image, dtype=np.float32) / 127.5 - 1.0)
    pixels = pixels.transpose(2, 0, 1)[None]
    embeds = model.get_input_embeddings(
        inputs["input_ids"],
        [inputs["images"][0], pixels],
        inputs["images_spatial_crop"],
        inputs["images_seq_mask"],
    ).inputs_embeds
    mx.eval(embeds)
    cache = [KVCache() for _ in model.language_model.layers]
    logits = model.language_model(inputs["input_ids"], inputs_embeds=embeds, cache=cache).logits[:, -1]
    return logits, cache


def trace(model, processor, image, max_tokens=30000, size=SIZE, temperature=0.0, on_token=None, prompt=PROMPT):
    """Decode until EOS. Returns the token ids and (index, seconds) per token."""
    logits, cache = prefill(model, processor, image, size, prompt)
    ids, marks = [], []
    start = time.perf_counter()
    for _ in range(max_tokens):
        if temperature > 0:
            token = mx.random.categorical(logits.astype(mx.float32) / temperature)
        else:
            token = mx.argmax(logits, axis=-1)
        mx.eval(token)
        tok = int(token.item())
        if tok == EOS:
            break
        ids.append(tok)
        marks.append((len(ids), time.perf_counter() - start))
        if on_token is not None:
            on_token(ids, marks[-1][1])
        logits = model.language_model(token[None], cache=cache).logits[:, -1]
    return ids, marks


def to_svg(text):
    match = SVG_RE.search(text)
    return match.group() if match else None
