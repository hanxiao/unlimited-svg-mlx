"""Image preparation and prompt layout for Unlimited-SVG."""

import math

import numpy as np
from PIL import Image, ImageOps


def flatten_alpha(image):
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def load_image(path, size=2048):
    """Pad the long edge to `size` on a grey square canvas, normalised to [-1, 1]."""
    with Image.open(path) as image:
        image = flatten_alpha(ImageOps.exif_transpose(image))
    canvas = ImageOps.pad(
        image, (size, size), method=Image.Resampling.BICUBIC, color=(127, 127, 127)
    )
    pixels = np.asarray(canvas, dtype=np.float32) / 255.0
    pixels = (pixels - 0.5) / 0.5
    return pixels.astype(np.float32), image.size


IMAGE_TOKEN_ID = 128815
PATCH_SIZE = 16
DOWNSAMPLE_RATIO = 4


def image_token_layout(image_size=2048):
    """The 1057 image tokens: 32x32 grid rows each followed by a newline token."""
    num_queries = math.ceil((image_size // PATCH_SIZE) / DOWNSAMPLE_RATIO)
    tokens = ([IMAGE_TOKEN_ID] * num_queries + [IMAGE_TOKEN_ID]) * num_queries
    tokens.append(IMAGE_TOKEN_ID)
    return tokens


def build_prompt(tokenizer, text=" SVG:", image_size=2048, bos_id=0):
    """Token ids for `[bos] + image tokens + text tokens` and the image mask."""
    ids = [bos_id] + image_token_layout(image_size) + tokenizer.encode(text)
    mask = np.zeros(len(ids), dtype=bool)
    mask[1 : 1 + len(image_token_layout(image_size))] = True
    return ids, mask
