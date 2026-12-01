"""Top-level Unlimited-SVG model in MLX."""

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .encoder import ClipEncoder, DeepEncoder, SamEncoder
from .language import LanguageModel


class UnlimitedSVG(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        lang = cfg["language_config"]
        self.cfg = cfg
        self.image_newline = mx.zeros((lang["hidden_size"],))
        self.view_seperator = mx.zeros((lang["hidden_size"],))
        self.encoder = DeepEncoder(
            SamEncoder(), ClipEncoder(), project_dim=2048, n_embed=lang["hidden_size"]
        )
        self.language_model = LanguageModel(lang)

    # -- vision ------------------------------------------------------------
    def image_features(self, pixels, image_size=2048):
        """pixels: (H, W, 3) float32 in [-1, 1] -> (grid*grid, hidden) features."""
        grid = image_size // 16
        cache = getattr(self, "_table_cache", None)
        if cache is None or cache[0] != grid:
            sam_pos, sam_rel = self.encoder.sam.tables(grid)
            cache = (grid, sam_pos, sam_rel, self._clip_pos(image_size // 64))
            self._table_cache = cache
        _, sam_pos, sam_rel, clip_pos = cache
        feats = self.encoder(mx.array(pixels)[None], sam_pos, sam_rel, clip_pos)
        return feats[0]

    def encode_image(self, pixels, image_size=2048):
        """pixels -> the 1057 embeddings that replace the image tokens."""
        return self._layout(self.image_features(pixels, image_size))

    def _clip_pos(self, grid):
        from .interp import bicubic

        table = self.encoder.clip.pos_embed  # (257, 1024)
        cls, patches = table[:1], table[1:]
        src = int(round(patches.shape[0] ** 0.5))
        if src != grid:
            resized = mx.array(bicubic(_np(patches).reshape(src, src, -1), grid, grid))
            # The interpolation runs in float32; keeping the result there would
            # upcast the whole encoder, the residual stream and the KV cache.
            patches = resized.astype(table.dtype).reshape(grid * grid, -1)
        return mx.concatenate([cls, patches], axis=0)[None]

    def _layout(self, feats):
        """Insert a newline embedding at the end of each row, then a separator.

        The tower runs in float32, as the released model does; the language model
        wants the weight dtype, and leaving it in float32 there would upcast the
        residual stream and the key/value cache with it.
        """
        grid = int(round(feats.shape[0] ** 0.5))
        rows = feats.reshape(grid, grid, -1)
        nl = mx.broadcast_to(self.image_newline, (grid, 1, self.image_newline.size))
        rows = mx.concatenate([rows, nl], axis=1).reshape(-1, feats.shape[-1])
        out = mx.concatenate([rows, self.view_seperator[None]], axis=0)
        return out.astype(self.language_model.embed_tokens.weight.dtype)

    # -- text --------------------------------------------------------------
    def embed_tokens(self, ids, image_embeds=None, image_mask=None):
        x = self.language_model.embed_tokens(mx.array(ids)[None])
        if image_embeds is not None:
            # Scatter the image features into the masked positions, the way the
            # reference's masked_scatter_ does.
            mask = mx.array(np.asarray(image_mask, dtype=bool))
            idx = mx.maximum(mx.cumsum(mask.astype(mx.int32), axis=0) - 1, 0)
            placed = image_embeds[idx][None]
            x = mx.where(mask[None, :, None], placed, x)
        return x

    def logits(self, inputs_embeds, cache=None):
        """Returns (logits, cache); a fresh cache is made for a prefill."""
        if cache is None:
            cache = self.language_model.new_cache()
            return self.language_model(inputs_embeds, "causal", cache), cache
        return self.language_model(inputs_embeds, None, cache), cache

    # -- loading -----------------------------------------------------------
    @classmethod
    def from_pretrained(cls, path):
        path = Path(path)
        cfg = json.loads((path / "config.json").read_text())
        model = cls(cfg)
        weights = mx.load(str(_weights_file(path)))
        model.load_weights(list(weights.items()), strict=False)
        model.eval()
        return model


def _weights_file(path):
    for name in ("model-fused.safetensors", "model.safetensors"):
        if (path / name).exists():
            return path / name
    raise FileNotFoundError(f"no converted weights in {path}")


def _np(array):
    import numpy as np

    return np.array(array.astype(mx.float32))
