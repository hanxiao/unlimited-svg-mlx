"""The 12-layer DeepSeek-V2 style MoE decoder in MLX."""

import mlx.core as mx
import mlx.nn as nn


class KVCache:
    """Key/value cache grown in fixed blocks and written in place.

    Rebuilding the cache with `concatenate` on every step looks harmless, but it
    copies the whole cache per layer per token and keeps every dead buffer in
    MLX's reuse pool: 2.3 ms per layer at 1000 tokens, which was 85 percent of a
    decode step. Growing by `step` tokens and writing at the offset costs nothing
    measurable.
    """

    step = 256

    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        prev = self.offset
        if self.keys is None or (prev + keys.shape[2]) > self.keys.shape[2]:
            b, h, _, kd = keys.shape
            vd = values.shape[3]
            blocks = (self.step + keys.shape[2] - 1) // self.step
            new_k = mx.zeros((b, h, blocks * self.step, kd), keys.dtype)
            new_v = mx.zeros((b, h, blocks * self.step, vd), values.dtype)
            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v
        self.offset += keys.shape[2]
        self.keys[..., prev : self.offset, :] = keys
        self.values[..., prev : self.offset, :] = values
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    def truncate(self, n):
        """Drop everything past `n` tokens, after a rejected draft."""
        self.offset = min(n, self.offset)


class Attention(nn.Module):
    """Multi-head attention with RoPE over the full head dimension."""

    def __init__(self, dim: int, heads: int, rope_theta: float = 10000.0):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim**-0.5
        self.rope_theta = rope_theta
        # Built once: passing the table in keeps the kernel from recomputing the
        # frequencies on every call, which at a long offset is most of the layer.
        self.freqs = rope_theta ** (mx.arange(0, self.head_dim, 2, dtype=mx.float32) / self.head_dim)
        self.qkv_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def __call__(self, x, mask, cache=None):
        b, t, _ = x.shape
        h, hd = self.heads, self.head_dim
        qkv = self.qkv_proj(x).reshape(b, t, 3, h, hd)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)

        offset = 0 if cache is None else cache.offset
        q = mx.fast.rope(q, hd, traditional=False, base=None, scale=1.0, offset=offset, freqs=self.freqs)
        k = mx.fast.rope(k, hd, traditional=False, base=None, scale=1.0, offset=offset, freqs=self.freqs)

        if cache is not None:
            if mask is None and t > 1:
                mask = causal_chunk_mask(t, offset).astype(q.dtype)
            k, v = cache.update_and_fetch(k, v)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, t, -1))


def causal_chunk_mask(q_len, offset):
    """Additive mask for q_len new tokens on top of `offset` cached ones."""
    rows = mx.arange(offset, offset + q_len)[:, None]
    cols = mx.arange(offset + q_len)[None, :]
    return mx.where(cols <= rows, 0.0, -1e9).astype(mx.float32)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class MoE(nn.Module):
    """Softmax-gated top-6 MoE with 64 routed and 2 shared experts.

    Expert weights are stacked: gate_up is (E, dim, 2*inter), down is (E, inter, dim),
    so a token's experts are gathered in one matmul instead of 64.
    """

    def __init__(self, dim: int, inter: int, experts: int, top_k: int, shared: int):
        super().__init__()
        self.top_k = top_k
        self.gate = nn.Linear(dim, experts, bias=False)
        self.gate_up = mx.zeros((experts, dim, 2 * inter))
        self.down = mx.zeros((experts, inter, dim))
        self.shared_experts = Mlp(dim, inter * shared)

    def __call__(self, x):
        b, t, dim = x.shape
        scores = mx.softmax(self._gate_logits(x), axis=-1)
        idx = mx.argpartition(-scores, kth=self.top_k - 1, axis=-1)[:, :, : self.top_k]
        weights = mx.take_along_axis(scores, idx, axis=-1).astype(x.dtype)

        rows = x.reshape(b * t, 1, 1, dim)
        picks = idx.reshape(b * t, self.top_k)
        gu = mx.gather_mm(rows, self.gate_up, rhs_indices=picks)[..., 0, :]
        gate, up = mx.split(gu, 2, axis=-1)
        h = (nn.silu(gate) * up)[..., None, :]
        out = mx.gather_mm(h, self.down, rhs_indices=picks)[..., 0, :]
        out = (out * weights.reshape(b * t, self.top_k, 1)).sum(axis=1)
        return out.reshape(b, t, dim) + self.shared_experts(x)

    def _gate_logits(self, x):
        """Router scores in float32, as the reference does."""
        w = self.gate.weight.astype(mx.float32)
        return x.astype(mx.float32) @ w.T


class DecoderLayer(nn.Module):
    def __init__(self, cfg, layer_idx: int):
        super().__init__()
        dim = cfg["hidden_size"]
        self.input_layernorm = nn.RMSNorm(dim, eps=cfg["rms_norm_eps"])
        self.self_attn = Attention(dim, cfg["num_attention_heads"], cfg["rope_theta"])
        self.post_attention_layernorm = nn.RMSNorm(dim, eps=cfg["rms_norm_eps"])
        if layer_idx >= cfg["first_k_dense_replace"]:
            self.mlp = MoE(
                dim,
                cfg["moe_intermediate_size"],
                cfg["n_routed_experts"],
                cfg["num_experts_per_tok"],
                cfg["n_shared_experts"],
            )
        else:
            self.mlp = Mlp(dim, cfg["intermediate_size"])

    def __call__(self, x, mask, cache=None):
        x = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class LanguageModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_layers = cfg["num_hidden_layers"]
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = [DecoderLayer(cfg, i) for i in range(self.n_layers)]
        self.norm = nn.RMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"])
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)

    def new_cache(self):
        return [KVCache() for _ in range(self.n_layers)]

    def __call__(self, inputs_embeds, mask, cache=None):
        x = inputs_embeds
        for i, layer in enumerate(self.layers):
            x = layer(x, mask, None if cache is None else cache[i])
        return self.lm_head(self.norm(x))
