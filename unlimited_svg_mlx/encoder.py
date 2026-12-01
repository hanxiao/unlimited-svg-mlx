"""DeepEncoder in MLX: SAM ViT-B (windowed + global attention) feeding CLIP-L."""

import mlx.core as mx
import mlx.nn as nn

from .interp import bicubic, linear


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm over NHWC tensors, as in SAM's neck."""

    def __init__(self, dims: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.bias = mx.zeros((dims,))
        self.eps = eps

    def __call__(self, x):
        mu = mx.mean(x, axis=-1, keepdims=True)
        var = mx.mean((x - mu) ** 2, axis=-1, keepdims=True)
        x = (x - mu) * mx.rsqrt(var + self.eps)
        return self.weight * x + self.bias


def _rel_bias(q, rel_pos_h, rel_pos_w, q_h, q_w):
    """Decomposed relative-position bias, matching SAM's add_decomposed_rel_pos.

    q: (B, heads, q_h*q_w, hd). Returns (rel_h, rel_w) with shapes
    (B, heads, q_h*q_w, k_h) and (B, heads, q_h*q_w, k_w).
    """
    b, heads, _, hd = q.shape
    r_q = q.reshape(b, heads, q_h, q_w, hd)
    rel_h = mx.einsum("bhiqc,ikc->bhiqk", r_q, rel_pos_h)
    rel_w = mx.einsum("bhiqc,qkc->bhiqk", r_q, rel_pos_w)
    return rel_h.reshape(b, heads, q_h * q_w, -1), rel_w.reshape(
        b, heads, q_h * q_w, -1
    )


class SamAttention(nn.Module):
    def __init__(self, dim: int, heads: int, rel_len: int = 0):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        if rel_len:
            self.rel_pos_h = mx.zeros((rel_len, self.head_dim))
            self.rel_pos_w = mx.zeros((rel_len, self.head_dim))

    def __call__(self, x, rel_pos_h, rel_pos_w, chunk=512):
        if x.ndim == 3:
            b, n, c = x.shape
            h = w = int(round(n**0.5))
        else:
            b, h, w, c = x.shape
        heads, hd = self.heads, self.head_dim
        qkv = self.qkv(x).reshape(b, h * w, 3, heads, hd)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        if rel_pos_h is not None:
            rel_h, rel_w = _rel_bias(q, rel_pos_h, rel_pos_w, h, w)

        pieces = []
        for s in range(0, h * w, chunk):
            e = min(s + chunk, h * w)
            scores = (q[:, :, s:e] @ k.transpose(0, 1, 3, 2)) * self.scale
            if rel_pos_h is not None:
                bias = rel_h[:, :, s:e, :, None] + rel_w[:, :, s:e, None, :]
                scores = scores + bias.reshape(b, heads, e - s, -1)
            probs = mx.softmax(scores.astype(mx.float32), axis=-1).astype(x.dtype)
            pieces.append(probs @ v)
        out = mx.concatenate(pieces, axis=2)
        out = out.transpose(0, 2, 1, 3).reshape(b, h, w, c)
        out = self.proj(out)
        return out.reshape(b, h * w, c) if x.ndim == 3 else out


class SamMlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.lin1 = nn.Linear(dim, hidden)
        self.lin2 = nn.Linear(hidden, dim)

    def __call__(self, x):
        return self.lin2(nn.gelu(self.lin1(x)))


class SamBlock(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int, window: int):
        super().__init__()
        self.window = window
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = SamAttention(dim, heads, rel_len=(2 * (window or 64) - 1))
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = SamMlp(dim, hidden)

    def __call__(self, x, rel_pos_h, rel_pos_w):
        shortcut = x
        x = self.norm1(x)
        if self.window > 0:
            x, shape = _window_partition(x, self.window)
        x = self.attn(x, rel_pos_h, rel_pos_w)
        if self.window > 0:
            x = _window_unpartition(x, self.window, shape)
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


def _window_partition(x, size):
    b, h, w, c = x.shape
    ph = (size - h % size) % size
    pw = (size - w % size) % size
    if ph or pw:
        x = mx.pad(x, [(0, 0), (0, ph), (0, pw), (0, 0)])
    hp, wp = h + ph, w + pw
    x = x.reshape(b, hp // size, size, wp // size, size, c)
    x = x.transpose(0, 1, 3, 2, 4, 5).reshape(-1, size * size, c)
    return x, (hp, wp, h, w)


def _window_unpartition(x, size, shape):
    hp, wp, h, w = shape
    n = x.shape[0] // (hp * wp // size // size)
    c = x.shape[-1]
    x = x.reshape(n, hp // size, wp // size, size, size, c)
    x = x.transpose(0, 1, 3, 2, 4, 5).reshape(n, hp, wp, c)
    return x[:, :h, :w]


class SamEncoder(nn.Module):
    """SAM ViT-B image encoder, ending in two stride-2 convs (net_2, net_3)."""

    def __init__(self, dim=768, depth=12, heads=12, window=14, global_blocks=(2, 5, 8, 11)):
        super().__init__()
        self.window = window
        self.global_blocks = tuple(global_blocks)
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=16, stride=16)
        self.pos_embed = mx.zeros((64, 64, dim))
        self.blocks = [
            SamBlock(dim, heads, 4 * dim, window if i not in self.global_blocks else 0)
            for i in range(depth)
        ]
        self.neck = [
            nn.Conv2d(dim, 256, kernel_size=1, bias=False),
            LayerNorm2d(256),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(256),
        ]
        self.net_2 = nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False)
        self.net_3 = nn.Conv2d(512, 1024, kernel_size=3, stride=2, padding=1, bias=False)

    def tables(self, grid):
        """Positional tables for a `grid`x`grid` token field.

        Returns (absolute pos embedding, [(rel_h, rel_w), ...]) where each
        relative table is already gathered to (q, k, head_dim) for its block.
        """
        pos = self._interp_pos(grid)
        rel = []
        for i in range(len(self.blocks)):
            q = grid if i in self.global_blocks else self.window
            rel.append((self._rel(i, q, width=False), self._rel(i, q, width=True)))
        return pos, rel

    def __call__(self, pixel_values, pos_embed=None, rel_pos=None):
        """pixel_values: (B, H, W, 3) in [-1, 1]. Returns (B, h, w, 1024)."""
        x = self.patch_embed(pixel_values)
        b, h, w, _ = x.shape
        if pos_embed is None or rel_pos is None:
            pos_embed, rel_pos = self.tables(h)
        x = x + pos_embed
        for blk, (rh, rw) in zip(self.blocks, rel_pos):
            x = blk(x, rh, rw)
        for layer in self.neck:
            x = layer(x)
        x = self.net_3(self.net_2(x))
        return x

    # -- positional tables -------------------------------------------------
    def _interp_pos(self, grid):
        table = self.pos_embed
        if table.shape[0] != grid:
            table = mx.array(bicubic(table.astype(mx.float32), grid, grid)).astype(table.dtype)
        return table[None]

    def _rel(self, i, q, width=False):
        blk = self.blocks[i].attn
        table = blk.rel_pos_w if width else blk.rel_pos_h
        n = 2 * q - 1
        if table.shape[0] != n:
            table = mx.array(linear(table.astype(mx.float32), n)).astype(table.dtype)
        return _gather_rel(mx.array(table), q)


def _gather_rel(rel, q):
    """get_rel_pos: rel_pos[i - j + q - 1] for every query/key pair."""
    qi = mx.arange(q).reshape(q, 1) * 1.0
    ki = mx.arange(q).reshape(1, q) * 1.0
    coords = (qi - ki) + (q - 1)
    return rel[coords.astype(mx.int32)]


class ClipMlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def __call__(self, x):
        h = self.fc1(x)
        return self.fc2(h * mx.sigmoid(1.702 * h))


class ClipBlock(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim**-0.5
        self.layer_norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.qkv_proj = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.layer_norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.mlp = ClipMlp(dim, hidden)

    def __call__(self, x):
        b, t, c = x.shape
        h, hd = self.heads, self.head_dim
        qkv = self.qkv_proj(self.layer_norm1(x)).reshape(b, t, 3, h, hd)
        q, k, v = (
            qkv[:, :, 0].transpose(0, 2, 1, 3),
            qkv[:, :, 1].transpose(0, 2, 1, 3),
            qkv[:, :, 2].transpose(0, 2, 1, 3),
        )
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        x = x + self.out_proj(attn.transpose(0, 2, 1, 3).reshape(b, t, c))
        return x + self.mlp(self.layer_norm2(x))


class ClipEncoder(nn.Module):
    """CLIP-L/14 text-free tower run over SAM patch embeddings."""

    def __init__(self, dim=1024, depth=24, heads=16, hidden=4096):
        super().__init__()
        self.class_embedding = mx.zeros((dim,))
        self.pos_embed = mx.zeros((257, dim))
        self.pre_layrnorm = nn.LayerNorm(dim, eps=1e-5)
        self.blocks = [ClipBlock(dim, heads, hidden) for _ in range(depth)]

    def __call__(self, patch_embeds, pos_embed):
        """patch_embeds: (B, h, w, dim) -> (B, h*w, dim), class token dropped."""
        b = patch_embeds.shape[0]
        x = patch_embeds.reshape(b, -1, patch_embeds.shape[-1])
        cls = mx.broadcast_to(self.class_embedding, (b, 1, self.class_embedding.size))
        x = mx.concatenate([cls, x], axis=1)
        x = x + pos_embed
        x = self.pre_layrnorm(x)
        for blk in self.blocks:
            x = blk(x)
        return x[:, 1:]


class DeepEncoder(nn.Module):
    def __init__(self, sam: SamEncoder, clip: ClipEncoder, project_dim: int = 2048, n_embed: int = 1280):
        super().__init__()
        self.sam = sam
        self.clip = clip
        self.projector = nn.Linear(project_dim, n_embed)

    def __call__(self, pixel_values, sam_pos=None, sam_rel=None, clip_pos=None):
        feat = self.sam(pixel_values, sam_pos, sam_rel)
        b, h, w, c = feat.shape
        clip_feat = self.clip(feat, clip_pos)
        x = mx.concatenate([clip_feat, feat.reshape(b, h * w, c)], axis=-1)
        return self.projector(x)
