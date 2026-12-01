"""Interpolation helpers that reproduce PyTorch's ``F.interpolate``.

The DeepEncoder resamples learned positional tables with
``F.interpolate(mode="bicubic", antialias=True, align_corners=False)`` and its
SAM relative-position tables with ``mode="linear"``. Both are carried out on
numpy float32 here, so the MLX port needs no torch at inference time, and both
match ATen's weight construction rather than an approximate resampler.
"""

import numpy as np

_A = -0.5  # PyTorch's cubic coefficient on the antialias path


def _cubic(x):
    x = np.abs(x)
    x2 = x * x
    x3 = x2 * x
    inner = ((_A + 2) * x - (_A + 3)) * x2 + 1
    outer = ((_A * x - 5 * _A) * x + 8 * _A) * x - 4 * _A
    return np.where(x < 1, inner, np.where(x < 2, outer, 0.0))


def _triangle(x):
    x = np.abs(x)
    return np.where(x < 1, 1 - x, 0.0)


def _weights(n_in, n_out, kernel, radius, antialias):
    """ATen's antialias weight matrix: W[i, o] for input i, output o."""
    scale = n_in / n_out
    support = radius * max(1.0, scale) if antialias else radius
    stretch = max(1.0, scale) if antialias else 1.0
    w = np.zeros((n_in, n_out), dtype=np.float64)
    scale32 = np.float32(n_in / n_out)
    for o in range(n_out):
        # ATen evaluates the source index in float32; matching it keeps the
        # tables bit-comparable with the reference implementation.
        center = float(np.float32(np.float32(o + 0.5) * scale32) - np.float32(0.5))
        left = int(np.floor(center - support + 0.5))
        right = int(np.ceil(center + support - 0.5))
        idx = np.arange(left, right + 1)
        taps = kernel((idx - center) / stretch)
        keep = (idx >= 0) & (idx < n_in)
        idx, taps = idx[keep], taps[keep]
        w[idx, o] = taps / taps.sum()
    return w.astype(np.float32)


def _resample(x, w, axis):
    """Apply a 1-D weight matrix along `axis` of a float array."""
    x = np.moveaxis(np.asarray(x, dtype=np.float32), axis, 0)
    out = np.tensordot(w.T.astype(np.float32), x, axes=([1], [0]))
    return np.moveaxis(out, 0, axis)


def bicubic(x, out_h, out_w):
    """Bicubic resize of an HxWxC float32 array, antialias, align_corners=False."""
    h, w = x.shape[:2]
    if (h, w) == (out_h, out_w):
        return np.asarray(x, dtype=np.float32)
    x = _resample(x, _weights(h, out_h, _cubic, 2.0, True), 0)
    return _resample(x, _weights(w, out_w, _cubic, 2.0, True), 1)


def linear(x, n_out):
    """1-D linear resample along axis 0, align_corners=False (no antialias)."""
    n_in = x.shape[0]
    if n_in == n_out:
        return np.asarray(x, dtype=np.float32)
    return _resample(x, _weights(n_in, n_out, _triangle, 1.0, False), 0)
