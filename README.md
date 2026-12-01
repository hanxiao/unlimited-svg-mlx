# Unlimited SVG on MLX

Unlimited-SVG traces a photo into one SVG file. This is the MLX implementation for Apple Silicon.

![Porsche 911 GT3 traced to SVG](examples/demo.gif)

## Install

```bash
pip install mlx numpy pillow tokenizers
```

## Weights

```bash
python scripts/download.py --out ~/models/Unlimited-SVG
python scripts/convert.py ~/models/Unlimited-SVG ~/models/Unlimited-SVG-mlx
export UNLIMITED_SVG_WEIGHTS=~/models/Unlimited-SVG-mlx
```

The released checkpoint is 3.336B parameters in 595 tensors. `convert.py` writes one 6.7 GB bf16 file and changes layout only: SAM's convolutions go from NCHW to NHWC, q, k and v are concatenated into one matmul per attention layer, and the 64 routed experts of each MoE layer are stacked into two tensors so the router reaches them with a single grouped matmul. No arithmetic changes, which `verify.py` checks.

## Trace

```bash
python -m unlimited_svg_mlx.cli examples/porsche-911.png out.svg
```

The photo is padded to a square, encoded at 2048 px into 1057 image tokens, and the model writes the SVG as text until it closes the tag. `--image-size 1024` encodes a quarter of the pixels and traces a coarser drawing. `examples/porsche-911.svg` came from 8789 tokens in 391.7 s.

## Speed

Mac Studio M3 Ultra, 80-core GPU, 512 GB, MLX 0.32.5.

| stage | measured |
| --- | --- |
| image encoder, 2048 px | 3.3 s |
| decode, first 2000 tokens | 30.3 tok/s |
| decode, whole 8789-token trace | 22.4 tok/s |

Decode is one token at a time and launch bound, not arithmetic bound: 41 ms per step, which falls to 13 ms with the 12 MoE layers removed and to 11 ms with attention removed. At batch size 1 the kernels are tiny and their launches are not. `scripts/bench.py` reproduces the numbers.

The key/value cache is concatenated rather than written into a preallocated buffer. A preallocated buffer is the obvious choice, but an in-place write makes MLX materialise the buffer and flush the pending graph at every layer, which measured 29.7 ms of a 33.8 ms step. Concatenation pays a copy per step instead and keeps the step in one graph. Both end up near the same step time, so the simpler one stays, with the allocator's reuse pool capped at 4 GB.

## Memory

MLX sizes its own limit from the recommended working set, 522 GB on this machine, so no allocation is ever refused. With the default limit, a cache that grew with the sequence took the process to the point where the kernel killed it and the window server froze for 40 s. `runtime.py` sets 32 GB (`--memory-gb`) and a 4 GB reuse pool instead, so a bug raises a Python error. The image encoder peaks at 15.4 GB and decode stays at 9.4 GB.

## Verify against PyTorch

```bash
python scripts/reference.py examples/porsche-crest.jpg ref.npz --size 512 --tokens 24
python scripts/verify.py examples/porsche-crest.jpg ref.npz --size 512
```

The reference runs the released checkpoint in PyTorch on the CPU and dumps encoder features, prefill logits and greedy tokens. On the crest at 512 px the MLX encoder features come out at cosine 0.970 to PyTorch, the prefill logits within 1.32 absolute, and all 24 greedy tokens identical.

## License

MIT. The model, its weights and its architecture are baidu/Unlimited-SVG, also MIT.
