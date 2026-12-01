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

The photo is padded to a square, encoded at 2048 px into 1057 image tokens, and the model writes the SVG as text until it closes the SVG element. `--image-size 1024` encodes a quarter of the pixels and traces a coarser drawing. `examples/porsche-911.svg` came from 8789 tokens in 283.9 s.

## Speed

Mac Studio M3 Ultra, 80-core GPU, 512 GB, MLX 0.32.5. Another GPU client was indexing this machine during the measurements, so absolute numbers move by about 20 percent; the ratios come from interleaved runs.

| stage | measured |
| --- | --- |
| image encoder, 2048 px | 3.3 s |
| decode, one token per pass, first 1500 tokens | 28.5 tok/s |
| decode, speculative draft 6, first 1500 tokens | 42.4 tok/s |
| full trace, 8789 tokens, draft 6 | 283.9 s, 31.0 tok/s |

The gain falls as the context grows, because the verify pass gets more expensive: 1.49 times at 1500 tokens, 1.28 times at 2500, 1.38 times over the whole trace against the 391.7 s the one-token path took on the same photo.

A decode step is a serial chain of about 700 kernels at batch size 1, and it costs 35 to 57 ms on this machine depending on what else is running. The arithmetic does not explain that. The model reads about 1.1 GB per token, which at 800 GB/s is 1.4 ms; 12 layers of attention measured alone cost 0.65 ms per layer and 12 MoE layers cost 0.18, yet the two chained together cost 2.9 ms per layer. What does move the number is the token count per pass: a pass carrying 8 tokens costs 1.2 times a pass carrying one, so the chain of kernels bounds throughput, not the arithmetic. `scripts/latency_probe.py` reproduces both numbers.

So the way to go faster is to put more tokens through each pass. The decoder drafts the tokens that followed the last occurrence of the current two-token suffix, verifies the whole draft in one forward pass, and keeps only the tokens the model itself would have picked. `--draft-len 0` turns it off. The same greedy rule runs either way, but the chunked attention kernel accumulates in a different order, so the speculative trace differs from the one-token trace by one color value in one path out of 368 lines.

Levers that measured no better: quantized weights (MLX's quantized kernels lose at batch size 1, bf16 `gather_mm` 0.25 ms against 1.88 ms for 8-bit `gather_qmm`), `mx.compile` (18 percent on a fixed-shape step, nothing once the cache length changes), `MLX_MAX_OPS_PER_BUFFER`, `MLX_METAL_FAST_SYNCH`, the residency knobs, and freezing the cache shapes.

The key/value cache is concatenated rather than written into a preallocated buffer. A preallocated buffer is the obvious choice, but an in-place write makes MLX materialise the buffer and flush the pending graph at every layer, which measured 29.7 ms of a 33.8 ms step. Concatenation pays a copy per step instead and keeps the step in one graph.

## Memory

MLX takes both its memory limit and its reuse pool size from the recommended working set, 522 GB on this machine, so dead buffers are never returned to the system. A cache rebuilt by concatenation on every step fills that pool quadratically: one layer of ten heads measured 9.6 GB pooled at 4000 steps against a 10 MB live cache, which is about 260 GB at 12 layers and 6000 tokens, and that is what took the machine down mid-trace. `runtime.py` caps the pool at 4 GB and sets a 32 GB allocation target (`--memory-gb`); the pool cap is what holds, since `set_memory_limit` is a soft target that drives eviction. A real run ends at 4.3 GB pooled, the encoder peaks at 15.4 GB and decode stays at 9.4 GB.

## Verify against PyTorch

```bash
python scripts/reference.py examples/porsche-crest.jpg ref.npz --size 512 --tokens 24
python scripts/verify.py examples/porsche-crest.jpg ref.npz --size 512
```

The reference runs the released checkpoint in PyTorch on the CPU and dumps encoder features, prefill logits and greedy tokens. On the crest at 512 px the MLX encoder features come out at cosine 0.970 to PyTorch, the prefill logits within 1.32 absolute, and all 24 greedy tokens identical.

## License

MIT. The model, its weights and its architecture are baidu/Unlimited-SVG, also MIT.
