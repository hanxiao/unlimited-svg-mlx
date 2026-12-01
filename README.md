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

The photo is padded to a square, encoded at 2048 px into 1057 image tokens, and the model writes the SVG as text until it closes the SVG element. `--image-size 1024` encodes a quarter of the pixels and traces a coarser drawing. `examples/porsche-911.svg` came from 9692 tokens in 68.4 s.

## Speed

Mac Studio M3 Ultra, 80-core GPU, 512 GB, MLX 0.32.5. Another GPU client was indexing this machine during the measurements, so absolute numbers move by about 20 percent.

| stage | measured |
| --- | --- |
| image encoder, 2048 px | 2.6 s |
| decode step at 1000 tokens of context | 4.10 ms, 244 tok/s |
| decode step at 6000 | 4.97 ms, 201 tok/s |
| decode, first 3000 tokens | 211.5 tok/s |
| full trace, 9692 tokens | 68.4 s, 141.8 tok/s |

Two things dominated the step and neither was the GPU. Float32 leaked from the vision tower into the language model, because the resampled position tables and the pixel tensor arrive as float32: that upcast the residual stream and the key/value cache, and a step cost 32 ms instead of 4.1. The tower itself stays float32, as the released model and the published Apple Silicon build run it, and its output is cast to the weight dtype at the boundary; running the tower in bfloat16 changed one trace into a black blob over the car. The cache grows in 256-token blocks and is written in place, because rebuilding it with `concatenate` on every step copies the whole cache per layer per token and costs 2.3 ms per layer at 1000 tokens. The RoPE frequency table is built once instead of on every call, worth 18 percent at long context.

This is within 3 percent of the decode path in `mlx-vlm` at the same context length, measured in one process: 4.97 ms against 4.83 ms at 6000 tokens.

Levers that measured no better: quantized weights (MLX's quantized kernels lose at batch size 1, bf16 `gather_mm` 0.25 ms against 1.88 ms for 8-bit `gather_qmm`), `mx.compile` (18 percent on a fixed-shape step, nothing once the cache length changes), `MLX_MAX_OPS_PER_BUFFER`, `MLX_METAL_FAST_SYNCH`, the residency knobs, freezing the cache shapes, and speculative decoding (75 tok/s against 137 once the step was fast, because a six-token draft pass costs more than the 1.8 tokens it accepts).

## Memory

MLX takes both its memory limit and its reuse pool size from the recommended working set, 522 GB on this machine, so dead buffers are never returned to the system. A cache rebuilt by concatenation on every step fills that pool quadratically: one layer of ten heads measured 9.6 GB pooled at 4000 steps against a 10 MB live cache, and that is what took the machine down mid-trace. `runtime.py` caps the pool at 4 GB and sets a 32 GB allocation target (`--memory-gb`); the pool cap is what holds, since `set_memory_limit` is a soft target that drives eviction. A full trace peaks at 15.4 GB in the float32 encoder and stays at 9.9 GB through decode.

## Verify against PyTorch

```bash
python scripts/reference.py examples/porsche-crest.jpg ref.npz --size 512 --tokens 24
python scripts/verify.py examples/porsche-crest.jpg ref.npz --size 512
```

The reference runs the released checkpoint in PyTorch on the CPU and dumps encoder features, prefill logits and greedy tokens. On the crest at 512 px all 24 greedy tokens come out identical.

## License

MIT. The model, its weights and its architecture are baidu/Unlimited-SVG, also MIT.
