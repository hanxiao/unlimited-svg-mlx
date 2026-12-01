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

The photo is padded to a square, encoded at 2048 px into 1057 image tokens, and the model writes the SVG as text until it closes the tag. `--image-size 1024` is four times cheaper and coarser. `examples/porsche-911.svg` came from 8789 tokens in 391.7 s.

## Speed

Mac Studio M3 Ultra, 80-core GPU, 512 GB, MLX 0.32.5.

| stage | measured |
| --- | --- |
| image encoder, 2048 px | 3.3 s |
| decode, first 2000 tokens | 30.3 tok/s |
| decode, whole 8789-token trace | 22.4 tok/s |

Decode is one token at a time and launch bound, not arithmetic bound: 41 ms per step, and dropping the 12 MoE layers takes that to 13 ms while dropping attention takes it to 11 ms, so the two together cost less than the sum of the parts they remove. `scripts/bench.py` reproduces the numbers.

The key/value cache is kept by concatenation, which is 30 ms per step faster than a preallocated buffer written in place. An in-place write makes MLX materialise the buffer and flush the pending graph at every layer, and 24 flushes per step cost more than the copies they save.

## Memory

MLX sizes its own limit from the recommended working set, 522 GB on this machine, so no allocation is ever refused and a runaway grows until the kernel kills the process. `runtime.py` sets 32 GB (`--memory-gb`) and a 4 GB reuse pool instead, so a bug raises a Python error. The image encoder peaks at 15.4 GB and decode stays at 9.4 GB.

## Verify against PyTorch

```bash
python scripts/reference.py examples/porsche-crest.jpg ref.npz --size 512 --tokens 24
python scripts/verify.py examples/porsche-crest.jpg ref.npz --size 512
```

The reference runs the released checkpoint in PyTorch on the CPU and dumps encoder features, prefill logits and greedy tokens. On the crest at 512 px the MLX encoder features come out at cosine 0.970 to PyTorch, the prefill logits within 1.32 absolute, and all 24 greedy tokens identical.

## License

MIT. The model, its weights and its architecture are baidu/Unlimited-SVG, also MIT.
