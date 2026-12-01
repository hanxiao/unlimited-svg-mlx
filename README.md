# Unlimited SVG on MLX

Unlimited-SVG traces a photo into one SVG file. This runs it on Apple Silicon through `mlx-vlm` and checks the trace against the released checkpoint, token for token.

![Porsche 911 GT3 RS traced to SVG](examples/porsche-911-gt3-rs.gif)

## Install

```bash
pip install mlx mlx-vlm numpy pillow
python scripts/download.py
export UNLIMITED_SVG_WEIGHTS=~/models/unlimited-svg-mlx
```

`download.py` fetches an mlx-vlm build of the model; `--convert` converts the original checkpoint instead.

## Trace

```bash
python -m unlimited_svg_mlx.cli examples/porsche-911-gt3-rs.jpg out.svg
```

The photo is composited on white, padded to a square on grey, encoded at 2048 px into 1057 image tokens, and the model writes the SVG as text until it closes the SVG element. `--image-size 1024` encodes a quarter of the pixels and traces a coarser drawing.

`examples/porsche-911-gt3-rs.svg` came from 10345 tokens in 99 s, `examples/mission-s.svg` from 8323 tokens in 67 s. The two recordings, `examples/porsche-911-gt3-rs.mp4` and `examples/mission-s.mp4`, show the photo, the drawing and the live rate side by side.

## Check it against the released checkpoint

```bash
python scripts/reference.py examples/porsche-crest.jpg ref.npz --size 512 --tokens 24
python scripts/check.py examples/porsche-crest.jpg ref.npz --size 512
```

`reference.py` runs `baidu/Unlimited-SVG` in PyTorch on the CPU and dumps the prompt tokens, the prefill logits and the first greedy tokens. `check.py` compares the MLX run against that dump. On the crest at 512 px the prompt tokens and all 24 greedy tokens are identical, and the prefill logits agree to 1.4 absolute. Tokens matching one for one is the check that matters: a port can be close in the logits and still drift a token later.

## What goes in

The model takes one image and a fixed text prompt. The image is padded to a square on grey at 2048 px, encoded by the SAM and CLIP towers into 1057 image tokens, and the text is `<image> SVG:` inside the model's plain user turn, so the prompt comes to 1060 tokens. The output is the SVG as text, greedy, up to the model's 32768 position limit.

There is no reasoning mode to turn up. The tokenizer has no thinking or reflection token among its 4279 additions, which are coordinate tokens like `.99` and markup tags like `<tr>`, and the model runs one forward pass per token with no chain of thought. What it does have is compute dials. Resolution is the useful one: the same photo scored a mean absolute pixel error of 8.99 against its input at 1024 px and 7.05 at 2048, for 1.6 times the wall clock. The processor can also tile the image 3 by 3, which makes the prompt 10372 tokens instead of 1060, but the released SVG path runs with tiling off and the tiled layout belongs to the OCR side of the family.

The prompt is not a place to gain either. `scripts/prompt_probe.py` traces a photo under each candidate and scores the result against the input: ` SVG, detailed:` ran to the 30000 token cap without closing the SVG, and ` Vectorize the image as SVG:` traced worse, a correlation of 0.844 against 0.888 for the shipped prompt.

## Speed

Mac Studio M3 Ultra, 80-core GPU, 512 GB, MLX 0.32.5, mlx-vlm 0.8.1. Another GPU client was indexing this machine throughout, so single measurements move by a factor of two; the figures below are the best of several runs.

| stage | measured |
| --- | --- |
| encoder and prefill, 2048 px | 2.5 to 4.2 s |
| decode step at 1000 tokens of context | 4.0 to 4.9 ms, 205 to 250 tok/s |
| decode step at 6000 | 4.5 ms, 223 tok/s |
| full trace, 10345 tokens | 99 s |

`scripts/bench.py` reproduces the step timings and the footprint.

The step is small enough that dtype decides it. A build of this model that let float32 into the language model, through resampled position tables and a float32 pixel tensor, ran at 32 ms a step and peaked at 15.4 GB; casting to the weight dtype at the boundary between the vision tower and the language model brought the same step to 4.1 ms. The vision tower itself stays in float32, as the released model runs it: in bfloat16 one trace drew a black blob over the car. Quantized weights are slower here, because MLX's quantized kernels are built for larger batches than one token.

## Memory

MLX takes its memory limit and its reuse pool size from the recommended working set, 522 GB on this machine, so nothing is ever refused. A cache rebuilt with `concatenate` on every step fills that pool quadratically and took this machine down mid-trace. `budget.py` caps the pool at 4 GB and sets a 32 GB allocation target (`--memory-gb`). A full trace peaks at 20.1 GB, almost all of it the float32 vision tower.

## Render the recording

```bash
python -m unlimited_svg_mlx.hud examples/mission-s.jpg mission-s.mp4 --weights $UNLIMITED_SVG_WEIGHTS
```

One trace, then the frames: the input on the left, the SVG as it is written on the right, and the decoding rate and output token count in the top right, both read from the run that produced the video. `--duration` sets the clip length; the numbers in it are the measured ones.

## What this is not

It is not another implementation of the model. `mlx-vlm` implements this architecture, and a second copy of it is a second thing to keep in step with the upstream kernels; the copy this repository started as measured 8 times slower than `mlx-vlm` for a reason that had nothing to do with the model. What is here is the part `mlx-vlm` does not have for this model: the token-level check against PyTorch, the latency and memory bench, the recording, and the memory guard.

## License

MIT. The model, its weights and its architecture are baidu/Unlimited-SVG, also MIT. The two example photos are Porsche press images.
