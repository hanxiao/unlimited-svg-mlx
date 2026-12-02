# Unlimited SVG on MLX

Unlimited-SVG traces a photo into one SVG file. This runs it on Apple Silicon through `mlx-vlm` and checks the trace against the released checkpoint, token for token.

![Porsche 911 GT3 RS, the photo and the trace being written](examples/911-gt3-rs-demo.gif)

![Porsche Mission S, the photo and the trace being written](examples/mission-s-demo.gif)

![A three-spoke wheel, the photo and the trace being written](examples/wheel-three-spoke-demo.gif)

Each recording is one trace, sped up, with the decoding rate and the output token count read from that run. The finished trace holds for three seconds at the end. `examples/porsche-911-gt3-rs.mp4`, `examples/mission-s.mp4` and `examples/wheel-three-spoke.mp4` are the full-size versions.

The wheel comes from the nine-wheel sheet in `examples/wheel-sheet.jpg`. All nine wheels are in that sheet, and the model draws every one of them when they are handed over one at a time. Below, each pair is the photo and its trace, and the nine traces are drawn in parallel from the elements each one wrote, holding five seconds at the end; `examples/wheel-sheet-traces.png` is the finished result and `examples/wheel-sheet-pairs.mp4` is the full-size recording.

![Nine wheels, each photo beside its drawing](examples/wheel-sheet-pairs.gif)

The nine traces are `examples/wheels/wheel-01.svg` to `wheel-09.svg`.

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

The photo is composited on white, padded to a square on grey, encoded at 2048 px into 1057 image tokens, and the model writes the SVG as text until it closes the SVG element. `examples/porsche-911-gt3-rs.svg` came from 10345 tokens in 99 s, `examples/mission-s.svg` from 8323 tokens in 67 s, and `examples/wheel-three-spoke.svg` from 5851 tokens in 34 s.

## What goes in

One image and a fixed text prompt. The text is `<image> SVG:` inside the model's plain user turn, so with the image the prompt comes to 1060 tokens at 2048 px. The output is the SVG as text, greedy, up to the model's 32768 position limit.

There is no reasoning mode to turn up. The tokenizer has no thinking or reflection token among its 4279 additions, which are coordinate tokens like `.99` and markup tags like `<tr>`, and the model runs one forward pass per token with no chain of thought. What it does have is compute dials, and they are not interchangeable.

## What moves the trace

Every row traces the same photo, renders the resulting SVG and scores it against the padded input the model was given: mean absolute pixel error, and the correlation of the two images, both at 512 px. Lower MAE and higher correlation are better. `scripts/ablate.py` reproduces the table.

| configuration | output tokens | wall | MAE | corr |
| --- | --- | --- | --- | --- |
| 512 px, grey pad, ` SVG:` | 2232 | 10 s | 32.89 | 0.2447 |
| 1024 px, grey pad, ` SVG:` | 7527 | 35 s | 8.99 | 0.8882 |
| 2048 px, grey pad, ` SVG:` | 8323 | 41 s | 7.05 | 0.8937 |
| 3072 px, grey pad, ` SVG:` | 32000 | 256 s | no closed SVG | |
| 1024 px, white pad, ` SVG:` | 7546 | 35 s | 16.87 | 0.7891 |
| 1024 px, black pad, ` SVG:` | 30000 | 178 s | no closed SVG | |
| 1024 px, ` SVG, detailed:` | 30000 | 177 s | no closed SVG | |
| 1024 px, ` Vectorize the image as SVG:` | 7594 | 36 s | 10.23 | 0.8436 |
| 1024 px, ` SVG:`, capped at 4000 tokens | 4000 | 18 s | no closed SVG | |
| 1024 px, ` SVG:`, best of 3 at temperature 0.7 | 7165 | 104 s | 7.42 | 0.8709 |

Resolution is the only lever that pays, up to a point. 512 px collapses, because the image reaches the language model as 64 tokens and the geometry is gone. Going from 1024 to 2048 cuts the error by 22 percent for 17 percent more time. Past 2048 it stops working: at 3072 the image is 2305 tokens of the 32768 position budget instead of 1057, the vision tower's global attention is quadratic in those tokens, and the run peaked at 69.5 GB and still had not closed the SVG after 32000 tokens. 2048 is the released configuration and also the ceiling. Padding is not cosmetic either: white padding doubles the error and black padding leaves the model writing until it hits the cap without ever closing the element. The prompt is not a place to gain, because the model was trained on that literal string. Capping the output length breaks the file, since the element closes only at the end.

Test-time compute does not pay at this model. Three samples at temperature 0.7 and keeping the best costs three times the compute and lands at an error of 7.42, against 8.99 for one greedy pass, while a single greedy pass at 2048 reaches 7.05 for less than half that time. Spending the same budget on pixels beats spending it on samples.

What the model cannot do is a sheet of nine detailed objects in one image. Given the whole grid, greedy and temperature 0.3 both ran to the 32000 token cap with the SVG still open, greedy collapsing into malformed repeated tags along the way. Given the nine wheels one at a time, every one closes, between 3886 and 6274 tokens each and 20 to 40 seconds apiece. The budget is the position limit, not the image: 32768 positions shared between the prompt and the drawing.

<details>
<summary>tokens and seconds for each wheel</summary>

| wheel | tokens | seconds |
| --- | --- | --- |
| 1 | 4234 | 27.7 |
| 2 | 6274 | 40.1 |
| 3 | 5165 | 33.8 |
| 4 | 4956 | 29.6 |
| 5 | 5158 | 26.2 |
| 6 | 3886 | 20.1 |
| 7 | 5649 | 28.6 |
| 8 | 4821 | 25.0 |
| 9 | 4638 | 30.0 |

</details>

## Check it against the released checkpoint

```bash
python scripts/reference.py examples/porsche-crest.jpg ref.npz --size 512 --tokens 24
python scripts/check.py examples/porsche-crest.jpg ref.npz --size 512
```

`reference.py` runs `baidu/Unlimited-SVG` in PyTorch on the CPU and dumps the prompt tokens, the prefill logits and the first greedy tokens. `check.py` compares the MLX run against that dump. On the crest at 512 px the prompt tokens and all 24 greedy tokens are identical, and the prefill logits agree to 1.4 absolute. Tokens matching one for one is the check that matters: a port can be close in the logits and still drift a token later.

## Speed

Mac Studio M3 Ultra, 80-core GPU, 512 GB, MLX 0.32.5, mlx-vlm 0.8.1. Another GPU client was indexing this machine throughout, so single measurements move by a factor of two; the figures below are the best of several runs.

| stage | measured |
| --- | --- |
| encoder and prefill, 2048 px | 2.5 to 4.2 s |
| decode step at 1000 tokens of context | 4.0 to 4.9 ms, 205 to 250 tok/s |
| decode step at 6000 | 4.5 ms, 223 tok/s |
| full trace, 10345 tokens | 99 s |

`scripts/bench.py` reproduces the step timings and the footprint. The step is small enough that dtype decides it: a build that let float32 into the language model, through resampled position tables and a float32 pixel tensor, ran at 32 ms a step and peaked at 15.4 GB, and casting to the weight dtype at the boundary brought the same step to 4.1 ms. The vision tower itself stays in float32, as the released model runs it, because in bfloat16 one trace drew a black blob over the car. Quantized weights are slower here, since MLX's quantized kernels are built for larger batches than one token.

## Memory

MLX takes its memory limit and its reuse pool size from the recommended working set, 522 GB on this machine, so nothing is ever refused. A cache rebuilt with `concatenate` on every step fills that pool quadratically and took this machine down mid-trace. `budget.py` caps the pool at 4 GB and sets a 32 GB allocation target (`--memory-gb`). A full trace peaks at 20.1 GB, almost all of it the float32 vision tower.

## Render the recording

```bash
python -m unlimited_svg_mlx.hud examples/mission-s.jpg mission-s.mp4 --weights $UNLIMITED_SVG_WEIGHTS
```

One trace, then the frames: the input on the left, the SVG as it is written on the right, and the decoding rate and output token count in the top right, both read from the run that produced the video. `--duration` sets the clip length, `--hold` how long the finished trace stays up. `scripts/sheet.py` does the same for several images in one grid, which is how the nine wheels were recorded.

The frames do not re-render the document. The model writes elements in document order and SVG paints in that order, so each element is rasterised once and composited onto the canvas, and a frame is whatever has been composited so far. A group carrying its own opacity is composited as a unit, since its members are blended before they reach the page; that keeps the last frame identical to a single render of the whole file, to within two levels per channel.

## What this is not

It is not another implementation of the model. `mlx-vlm` implements this architecture, and a second copy of it is a second thing to keep in step with the upstream kernels; the copy this repository started as measured 8 times slower than `mlx-vlm` for a reason that had nothing to do with the model. What is here is the part `mlx-vlm` does not have for this model: the token-level check against PyTorch, the latency and memory bench, the ablation table above, the recording, and the memory guard.

## License

MIT. The model, its weights and its architecture are baidu/Unlimited-SVG, also MIT. The example photos are Porsche press images.
