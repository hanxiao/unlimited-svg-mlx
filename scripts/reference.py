"""PyTorch reference dump: run the original checkpoint and save what to compare.

    python scripts/reference.py IMAGE OUT.npz [--size 512] [--tokens 32]

The port is checked against this on the same image: encoder features, the
prefill logits and the first greedy tokens. It needs the HF weights and a
`torch` + `transformers` install, not the MLX checkpoint.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

IMAGE_TOKEN_ID = 128815

# The released modeling code calls .cuda() unconditionally; this reference runs
# on the CPU, so make the device moves no-ops.
torch.Tensor.cuda = lambda self, *a, **k: self


def flatten_alpha(image):
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def prepare(path, size):
    with Image.open(path) as image:
        image = flatten_alpha(ImageOps.exif_transpose(image))
    canvas = ImageOps.pad(image, (size, size), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    px = np.asarray(canvas, dtype=np.float32) / 255.0
    px = (px - 0.5) / 0.5
    return torch.from_numpy(px).permute(2, 0, 1)[None].to(torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--model", default=os.environ.get("UNLIMITED_SVG_HF", "Unlimited-SVG"))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--tokens", type=int, default=32)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    # The released shard carries no safetensors metadata, so the loader needs the
    # state dict handed to it explicitly.
    state = load_file(str(Path(args.model) / "model-00001-of-000001.safetensors"))
    model = AutoModel.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        low_cpu_mem_usage=False,
        state_dict=state,
    ).eval()

    pixels = prepare(args.image, args.size)
    with torch.inference_mode():
        sam = model.model.sam_model(pixels)
        clip = model.model.vision_model(pixels, sam)
        feats = model.model.projector(
            torch.cat([clip[:, 1:], sam.flatten(2).permute(0, 2, 1)], dim=-1)
        )

    nq = (args.size // 16) // 4
    ids = [0] + ([IMAGE_TOKEN_ID] * nq + [IMAGE_TOKEN_ID]) * nq + [IMAGE_TOKEN_ID]
    ids += tok.encode(" SVG:", add_special_tokens=False)
    mask = [False] + [True] * (len(ids) - 1 - len(tok.encode(" SVG:", add_special_tokens=False)))
    mask += [False] * len(tok.encode(" SVG:", add_special_tokens=False))
    input_ids = torch.tensor([ids])
    images_seq_mask = torch.tensor([mask])

    out = {"feats": feats[0].float().numpy(), "input_ids": np.array(ids)}
    with torch.inference_mode():
        res = model(
            input_ids=input_ids,
            images=[(torch.zeros(1, 3, args.size, args.size, dtype=torch.bfloat16), pixels)],
            images_seq_mask=images_seq_mask,
            images_spatial_crop=torch.tensor([[1, 1]]),
            use_cache=True,
        )
        logits = res.logits[:, -1]
        out["logits0"] = logits[0].float().numpy()
        past = res.past_key_values
        produced = []
        for _ in range(args.tokens):
            nxt = int(torch.argmax(logits[0]))
            produced.append(nxt)
            step = model(
                input_ids=torch.tensor([[nxt]]),
                use_cache=True,
                past_key_values=past,
            )
            logits = step.logits[:, -1]
            past = step.past_key_values
    out["tokens"] = np.array(produced)
    np.savez(args.out, **out)
    print(f"wrote {args.out}: feats {feats.shape}, tokens {produced[:8]}...")


if __name__ == "__main__":
    main()
