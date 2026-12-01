"""Weight conversion: baidu/Unlimited-SVG safetensors -> MLX checkpoint.

Three kinds of surgery happen here, none of which change the arithmetic:

* SAM's conv2d weights go from NCHW to MLX's NHWC.
* q/k/v projections are concatenated into one matmul per attention layer.
* the 64 routed experts of every MoE layer are stacked into two tensors so the
  router can gather them with a single grouped matmul.

PyTorch-only positional tables (SAM's absolute embedding, CLIP's patch table)
are kept in their native size; the MLX side resamples them for the image size it
is given.
"""

import json
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from safetensors import safe_open

SAM_CONV = ("patch_embed.proj", "neck.0", "neck.2", "net_2", "net_3")


def _to_nhwc(w):
    return np.ascontiguousarray(np.transpose(w.to(torch.float32).numpy(), (0, 2, 3, 1)))


def convert(src: Path, dst: Path, dtype=mx.bfloat16):
    files = sorted(src.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"no safetensors in {src}")
    raw = {}
    for f in files:
        with safe_open(str(f), framework="pt") as fh:
            for k in fh.keys():
                raw[k] = fh.get_tensor(k)

    out = {}

    def put(name, arr):
        if isinstance(arr, torch.Tensor):
            arr = arr.to(torch.float32).numpy()
        out[name] = mx.array(np.asarray(arr, dtype=np.float32)).astype(dtype)

    # ---- language model -------------------------------------------------
    put("language_model.embed_tokens.weight", raw["model.embed_tokens.weight"])
    put("language_model.lm_head.weight", raw["lm_head.weight"])
    put("language_model.norm.weight", raw["model.norm.weight"])
    n_layers = max(int(k.split(".")[2]) for k in raw if k.startswith("model.layers.")) + 1
    for i in range(n_layers):
        p = f"model.layers.{i}"
        q = f"language_model.layers.{i}"
        for name in ("input_layernorm", "post_attention_layernorm"):
            put(f"{q}.{name}.weight", raw[f"{p}.{name}.weight"])
        attn = raw
        qkv = torch.cat(
            [
                attn[f"{p}.self_attn.q_proj.weight"],
                attn[f"{p}.self_attn.k_proj.weight"],
                attn[f"{p}.self_attn.v_proj.weight"],
            ],
            axis=0,
        )
        put(f"{q}.self_attn.qkv_proj.weight", qkv)
        put(f"{q}.self_attn.o_proj.weight", raw[f"{p}.self_attn.o_proj.weight"])

        if f"{p}.mlp.gate.weight" in raw:
            experts = sorted(
                int(k.split(".")[5])
                for k in raw
                if k.startswith(f"{p}.mlp.experts.") and k.endswith(".gate_proj.weight")
            )
            gate_up = torch.stack(
                [
                    torch.cat(
                        [
                            raw[f"{p}.mlp.experts.{e}.gate_proj.weight"],
                            raw[f"{p}.mlp.experts.{e}.up_proj.weight"],
                        ],
                        axis=0,
                    )
                    for e in experts
                ]
            )  # (E, 2*inter, dim)
            down = torch.stack([raw[f"{p}.mlp.experts.{e}.down_proj.weight"] for e in experts])
            put(f"{q}.mlp.gate.weight", raw[f"{p}.mlp.gate.weight"])
            put(f"{q}.mlp.gate_up", gate_up.permute(0, 2, 1))
            put(f"{q}.mlp.down", down.permute(0, 2, 1))
            for name in ("gate_proj", "up_proj", "down_proj"):
                put(
                    f"{q}.mlp.shared_experts.{name}.weight",
                    raw[f"{p}.mlp.shared_experts.{name}.weight"],
                )
        else:
            for name in ("gate_proj", "up_proj", "down_proj"):
                put(f"{q}.mlp.{name}.weight", raw[f"{p}.mlp.{name}.weight"])

    # ---- projector and image tokens --------------------------------------
    put("encoder.projector.weight", raw["model.projector.layers.weight"])
    put("encoder.projector.bias", raw["model.projector.layers.bias"])
    put("image_newline", raw["model.image_newline"])
    put("view_seperator", raw["model.view_seperator"])

    # ---- SAM -------------------------------------------------------------
    put("encoder.sam.pos_embed", raw["model.sam_model.pos_embed"][0])
    put("encoder.sam.patch_embed.weight", _to_nhwc(raw["model.sam_model.patch_embed.proj.weight"]))
    put("encoder.sam.patch_embed.bias", raw["model.sam_model.patch_embed.proj.bias"])
    n_blocks = max(int(k.split(".")[3]) for k in raw if k.startswith("model.sam_model.blocks.")) + 1
    for i in range(n_blocks):
        p = f"model.sam_model.blocks.{i}"
        q = f"encoder.sam.blocks.{i}"
        for name in ("norm1", "norm2", "mlp.lin1", "mlp.lin2"):
            for suffix in ("weight", "bias"):
                put(f"{q}.{name}.{suffix}", raw[f"{p}.{name}.{suffix}"])
        for suffix in ("weight", "bias"):
            put(f"{q}.attn.qkv.{suffix}", raw[f"{p}.attn.qkv.{suffix}"])
            put(f"{q}.attn.proj.{suffix}", raw[f"{p}.attn.proj.{suffix}"])
        for axis in ("h", "w"):
            key = f"{p}.attn.rel_pos_{axis}"
            if key in raw:
                put(f"{q}.attn.rel_pos_{axis}", raw[key])
    for i in range(4):
        key = f"model.sam_model.neck.{i}"
        suffix = "weight" if i in (0, 2) else ""
        w = raw[f"{key}.weight"]
        put(f"encoder.sam.neck.{i}.weight", _to_nhwc(w) if w.ndim == 4 else w)
        if f"{key}.bias" in raw:
            put(f"encoder.sam.neck.{i}.bias", raw[f"{key}.bias"])
    for name in ("net_2", "net_3"):
        put(f"encoder.sam.{name}.weight", _to_nhwc(raw[f"model.sam_model.{name}.weight"]))

    # ---- CLIP ------------------------------------------------------------
    v = "model.vision_model"
    put("encoder.clip.class_embedding", raw[f"{v}.embeddings.class_embedding"])
    put("encoder.clip.pos_embed", raw[f"{v}.embeddings.position_embedding.weight"])
    for suffix in ("weight", "bias"):
        put(f"encoder.clip.pre_layrnorm.{suffix}", raw[f"{v}.pre_layrnorm.{suffix}"])
    n_clip = max(int(k.split(".")[4]) for k in raw if k.startswith(f"{v}.transformer.layers.")) + 1
    clip_names = {
        "layer_norm1": "layer_norm1",
        "layer_norm2": "layer_norm2",
        "self_attn.qkv_proj": "qkv_proj",
        "self_attn.out_proj": "out_proj",
        "mlp.fc1": "mlp.fc1",
        "mlp.fc2": "mlp.fc2",
    }
    for i in range(n_clip):
        p = f"{v}.transformer.layers.{i}"
        q = f"encoder.clip.blocks.{i}"
        for src_name, dst_name in clip_names.items():
            for suffix in ("weight", "bias"):
                put(f"{q}.{dst_name}.{suffix}", raw[f"{p}.{src_name}.{suffix}"])

    dst.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(dst / "model-fused.safetensors"), out)
    cfg = json.loads((src / "config.json").read_text())
    lang = dict(cfg["language_config"])
    lang.update(
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=False,
        first_k_dense_replace=cfg["first_k_dense_replace"],
    )
    cfg["language_config"] = lang
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (dst / name).write_bytes((src / name).read_bytes())
    total = sum(a.size for a in out.values())
    print(f"wrote {dst}/model-fused.safetensors: {len(out)} tensors, {total/1e9:.3f}B params")


if __name__ == "__main__":
    src = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("UNLIMITED_SVG_HF", "Unlimited-SVG"))
    dst = Path(sys.argv[2] if len(sys.argv) > 2 else os.environ.get("UNLIMITED_SVG_WEIGHTS", "unlimited-svg-mlx-weights"))
    convert(src, dst)
