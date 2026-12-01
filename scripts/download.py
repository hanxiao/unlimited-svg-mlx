"""Fetch the weights.

    python scripts/download.py                     # a published mlx-vlm build
    python scripts/download.py --convert           # convert the original yourself
    python scripts/download.py --repo baidu/Unlimited-SVG --out ~/models/Unlimited-SVG

The default is Xylolabs' bf16 build, which is the released checkpoint in
mlx-vlm's layout. Any other mlx-vlm build of the same model works too; pass
`--repo`. With `--convert` the original safetensors are fetched and converted by
`mlx_vlm.convert`, which needs torch.
"""

import argparse
import subprocess
import sys
from pathlib import Path

DEFAULT_REPO = "Xylolabs/Unlimited-SVG-MLX-bf16"
ORIGINAL = "baidu/Unlimited-SVG"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--out", default="~/models/unlimited-svg-mlx")
    ap.add_argument("--convert", action="store_true", help="convert from the original checkpoint")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    out = Path(args.out).expanduser()
    if args.convert:
        src = out.parent / "Unlimited-SVG"
        snapshot_download(ORIGINAL, local_dir=str(src))
        subprocess.run(
            [sys.executable, "-m", "mlx_vlm.convert", "--hf-path", str(src), "--mlx-path", str(out)],
            check=True,
        )
    else:
        snapshot_download(args.repo, local_dir=str(out))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"{out} ({size / 1e9:.1f} GB)")
    print(f"export UNLIMITED_SVG_WEIGHTS={out}")


if __name__ == "__main__":
    main()
