"""Fetch the released Unlimited-SVG checkpoint.

    python scripts/download.py --out ~/models/Unlimited-SVG
"""

import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="baidu/Unlimited-SVG")
    ap.add_argument("--out", default="~/models/Unlimited-SVG")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    out = Path(args.out).expanduser()
    path = snapshot_download(args.repo, local_dir=str(out))
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    print(f"downloaded {path} ({size / 1e9:.1f} GB)")


if __name__ == "__main__":
    main()
