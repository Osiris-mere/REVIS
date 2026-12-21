"""Windows-friendly pilot and medium runs using the active Python environment."""

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import torch

from experiment import read

REV = "08d957b917e5a378a2f99d35b6293c536a66298b"


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for split in ("random", "popular", "adversarial"):
        path = folder / f"coco_pope_{split}.json"
        if not path.exists():
            print("Downloading", path.name, flush=True)
            with urlopen(
                f"https://raw.githubusercontent.com/RUCAIBox/POPE/{REV}/output/coco/{path.name}",
                timeout=60,
            ) as stream:
                tmp = path.with_suffix(".part")
                tmp.write_bytes(stream.read())
            if len(read(tmp)) != 3000:
                raise ValueError(tmp)
            tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "size", choices=["pilot", "medium", "full"], default="pilot", nargs="?"
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    if not args.prepare_only:
        if not torch.cuda.is_available():
            raise SystemExit(
                "CUDA unavailable. Check the NVIDIA driver and PyTorch CUDA wheel."
            )
        import accelerate
        import bitsandbytes as bnb

        print(
            torch.cuda.get_device_name(),
            torch.__version__,
            bnb.__version__,
            accelerate.__version__,
            flush=True,
        )
    cache = Path("runs/cache")
    prepare(cache / "pope")
    out = Path("runs") / (args.size + "-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    cmd = [
        sys.executable,
        "-u",
        "experiment.py",
        "--nf4",
        "--download",
        "--train",
        str(cache / "train2014"),
        "--val",
        str(cache / "val2014"),
        "--pope",
        str(cache / "pope"),
        "--out",
        str(out),
    ]
    if args.size == "pilot":
        cmd.extend(["--samples", "8", "--cal", "12", "--limit", "6", "--layers", "12", "24", "--taus", "0", "0.2"])
    elif args.size == "medium":
        cmd.extend(["--limit", "300"])
    if args.prepare_only:
        cmd.append("--prepare-only")
    print("Preparing COCO images", out, flush=True)
    subprocess.run(cmd, check=True)
    if not args.prepare_only:
        archive = out.with_suffix(".zip")
        with ZipFile(archive, "x") as z:
            for path in out.glob("*.json*"):
                z.write(path, path.name)
        print("Results:", archive.resolve())


if __name__ == "__main__":
    main()
