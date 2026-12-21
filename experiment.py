import argparse
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

import torch
from PIL import Image

from revis import Gate, Qwen, extract


def read(path):
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows or any(r["label"] not in ("yes", "no") or not r["text"] for r in rows):
        raise ValueError(path)
    return rows


def metrics(rows):
    if not rows:
        raise ValueError("Empty evaluation")
    tp, fp, tn, fn = [
        sum((r["label"], r["prediction"]) == pair for r in rows)
        for pair in (("yes", "yes"), ("no", "yes"), ("no", "no"), ("yes", "no"))
    ]
    n = len(rows)
    if tp + fp + tn + fn != n:
        raise ValueError("Non-binary answer")
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": (tp + tn) / n,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "yes_ratio": (tp + fp) / n,
    }


def evaluate(model, root, rows, gate, path):
    results = []
    print("Evaluating", path.name, len(rows), flush=True)
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            answer, margin = model.predict(root / row["image"], row["text"], gate)
            results.append(dict(row, prediction=answer, margin=margin))
            print(json.dumps(results[-1]), file=f, flush=True)
    stats = metrics(results)
    if gate:
        hits, total = map(sum, zip(*gate.counts))
        stats["token_rate"] = hits / total
    return stats


def check_split(train, test):
    if train & {r["image"] for r in test}:
        raise ValueError("Image leakage")


def run(model, train, val, tests, out, oh, cal, layers, taus):
    for rows in tests.values():
        check_split(
            {r["image_id"] + ".jpg" for r in oh} | {r["image"] for r in cal}, rows
        )
    if min(layers) < 0 or max(layers) >= len(model.layers) - 1:
        raise ValueError("Exclude final normalized state")
    vectors = extract(model, oh, train, layers)
    torch.save(vectors, out / "vectors.pt")
    grid = []
    for i in layers:
        if not vectors[i]["visual"].norm():
            raise ValueError(f"Degenerate direction at {i}")
        for t in taus:
            gate = Gate(vectors[i]["visual"], i, t, "adaptive")
            stats = evaluate(model, train, cal, gate, out / f"cal_{i}_{t}.jsonl")
            grid.append(dict(layer=i, tau=t, **stats))
    best = max(grid, key=lambda r: (r["f1"], r["accuracy"], -r["token_rate"]))
    (out / "selection.json").write_text(
        json.dumps({"grid": grid, "best": best}, indent=2)
    )
    i, t = best["layer"], best["tau"]
    modes = {
        "baseline": None,
        "always": (i, t, "always", "visual"),
        "official_gate": (i, 0.2, "fixed", "visual"),
        "fixed": (i, t, "fixed", "visual"),
        "raw": (i, t, "adaptive", "raw"),
        "default_tau": (i, 0.2, "adaptive", "visual"),
        "first_layer": (layers[0], t, "adaptive", "visual"),
        "adaptive": (i, t, "adaptive", "visual"),
    }
    summary = {}
    for split, rows in tests.items():
        summary[split] = {}
        for name, params in modes.items():
            gate = None
            if params:
                j, tau, mode, key = params
                gate = Gate(vectors[j][key], j, tau, mode)
            summary[split][name] = evaluate(
                model, val, rows, gate, out / f"{split}_{name}.jsonl"
            )
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def ensure_image(path, download):
    def validate(file):
        with Image.open(file) as im:
            im.load()

    if path.is_file():
        try:
            validate(path)
            return
        except OSError:
            if not download:
                raise
    if not download:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    split = path.name.split("_")[1]
    for attempt in range(4):
        host = ("s3.amazonaws.com", "s3.us-east-1.amazonaws.com")[attempt % 2]
        url = f"https://{host}/images.cocodataset.org/{split}/{path.name}"
        try:
            with urlopen(url, timeout=45) as response:
                temp.write_bytes(response.read())
            validate(temp)
            temp.replace(path)
            return
        except (HTTPException, OSError) as error:
            print(f"{attempt + 1}/4 {url}: {error}", flush=True)
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def prepare_images(paths, download):
    failed = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = {pool.submit(ensure_image, path, download): path for path in paths}
        for n, task in enumerate(as_completed(tasks), 1):
            try:
                task.result()
            except (HTTPException, OSError, ValueError) as error:
                failed.append(f"{tasks[task]}: {error}")
            if n % 10 == 0 or n == len(paths):
                print(
                    f"Images checked {n}/{len(paths)}, failed {len(failed)}", flush=True
                )
    if failed:
        raise RuntimeError(
            "Image preparation failed. Retry to reuse valid images.\n"
            + "\n".join(failed)
        )


def main():
    p = argparse.ArgumentParser()
    for arg in ("train", "val", "pope", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--layers", nargs="+", type=int, default=[12, 18, 24, 30])
    p.add_argument("--taus", nargs="+", type=float, default=[-0.05, 0.0, 0.05, 0.2])
    p.add_argument("--cal", type=int, default=120)
    p.add_argument("--limit", type=int)
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--download", action="store_true", help="Fetch missing COCO images")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--nf4", action="store_true")
    args = p.parse_args()
    if args.samples < 2 or args.cal < 1 or (args.limit is not None and args.limit < 1):
        p.error("Need >=2 extraction samples and positive calibration/test sizes")
    torch.manual_seed(42)
    rng = random.Random(42)
    oh = rng.sample(
        json.loads(Path("data/OH_sampled_data_100.json").read_text(encoding="utf-8"))[
            "annotations"
        ],
        args.samples,
    )
    excluded = {r["image_id"] + ".jpg" for r in oh}
    cal = rng.sample(
        [
            r
            for r in read(Path("data/coco_pope_calibration_merged.jsonl"))
            if r["image"] not in excluded
        ],
        args.cal,
    )
    tests = {
        s: read(args.pope / f"coco_pope_{s}.json")[: args.limit]
        for s in ("random", "popular", "adversarial")
    }
    paths = []
    for root, names in [
        (args.train, [r["image_id"] + ".jpg" for r in oh] + [r["image"] for r in cal]),
        (args.val, [r["image"] for rows in tests.values() for r in rows]),
    ]:
        split = "train2014" if root == args.train else "val2014"
        for name in sorted(set(names)):
            if not re.fullmatch(r"COCO_" + split + r"_[0-9]{12}[.]jpg", name):
                raise ValueError(name)
            paths.append(root / name)
    prepare_images(paths, args.download)
    if args.prepare_only:
        print("Images ready", len(oh), len(cal), {k: len(v) for k, v in tests.items()})
        return
    args.out.mkdir(parents=True)
    (args.out / "config.json").write_text(
        json.dumps(
            dict(vars(args), seed=42, images=[r["image_id"] for r in oh]),
            default=str,
            indent=2,
        )
    )
    print(
        run(
            Qwen(args.model, nf4=args.nf4),
            args.train,
            args.val,
            tests,
            args.out,
            oh,
            cal,
            args.layers,
            args.taus,
        )
    )


if __name__ == "__main__":
    main()
