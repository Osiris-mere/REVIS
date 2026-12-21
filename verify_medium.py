"""Recompute the medium run from a results ZIP. Usage: python verify_medium.py RUN.zip"""

import csv
import json
import sys
import zipfile
from math import isclose
from pathlib import Path


def scores(rows):
    tp, fp, tn, fn = [
        sum((r["label"], r["prediction"]) == pair for r in rows)
        for pair in (("yes", "yes"), ("no", "yes"), ("no", "no"), ("yes", "no"))
    ]
    n = len(rows)
    assert n == tp + fp + tn + fn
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


def verify(path):
    z = zipfile.ZipFile(path)
    assert z.testzip() is None
    cfg, sel, metrics = [
        json.loads(z.read(k + ".json")) for k in ("config", "selection", "metrics")
    ]
    assert len(sel["grid"]) == 16 and len(metrics) == 3
    assert (
        max(sel["grid"], key=lambda x: (x["f1"], x["accuracy"], -x["token_rate"]))
        == sel["best"]
    )
    records = []

    def check(name, ref, n):
        rows = list(map(json.loads, z.read(name + ".jsonl").splitlines()))
        assert len(rows) == n
        assert all(isclose(ref[k], v) for k, v in scores(rows).items())
        assert all((r["margin"] >= 0) == (r["prediction"] == "yes") for r in rows)
        records.append(
            dict(run=name, **scores(rows), token_rate=ref.get("token_rate", ""))
        )
        return rows

    def keys(rows):
        return [(r["image"], r["text"], r["label"]) for r in rows]

    cal = [check(f"cal_{g['layer']}_{g['tau']}", g, 120) for g in sel["grid"]]
    assert all(keys(c) == keys(cal[0]) for c in cal)
    pooled = {}
    for split, methods in metrics.items():
        assert len(methods) == 8
        for mode, ref in methods.items():
            pooled.setdefault(mode, []).extend(check(split + "_" + mode, ref, 300))
    base = pooled["baseline"]
    for mode, rows in pooled.items():
        assert keys(rows) == keys(base)
        records.append(dict(run="pooled_" + mode, **scores(rows), token_rate=""))
    images = [
        set(cfg["images"]),
        {Path(r["image"]).stem for r in cal[0]},
        {Path(r["image"]).stem for r in base},
    ]
    assert sum(map(len, images)) == len(set.union(*images))
    print(
        "Files, extraction/calibration/test images, distinct test pairs:",
        len(z.namelist()),
        list(map(len, images)),
        len(set(keys(base))),
    )
    with open("medium.csv", "w", newline="", encoding="utf-8") as out:
        w = csv.DictWriter(out, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    return pooled, sel, metrics


def sensitivity(pooled):
    import numpy as np

    for mode in ("baseline", "fixed", "adaptive"):
        unique = {(r["image"], r["text"]): r for r in pooled[mode]}
        print("Unique", mode, scores(list(unique.values())))
    for mode in ("baseline", "fixed"):
        by_image = {}
        for x, y in zip(pooled["adaptive"], pooled[mode]):
            by_image.setdefault(x["image"], []).append(
                int(x["prediction"] == x["label"]) - int(y["prediction"] == y["label"])
            )
        assert len(by_image) == 50 and all(len(v) == 18 for v in by_image.values())
        samples = np.random.default_rng(42).choice(
            [np.mean(v) for v in by_image.values()], (10000, 50)
        )
        print("Adaptive minus", mode, np.percentile(samples.mean(1) * 100, [2.5, 97.5]))


if __name__ == "__main__":
    sensitivity(verify(sys.argv[1])[0])
