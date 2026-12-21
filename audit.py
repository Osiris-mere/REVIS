import json
import sys
from collections import Counter
from pathlib import Path

from experiment import check_split, read

oh = json.loads(Path("data/OH_sampled_data_100.json").read_text())["annotations"]
train = {r["image_id"] + ".jpg" for r in oh}
print("OH", len(oh), len(train))
for file in [
    Path("data/coco_pope_calibration_merged.jsonl"),
    *sorted(Path(sys.argv[1]).glob("coco_pope_*.json")),
]:
    rows = read(file)
    images = {r["image"] for r in rows}
    print(
        file.name,
        len(rows),
        len(images),
        Counter(r["label"] for r in rows),
        "overlap",
        len(images & train),
    )
    if file.suffix == ".jsonl":
        train.update(images)
    else:
        check_split(train, rows)
