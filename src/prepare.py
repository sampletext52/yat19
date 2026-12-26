import argparse
import collections
import json
import os
import shutil
import sys

import yaml

from common import ANN, CLASSES, IMAGES, ROOT


def load(path):
    d = json.loads(open(path, encoding="utf-8").read())
    boxes = collections.defaultdict(list)
    for a in d["annotations"]:
        boxes[a["image_id"]].append(a)
    return [(im, boxes[im["id"]]) for im in d["images"]]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--train", nargs="+", default=["train_random.json", "train_random2.json", "train_seal.json"],
                    help="файлы из annotations/")
    a = ap.parse_args()
    out = ROOT / "data" / "yolo" / a.name
    if out.exists():
        shutil.rmtree(out)
    parts = {"train": a.train, "val": ["val_random.json", "val_seal.json"],
             "test": ["test_random.json", "test_seal.json"]}
    for split, files in parts.items():
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        items = []
        for f in files:
            items += load(ANN / f)
        stat = collections.Counter()
        for im, anns in items:
            src, dst = IMAGES / im["file_name"], out / "images" / split / im["file_name"]
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy(src, dst)
            rows = []
            for b in anns:
                x, y, w, h = b["bbox"]
                c = b["category_id"] - 1
                stat[CLASSES[c]] += 1
                rows.append(f"{c} {(x + w / 2) / im['width']:.6f} {(y + h / 2) / im['height']:.6f} "
                            f"{w / im['width']:.6f} {h / im['height']:.6f}")
            (out / "labels" / split / (dst.stem + ".txt")).write_text("\n".join(rows))
        print(split, len(items), "страниц", dict(stat))
    cfg = {"path": str(out), "train": "images/train", "val": "images/val", "test": "images/test",
           "names": dict(enumerate(CLASSES))}
    (out / "data.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")


if __name__ == "__main__":
    main()
