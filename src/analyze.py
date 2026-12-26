import argparse
import collections
import json
import sys

import numpy as np
from PIL import Image

from common import CLASSES, IMAGES, ROOT, fond
from evaluate import iou, merge


def is_color(name):
    a = np.asarray(Image.open(IMAGES / name).convert("RGB").resize((64, 64)), int)
    return float((a.max(-1) - a.min(-1)).mean()) > 8


def analyze(gt, preds, conf):
    G = collections.defaultdict(list)
    for a in gt["annotations"]:
        G[a["image_id"]].append(a)
    fp = {c: collections.Counter() for c in CLASSES}
    fn = {c: collections.Counter() for c in CLASSES}
    groups = {c: collections.defaultdict(lambda: [0, 0, 0]) for c in CLASSES}
    pages = []
    for im in gt["images"]:
        name, g = im["file_name"], G[im["id"]]
        keys = ["цветная" if is_color(name) else "чёрно-белая", "фонд " + fond(name)]
        rec = {"file": name, "tp": [], "fp": [], "fn": []}
        for ci, c in enumerate(CLASSES, 1):
            own = [a["bbox"] for a in g if a["category_id"] == ci]
            other = [a["bbox"] for a in g if a["category_id"] != ci]
            det = sorted((p for p in preds.get(name, []) if p["category_id"] == ci and p["score"] >= conf[c]),
                         key=lambda p: -p["score"])
            m = iou([p["bbox"] for p in det], own) if det and own else np.zeros((len(det), len(own)))
            o = iou([p["bbox"] for p in det], other) if det and other else np.zeros((len(det), len(other)))
            used = set()
            for i, p in enumerate(det):
                free = [j for j in range(len(own)) if j not in used and m[i, j] >= 0.5]
                if free:
                    used.add(max(free, key=lambda j: m[i, j]))
                    rec["tp"].append([c, p["bbox"], p["score"]])
                    continue
                best = m[i].max() if len(own) else 0
                kind = ("дубль" if best >= 0.5 else "неточная рамка" if best >= 0.1
                        else "другой класс" if len(other) and o[i].max() >= 0.5 else "фон")
                fp[c][kind] += 1
                rec["fp"].append([c, p["bbox"], p["score"], kind])
            for j, b in enumerate(own):
                if j not in used:
                    kind = "неточная рамка" if len(det) and m[:, j].max() >= 0.1 else "не найден"
                    fn[c][kind] += 1
                    rec["fn"].append([c, b, kind])
            nfp = sum(x[0] == c for x in rec["fp"])
            for k in keys:
                groups[c][k][0] += len(used)
                groups[c][k][1] += len(own)
                groups[c][k][2] += nfp
        pages.append(rec)
    return fp, fn, groups, pages


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    a = ap.parse_args()
    preds = json.load(open(ROOT / "results" / "pred" / f"{a.name}_test.json"))
    val = json.load(open(ROOT / "results" / "metrics" / f"{a.name}.json"))["val"]
    conf = {c: val[c]["conf"] for c in CLASSES}
    out = {}
    for s in ("test_random", "test_seal"):
        fp, fn, groups, pages = analyze(merge([f"{s}.json"]), preds, conf)
        out[s] = {"conf": conf, "fp": fp, "fn": fn, "groups": groups, "pages": pages}
        print("==", s)
        for c in CLASSES:
            print(c, "FP", dict(fp[c]), "FN", dict(fn[c]))
            for k, (tp, n, f) in sorted(groups[c].items(), key=lambda t: -t[1][1]):
                if n or f:
                    print(f"   {k:18s} найдено {tp}/{n}, ложных {f}")
    json.dump(out, open(ROOT / "results" / "metrics" / f"{a.name}_errors.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
