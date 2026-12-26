import argparse
import collections
import contextlib
import copy
import io
import json
import sys

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from common import ANN, CLASSES, ROOT, unit


def merge(files):
    out = {"images": [], "annotations": [], "categories": [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]}
    for f in files:
        d = json.load(open(ANN / f, encoding="utf-8"))
        shift = len(out["images"])
        out["images"] += [{**im, "id": im["id"] + shift} for im in d["images"]]
        for an in d["annotations"]:
            out["annotations"].append({**an, "id": len(out["annotations"]) + 1, "image_id": an["image_id"] + shift})
    return out


def iou(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    return inter / (a[:, 2:].prod(-1)[:, None] + b[:, 2:].prod(-1)[None] - inter + 1e-9)


def match(gt, det, thr=0.5):
    det = sorted(det, key=lambda d: -d["score"])
    if not det:
        return []
    m = iou([d["bbox"] for d in det], [g["bbox"] for g in gt]) if gt else np.zeros((len(det), 0))
    used, res = set(), []
    for i, d in enumerate(det):
        best, bj = thr, -1
        for j in range(len(gt)):
            if j not in used and m[i, j] >= best:
                best, bj = m[i, j], j
        if bj >= 0:
            used.add(bj)
        res.append((d["score"], bj >= 0))
    return res


def per_image(gt, preds):
    G, D = collections.defaultdict(list), collections.defaultdict(list)
    for a in gt["annotations"]:
        G[a["image_id"], a["category_id"]].append(a)
    for im in gt["images"]:
        for p in preds.get(im["file_name"], []):
            D[im["id"], p["category_id"]].append(p)
    return {c: [(len(G[im["id"], c]), match(G[im["id"], c], D[im["id"], c])) for im in gt["images"]]
            for c in range(1, len(CLASSES) + 1)}


def ap50(rows):
    n = sum(r[0] for r in rows)
    if not n:
        return float("nan")
    s = sorted((x for r in rows for x in r[1]), key=lambda x: -x[0])
    if not s:
        return 0.0
    tp = np.cumsum([x[1] for x in s])
    prec = tp / np.arange(1, len(s) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    rec = tp / n
    grid = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, grid, side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


def prf(rows, conf):
    n = sum(r[0] for r in rows)
    kept = [x for r in rows for x in r[1] if x[0] >= conf]
    tp = sum(x[1] for x in kept)
    p, r = tp / max(len(kept), 1), tp / max(n, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9), tp, len(kept) - tp, n - tp


def best_conf(rows):
    grid = np.arange(0.05, 0.95, 0.01)
    return float(grid[int(np.argmax([prf(rows, c)[2] for c in grid]))])


def coco_ap(gt, preds):
    ids = {im["file_name"]: im["id"] for im in gt["images"]}
    det = [{"image_id": ids[f], "category_id": p["category_id"], "bbox": p["bbox"], "score": p["score"]}
           for f, ps in preds.items() if f in ids for p in ps]
    if not det:
        return {c: 0.0 for c in CLASSES}
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO()
        g.dataset = copy.deepcopy(gt)
        g.createIndex()
        e = COCOeval(g, g.loadRes(det), "bbox")
        e.evaluate()
        e.accumulate()
    pr = e.eval["precision"][:, :, :, 0, 2]
    return {c: float(pr[:, :, i][pr[:, :, i] > -1].mean()) if (pr[:, :, i] > -1).any() else float("nan")
            for i, c in enumerate(CLASSES)}


def bootstrap(rows, units, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    by = collections.defaultdict(list)
    for r, u in zip(rows, units):
        by[u].append(r)
    keys = list(by)
    vals = []
    for _ in range(n):
        vals.append(ap50([r for k in rng.choice(len(keys), len(keys)) for r in by[keys[k]]]))
    return [float(v) for v in np.nanpercentile(vals, [2.5, 97.5])]


def evaluate(files, preds, conf=None, ci=False):
    gt = merge(files)
    rows, ap = per_image(gt, preds), coco_ap(gt, preds)
    out = {}
    for i, c in enumerate(CLASSES):
        r = rows[i + 1]
        t = conf[c] if conf else best_conf(r)
        p, rc, f1, tp, fp, fn = prf(r, t)
        out[c] = {"AP50": ap50(r), "AP50-95": ap[c], "conf": t, "P": p, "R": rc, "F1": f1, "TP": tp, "FP": fp, "FN": fn}
        if ci:
            out[c]["AP50_CI95"] = bootstrap(r, [unit(im["file_name"]) for im in gt["images"]])
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="имя эксперимента; читает results/pred/<name>_{val,test}.json")
    a = ap.parse_args()
    P = {s: json.load(open(ROOT / "results" / "pred" / f"{a.name}_{s}.json")) for s in ("val", "test")}
    val = evaluate(["val_random.json", "val_seal.json"], P["val"])
    conf = {c: val[c]["conf"] for c in CLASSES}
    res = {"name": a.name, "val": val,
           "test_random": evaluate(["test_random.json"], P["test"], conf, True),
           "test_seal": evaluate(["test_seal.json"], P["test"], conf, True)}
    (ROOT / "results" / "metrics").mkdir(parents=True, exist_ok=True)
    json.dump(res, open(ROOT / "results" / "metrics" / f"{a.name}.json", "w"), indent=1)
    for s in ("val", "test_random", "test_seal"):
        for c in CLASSES:
            m = res[s][c]
            print(f"{s:12s} {c:10s} AP50 {m['AP50']:.3f} AP50-95 {m['AP50-95']:.3f} "
                  f"P {m['P']:.3f} R {m['R']:.3f} F1 {m['F1']:.3f} conf {m['conf']:.2f} TP/FP/FN {m['TP']}/{m['FP']}/{m['FN']}")


if __name__ == "__main__":
    main()
