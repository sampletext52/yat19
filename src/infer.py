import argparse
import csv
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from ultralytics import YOLO

from common import CLASSES, ROOT

COLORS = {"seal": (214, 39, 40), "signature": (31, 90, 200)}


def draw(path, objects, out):
    im = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(im)
    for o in objects:
        x, y, w, h = o["bbox"]
        d.rectangle([x, y, x + w, y + h], outline=COLORS[o["class"]], width=3)
    im.save(out, quality=88)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="изображение или папка")
    ap.add_argument("--weights", default=str(ROOT / "weights" / "best.pt"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "inference.json"), help="размер входа и пороги классов")
    ap.add_argument("--out", default="out")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no-draw", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(a.config, encoding="utf-8"))
    src = Path(a.source)
    files = [src] if src.is_file() else sorted(p for p in src.iterdir()
                                              if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, res = YOLO(a.weights), {}
    for i in range(0, len(files), a.batch):
        part = files[i: i + a.batch]
        for p, r in zip(part, model.predict([str(p) for p in part], imgsz=cfg["imgsz"], conf=min(cfg["conf"].values()),
                                            iou=cfg["iou"], max_det=300, verbose=False)):
            objs = []
            for (x1, y1, x2, y2), s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                name = CLASSES[int(c)]
                if s >= cfg["conf"][name]:
                    objs.append({"class": name, "score": round(s, 3),
                                 "bbox": [round(v, 1) for v in (x1, y1, x2 - x1, y2 - y1)]})
            res[p.name] = objs
            if not a.no_draw:
                draw(p, objs, out / f"{p.stem}.jpg")
    json.dump(res, open(out / "predictions.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", *CLASSES])
        w.writerows([n, *(sum(o["class"] == c for o in v) for c in CLASSES)] for n, v in res.items())
    print(f"страниц: {len(res)}; " + "; ".join(f"{c}: {sum(o['class'] == c for v in res.values() for o in v)}" for c in CLASSES))


if __name__ == "__main__":
    main()
