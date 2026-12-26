import argparse
import json

from ultralytics import YOLO

from common import ANN, IMAGES, ROOT


def predict(model, files, imgsz, conf=0.01, batch=4, iou=0.4):
    out = {}
    for i in range(0, len(files), batch):
        part = files[i: i + batch]
        for f, r in zip(part, model.predict([str(IMAGES / f) for f in part], imgsz=imgsz, conf=conf, iou=iou,
                                            max_det=300, verbose=False)):
            out[f] = [{"category_id": int(c) + 1, "score": round(float(s), 4),
                       "bbox": [round(float(x1), 1), round(float(y1), 1), round(float(x2 - x1), 1), round(float(y2 - y1), 1)]}
                      for (x1, y1, x2, y2), s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--weights", help="по умолчанию runs/<name>/weights/best.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    a = ap.parse_args()
    model = YOLO(a.weights or ROOT / "runs" / a.name / "weights" / "best.pt")
    (ROOT / "results" / "pred").mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        files = [im["file_name"] for kind in ("random", "seal")
                 for im in json.load(open(ANN / f"{split}_{kind}.json", encoding="utf-8"))["images"]]
        json.dump(predict(model, files, a.imgsz), open(ROOT / "results" / "pred" / f"{a.name}_{split}.json", "w"))


if __name__ == "__main__":
    main()
