import argparse
import json

import torch
from huggingface_hub import hf_hub_download, list_repo_files
from PIL import Image
from rfdetr import RFDETRBase

from common import ANN, IMAGES, ROOT

REPO = "bluecopa/rf-detr-stamp-signature-detector"
OUTPUT = {1: 1, 0: 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    torch.serialization.add_safe_globals([argparse.Namespace])
    ckpt = next(f for f in list_repo_files(REPO) if f.endswith(".pth"))
    model = RFDETRBase(pretrain_weights=hf_hub_download(REPO, ckpt), num_classes=4)
    (ROOT / "results" / "pred").mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        ims = [im for kind in ("random", "seal")
               for im in json.load(open(ANN / f"{split}_{kind}.json", encoding="utf-8"))["images"]]
        res = {}
        for i in range(0, len(ims), a.batch):
            part = ims[i: i + a.batch]
            det = model.predict([Image.open(IMAGES / im["file_name"]).convert("RGB").resize((560, 560), Image.BILINEAR)
                                 for im in part], threshold=0.05)
            for im, d in zip(part, det if isinstance(det, list) else [det]):
                kx, ky = im["width"] / 560, im["height"] / 560
                res[im["file_name"]] = [
                    {"category_id": OUTPUT[int(c)], "score": round(float(s), 4),
                     "bbox": [float(x1 * kx), float(y1 * ky), float((x2 - x1) * kx), float((y2 - y1) * ky)]}
                    for (x1, y1, x2, y2), s, c in zip(d.xyxy, d.confidence, d.class_id) if int(c) in OUTPUT]
        json.dump(res, open(ROOT / "results" / "pred" / f"exp0_external_{split}.json", "w"))


if __name__ == "__main__":
    main()
