import csv
import json
import zipfile
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
IMAGES = ROOT / "data" / "images"
ANN = ROOT / "annotations"
CLASSES = ["seal", "signature"]


def fond(name: str) -> str:
    return "_".join(name.split("_")[1:4])


@lru_cache(None)
def metadata() -> dict:
    with open(RAW / "metadata.csv", encoding="utf-8-sig") as f:
        return {r["filename"]: r for r in csv.DictReader(f)}


def unit(name: str) -> str:
    return metadata()[name]["archive_url"].rsplit("/", 1)[-1]


@lru_cache(None)
def _jsons():
    z = zipfile.ZipFile(RAW / "jsons_0.zip")
    return z, {Path(n).stem: n for n in z.namelist() if n.endswith(".json")}


def text_lines(name: str):
    z, idx = _jsons()
    j = json.loads(z.read(idx[Path(name).stem]))
    w, h = j["images"][0]["width"], j["images"][0]["height"]
    out = []
    for a in j["annotations"]:
        x, y, bw, bh = a["bbox"]
        out.append([x / w, y / h, (x + bw) / w, (y + bh) / h])
    return out
