import argparse
import shutil
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

from common import IMAGES, RAW

REPO = "konstantinkozhin/YAT-19"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=int, default=0, help="номер пакета; разметка в репозитории сделана для 0")
    n = ap.parse_args().package
    RAW.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    for remote, local in [("metadata.csv", "metadata.csv"),
                          (f"jsons/jsons {n}.zip", "jsons_0.zip"),
                          (f"images 1440/images {n}.zip", "images_1440_0.zip")]:
        if not (RAW / local).exists():
            shutil.copy(hf_hub_download(REPO, remote, repo_type="dataset"), RAW / local)
        print("ok", remote)
    with zipfile.ZipFile(RAW / "images_1440_0.zip") as z:
        for m in z.namelist():
            if m.lower().endswith(".jpg") and not (IMAGES / Path(m).name).exists():
                with z.open(m) as src, open(IMAGES / Path(m).name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    print("изображений:", sum(1 for _ in IMAGES.glob("*.jpg")))


if __name__ == "__main__":
    main()
