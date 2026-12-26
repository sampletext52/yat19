import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

from common import ROOT


def save_log(name):
    out = ROOT / "results" / "training"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "runs" / name / "results.csv", out / f"{name}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="например configs/exp2_s1280.yaml")
    ap.add_argument("--resume", action="store_true", help="продолжить прерванное обучение с last.pt")
    a = ap.parse_args()
    if a.resume:
        last = ROOT / "runs" / Path(a.config).stem / "weights" / "last.pt"
        YOLO(last).train(resume=True, workers=2)
        save_log(Path(a.config).stem)
        return
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    model = YOLO(cfg.pop("model"))
    data = ROOT / "data" / "yolo" / cfg.pop("dataset") / "data.yaml"
    model.train(data=str(data), project=str(ROOT / "runs"), name=Path(a.config).stem, exist_ok=True, **cfg)
    save_log(Path(a.config).stem)


if __name__ == "__main__":
    main()
