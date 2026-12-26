import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import ANN, CLASSES, IMAGES, ROOT
from evaluate import merge, per_image

OUT = ROOT / "results" / "figures"
RU = {"seal": "печать", "signature": "подпись"}
COLOR = {"seal": "#f47230", "signature": "#257de0"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 13, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pr_curve(name):
    preds = json.load(open(ROOT / "results" / "pred" / f"{name}_test.json"))
    conf = json.load(open(ROOT / "results" / "metrics" / f"{name}.json"))["val"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, (split, title) in zip(axes, [("test_random", "случайные страницы"), ("test_seal", "страницы с печатями")]):
        rows = per_image(merge([f"{split}.json"]), preds)
        for i, c in enumerate(CLASSES, 1):
            n = sum(r[0] for r in rows[i])
            s = sorted((x for r in rows[i] for x in r[1]), key=lambda x: -x[0])
            tp = np.cumsum([x[1] for x in s])
            p, r = tp / np.arange(1, len(s) + 1), tp / n
            ax.plot(r, p, color=COLOR[c], lw=2, label=RU[c])
            k = sum(x[0] >= conf[c]["conf"] for x in s) - 1
            if k >= 0:
                ax.plot(r[k], p[k], "o", ms=9, color=COLOR[c], mec="white", mew=2)
        ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Полнота", title=title)
        ax.title.set_size(13)
    axes[0].set_ylabel("Точность")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, "pr_curves.png")


def training(name):
    rows = list(csv.DictReader(open(ROOT / "results" / "training" / f"{name}.csv")))
    rows = [{k.strip(): float(v) for k, v in r.items()} for r in rows]
    x = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].plot(x, [r["train/box_loss"] for r in rows], color="#257de0", lw=2, label="рамки")
    ax[0].plot(x, [r["train/cls_loss"] for r in rows], color="#f47230", lw=2, label="классы")
    ax[0].set(xlabel="Эпоха", ylabel="Функция потерь, обучение")
    ax[0].legend(frameon=False)
    ax[1].plot(x, [r["metrics/mAP50(B)"] for r in rows], color="#257de0", lw=2, label="mAP50")
    ax[1].plot(x, [r["metrics/mAP50-95(B)"] for r in rows], color="#f47230", lw=2, label="mAP50-95")
    ax[1].set(xlabel="Эпоха", ylabel="Метрика на валидации", ylim=(0, 1))
    ax[1].legend(frameon=False)
    fig.tight_layout()
    save(fig, "training.png")


def comparison(names, labels):
    fig, ax = plt.subplots(figsize=(8.5, 0.52 * len(names) + 1.3))
    M = [json.load(open(ROOT / "results" / "metrics" / f"{n}.json"))["val"] for n in names]
    y = np.arange(len(names))[::-1]
    for yi, m in zip(y, M):
        ax.plot([m[c]["AP50"] for c in CLASSES], [yi, yi], color="#c9c9c9", lw=2, zorder=1)
    for c in CLASSES:
        ax.plot([m[c]["AP50"] for m in M], y, "o", ms=10, color=COLOR[c], mec="white", mew=1.5, label=RU[c], zorder=2)
    ax.set_yticks(y, labels, color=INK)
    ax.set(xlim=(0, 1), xlabel="AP50 на валидации", ylim=(-0.6, len(names) - 0.4))
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "comparison.png")


def sheet(items, out, cols=2, width=1100, height=850):
    font = ImageFont.truetype("times.ttf", 52)
    rows = -(-len(items) // cols)
    S = Image.new("RGB", (cols * width + (cols - 1) * 20, rows * (height + 80)), "white")
    for k, (name, boxes, cap) in enumerate(items):
        im = Image.open(IMAGES / name).convert("RGB")
        s = min(width / im.width, height / im.height)
        im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        for c, (x, y, w, h), style in boxes:
            color = {"seal": "#e8531a", "signature": "#1565d8", "fp": "#d0021b", "fn": "#c79200"}[c]
            b = [x * s, y * s, (x + w) * s, (y + h) * s]
            if style == "solid":
                d.rectangle(b, outline=color, width=4)
            else:
                for t in np.arange(b[0], b[2], 16):
                    for yy in (b[1], b[3]):
                        d.line([t, yy, min(t + 9, b[2]), yy], fill=color, width=4)
                for t in np.arange(b[1], b[3], 16):
                    for xx in (b[0], b[2]):
                        d.line([xx, t, xx, min(t + 9, b[3])], fill=color, width=4)
        x0, y0 = k % cols * (width + 20), k // cols * (height + 80)
        S.paste(im, (x0 + (width - im.width) // 2, y0))
        ImageDraw.Draw(S).text((x0 + width / 2, y0 + height + 40), cap, font=font, fill=INK, anchor="mm")
    S.thumbnail((2000, 2600), Image.LANCZOS)
    S.save(OUT / out, quality=88)


def annotated(name, split):
    gt = merge([f"{split}.json"])
    i = next(im["id"] for im in gt["images"] if im["file_name"] == name)
    return [(CLASSES[a["category_id"] - 1], a["bbox"], "solid") for a in gt["annotations"] if a["image_id"] == i]


def predicted(exp, name):
    err = json.load(open(ROOT / "results" / "metrics" / f"{exp}_errors.json", encoding="utf-8"))
    p = next(p for s in err.values() for p in s["pages"] if p["file"] == name)
    return ([(c, b, "solid") for c, b, _ in p["tp"]] + [("fp", x[1], "solid") for x in p["fp"]]
            + [("fn", x[1], "dash") for x in p["fn"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "figures.json"))
    cfg = json.load(open(ap.parse_args().config, encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    final = cfg["final"]
    pr_curve(final)
    if (ROOT / "results" / "training" / f"{final}.csv").exists():
        training(final)
    comparison([n for n, _ in cfg["comparison"]], [t for _, t in cfg["comparison"]])
    letters = "абвгде"
    sheet([(n, annotated(n, s), letters[i] + ")") for i, (n, s) in enumerate(cfg["annotation"])], "annotation.jpg")
    for key in ("good", "errors"):
        sheet([(n, predicted(final, n), letters[i] + ")") for i, n in enumerate(cfg[key])], f"{key}.jpg")


if __name__ == "__main__":
    main()
