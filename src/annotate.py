import argparse
import json

from PIL import Image, ImageDraw, ImageFont

from common import IMAGES, text_lines

MAX_W, MAX_H, HEADER = 1000, 1150, 18


def scale(im):
    return min(MAX_W / im.width, MAX_H / im.height)


def page(name, idx):
    im = Image.open(IMAGES / name).convert("RGB")
    s = scale(im)
    im = im.resize((int(im.width * s), int(im.height * s)))
    font, d = ImageFont.load_default(13), ImageDraw.Draw(im)
    for i, (x1, y1, x2, y2) in enumerate(text_lines(name)):
        x1, x2, y1, y2 = x1 * im.width, x2 * im.width, y1 * im.height, y2 * im.height
        d.rectangle([x1, y1, x2, y2], outline=(0, 140, 255))
        w = d.textlength(str(i), font=font)
        x, y = max(0, x1 - w - 1), (y1 + y2) / 2 - 7
        d.rectangle([x, y, x + w, y + 14], fill="yellow")
        d.text((x, y - 1), str(i), fill="red", font=font)
    out = Image.new("RGB", (im.width, im.height + HEADER), "white")
    out.paste(im, (0, HEADER))
    ImageDraw.Draw(out).text((3, 1), f"#{idx} {name}", fill="black", font=font)
    return out


def parse(names, labels):
    ann = {}
    for line in open(labels, encoding="utf-8"):
        if line.strip():
            i, *tokens = line.split()
            ann[int(i)] = tokens
    images, annotations = [], []
    for i, name in enumerate(names):
        w, h = Image.open(IMAGES / name).size
        s, lines, cat = min(MAX_W / w, MAX_H / h), text_lines(name), None
        images.append({"id": i + 1, "file_name": name, "width": w, "height": h})
        for t in ann.get(i, []):
            if t in "ST":
                cat = 2 if t == "S" else 1
                continue
            if "," in t:
                x1, y1, x2, y2 = (float(v) / s for v in t.split(","))
                y1, y2 = y1 - HEADER / s, y2 - HEADER / s
            else:
                q = [lines[int(k)] for k in t.split("+")]
                x1, y1 = min(b[0] for b in q) * w, min(b[1] for b in q) * h
                x2, y2 = max(b[2] for b in q) * w, max(b[3] for b in q) * h
            box = [round(v, 1) for v in (x1, y1, x2 - x1, y2 - y1)]
            annotations.append({"id": len(annotations) + 1, "image_id": i + 1, "category_id": cat, "bbox": box,
                                "area": round(box[2] * box[3], 1), "iscrowd": 0})
    return {"images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "seal"}, {"id": 2, "name": "signature"}]}


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Разметка через выбор строк PP-OCR.\n\n"
            "Подпись почти всегда занимает строку, которую уже нашёл PP-OCRv6. Поэтому вместо рисования\n"
            "рамок разметчик видит страницу с пронумерованными строками и пишет номера.\n\n"
            "  render LIST PREFIX           листы для просмотра: страницы с номерами строк\n"
            "  apply  LIST LABELS OUT.json  текстовая разметка -> COCO\n\n"
            "LIST: имена файлов, по одному в строке. LABELS: одна строка на страницу\n"
            "  <номер страницы в LIST> S <подписи> T <печати>\n"
            "Объект задаётся номером строки (12), объединением строк (12+13) или рамкой x1,y1,x2,y2\n"
            "в пикселях показанной страницы. Страницы без записи считаются пустыми.\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("mode", choices=["render", "apply"])
    ap.add_argument("list")
    ap.add_argument("target", help="render: префикс листов; apply: файл LABELS")
    ap.add_argument("out", nargs="?", help="apply: выходной COCO-файл")
    a = ap.parse_args()
    names = open(a.list, encoding="utf-8").read().split()
    if a.mode == "apply":
        json.dump(parse(names, a.target), open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        return
    for k in range(0, len(names), 2):
        pages = [page(n, k + j) for j, n in enumerate(names[k: k + 2])]
        sheet = Image.new("RGB", (sum(p.width + 8 for p in pages), max(p.height for p in pages)), "white")
        x = 0
        for p in pages:
            sheet.paste(p, (x, 0))
            x += p.width + 8
        sheet.save(f"{a.target}{k // 2:03d}.jpg", quality=88)


if __name__ == "__main__":
    main()
