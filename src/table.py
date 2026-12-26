import json

from common import CLASSES, ROOT

SPLITS = [("val", "Валидация, 41 страница"), ("test_random", "Тест, 80 случайных страниц"),
          ("test_seal", "Тест, 20 страниц с печатями")]


def main():
    cfg = json.load(open(ROOT / "configs" / "figures.json", encoding="utf-8"))
    M = [(t, json.load(open(ROOT / "results" / "metrics" / f"{n}.json"))) for n, t in cfg["comparison"]]
    out = ["# Метрики", "", "Пороги уверенности для P, R и F1 выбраны на валидации отдельно для каждой модели и класса. "
           "В скобках 95 % доверительный интервал AP50, бутстрэп по архивным делам.", ""]
    for s, title in SPLITS:
        out += [f"## {title}", "", "| Модель | Класс | AP50 | AP50-95 | P | R | F1 |", "|---|---|---|---|---|---|---|"]
        for t, m in M:
            for c in CLASSES:
                r = m[s][c]
                ci = "" if s == "val" else " ({:.2f}–{:.2f})".format(*r["AP50_CI95"])
                out.append(f"| {t} | {'печать' if c == 'seal' else 'подпись'} | {r['AP50']:.3f}{ci} | {r['AP50-95']:.3f} | "
                           f"{r['P']:.3f} | {r['R']:.3f} | {r['F1']:.3f} |")
        out.append("")
    (ROOT / "results" / "metrics.md").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
