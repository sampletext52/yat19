import collections
import csv
import random

from common import ANN, IMAGES, fond, unit

RATIO = {"train": 0.7, "val": 0.1, "test": 0.2}


def main():
    rng = random.Random(19)
    by_fond = collections.defaultdict(lambda: collections.defaultdict(list))
    for p in sorted(IMAGES.glob("*.jpg")):
        by_fond[fond(p.name)][unit(p.name)].append(p.name)
    rows = []
    for f in sorted(by_fond):
        units = sorted(by_fond[f])
        rng.shuffle(units)
        total = sum(len(v) for v in by_fond[f].values())
        got = dict.fromkeys(RATIO, 0)
        for u in units:
            s = max(RATIO, key=lambda k: RATIO[k] - got[k] / total)
            got[s] += len(by_fond[f][u])
            rows += [(n, f, u, s) for n in by_fond[f][u]]
    ANN.mkdir(exist_ok=True)
    with open(ANN / "splits.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "fond", "unit", "split"])
        w.writerows(sorted(rows))
    print(collections.Counter(r[3] for r in rows))
    print({s: len({r[2] for r in rows if r[3] == s}) for s in RATIO})


if __name__ == "__main__":
    main()
