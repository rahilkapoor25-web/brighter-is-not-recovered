"""Extension (new data slice): results split by how dark the image is.

LIS ships annotation subsets by exposure ratio between the normal and dark shot
(lis_coco_png_{10x,20x,30x,40x,50x,100x}_test+1.json); 100x is the darkest.
We score the SAME test detections on each subset, so no extra inference is needed.

Usage:  python -m src.slices --data_dir /tmp/LIS --arms A N G Z S E E1
Output: results/tables/test_by_darkness.csv
"""
import argparse, csv, json, os
import numpy as np

from src.common import RESULTS, WORK, load_config
from src.data import file_number
from src.evaluate import load_gt, box_ap
from src.bootstrap import FastAP, interval

RATIOS = ["10x", "20x", "30x", "40x", "50x", "100x"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data/LIS")
    p.add_argument("--arms", nargs="+", required=True)
    args = p.parse_args()
    cfg = load_config()

    gt = json.load(open(os.path.join(WORK, "test_gt.json")))
    by_dark = {file_number(im["dark_path"]): im["id"] for im in gt["images"]}
    coco = load_gt(gt)
    fast = {a: FastAP(coco, json.load(open(os.path.join(RESULTS, "detections", "test", f"{a}.json"))))
            for a in args.arms}
    rows = []
    for r in RATIOS:
        f = os.path.join(args.data_dir, "annotations", f"lis_coco_png_{r}_test+1.json")
        if not os.path.exists(f):
            print("[slices] missing", f); continue
        nums = [file_number(im["file_name"]) for im in json.load(open(f))["images"]]
        ids = sorted(by_dark[n if n % 2 == 0 else n + 1] for n in nums
                     if (n if n % 2 == 0 else n + 1) in by_dark)
        rng = np.random.RandomState(cfg["seed"])
        draws = [rng.choice(ids, len(ids), replace=True) for _ in range(cfg["bootstrap_B"])]
        row = {"ratio": r, "images": len(ids)}
        apA = fast["A"].ap(ids)[0] if "A" in fast else None
        sampA = np.array([fast["A"].ap(d)[0] for d in draws]) if "A" in fast else None
        for a in args.arms:
            ap = fast[a].ap(ids)[0]
            row[a] = round(ap, 2)
            if a != "A" and apA is not None:
                d = np.array([fast[a].ap(dr)[0] for dr in draws]) - sampA
                lo, hi = interval(d, 0.95)
                row[f"dAP_{a}"] = f"{ap - apA:+.2f} [{lo:+.2f}, {hi:+.2f}]"
        rows.append(row)
        print(row)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    path = os.path.join(RESULTS, "tables", "test_by_darkness.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("[slices] saved", path)


if __name__ == "__main__":
    main()
