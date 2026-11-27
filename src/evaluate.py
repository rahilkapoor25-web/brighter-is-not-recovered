"""Box AP for every arm with pycocotools, plus delta-AP and gap closure (GC).

Usage:  python -m src.evaluate --split test
Output: results/tables/<split>_ap.csv
"""
import argparse, contextlib, csv, glob, io, json, os

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from src.common import RESULTS, WORK

LIS_REFERENCE_DARK_BOX_AP = 22.8   # LIS paper, COCO Mask R-CNN on dark sRGB (full 669-image test set)


def load_gt(gt):
    """gt: path or dict -> silent pycocotools COCO object."""
    coco = COCO()
    coco.dataset = json.load(open(gt)) if isinstance(gt, str) else gt
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco


def box_ap(coco_gt, dets, img_ids=None):
    """Return (AP, AP50) in points (0-100). Empty detections give 0.
    img_ids: score only these images (default: all images in the GT)."""
    if not dets:
        return 0.0, 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(dets)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        if img_ids is not None:
            ev.params.imgIds = list(img_ids)
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return 100 * ev.stats[0], 100 * ev.stats[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    args = p.parse_args()

    coco_gt = load_gt(os.path.join(WORK, f"{args.split.split('_first')[0]}_gt.json"))
    det_dir = os.path.join(RESULTS, "detections", args.split)
    img_ids = None
    if "_first" in args.split:   # quick runs: score only the images that were run
        n = int(args.split.split("_first")[1])
        img_ids = sorted(coco_gt.getImgIds())[:n]
    rows = {}
    for f in sorted(glob.glob(os.path.join(det_dir, "*.json"))):
        arm = os.path.splitext(os.path.basename(f))[0]
        rows[arm] = box_ap(coco_gt, json.load(open(f)), img_ids)

    A = rows.get("A", (None,))[0]
    N = rows.get("N", (None,))[0]
    out = []
    print(f"\n{'arm':<12}{'boxAP':>8}{'AP50':>8}{'dAP':>8}{'GC':>8}")
    for arm, (ap, ap50) in rows.items():
        d = ap - A if A is not None else None
        gc = d / (N - A) if (A is not None and N is not None and N != A) else None
        out.append({"arm": arm, "box_AP": round(ap, 2), "AP50": round(ap50, 2),
                    "dAP": None if d is None else round(d, 2),
                    "GC": None if gc is None else round(gc, 3)})
        print(f"{arm:<12}{ap:8.2f}{ap50:8.2f}"
              f"{'' if d is None else f'{d:8.2f}'}{'' if gc is None else f'{gc:8.3f}'}")
    if A is not None and N is not None:
        print(f"\ngap AP(N)-AP(A) = {N - A:.2f} box AP")
    if A is not None and args.split == "test":
        diff = A - LIS_REFERENCE_DARK_BOX_AP
        flag = "CHECK class mapping / annotations / loading" if abs(diff) > 5 else "within 5 points"
        print(f"LIS reference check: our dark AP {A:.2f} vs LIS 22.8 -> diff {diff:+.2f} ({flag})")

    os.makedirs(os.path.join(RESULTS, "tables"), exist_ok=True)
    path = os.path.join(RESULTS, "tables", f"{args.split}_ap.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "box_AP", "AP50", "dAP", "GC"])
        w.writeheader(); w.writerows(out)
    print("saved", path)


if __name__ == "__main__":
    main()
