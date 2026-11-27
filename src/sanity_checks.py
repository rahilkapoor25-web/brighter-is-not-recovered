"""Sanity checks from Section 6.6 of the proposal, run on dev images before any result is trusted.

1. Evaluation: ground truth submitted as detections must give box AP = 100.
2. Identity enhancer and gamma=1 must reproduce arm A exactly (pixels and detections).
3. Lossless storage: an arm image saved as PNG and reloaded must be pixel-identical.
4. Shuffling which image the detections belong to must drive AP close to zero.
(The bootstrap checks are added with the bootstrap code.)

Usage:  python -m src.sanity_checks --data_dir /tmp/LIS --n 50
Output: results/logs/sanity_checks.txt
"""
import argparse, json, os, tempfile
import numpy as np
from PIL import Image

from src.common import RESULTS, WORK, load_config, set_seed, ensure_dirs
from src.data import load_rgb
from src.detector import build_detector, detect
from src.arms import apply_gamma, make_input
from src.evaluate import load_gt, box_ap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data/LIS")
    p.add_argument("--n", type=int, default=50)
    args = p.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    ensure_dirs()

    gt = json.load(open(os.path.join(WORK, "dev_gt.json")))
    images = gt["images"][: args.n]
    ids = [im["id"] for im in images]
    coco = load_gt(gt)
    lines, ok_all = [], True

    def report(name, ok, detail):
        nonlocal ok_all
        ok_all &= ok
        line = f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}"
        print(line); lines.append(line)

    # 1. GT as detections -> AP 100. COCO evaluation keeps at most 100 detections per image,
    #    so images with more than 100 boxes cannot reach 100; the check uses the other images
    #    and reports the capped value too.
    n_boxes = {}
    for a in gt["annotations"]:
        n_boxes[a["image_id"]] = n_boxes.get(a["image_id"], 0) + 1
    gt_dets = [{"image_id": a["image_id"], "category_id": a["category_id"],
                "bbox": a["bbox"], "score": 1.0} for a in gt["annotations"] if a["image_id"] in ids]
    ap_all, _ = box_ap(coco, gt_dets, ids)
    ok_ids = [i for i in ids if n_boxes.get(i, 0) <= 100 and
              all(a["bbox"][2] > 1 and a["bbox"][3] > 1 for a in gt["annotations"] if a["image_id"] == i)]
    ap, _ = box_ap(coco, [d for d in gt_dets if d["image_id"] in ok_ids], ok_ids)
    report("GT-as-detections gives AP 100", abs(ap - 100) < 1e-6,
           f"AP = {ap:.4f} on {len(ok_ids)} images with <=100 boxes and no <=1px box "
           f"(all {len(ids)} images: {ap_all:.4f}; COCO caps detections at 100 per image)")

    model, device = build_detector()
    dets_A, dets_I, dets_G1 = [], [], []
    pixels_ok, png_ok = True, True
    for k, im in enumerate(images):
        dark = load_rgb(args.data_dir, im["dark_path"], im["width"], im["height"])
        normal = load_rgb(args.data_dir, im["normal_path"], im["width"], im["height"])
        x_i, x_g1 = make_input("I", dark, normal, cfg), apply_gamma(dark, 1.0)
        pixels_ok &= np.array_equal(x_i, dark) and np.array_equal(x_g1, dark)
        dets_A += detect(model, device, dark, im["id"])
        dets_I += detect(model, device, x_i, im["id"])
        dets_G1 += detect(model, device, x_g1, im["id"])
        if k < 5:   # 3. PNG round trip on a few images (a non-trivial arm: gamma 0.5)
            x = apply_gamma(dark, 0.5)
            with tempfile.NamedTemporaryFile(suffix=".png") as f:
                Image.fromarray(x).save(f.name)
                png_ok &= np.array_equal(np.asarray(Image.open(f.name).convert("RGB")), x)

    report("identity and gamma=1 give pixel-identical inputs", pixels_ok, f"{len(images)} images")
    ap_A, _ = box_ap(coco, dets_A, ids)
    ap_I, _ = box_ap(coco, dets_I, ids)
    ap_G1, _ = box_ap(coco, dets_G1, ids)
    report("identity and gamma=1 reproduce arm A", ap_A == ap_I == ap_G1,
           f"AP A={ap_A:.4f} I={ap_I:.4f} gamma1={ap_G1:.4f}")
    report("PNG save/reload is lossless", png_ok, "5 images")

    # 4. shuffle image ids of the detections
    rng = np.random.RandomState(cfg["seed"])
    perm = dict(zip(ids, rng.permutation(ids)))
    shuffled = [dict(d, image_id=int(perm[d["image_id"]])) for d in dets_A]
    ap_s, _ = box_ap(coco, shuffled, ids)
    report("shuffled detections drive AP near zero", ap_s < 0.2 * max(ap_A, 1e-9) or ap_s < 1.0,
           f"AP shuffled={ap_s:.2f} vs real={ap_A:.2f}")

    lines.append("ALL PASS" if ok_all else "SOME CHECKS FAILED")
    with open(os.path.join(RESULTS, "logs", "sanity_checks.txt"), "w") as f:
        f.write(f"seed={cfg['seed']} n_images={len(images)} device={device}\n" + "\n".join(lines) + "\n")
    print(lines[-1])


if __name__ == "__main__":
    main()
