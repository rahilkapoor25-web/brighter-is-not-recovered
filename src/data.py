"""Load LIS dark/normal pairs and write clean COCO ground-truth files.

Facts used (from the LIS README):
  * RGB_Normal holds odd image numbers, RGB_Dark holds even numbers; a pair is (n, n+1).
  * lis_coco_* annotations use 0-based category ids whose TRUE meaning is
    0 bicycle, 1 car, 2 motorbike, 3 bus, 4 bottle, 5 chair, 6 diningtable, 7 tvmonitor.
    The 'categories' block inside the json has misaligned names, so we ignore it
    and write our own (ids 1..8).
  * Dark and normal images are pixel-aligned, so one set of boxes serves both.

Usage:  python -m src.data --data_dir /tmp/LIS      (writes work/test_gt.json, work/dev_gt.json)
"""
import argparse, glob, json, os, re
import numpy as np
from PIL import Image

from src.common import WORK, load_config, set_seed, ensure_dirs

CLASSES = ["bicycle", "car", "motorcycle", "bus", "bottle", "chair", "dining table", "tv"]
# torchvision COCO label id for each class above (same order)
COCO_LABELS = [2, 3, 4, 6, 44, 62, 67, 72]
COCO_TO_OURS = {c: i + 1 for i, c in enumerate(COCO_LABELS)}   # our category ids are 1..8


def file_number(path):
    m = re.search(r"(\d+)\.\w+$", path)
    if not m:
        raise ValueError(f"no image number in {path}")
    return int(m.group(1))


def index_folder(folder):
    """Map image number -> file path for every image in a folder."""
    idx = {}
    for f in glob.glob(os.path.join(folder, "*")):
        try:
            idx[file_number(f)] = f
        except ValueError:
            pass
    return idx


def build_gt(data_dir, ann_rel, dark_rel, normal_rel, out_path, limit=None, seed=0):
    ann = json.load(open(os.path.join(data_dir, ann_rel)))
    dark_idx = index_folder(os.path.join(data_dir, dark_rel))
    norm_idx = index_folder(os.path.join(data_dir, normal_rel))

    cat_ids = {a["category_id"] for a in ann["annotations"]}
    if not cat_ids <= set(range(8)):
        raise ValueError(f"expected 0-based category ids 0..7, got {sorted(cat_ids)}")

    images = sorted(ann["images"], key=lambda im: im["id"])
    if limit and limit < len(images):
        rng = np.random.RandomState(seed)
        keep = sorted(rng.choice(len(images), limit, replace=False))
        images = [images[i] for i in keep]

    new_images, id_map, missing = [], {}, 0
    for im in images:
        n = file_number(im["file_name"])
        dark_n, norm_n = (n, n - 1) if n % 2 == 0 else (n + 1, n)
        if dark_n not in dark_idx or norm_n not in norm_idx:
            missing += 1
            continue
        new_id = len(new_images) + 1
        id_map[im["id"]] = new_id
        new_images.append({
            "id": new_id, "width": im["width"], "height": im["height"],
            "file_name": f"pair_{norm_n}_{dark_n}",
            "dark_path": os.path.relpath(dark_idx[dark_n], data_dir),
            "normal_path": os.path.relpath(norm_idx[norm_n], data_dir),
        })

    new_anns = []
    for a in ann["annotations"]:
        if a["image_id"] not in id_map:
            continue
        x, y, w, h = a["bbox"]
        new_anns.append({
            "id": len(new_anns) + 1, "image_id": id_map[a["image_id"]],
            "category_id": a["category_id"] + 1, "bbox": [x, y, w, h],
            "area": a.get("area", w * h), "iscrowd": a.get("iscrowd", 0),
        })

    # report anything that can stop ground truth from scoring a perfect AP against itself
    per_img = {}
    for a in new_anns:
        per_img[a["image_id"]] = per_img.get(a["image_id"], 0) + 1
    degenerate = sum(1 for a in new_anns if a["bbox"][2] <= 1 or a["bbox"][3] <= 1)
    crowd = sum(1 for a in new_anns if a["iscrowd"])
    print(f"[data]   boxes with width or height <= 1 px: {degenerate}; iscrowd boxes: {crowd}; "
          f"max boxes in one image: {max(per_img.values()) if per_img else 0}")

    gt = {"images": new_images, "annotations": new_anns,
          "categories": [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]}
    json.dump(gt, open(out_path, "w"))
    print(f"[data] {ann_rel}: {len(new_images)} pairs, {len(new_anns)} boxes, "
          f"{missing} skipped (image file missing) -> {out_path}")
    return gt


def load_rgb(data_dir, rel_path, width, height):
    """Load an image as uint8 RGB at the annotation resolution (width x height)."""
    im = Image.open(os.path.join(data_dir, rel_path)).convert("RGB")
    if im.size != (width, height):
        im = im.resize((width, height), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data/LIS")
    args = p.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    ensure_dirs()
    d = cfg["data"]
    build_gt(args.data_dir, d["test_ann"], d["dark_dir"], d["normal_dir"],
             os.path.join(WORK, "test_gt.json"))
    build_gt(args.data_dir, d["dev_ann"], d["dark_dir"], d["normal_dir"],
             os.path.join(WORK, "dev_gt.json"), limit=d["dev_size"], seed=cfg["seed"])
