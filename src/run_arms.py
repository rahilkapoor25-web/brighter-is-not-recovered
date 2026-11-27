"""Run the frozen detector on every arm and save the detections.

Usage:  python -m src.run_arms --data_dir /tmp/LIS --split test --arms A N
Output: results/detections/<split>/<arm>.json   (COCO detection format)
        results/logs/<split>_<arm>_inputs.csv  (per-image mean luma, gamma if any)
"""
import argparse, csv, json, os, time

from src.common import RESULTS, WORK, load_config, set_seed, ensure_dirs
from src.data import load_rgb
from src.detector import build_detector, detect
from src.arms import ArmMaker, mean_luma


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data/LIS")
    p.add_argument("--split", default="test", choices=["test", "dev"])
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--limit", type=int, default=None, help="first N images only (quick checks)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    ensure_dirs()
    gt = json.load(open(os.path.join(WORK, f"{args.split}_gt.json")))
    images = gt["images"][: args.limit] if args.limit else gt["images"]

    out_dir = os.path.join(RESULTS, "detections", args.split + (f"_first{args.limit}" if args.limit else ""))
    os.makedirs(out_dir, exist_ok=True)
    arms = [a for a in args.arms
            if args.overwrite or not os.path.exists(os.path.join(out_dir, f"{a}.json"))]
    if not arms:
        print("[run_arms] all requested arms already done:", args.arms)
        return

    model, device = build_detector()
    maker = ArmMaker(cfg, device)
    dets = {a: [] for a in arms}
    logs = {a: [] for a in arms}
    t0 = time.time()
    for k, im in enumerate(images):
        dark = load_rgb(args.data_dir, im["dark_path"], im["width"], im["height"])
        normal = load_rgb(args.data_dir, im["normal_path"], im["width"], im["height"])
        maker.new_image(dark, normal)
        for a in arms:
            x = maker.get(a)
            dets[a] += detect(model, device, x, im["id"])
            row = {"image_id": im["id"], "mean_luma": round(mean_luma(x), 6)}
            if a in maker.gamma_log:   # matched-gamma arms: record gamma and whether the match was reachable
                g, reached = maker.gamma_log[a]
                row.update(gamma=round(g, 6), match_reached=reached)
            logs[a].append(row)
        if (k + 1) % 100 == 0:
            print(f"[run_arms] {k+1}/{len(images)} images, {time.time()-t0:.0f}s")

    for a in arms:
        json.dump(dets[a], open(os.path.join(out_dir, f"{a}.json"), "w"))
        with open(os.path.join(RESULTS, "logs", f"{os.path.basename(out_dir)}_{a}_inputs.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(logs[a][0].keys()))
            w.writeheader(); w.writerows(logs[a])
        print(f"[run_arms] {args.split} arm {a}: {len(dets[a])} detections saved")
    print(f"[run_arms] done in {time.time()-t0:.0f}s on {device}")


if __name__ == "__main__":
    main()
