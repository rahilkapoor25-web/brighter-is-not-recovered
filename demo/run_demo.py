"""OFFLINE viva demo: dark image -> (enhancement) -> frozen Mask R-CNN -> boxes.

Runs with NO network access: Python's socket layer is blocked before anything is imported,
so any attempted download would fail loudly instead of silently working. All weights and
images come from demo/assets/ (created once by setup_demo.py) and are checksum-verified.

Usage (from the repo root):
  python demo/run_demo.py                      # sample 1, arms A G Z S E N, shows a window
  python demo/run_demo.py --sample 2           # samples 1-3 (the images in fig_examples.jpg)
  python demo/run_demo.py --arms A Z M_Z N     # any of: A G Z S E M_Z M_S M_E N
  python demo/run_demo.py --image my_dark.jpg  # your own dark photo (no normal / ground truth)
  python demo/run_demo.py --no-show            # just save demo/output/<name>.png
"""
import argparse, hashlib, json, os, socket, sys, time


def block_network():
    def refuse(*a, **k):
        raise RuntimeError("network access attempted during the offline demo")
    socket.socket.connect = refuse
    socket.socket.connect_ex = refuse
    socket.create_connection = refuse
    socket.getaddrinfo = refuse
    os.environ["HF_HUB_OFFLINE"] = "1"


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "demo", "assets")
NAMES = {"A": "Dark (A)", "N": "Normal (N)", "G": "Global gamma", "Z": "Zero-DCE++", "S": "SCI",
         "E": "EnlightenGAN", "M_Z": "Matched gamma (Z)", "M_S": "Matched gamma (S)", "M_E": "Matched gamma (E)"}


def verify_assets():
    mpath = os.path.join(ASSETS, "manifest.json")
    if not os.path.exists(mpath):
        sys.exit("demo/assets is missing: run  python demo/setup_demo.py  once with internet.")
    manifest = json.load(open(mpath))
    for rel, sha in manifest["sha256"].items():
        p = os.path.join(ASSETS, rel)
        if not os.path.exists(p):
            sys.exit(f"missing {rel}: rerun python demo/setup_demo.py")
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != sha:
            sys.exit(f"checksum mismatch for {rel}: delete demo/assets and rerun setup")
    print(f"[demo] {len(manifest['sha256'])} asset files verified (SHA-256), network blocked")
    return manifest


def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx)); ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    return inter / (aw * ah + bw * bh - inter + 1e-12)


def count_found(dets, gt):
    """Objects matched by a same-class detection with IoU >= 0.5 (greedy by score), as in src/objects.py."""
    used, found = set(), 0
    for d in sorted(dets, key=lambda d: -d["score"]):
        best, bj = 0.5, None
        for j, g in enumerate(gt):
            if j not in used and g["class"] == d["class"] and iou(d["bbox"], g["bbox"]) >= best:
                best, bj = iou(d["bbox"], g["bbox"]), j
        if bj is not None:
            used.add(bj); found += 1
    return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sample", type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--image", default=None, help="path to your own dark image instead of a sample")
    p.add_argument("--arms", nargs="+", default=["A", "G", "Z", "S", "E", "N"])
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--allow-network", action="store_true", help="debug only; the viva demo should not need it")
    args = p.parse_args()

    if not args.allow_network:
        block_network()
    manifest = verify_assets()

    sys.path.insert(0, ROOT)
    import numpy as np
    import torch
    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from src.common import load_config
    from src.data import CLASSES, load_rgb
    from src.detector import build_detector, detect
    from src.enhancers import Enhancer
    from src.arms import ArmMaker, mean_luma

    cfg = load_config()
    tau = float(cfg["tuned_on_dev"]["score_threshold_tau"])
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    if args.image:
        im = Image.open(args.image).convert("RGB")
        w, h = im.size
        dark, normal, gt, name = np.asarray(im, dtype=np.uint8), None, None, os.path.splitext(os.path.basename(args.image))[0]
        arms = [a for a in args.arms if a != "N"]
    else:
        s = json.load(open(os.path.join(ASSETS, "samples.json")))[args.sample - 1]
        w, h = s["width"], s["height"]
        dark = load_rgb(ASSETS, s["dark"], w, h)
        normal = load_rgb(ASSETS, s["normal"], w, h)
        gt, name, arms = s["gt"], s["name"], args.arms
        print(f"[demo] {name}: LIS pair {s['lis_pair']}, {len(gt)} labelled objects, {w}x{h}")

    t0 = time.time()
    model, device = build_detector(device, weights_path=os.path.join(ASSETS, manifest["detector"]))
    maker = ArmMaker(cfg, device)
    sci_w = cfg["tuned_on_dev"]["sci_weight"]
    needed = {a.replace("M_", "") for a in arms}
    if "Z" in needed: maker.enh["Z"] = Enhancer("Z", device, weight_file=os.path.join(ASSETS, manifest["zdce"]))
    if "S" in needed: maker.enh["S"] = Enhancer("S", device, sci_weight=sci_w, weight_file=os.path.join(ASSETS, manifest[f"sci_{sci_w}"]))
    if "E" in needed: maker.enh["E"] = Enhancer("E", device, weight_file=os.path.join(ASSETS, manifest["egan"]))
    maker.new_image(dark, normal)
    print(f"[demo] models loaded in {time.time() - t0:.1f}s on {device}; score threshold tau={tau} (chosen on dev)")

    cols = min(3, len(arms)); rows = (len(arms) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.3 * rows), squeeze=False)
    for i, a in enumerate(arms):
        t = time.time()
        x = maker.get(a)
        dets = [dict(d, **{"class": CLASSES[d["category_id"] - 1]}) for d in detect(model, device, x, 0) if d["score"] >= tau]
        title = f"{NAMES[a]} | luma {mean_luma(x):.3f} | {len(dets)} boxes"
        line = f"  {NAMES[a]:<18} mean luma {mean_luma(x):.3f}  boxes {len(dets):2d}"
        if gt is not None:
            found = count_found(dets, gt)
            title += f" | found {found}/{len(gt)}"
            line += f"  objects found {found}/{len(gt)}"
        print(line + f"  ({time.time() - t:.1f}s)")
        ax = axes[i // cols][i % cols]
        ax.imshow(x); ax.set_title(title, fontsize=10); ax.axis("off")
        for d in dets:
            bx, by, bw, bh = d["bbox"]
            ax.add_patch(plt.Rectangle((bx, by), bw, bh, fill=False, color="#00ff66", lw=1.6))
            ax.text(bx, by - 4, f"{d['class']} {d['score']:.2f}", color="#00ff66", fontsize=7)
    for j in range(len(arms), rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle(f"Frozen Mask R-CNN on {name} (boxes with score >= {tau})", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.join(ROOT, "demo", "output"), exist_ok=True)
    out = os.path.join(ROOT, "demo", "output", f"{name}.png")
    fig.savefig(out, dpi=110)
    print(f"[demo] saved {os.path.relpath(out, ROOT)}  (total {time.time() - t0:.1f}s)")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
