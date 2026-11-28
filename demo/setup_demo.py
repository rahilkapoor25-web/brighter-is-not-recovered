"""ONE-TIME setup for the offline viva demo (needs internet once; ~250 MB).

Downloads into demo/assets/:
  * Mask R-CNN R50-FPN COCO_V1 weights (the exact torchvision file used in the experiments)
  * Zero-DCE++, SCI (easy/medium/difficult) and EnlightenGAN-ONNX weights at the pinned commits
  * 3 LIS test pairs (dark JPG + normal PNG) and their ground-truth boxes -- the same 3 images as
    results/figures/fig_examples.jpg (picked with the project seed)
Every file is checked by SHA-256 and listed in demo/assets/manifest.json.
After this, run_demo.py never touches the network.

Usage (from the repo root):  python demo/setup_demo.py
"""
import hashlib, json, os, shutil, sys, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.enhancers import REPOS, WEIGHTS          # pinned commits + SHA-256 (single source of truth)
from src.data import CLASSES, file_number
from src.common import load_config

ASSETS = os.path.join(ROOT, "demo", "assets")
MASKRCNN_URL = "https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth"
MASKRCNN_FILE = "maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth"   # torchvision names files by SHA-256 prefix
RAW = "https://raw.githubusercontent.com/{repo}/{commit}/{path}"
ENHANCER_FILES = {   # key in WEIGHTS -> (repo key, path inside repo)
    "zdce": ("zdce", "Zero-DCE%2B%2B/snapshots_Zero_DCE%2B%2B/Epoch99.pth"),
    "sci_easy": ("sci", "CVPR/weights/easy.pt"),
    "sci_medium": ("sci", "CVPR/weights/medium.pt"),
    "sci_difficult": ("sci", "CVPR/weights/difficult.pt"),
    "egan": ("egan", "enlighten_inference/enlighten.onnx"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest):
    if os.path.exists(dest):
        print(f"  exists  {os.path.relpath(dest, ROOT)}")
        return
    print(f"  get     {url}")
    tmp = dest + ".part"
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    os.replace(tmp, dest)


def main():
    os.makedirs(os.path.join(ASSETS, "samples"), exist_ok=True)
    manifest = {}

    print("[1/3] detector weights")
    det = os.path.join(ASSETS, MASKRCNN_FILE)
    download(MASKRCNN_URL, det)
    if not sha256(det).startswith("bf2d0c1e"):
        sys.exit("Mask R-CNN weights failed the checksum; delete the file and rerun.")
    manifest["detector"] = MASKRCNN_FILE

    print("[2/3] enhancer weights (pinned commits)")
    for key, (repo_key, path) in ENHANCER_FILES.items():
        repo_url, commit = REPOS[repo_key]
        repo = repo_url.replace("https://github.com/", "").replace(".git", "")
        name = os.path.basename(path).replace("%2B", "+")
        dest = os.path.join(ASSETS, f"{key}_{name}")
        download(RAW.format(repo=repo, commit=commit, path=path), dest)
        if sha256(dest) != WEIGHTS[key][1]:
            sys.exit(f"{dest} failed the checksum; delete it and rerun.")
        manifest[key] = os.path.basename(dest)

    print("[3/3] 3 LIS test pairs (CC BY 4.0) + ground truth")
    from huggingface_hub import hf_hub_download
    cache = os.path.join(ASSETS, "_hf")
    ann_path = hf_hub_download("Linwei-Chen/LIS", "annotations/lis_coco_png_test+1.json",
                               repo_type="dataset", local_dir=cache)
    ann = json.load(open(ann_path))
    images = sorted(ann["images"], key=lambda im: im["id"])
    import numpy as np
    picks = np.random.RandomState(load_config()["seed"]).choice(len(images), 3, replace=False)
    samples = []
    for k, idx in enumerate(picks, 1):
        im = images[int(idx)]
        n = file_number(im["file_name"])
        dark_n, norm_n = (n, n - 1) if n % 2 == 0 else (n + 1, n)
        files = {}
        for kind, folder, num, ext in [("dark", "RGB_Dark", dark_n, "JPG"), ("normal", "RGB_Normal", norm_n, "png")]:
            src = hf_hub_download("Linwei-Chen/LIS", f"{folder}/JPEGImages/{num}.{ext}", repo_type="dataset", local_dir=cache)
            dst = os.path.join(ASSETS, "samples", f"sample{k}_{kind}.{ext.lower()}")
            shutil.copyfile(src, dst)
            files[kind] = os.path.relpath(dst, ASSETS)
        boxes = [{"bbox": a["bbox"], "class": CLASSES[a["category_id"]]}
                 for a in ann["annotations"] if a["image_id"] == im["id"]]
        samples.append({"name": f"sample{k}", "lis_pair": [norm_n, dark_n], "width": im["width"],
                        "height": im["height"], **files, "gt": boxes})
        print(f"  sample{k}: LIS pair {norm_n}/{dark_n}, {len(boxes)} labelled objects")
    json.dump(samples, open(os.path.join(ASSETS, "samples.json"), "w"), indent=1)
    shutil.rmtree(cache, ignore_errors=True)

    for root, _, fs in os.walk(ASSETS):
        for f in fs:
            if f != "manifest.json":
                p = os.path.join(root, f)
                manifest.setdefault("sha256", {})[os.path.relpath(p, ASSETS).replace(os.sep, "/")] = sha256(p)
    json.dump(manifest, open(os.path.join(ASSETS, "manifest.json"), "w"), indent=1)
    total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(ASSETS) for f in fs) / 1e6
    print(f"Done: {len(manifest['sha256'])} files, {total:.0f} MB in demo/assets. You can now go offline.")


if __name__ == "__main__":
    main()
