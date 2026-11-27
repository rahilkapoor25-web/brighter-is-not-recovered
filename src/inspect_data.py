"""Step 1: look at the downloaded LIS data before writing any experiment code.

Prints annotation files, image counts, category ids, image sizes, and checks
that every annotated image has both a dark and a normal file.
Usage:  python -m src.inspect_data --data_dir /tmp/LIS
"""
import argparse, collections, glob, json, os, re
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default="data/LIS")
args = p.parse_args()
D = args.data_dir


def num_of(path):
    m = re.search(r"(\d+)\.\w+$", path)
    return int(m.group(1)) if m else None


def index_folder(folder):
    idx = {}
    for f in glob.glob(os.path.join(D, folder, "JPEGImages", "*")):
        n = num_of(f)
        if n is not None:
            idx[n] = f
    return idx


print("== top level:", sorted(os.listdir(D)))
dark = index_folder("RGB_Dark")
normal = index_folder("RGB_Normal")
print(f"== RGB_Dark images: {len(dark)}   RGB_Normal images: {len(normal)}")
for name, idx in [("dark", dark), ("normal", normal)]:
    nums = sorted(idx)
    exts = collections.Counter(os.path.splitext(f)[1] for f in idx.values())
    odd = sum(n % 2 for n in nums)
    print(f"   {name}: ids {nums[:3]}..{nums[-3:]}  odd={odd} even={len(nums)-odd}  ext={dict(exts)}")
    for n in nums[:3]:
        im = Image.open(idx[n])
        exif = im.getexif().get(274) if hasattr(im, "getexif") else None
        print(f"     sample {os.path.basename(idx[n])}: size={im.size} mode={im.mode} exif_orientation={exif}")

print("\n== annotation files:")
for f in sorted(glob.glob(os.path.join(D, "annotations", "*.json"))):
    try:
        a = json.load(open(f))
    except Exception as e:
        print(f"   {os.path.basename(f)}: could not read ({e})")
        continue
    imgs, anns = a.get("images", []), a.get("annotations", [])
    cats = collections.Counter(x["category_id"] for x in anns)
    sizes = collections.Counter((i.get("width"), i.get("height")) for i in imgs)
    nums = [num_of(i["file_name"]) for i in imgs]
    has_dark = sum((n if n % 2 == 0 else n + 1) in dark for n in nums if n is not None)
    has_norm = sum((n if n % 2 == 1 else n - 1) in normal for n in nums if n is not None)
    print(f"   {os.path.basename(f)}: {len(imgs)} images, {len(anns)} boxes")
    print(f"      category ids: {dict(sorted(cats.items()))}")
    print(f"      categories block: {[(c['id'], c['name']) for c in a.get('categories', [])]}")
    print(f"      sizes: {dict(sizes.most_common(3))}   first files: {[i['file_name'] for i in imgs[:2]]}")
    print(f"      pairs found -> dark: {has_dark}/{len(imgs)}  normal: {has_norm}/{len(imgs)}")
    if anns:
        print(f"      sample ann keys: {sorted(anns[0].keys())}")
