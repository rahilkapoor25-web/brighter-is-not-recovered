"""All report figures, generated only from committed tables/detections (Section 8 of the proposal).

  fig_gap_closure.png       GC with 95% intervals; reference lines at 0 and 0.25        (O1)
  fig_learned_contrib.png   L(m) with Bonferroni 98.3% intervals and the +-1 AP band     (O2)
  fig_object_counts.png     recovered / lost per 100 objects and dFP per image          (O3)
  fig_by_darkness.png       box AP per exposure ratio (extension: new data slice)
  fig_examples.jpg          dark / Zero-DCE++ / matched gamma / normal with detections  (needs --data_dir)
Usage:  python -m src.figures --data_dir /tmp/LIS
"""
import argparse, csv, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common import RESULTS, WORK, load_config

FIG = os.path.join(RESULTS, "figures")
NAMES = {"A": "Dark", "N": "Normal", "G": "Gamma", "Z": "Zero-DCE++", "S": "SCI", "E": "EnlightenGAN",
         "E1": "Zero-DCE++ +denoise", "M_Z": "Matched γ (Z)", "M_S": "Matched γ (S)", "M_E": "Matched γ (E)"}


def read(name):
    path = os.path.join(RESULTS, "tables", name)
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def f(x):
    return float(x) if x not in (None, "", "None") else np.nan


def gap_closure(rows):
    rows = [r for r in rows if r.get("GC") not in (None, "")]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6, 3.2))
    y = np.arange(len(rows))
    gc = np.array([f(r["GC"]) for r in rows])
    lo = np.array([f(r["GC_lo"]) for r in rows]); hi = np.array([f(r["GC_hi"]) for r in rows])
    ax.errorbar(gc, y, xerr=[gc - lo, hi - gc], fmt="o", color="#1f4e79", capsize=4)
    ax.axvline(0, color="grey", lw=1); ax.axvline(0.25, color="#c0392b", lw=1, ls="--", label="GC = 0.25 (H1)")
    ax.set_yticks(y, [NAMES.get(r["arm"], r["arm"]) for r in rows]); ax.invert_yaxis()
    ax.set_xlabel("Gap closure (fraction of dark→normal box-AP gap recovered)")
    stable = rows[0].get("GC_stable", "True") == "True"
    ax.set_title("Gap closure, 95% paired-bootstrap intervals" + ("" if stable else " (UNSTABLE: gap < 2 AP)"), fontsize=9)
    ax.legend(fontsize=8, loc="lower right"); fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_gap_closure.png"), dpi=200); plt.close(fig)


def learned(rows):
    rows = [r for r in rows if r.get("L") not in (None, "")]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6, 2.6))
    y = np.arange(len(rows))
    L = np.array([f(r["L"]) for r in rows])
    lo = np.array([f(r["L_lo983"]) for r in rows]); hi = np.array([f(r["L_hi983"]) for r in rows])
    ax.axvspan(-1, 1, color="#eeeeee", label="±1.0 AP (practically negligible)")
    ax.errorbar(L, y, xerr=[L - lo, hi - L], fmt="o", color="#1f4e79", capsize=4)
    ax.axvline(0, color="grey", lw=1)
    ax.set_yticks(y, [NAMES.get(r["arm"], r["arm"]) for r in rows]); ax.invert_yaxis()
    ax.set_xlabel("L(m) = AP(enhancer) − AP(brightness-matched gamma)  [box AP]")
    ax.set_title("Learned contribution beyond brightness, Bonferroni 98.3% intervals", fontsize=9)
    ax.legend(fontsize=8, loc="lower right"); fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_learned_contrib.png"), dpi=200); plt.close(fig)


def objects(rows):
    if not rows:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3))
    x = np.arange(len(rows)); names = [NAMES.get(r["arm"], r["arm"]) for r in rows]
    n = np.array([f(r["objects"]) for r in rows])
    a1.bar(x - 0.2, 100 * np.array([f(r["recovered"]) for r in rows]) / n, 0.4, label="recovered", color="#27ae60")
    a1.bar(x + 0.2, 100 * np.array([f(r["lost"]) for r in rows]) / n, 0.4, label="lost", color="#c0392b")
    a1.set_xticks(x, names, rotation=30, ha="right", fontsize=8); a1.set_ylabel("per 100 objects"); a1.legend(fontsize=8)
    a1.set_title("Objects vs dark input", fontsize=9)
    d = np.array([f(r["dFP_per_image"]) for r in rows])
    lo = np.array([f(r["dFP_lo"]) for r in rows]); hi = np.array([f(r["dFP_hi"]) for r in rows])
    a2.bar(x, d, color="#7f8c8d"); a2.errorbar(x, d, yerr=[d - lo, hi - d], fmt="none", color="k", capsize=3)
    a2.axhline(0, color="k", lw=0.8)
    a2.set_xticks(x, names, rotation=30, ha="right", fontsize=8); a2.set_ylabel("Δ unmatched detections / image")
    a2.set_title("Extra unmatched detections (95% CI)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_object_counts.png"), dpi=200); plt.close(fig)


def darkness(rows):
    if not rows:
        return
    arms = [k for k in rows[0] if k not in ("ratio", "images") and not k.startswith("dAP_")]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    x = np.arange(len(rows))
    for a in arms:
        ax.plot(x, [f(r[a]) for r in rows], marker="o", label=NAMES.get(a, a))
    ax.set_xticks(x, [f"{r['ratio']}\n(n={r['images']})" for r in rows], fontsize=8)
    ax.set_xlabel("Exposure ratio normal/dark (darker →)"); ax.set_ylabel("box AP")
    ax.legend(fontsize=7, ncol=2); ax.set_title("Box AP by darkness level (test)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_by_darkness.png"), dpi=200); plt.close(fig)


def examples(data_dir, n=3):
    from src.data import load_rgb
    from src.arms import ArmMaker
    cfg = load_config()
    gt = json.load(open(os.path.join(WORK, "test_gt.json")))
    tau = float(cfg["tuned_on_dev"]["score_threshold_tau"])
    arms = ["A", "Z", "M_Z", "N"]
    dets = {}
    for a in arms:
        p = os.path.join(RESULTS, "detections", "test", f"{a}.json")
        if not os.path.exists(p):
            return
        for d in json.load(open(p)):
            dets.setdefault((a, d["image_id"]), []).append(d)
    rng = np.random.RandomState(cfg["seed"])
    picks = [gt["images"][i] for i in rng.choice(len(gt["images"]), n, replace=False)]
    maker = ArmMaker(cfg)
    fig, axes = plt.subplots(n, 4, figsize=(12, 2.8 * n))
    for r, im in enumerate(picks):
        dark = load_rgb(data_dir, im["dark_path"], im["width"], im["height"])
        normal = load_rgb(data_dir, im["normal_path"], im["width"], im["height"])
        maker.new_image(dark, normal)
        for c, a in enumerate(arms):
            ax = axes[r, c]; ax.imshow(maker.get(a)); ax.axis("off")
            for d in dets.get((a, im["id"]), []):
                if d["score"] >= tau:
                    x, y, w, h = d["bbox"]
                    ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, color="#00ff66", lw=1))
            if r == 0:
                ax.set_title(NAMES[a], fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_examples.jpg"), dpi=150, pil_kwargs={"quality": 85}); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=None)
    args = p.parse_args()
    os.makedirs(FIG, exist_ok=True)
    main = read("test_main_table.csv")
    gap_closure(main)
    learned(main)
    objects(read("test_object_counts.csv"))
    darkness(read("test_by_darkness.csv"))
    if args.data_dir:
        examples(args.data_dir)
    print("[figures] saved to", FIG, ":", sorted(os.listdir(FIG)))
