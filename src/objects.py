"""Object-level error counts (Section 6.3 of the proposal).

A detection matches a ground-truth object if same class and IoU >= 0.5; matching is greedy
by confidence and each object is matched at most once. Only detections with score >= tau
count; tau is chosen ON DEV as the value that maximises F1 on dark images (arm A).

Compared with the dark original (arm A), for each arm:
  recovered  object missed in A but matched in the arm
  lost       object matched in A but missed in the arm
  dFP        unmatched detections (score >= tau) in the arm minus those in A
             (an unmatched detection may be an invented object, a wrong class,
              a loose box with IoU < 0.5, or a duplicate)

Usage:  python -m src.objects choose_tau            -> prints tau (put it in configs/settings.yaml)
        python -m src.objects counts --arms Z S E G -> results/tables/test_object_counts.csv
"""
import argparse, csv, json, os
from collections import defaultdict
import numpy as np

from src.common import RESULTS, WORK, load_config, set_seed


def iou(box, boxes):
    x, y, w, h = box
    bx, by, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    iw = np.clip(np.minimum(x + w, bx + bw) - np.maximum(x, bx), 0, None)
    ih = np.clip(np.minimum(y + h, by + bh) - np.maximum(y, by), 0, None)
    inter = iw * ih
    return inter / (w * h + bw * bh - inter + 1e-12)


def match_image(gts, dets, tau):
    """Return (set of matched GT ids, number of unmatched detections) for one image."""
    dets = sorted([d for d in dets if d["score"] >= tau], key=lambda d: -d["score"])
    matched, fp = set(), 0
    for d in dets:
        cand = [g for g in gts if g["category_id"] == d["category_id"] and g["id"] not in matched]
        if cand:
            ious = iou(d["bbox"], np.array([g["bbox"] for g in cand], dtype=float))
            j = int(np.argmax(ious))
            if ious[j] >= 0.5:
                matched.add(cand[j]["id"]); continue
        fp += 1
    return matched, fp


def load(split, arm):
    gt = json.load(open(os.path.join(WORK, f"{split}_gt.json")))
    gts = defaultdict(list)
    for a in gt["annotations"]:
        gts[a["image_id"]].append(a)
    dets = defaultdict(list)
    for d in json.load(open(os.path.join(RESULTS, "detections", split, f"{arm}.json"))):
        dets[d["image_id"]].append(d)
    return [im["id"] for im in gt["images"]], gts, dets


def choose_tau(split="dev"):
    ids, gts, dets = load(split, "A")
    n_gt = sum(len(gts[i]) for i in ids)
    best = None
    rows = []
    for tau in np.round(np.arange(0.05, 0.96, 0.05), 2):
        tp = fp = 0
        for i in ids:
            m, f = match_image(gts[i], dets[i], tau)
            tp += len(m); fp += f
        prec = tp / max(tp + fp, 1); rec = tp / max(n_gt, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        rows.append({"tau": float(tau), "precision": round(prec, 4), "recall": round(rec, 4), "F1": round(f1, 4)})
        if best is None or f1 > best[1]:
            best = (float(tau), f1)
    with open(os.path.join(RESULTS, "tables", "dev_tau_selection.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[objects] tau chosen on {split} (max F1 on dark): {best[0]} (F1 {best[1]:.4f})")
    return best[0]


def counts(arms, split="test"):
    cfg = load_config()
    set_seed(cfg["seed"])
    tau = float(cfg["tuned_on_dev"]["score_threshold_tau"])
    ids, gts, dets_A = load(split, "A")
    base = {i: match_image(gts[i], dets_A[i], tau) for i in ids}
    n_obj = np.array([len(gts[i]) for i in ids])
    rng = np.random.RandomState(cfg["seed"])
    draws = [rng.randint(0, len(ids), len(ids)) for _ in range(cfg["bootstrap_B"])]
    out = []
    for arm in arms:
        _, _, dets = load(split, arm)
        rec, lost, dfp = [], [], []
        for i in ids:
            m, f = match_image(gts[i], dets[i], tau)
            mA, fA = base[i]
            rec.append(len(m - mA)); lost.append(len(mA - m)); dfp.append(f - fA)
        rec, lost, dfp = map(np.array, (rec, lost, dfp))
        net = lambda s: (rec[s].sum() - lost[s].sum()) / n_obj[s].sum()
        allx = np.arange(len(ids))
        net_b = np.array([net(s) for s in draws]); dfp_b = np.array([dfp[s].mean() for s in draws])
        out.append({"arm": arm, "tau": tau, "objects": int(n_obj.sum()),
                    "recovered": int(rec.sum()), "lost": int(lost.sum()),
                    "net_recovery_rate": round(net(allx), 4),
                    "net_lo": round(np.percentile(net_b, 2.5), 4), "net_hi": round(np.percentile(net_b, 97.5), 4),
                    "dFP_per_image": round(dfp.mean(), 3),
                    "dFP_lo": round(np.percentile(dfp_b, 2.5), 3), "dFP_hi": round(np.percentile(dfp_b, 97.5), 3)})
        print(out[-1])
    path = os.path.join(RESULTS, "tables", f"{split}_object_counts.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print("[objects] saved", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["choose_tau", "counts"])
    p.add_argument("--arms", nargs="+", default=[])
    p.add_argument("--split", default=None)
    a = p.parse_args()
    if a.mode == "choose_tau":
        choose_tau(a.split or "dev")
    else:
        counts(a.arms, a.split or "test")
