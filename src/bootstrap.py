"""Paired bootstrap over test images (Section 6.4 of the proposal).

Speed trick: pycocotools' expensive step (matching detections to ground truth, `evaluate`)
is done ONCE per arm. Each bootstrap sample only rebuilds the list of per-image results with
the drawn images (an image drawn twice appears twice, as the bootstrap requires) and re-runs
`accumulate`, which is cheap. This is exactly equivalent to giving each draw a new unique
image id and re-running the full evaluation.

Every arm uses the SAME drawn images in a sample, so all comparisons are paired.

Outputs (results/tables/):
  bootstrap_samples.csv  one row per sample: AP of every arm
  main_table.csv         AP, AP50, gap, dAP, GC, L(m) with 95% intervals (+98.3% for L(m))
Usage:  python -m src.bootstrap --arms A N G Z S E M_Z M_S M_E
"""
import argparse, contextlib, copy, csv, io, json, os
import numpy as np
from pycocotools.cocoeval import COCOeval

from src.common import RESULTS, WORK, load_config, set_seed
from src.evaluate import load_gt, box_ap


class FastAP:
    """Evaluate one arm once; then compute AP/AP50 for any multiset of images quickly."""

    def __init__(self, coco_gt, dets):
        with contextlib.redirect_stdout(io.StringIO()):
            dt = coco_gt.loadRes(dets) if dets else None
            self.ev = COCOeval(coco_gt, dt, "bbox")
            self.ev.evaluate()
        p = self.ev._paramsEval
        self.K, self.A, self.I = len(p.catIds), len(p.areaRng), len(p.imgIds)
        self.pos = {img: i for i, img in enumerate(p.imgIds)}
        self.all_area = p.areaRngLbl.index("all")
        # keep only area='all' entries: evalImgs index = k*A*I + a*I + i
        self.table = [[self.ev.evalImgs[k * self.A * self.I + self.all_area * self.I + i]
                       for i in range(self.I)] for k in range(self.K)]

    def ap(self, img_ids):
        ev = self.ev
        idx = [self.pos[i] for i in img_ids]
        n = len(idx)
        evalImgs = [None] * (self.K * self.A * n)
        for k in range(self.K):
            row = self.table[k]
            base = k * self.A * n + self.all_area * n
            evalImgs[base: base + n] = [row[j] for j in idx]
        ev.evalImgs = evalImgs
        pe = copy.copy(self.ev._paramsEval)
        pe.imgIds = list(range(n))
        saved_pe, saved_p = ev._paramsEval, ev.params
        ev._paramsEval = pe
        ev.params = copy.copy(pe)
        ev.params.areaRng, ev.params.areaRngLbl = [pe.areaRng[self.all_area]], ["all"]
        ev.params.maxDets = [100]
        with contextlib.redirect_stdout(io.StringIO()):
            ev.accumulate()
        ev._paramsEval, ev.params = saved_pe, saved_p
        prec = ev.eval["precision"][:, :, :, 0, 0]          # [T, R, K]
        ap = prec[prec > -1].mean() if (prec > -1).any() else 0.0
        p50 = prec[0]
        ap50 = p50[p50 > -1].mean() if (p50 > -1).any() else 0.0
        return 100 * float(ap), 100 * float(ap50)


def interval(x, level):
    lo = (1 - level) / 2 * 100
    return float(np.percentile(x, lo)), float(np.percentile(x, 100 - lo))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--B", type=int, default=None)
    args = p.parse_args()
    cfg = load_config()
    B = args.B or cfg["bootstrap_B"]
    set_seed(cfg["seed"])

    coco = load_gt(os.path.join(WORK, f"{args.split}_gt.json"))
    img_ids = sorted(coco.getImgIds())
    fast = {}
    for a in args.arms:
        dets = json.load(open(os.path.join(RESULTS, "detections", args.split, f"{a}.json")))
        fast[a] = FastAP(coco, dets)
        print(f"[bootstrap] evaluated arm {a}")

    full = {a: fast[a].ap(img_ids) for a in args.arms}
    # bootstrap code checks (proposal Section 6.6): each image once, and every image twice,
    # must both reproduce the standard pycocotools AP of the full test set
    a0 = args.arms[0]
    ref = box_ap(coco, json.load(open(os.path.join(RESULTS, "detections", args.split, f"{a0}.json"))))[0]
    once, twice = full[a0][0], fast[a0].ap(img_ids + img_ids)[0]
    ok = abs(once - ref) < 1e-9 and abs(twice - ref) < 1e-9
    print(f"[{'PASS' if ok else 'FAIL'}] bootstrap check on arm {a0}: pycocotools {ref:.6f}, "
          f"each image once {once:.6f}, every image twice {twice:.6f}")
    rng = np.random.RandomState(cfg["seed"])
    samples = []
    for b in range(B):
        draw = rng.choice(img_ids, size=len(img_ids), replace=True)
        samples.append({a: fast[a].ap(draw)[0] for a in args.arms})
        if (b + 1) % 100 == 0:
            print(f"[bootstrap] {b+1}/{B}")

    with open(os.path.join(RESULTS, "tables", f"{args.split}_bootstrap_samples.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=args.arms)
        w.writeheader(); w.writerows(samples)

    S = {a: np.array([s[a] for s in samples]) for a in args.arms}
    rows = []
    has_gap = "A" in S and "N" in S
    if has_gap:
        gap = S["N"] - S["A"]
        g_full = full["N"][0] - full["A"][0]
        g_lo, g_hi = interval(gap, 0.95)
        stable = g_lo >= 2.0
        print(f"[bootstrap] gap AP(N)-AP(A) = {g_full:.2f} [{g_lo:.2f}, {g_hi:.2f}]  "
              f"-> GC {'stable' if stable else 'UNSTABLE (lower bound < 2 AP): judge H1 with dAP'}")
    for a in args.arms:
        ap, ap50 = full[a]
        r = {"arm": a, "box_AP": round(ap, 2), "AP50": round(ap50, 2)}
        lo, hi = interval(S[a], 0.95)
        r.update(AP_lo=round(lo, 2), AP_hi=round(hi, 2))
        if "A" in S and a != "A":
            d = S[a] - S["A"]
            r.update(dAP=round(ap - full["A"][0], 2), dAP_lo=round(interval(d, .95)[0], 2),
                     dAP_hi=round(interval(d, .95)[1], 2))
        if has_gap and a not in ("A", "N"):
            gc = (S[a] - S["A"]) / gap
            r.update(GC=round((ap - full["A"][0]) / g_full, 3), GC_lo=round(interval(gc, .95)[0], 3),
                     GC_hi=round(interval(gc, .95)[1], 3), GC_stable=stable)
        m = "M_" + a
        if m in S:   # learned contribution L(m) = AP(m) - AP(M_m), Bonferroni 98.3% interval
            L = S[a] - S[m]
            lo, hi = interval(L, 1 - 0.05 / 3)
            label = ("meaningfully helps beyond brightness" if lo > 1.0 else
                     "helps beyond brightness" if lo > 0 else
                     "worse than brightness alone" if hi < 0 else "inconclusive")
            if -1.0 < lo and hi < 1.0:
                label = label + " + practically negligible" if label != "inconclusive" else "practically negligible"
            r.update(L=round(ap - full[m][0], 2), L_lo983=round(lo, 2), L_hi983=round(hi, 2), L_label=label)
        rows.append(r)
    if has_gap:
        rows.append({"arm": "gap(N-A)", "box_AP": round(g_full, 2), "AP_lo": round(g_lo, 2), "AP_hi": round(g_hi, 2)})

    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    path = os.path.join(RESULTS, "tables", f"{args.split}_main_table.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)
    print("[bootstrap] B =", B, "seed =", cfg["seed"], "->", path)


if __name__ == "__main__":
    main()
