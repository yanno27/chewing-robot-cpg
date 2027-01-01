"""Rebalanced score: ViewGum's hue spread after the unmixed yellow and blue are weighted back to their share in the unchewed piece.

    python rebalanced_score.py --photos FOLDER [FOLDER ...] [--workers 4]      # -> data/mixing_scores/piece_scores_rebalanced.csv

Why: ViewGum's spread drops when a face shows mostly one colour, mixed or not, so a piece whose faces both show mostly
yellow (the blue folded inside or on its sides) reads as mixed.
How: every pixel is sorted by its hue into unmixed yellow or unmixed blue (nearer that colour of the unchewed piece
than the hand-mixed green) or mixed (nearer the hand-mixed green). The unmixed yellow and blue pixels are weighted back
to the unchewed piece's proportion between them (each weight kept between 1/10 and 10, mixed pixels keep weight 1), and
the spread is taken on the weighted pixels, both faces pooled where there are two. Scale as in piece_scores.py. Neither
reference moves, and a piece whose unmixed pixels already have that proportion keeps its ViewGum score. A piece with
only one unmixed colour left (or none) is not reweighted.

It needs the original photographs, which are not in this repository (--photos).
The pixels are those of the saved scores: each photo is read again and outlined as when it was scored (plain, the first
outline of score_wide.py, or a crop listed in photos.csv, with a lower saturation threshold or a median balance for
the hand-mixed references), and an outline is accepted only if it gives the photo's saved ViewGum spread to 2e-4;
otherwise the script stops. About 820 photos, some 25 minutes with 4 workers.
"""
import argparse
import itertools
import multiprocessing
import os
import types

import numpy as np
import pandas as pd
from scipy import ndimage

import score_specimens as ss
from piece_scores import REFERENCES, SCORES
from viewgum_score import hue_hsi, viewgum_numbers

CAP = 10.0                                    # largest weight (and 1/CAP the smallest) for the unmixed pixels
SPLIT_DEG = 120.0                             # only to sort the UNCHEWED piece's pixels into its yellow and blue
BOXES = [(0.2, 0.8, 0.2, 0.8), (0.15, 0.75, 0.15, 0.85), (0.20, 0.80, 0.25, 0.95), (0.375, 0.75, 0.283, 0.783),
         (0.20, 0.65, 0.40, 0.78), (0.20, 0.62, 0.20, 0.70), (0.36, 0.64, 0.45, 0.85), (0.24, 0.58, 0.36, 0.72)]
M, PS, PM = (pd.read_csv(os.path.join(SCORES, f)) for f in ("photos.csv", "photo_scores.csv", "piece_scores.csv"))


def photo_index(roots):
    """file name -> path, for the photos in these folders and all folders under them."""
    return {f: os.path.join(folder, f) for root in roots for folder, _, files in os.walk(root) for f in files if f.lower().endswith(ss.EXTS)}


def far_piece(rgb):
    """score_wide.py's replacement first outline (the strongly coloured piece) when the first outline spreads."""
    s, i = ss.sat_int(rgb)
    seed = ndimage.binary_opening((s >= ss.MIN_SAT) & (i >= ss.MIN_INT) & (i <= ss.MAX_INT), iterations=2)
    r0 = max(5, int(0.004 * np.hypot(*s.shape)))
    lab, n = ndimage.label(ndimage.binary_dilation(seed, iterations=r0))
    if n == 0:
        return np.zeros(s.shape, bool)
    sizes = ndimage.sum(seed, lab, index=np.arange(1, n + 1))
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    order = [k for k in np.argsort(sizes)[::-1] + 1 if k not in edge]
    k = order[0] if order else int(np.argmax(sizes)) + 1
    return ndimage.binary_fill_holes(ndimage.binary_erosion(lab == k, iterations=r0))


def hues(rgb, crop=None, min_sat=None, pre=False, far=False):
    """Hues (radians) inside the outline, as score_specimens.score(path, wb=False), with the variants above."""
    if crop:
        x0, x1, y0, y1 = crop
        H, W = rgb.shape[:2]
        rgb = rgb[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)]
    old = ss.MIN_SAT
    if min_sat:
        ss.MIN_SAT = min_sat
    try:
        first = rgb
        if pre:
            med = np.median(rgb.reshape(-1, 3), axis=0)
            first = np.clip(rgb * (med.mean() / med), 0, 1)
        _, region0, _, _ = ss.specimen_mask(first)
        if far and region0.mean() > 0.20:
            region0 = far_piece(first)
        balanced, _ = ss.white_balance(rgb, region0)
        m, _, _, _ = ss.specimen_mask(balanced)
    finally:
        ss.MIN_SAT = old
    px = rgb[m]
    h = hue_hsi(px[:, 0], px[:, 1], px[:, 2])
    return h[np.isfinite(h)]


def vg_sd(h, w=None):
    w = np.ones(len(h)) if w is None else w
    z = (w * np.exp(1j * h)).sum() / w.sum()
    return viewgum_numbers(np.angle(z), abs(z))[1]


def candidates(crop):
    yield {}, "plain"
    yield dict(far=True), "wide outline"
    boxes = [tuple(float(v) for v in box.split()) for box in crop.split(";")] if isinstance(crop, str) else []      # x0 x1 y0 y1, shares of the frame
    for box in boxes + [bx for bx in BOXES if bx not in boxes]:
        for ms, pre in itertools.product((None, 0.12), (False, True)):
            yield dict(crop=box, min_sat=ms, pre=pre), (f"crop x {box[0]:g}-{box[1]:g}, y {box[2]:g}-{box[3]:g}"
                                                         + (", MIN_SAT 0.12" if ms else "") + (", median pre-balance" if pre else ""))


def photo_hues(row, idx):
    """(hues, method) of one map row, reproducing its saved ViewGum SD."""
    saved = PS[(PS.file == row.file) & (PS.specimen == row.specimen)].viewgum_sd
    if len(saved) != 1:
        raise SystemExit(f"{row.file} ({row.specimen}): {len(saved)} rows in photo_scores.csv")
    if row.file not in idx:
        raise SystemExit(f"{row.file} ({row.specimen}): photo not found under the photo folder")
    rgb, target = ss.load(idx[row.file]), float(saved.iloc[0])
    for kw, how in candidates(row.crop):
        h = hues(rgb, **kw)
        if len(h) >= 50 and abs(vg_sd(h) - target) < 2e-4:
            return h, how
    raise SystemExit(f"{row.file} ({row.specimen}): no outline method reproduces its saved SD {target:.5f}")


def dist(a, b):
    return np.abs((a - b + 180.0) % 360.0 - 180.0)


def centre(d):
    """median hue (degrees) of a cluster, around its circular mean"""
    m = np.degrees(np.angle(np.exp(1j * np.radians(d)).mean()))
    return (m + np.median((d - m + 180.0) % 360.0 - 180.0)) % 360.0


def classes(h, c):
    """(unmixed yellow, unmixed blue) masks; the rest is mixed (nearest the hand-mixed green)."""
    d = np.degrees(h) % 360.0
    dy, db, dm = dist(d, c["yellow"]), dist(d, c["blue"]), dist(d, c["mix"])
    return (dy < dm) & (dy <= db), (db < dm) & (db < dy)


def weights(h, c):
    y, b = classes(h, c)
    ny, nb = int(y.sum()), int(b.sum())
    w = np.ones(len(h))
    if ny and nb:
        w[y] = np.clip((ny + nb) * c["target"] / ny, 1 / CAP, CAP)
        w[b] = np.clip((ny + nb) * (1 - c["target"]) / nb, 1 / CAP, CAP)
    return w, y.mean(), b.mean()


IDX, REF = {}, {}                             # set in each worker by init()


def init(idx, ref):
    IDX.update(idx)
    REF.update(ref)


def point(p):
    """one row of piece_scores.csv (one face, or both faces pooled) -> its row of the output table"""
    try:
        return _point(types.SimpleNamespace(**p))
    except SystemExit as e:                   # a worker stopping on SystemExit would leave the pool waiting
        raise RuntimeError(str(e)) from None


def _point(p):
    photos = M[(M.specimen == p.specimen) & (M.cycles == p.cycles)].sort_values("side")
    if len(photos) != p.faces:
        raise SystemExit(f"{p.specimen} at {p.cycles}: {len(photos)} photos for {p.faces} faces")
    got = [photo_hues(r, IDX) for r in photos.itertuples()]
    h = np.concatenate([g[0] for g in got])
    r = REF[p.material]
    w, uy, ub = weights(h, r["c"])
    pct = lambda sd: (r["sd0"] - sd) / (r["sd0"] - r["sd100"]) * 100
    vg = pct(vg_sd(h))
    if abs(vg - p.viewgum_pct) > 0.05:
        raise SystemExit(f"{p.specimen} at {p.cycles}: ViewGum {vg:.2f} here vs {p.viewgum_pct:.2f} in piece_scores.csv")
    return dict(condition=p.condition, piece=p.piece, specimen=p.specimen, cycles=p.cycles, faces=p.faces, viewgum_pct=p.viewgum_pct,
                rebalanced_pct=round(pct(vg_sd(h, w)), 2), unmixed_yellow=round(uy, 4), unmixed_blue=round(ub, 4), mixed=round(1 - uy - ub, 4),
                photos=" ".join(photos.file), outline="; ".join(g[1] for g in got))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", required=True, nargs="+", help="folders with the original photographs")
    ap.add_argument("--workers", type=int, default=4, help="processes in parallel (each holds a few full-size photos)")
    args = ap.parse_args()
    idx = photo_index(args.photos)
    ref = {}
    for mat, (u_lab, m_lab) in REFERENCES.items():
        un = np.concatenate([photo_hues(r, idx)[0] for r in M[M.specimen == u_lab].itertuples()])
        mx = np.concatenate([photo_hues(r, idx)[0] for r in M[M.specimen == m_lab].itertuples()])
        d = np.degrees(un) % 360.0
        ys = (d < SPLIT_DEG) | (d >= SPLIT_DEG + 180.0)
        c = dict(yellow=centre(d[ys]), blue=centre(d[~ys]), mix=centre(np.degrees(mx) % 360.0))
        y, b = classes(un, c)
        c["target"] = y.sum() / (y.sum() + b.sum())
        ref[mat] = dict(c=c, sd0=vg_sd(un), sd100=vg_sd(mx), sd0_reb=vg_sd(un, weights(un, c)[0]),
                        sd100_reb=vg_sd(mx, weights(mx, c)[0]))
        print(f"{mat}: yellow {c['yellow']:.1f}, blue {c['blue']:.1f}, hand-mixed {c['mix']:.1f} deg; unmixed yellow share "
              f"(unchewed) {c['target']:.3f}; reference SDs {ref[mat]['sd0']:.4f} / {ref[mat]['sd100']:.4f} "
              f"(rebalanced {ref[mat]['sd0_reb']:.4f} / {ref[mat]['sd100_reb']:.4f})")
    pts = PM.to_dict("records")                 # one face at the pauses, both faces pooled after 50, 60 and 100 cycles
    rows = []
    with multiprocessing.Pool(args.workers, initializer=init, initargs=(idx, ref)) as pool:
        for k, row in enumerate(pool.imap(point, pts, chunksize=4), 1):
            rows.append(row)
            print(f"{k:3d}/{len(pts)} {row['specimen']} {row['cycles']} ({row['faces']} face(s)): ViewGum {row['viewgum_pct']:6.2f}"
                  f" -> rebalanced {row['rebalanced_pct']:6.2f}", flush=True)
    out = pd.DataFrame(rows); out["piece"] = out.piece.astype("Int64")
    out.to_csv(os.path.join(SCORES, "piece_scores_rebalanced.csv"), index=False)
    print(f"written: piece_scores_rebalanced.csv ({len(out)} points, {(out.faces == 2).sum()} of them two faces)")


if __name__ == "__main__":
    main()
