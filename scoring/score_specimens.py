"""Batch scoring of two-colour specimen photos: one table and one contact sheet for a whole folder.

    python score_specimens.py PHOTO_FOLDER [--map specimens.csv] [--out OUT_FOLDER] [--no-wb]

Which photo is which, either way (the map wins when a file is in both):
  * file name SPECIMEN_CYCLES_SIDE.jpg, e.g. seq07_50_A.jpg, seq07_50_B.jpg, seq07_5_A.jpg, ref-unchewed_0_A.jpg
    (SPECIMEN: any label without "_"; CYCLES: a number; SIDE: A, B, ...);
  * or a map CSV with the columns file, specimen, cycles, side (the phone's IMG_xxxx.jpg names can stay).
Files matching neither are scored and listed with specimen "?".

Per photo:
  1. white balance on the background: the white around the specimen is made neutral grey, so a warmer or cooler
     light does not shift the hue (--no-wb to skip);
  2. the specimen is cut out: nearby coloured patches grouped into one outline (largest group; specks and hairs
     dropped), edge trimmed; inside it, highlights, grey seams and deep shadow left out (magenta on the contact sheet);
  3. the score is ViewGum's Ch 0 St. Dev. = sqrt(1 - R) of the HSI hue (R: how tightly the hues cluster; lower =
     better mixed), matched to ViewGum 1.4 on test images; ViewGum's Ch 0 Average and the spread in degrees too;
  4. a colour-share corrected score, sd_balanced (not a ViewGum number): the same sqrt(1 - R) with the yellow side
     and the blue side of the hue wheel (split at SPLIT_DEG and opposite) weighted half each, so a face that happens
     to show mostly one colour no longer reads as mixed (ViewGum's SD drops when one colour dominates, mixed or not).
     yellow_share is the share of pixels on the yellow side.
Out (in --out, default PHOTO_FOLDER/scores):
  photo_scores.csv     one row per photo (score in radians and degrees, pixels, warnings)
  specimen_scores.csv  one row per specimen and number of cycles: mean over the sides photographed
  contact_sheet.png    every cut-out with its outline and score, to check the masks at a glance
The scores in data/mixing_scores/ were computed with --no-wb, on the camera's own pixels, as ViewGum reads a photo.
"""
import argparse
import csv
import os
import re
import sys

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from viewgum_score import circ_stats, hue_hsi, viewgum_numbers

EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".heic")
NAME_RE = re.compile(r"^(?P<spec>[^_]+)_(?P<cyc>\d+)_(?P<side>[A-Za-z0-9]+)$")
MIN_SAT, MIN_INT, MAX_INT = 0.25, 0.08, 0.97     # fragments that find the specimen: clearly coloured, not black, not white
SPLIT_DEG = 120.0                                 # sd_balanced: yellow side below, blue side above (and 300 deg opposite)
SAT_IN = 0.06                                     # inside the outline (on the balanced copy): any pixel with some colour
SAT_EDGE = 0.08                                   # the outline (balanced copy): where the colour fades; background < 0.03, lower merges shadow


def load(path):
    if path.lower().endswith(".heic"):
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except ImportError:
            return load_heic_sips(path)
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.asarray(im, dtype=np.float64) / 255.0


def load_heic_sips(path):
    """HEIC without pillow-heif, on macOS: sips to a temporary JPEG. The pixel values are kept as they are (Display P3,
    no colour conversion), as in a JPEG exported from the phone."""
    import shutil
    import subprocess
    import tempfile
    if not shutil.which("sips"):
        sys.exit("HEIC photo: pip install pillow-heif, or export the photos as JPEG")
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "photo.jpg")
        subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", "best", path, "--out", out],
                       check=True, capture_output=True)
        im = ImageOps.exif_transpose(Image.open(out)).convert("RGB")
        return np.asarray(im, dtype=np.float64) / 255.0


def sat_int(rgb):
    s3 = rgb.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(s3 > 0, 1.0 - 3.0 * rgb.min(-1) / s3, 0.0)
    return s, s3 / 3.0


def specimen_mask(rgb):
    """The specimen: strongly coloured fragments grouped into one outline (an unmixed specimen is separate patches
    of each colour, split by greyish seams), holes filled, edge trimmed by ~1.5 % of its size; inside it, every pixel
    with some colour (highlights, grey seams and deep shadow left out)."""
    s, i = sat_int(rgb)
    ok_i = (i >= MIN_INT) & (i <= MAX_INT)
    seed = ndimage.binary_opening((s >= MIN_SAT) & ok_i, iterations=2)          # specks and hairs dropped
    empty = np.zeros(s.shape, bool)
    if not seed.any():
        return empty, empty, 0, 0
    r0 = max(5, int(0.004 * np.hypot(*s.shape)))                               # fragments closer than ~2 r0 join
    near = ndimage.binary_dilation(seed, iterations=r0)
    lab, n = ndimage.label(near)                                                # fine clusters: the outline
    grp, ng = ndimage.label(ndimage.distance_transform_edt(~seed) <= 3 * r0)   # coarse groups: the choice
    idx = np.arange(1, ng + 1)
    sizes = ndimage.sum(seed, grp, index=idx)
    # Which group is the specimen: not one touching the photo's edge (a hand, a part of the box) and not one of a
    # single colour (blue clip, skin: hue spread < ~6 deg; a two-colour specimen is far wider), then the largest.
    # Decided on coarse groups, because a small specimen can fall apart into one-colour fragments.
    edge = np.isin(idx, np.unique(np.concatenate([grp[0], grp[-1], grp[:, 0], grp[:, -1]])))
    h = hue_hsi(rgb[..., 0][seed], rgb[..., 1][seed], rgb[..., 2][seed])
    ok = np.isfinite(h)
    ls = grp[seed][ok]
    c = ndimage.sum(np.cos(h[ok]), ls, index=idx); sn = ndimage.sum(np.sin(h[ok]), ls, index=idx)
    cnt = np.maximum(ndimage.sum(np.ones(ls.size), ls, index=idx), 1)
    uniform = np.hypot(c, sn) / cnt > 0.995
    cand = sizes >= 0.02 * sizes.max()
    for drop in (edge, uniform):                                                # each rule only if something is left
        if (cand & ~drop).any():
            cand = cand & ~drop
    k = int(np.argmax(np.where(cand, sizes, -1)))
    others = int((sizes > 0.05 * sizes[k]).sum() - 1)                          # other groups >= 5 % of the specimen
    # the outline: the fine clusters of that group, crumbs (< 5 % of its largest cluster) left out, each grown out to
    # where its colour fades (s >= SAT_EDGE: pale, crumbly specimens are mostly below MIN_SAT)
    fine = np.unique(lab[seed & (grp == k + 1)])
    fine = fine[fine > 0]
    fsz = ndimage.sum(seed, lab, index=fine)
    keep = fine[fsz >= 0.05 * fsz.max()]
    core_seed = np.isin(lab, keep) & seed
    weak, _ = ndimage.label((s >= SAT_EDGE) & ok_i)
    grown = np.isin(weak, np.unique(weak[core_seed])) | core_seed
    region = ndimage.binary_fill_holes(
        ndimage.binary_erosion(ndimage.binary_dilation(grown, iterations=r0), iterations=r0))
    trim = max(2, int(0.015 * 2 * np.sqrt(region.sum() / np.pi)))
    core = ndimage.binary_erosion(region, iterations=trim)
    return core & (s >= SAT_IN) & ok_i, region, others, trim


def white_balance(rgb, blob):
    """Channel gains that make the background ring around the specimen neutral grey."""
    if blob.sum() == 0:
        return rgb, (1.0, 1.0, 1.0)
    r = int(max(20, 0.5 * np.sqrt(blob.sum())))
    near = ndimage.binary_dilation(blob, iterations=r) & ~ndimage.binary_dilation(blob, iterations=max(4, r // 4))
    s, i = sat_int(rgb)
    bg = near & (s < 0.15) & (i > 0.35) & (i < 0.99)
    if bg.sum() < 500:
        return rgb, (1.0, 1.0, 1.0)
    med = np.median(rgb[bg], axis=0)
    g = med.mean() / np.maximum(med, 1e-6)
    return np.clip(rgb * g, 0.0, 1.0), tuple(float(x) for x in g)


def score(path, wb=True):
    rgb = load(path)
    _, region0, _, _ = specimen_mask(rgb)
    # The specimen is always found on a balanced copy (background made neutral grey), so "some colour" means colour
    # against the background, not against pure grey: a tinted light box no longer hides pale specimen or shows its
    # shadow as colour. The score uses the balanced pixels with wb, the camera's own pixels with --no-wb (as ViewGum).
    balanced, gains = white_balance(rgb, region0)
    if wb:
        rgb = balanced
    m, region, others, trim = specimen_mask(balanced)
    out = dict(pixels=int(m.sum()), gains=gains, others=others, trim=trim, rgb=rgb, mask=m, region=region)
    warn = []
    if m.sum() < 2000:
        warn.append("few pixels")
    if region.sum():
        ys, xs = np.nonzero(region)
        if ys.min() == 0 or xs.min() == 0 or ys.max() == m.shape[0] - 1 or xs.max() == m.shape[1] - 1:
            warn.append("touches the edge")
    if others:
        warn.append(f"{others} other coloured patch(es) ignored")
    if gains == (1.0, 1.0, 1.0):
        warn.append("no white background found: outline on the unbalanced photo")
    out["warn"] = "; ".join(warn)
    if m.sum() < 50:
        out.update(mean=np.nan, sd=np.nan, R=np.nan, vg_avg=np.nan, vg_sd=np.nan, sd_bal=np.nan, share_y=np.nan,
                   h=np.array([]))
        return out
    px = rgb[m]
    h = hue_hsi(px[:, 0], px[:, 1], px[:, 2])
    h = h[np.isfinite(h)]
    mean, R, sd, _ = circ_stats(h)
    vg_avg, vg_sd = viewgum_numbers(mean, R)
    sd_bal, share_y = balanced_sd(h)
    out.update(mean=mean, sd=sd, R=R, vg_avg=vg_avg, vg_sd=vg_sd, sd_bal=sd_bal, share_y=share_y, h=h)
    return out


def balanced_sd(h):
    """(sd_balanced, yellow_share) of hues h in radians: sqrt(1 - R) with the two colour sides weighted half each."""
    deg = np.degrees(h) % 360.0
    blue = (deg >= SPLIT_DEG) & (deg < SPLIT_DEG + 180.0)
    if blue.all() or not blue.any():
        return np.nan, float((~blue).mean()) if len(h) else np.nan
    z = np.exp(1j * h)
    R = abs(0.5 * z[~blue].mean() + 0.5 * z[blue].mean())
    return float(np.sqrt(max(0.0, 1.0 - R))), float((~blue).mean())


def identify(fname, mp):
    stem = os.path.splitext(fname)[0]
    if fname in mp:
        return mp[fname]
    mt = NAME_RE.match(stem)
    if mt:
        return mt["spec"], int(mt["cyc"]), mt["side"].upper()
    return "?", -1, stem


def for_sheet(res, max_side=500):
    """Keep only a small crop around the specimen for the contact sheet (a full 12 MP photo is ~290 MB in memory)."""
    keep = {k: res[k] for k in ("vg_sd", "sd", "warn")}
    reg = res["region"]
    if reg.sum() == 0:
        return dict(keep, rgb=None, mask=reg[:1, :1], region=reg[:1, :1])
    ys, xs = np.nonzero(reg)
    pad = int(0.25 * max(np.ptp(ys), np.ptp(xs))) + 10
    y0, y1 = max(0, ys.min() - pad), min(reg.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(reg.shape[1], xs.max() + pad)
    st = max(1, int(np.ceil(max(y1 - y0, x1 - x0) / max_side)))
    sl = (slice(y0, y1, st), slice(x0, x1, st))
    return dict(keep, rgb=res["rgb"][sl].astype(np.float32), mask=res["mask"][sl], region=res["region"][sl])


def contact_sheet(items, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(items)
    cols = min(5, n); rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.6 * rows), squeeze=False, layout="constrained")
    for ax in axs.flat:
        ax.axis("off")
    for ax, (label, res) in zip(axs.flat, items):
        m = res["mask"]
        if res["region"].sum() == 0:
            ax.set_title(f"{label}\nno specimen found", fontsize=9); continue
        ys, xs = np.nonzero(res["region"])
        pad = int(0.25 * max(np.ptp(ys), np.ptp(xs))) + 10
        y0, y1 = max(0, ys.min() - pad), min(m.shape[0], ys.max() + pad)
        x0, x1 = max(0, xs.min() - pad), min(m.shape[1], xs.max() + pad)
        ax.imshow(res["rgb"][y0:y1, x0:x1])
        ax.contour(res["region"][y0:y1, x0:x1], levels=[0.5], colors="black", linewidths=0.6)
        left_out = (~m & res["region"])[y0:y1, x0:x1]
        if left_out.any():
            ax.contourf(left_out, levels=[0.5, 1.5], colors="magenta", alpha=0.45)
        ax.set_title(f"{label}\nViewGum SD {res['vg_sd']:.4f} ({np.degrees(res['sd']):.0f}°)" + ("  ⚠" if res["warn"] else ""),
                     fontsize=9)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("--map", help="CSV with columns file, specimen, cycles, side")
    p.add_argument("--out")
    p.add_argument("--no-wb", action="store_true", help="no white balance on the background")
    a = p.parse_args()
    out = a.out or os.path.join(a.folder, "scores")
    os.makedirs(out, exist_ok=True)
    mp = {}
    if a.map:
        for r in csv.DictReader(open(a.map, newline="")):
            mp[r["file"].strip()] = (r["specimen"].strip(), int(r["cycles"]), r["side"].strip().upper())
    files = sorted(f for f in os.listdir(a.folder) if f.lower().endswith(EXTS))
    if not files:
        sys.exit(f"no photo in {a.folder}")
    rows, items = [], []
    for f in files:
        spec, cyc, side = identify(f, mp)
        res = score(os.path.join(a.folder, f), wb=not a.no_wb)
        sd = res["sd"]
        rows.append(dict(file=f, specimen=spec, cycles=cyc, side=side, viewgum_sd=f"{res['vg_sd']:.5f}",
                         viewgum_avg=f"{res['vg_avg']:.5f}", spread_deg=f"{np.degrees(sd):.1f}",
                         mean_hue_deg=f"{np.degrees(res['mean']):.1f}", R=f"{res['R']:.5f}",
                         sd_balanced=f"{res['sd_bal']:.5f}", yellow_share=f"{res['share_y']:.3f}", pixels=res["pixels"],
                         wb_gains="/".join(f"{g:.3f}" for g in res["gains"]), warnings=res["warn"]))
        items.append((f"{spec} · {cyc} cycles · {side}" if spec != "?" else f, for_sheet(res)))
        print(f"{f:28s} {spec:>14s} {cyc:>4d} {side:>3s}  ViewGum SD {res['vg_sd']:.5f}  avg {res['vg_avg']:.5f}  "
              f"(spread {np.degrees(sd):5.1f} deg, mean hue {np.degrees(res['mean']):5.1f} deg)  balanced {res['sd_bal']:.5f} "
              f"(yellow {res['share_y']:.2f})  {res['pixels']:>9,} px  {res['warn']}")
        del res["h"]
    with open(os.path.join(out, "photo_scores.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    groups = {}
    for r in rows:
        if r["specimen"] != "?" and r["viewgum_sd"] != "nan":
            groups.setdefault((r["specimen"], r["cycles"]), []).append(r)
    with open(os.path.join(out, "specimen_scores.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["specimen", "cycles", "sides", "viewgum_sd_mean", "viewgum_sd_per_side", "spread_deg_per_side",
                    "sd_balanced_mean", "sd_balanced_per_side", "yellow_share_per_side"])
        print("\nper specimen (mean over the sides photographed):")
        for (spec, cyc), rs in sorted(groups.items()):
            v = [float(r["viewgum_sd"]) for r in rs]
            vb = [float(r["sd_balanced"]) for r in rs]
            w.writerow([spec, cyc, "+".join(r["side"] for r in rs), f"{np.mean(v):.5f}", " ".join(f"{x:.5f}" for x in v),
                        " ".join(r["spread_deg"] for r in rs), f"{np.mean(vb):.5f}", " ".join(f"{x:.5f}" for x in vb),
                        " ".join(r["yellow_share"] for r in rs)])
            note = "" if len(rs) > 1 else "   (one side only)"
            print(f"  {spec:>14s} {cyc:>4d} cycles: ViewGum SD {np.mean(v):.5f}  "
                  f"[{', '.join(r['side'] for r in rs)}]{note}")
    contact_sheet(items, os.path.join(out, "contact_sheet.png"))
    print(f"\nwritten: {out}/photo_scores.csv, specimen_scores.csv, contact_sheet.png")


if __name__ == "__main__":
    main()
