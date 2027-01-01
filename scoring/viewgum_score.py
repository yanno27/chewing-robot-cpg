"""Two-colour mixing score of a specimen image, computed the way ViewGum describes it
(circular standard deviation of the hue), to check the formulas against ViewGum itself.

    python viewgum_score.py IMAGE [IMAGE ...] [--circle CX CY R] [--no-auto] [--min-sat 0.15] [--shrink 3]

Pixels measured:
  * auto (default): coloured pixels only. Background, white highlights, grey and black shadow have no
    real hue and are dropped (saturation < --min-sat, or intensity outside --min-int/--max-int).
    The largest connected blob is kept and its edge eroded by --shrink pixels.
  * --circle CX CY R: only pixels inside that circle (pixel coordinates, like ViewGum's drawn circle).
    Combined with auto unless --no-auto.
Each image gets IMAGE_viewgum_check.png next to it: the measured pixels and the hue histogram.

The "ViewGum" line gives ViewGum's own Ch 0 Average and Ch 0 St. Dev. (HSI hue turned by 180 deg, as a fraction of
the wheel; St. Dev. = sqrt(1 - R)), matched to ViewGum 1.4 on ten test images. The lines above it give the circular
statistics in other units for reference (HSI and HSV hue; fraction of the wheel, radians, degrees).
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

TWO_PI = 2.0 * np.pi


def hue_hsi(r, g, b):
    """HSI hue in radians (Gonzalez & Woods). nan where r = g = b (grey: no hue)."""
    num = 0.5 * ((r - g) + (r - b))
    den = np.sqrt((r - g) ** 2 + (r - b) * (g - b))
    with np.errstate(invalid="ignore", divide="ignore"):
        theta = np.arccos(np.clip(num / den, -1.0, 1.0))
    h = np.where(b <= g, theta, TWO_PI - theta)
    return np.where(den > 1e-9, h, np.nan)


def hue_hsv(r, g, b):
    """HSV (hexcone) hue in radians. nan where max = min."""
    mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    d = mx - mn
    with np.errstate(invalid="ignore", divide="ignore"):
        h = np.where(mx == r, ((g - b) / d) % 6.0, np.where(mx == g, (b - r) / d + 2.0, (r - g) / d + 4.0))
    return np.where(d > 1e-9, h * (np.pi / 3.0), np.nan)


def circ_stats(h):
    """Circular mean (rad, 0..2pi), mean resultant length R, circular SD sqrt(-2 ln R), angular dev. sqrt(2(1-R))."""
    c, s = np.cos(h).mean(), np.sin(h).mean()
    R = min(float(np.hypot(c, s)), 1.0)                # rounding can give 1 + 1e-16
    mean = float(np.arctan2(s, c)) % TWO_PI
    csd = abs(float(np.sqrt(max(-2.0 * np.log(max(R, 1e-300)), 0.0))))
    adev = float(np.sqrt(2.0 * (1.0 - R)))
    return mean, R, csd, adev


def viewgum_hue(px):
    """Hue as ViewGum 1.4 takes it, in radians: HSI hue, with grey pixels (R = G = B) at 0 (red); nan for pure white
    (ViewGum then reports NAN). Checked on ten test images."""
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    h = hue_hsi(r, g, b)
    grey = ~np.isfinite(h)
    h = np.where(grey, 0.0, h)
    return np.where(grey & (r >= 1.0) & (g >= 1.0) & (b >= 1.0), np.nan, h)


def viewgum_numbers(mean, R):
    """ViewGum's Ch 0 Average and Ch 0 St. Dev. (checked against ViewGum 1.4 on ten test images):
    hue as a fraction of the wheel, turned by 180 deg (yellow 0.6667, blue 0.1667); St. Dev. = sqrt(1 - R), the
    square root of the circular variance ("variance of hue", VOH = 1 - R)."""
    return ((mean + np.pi) % TWO_PI) / TWO_PI, float(np.sqrt(max(1.0 - R, 0.0)))


def measure_mask(rgb, args):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    i = (r + g + b) / 3.0
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(r + g + b > 0, 1.0 - 3.0 * np.minimum(np.minimum(r, g), b) / (r + g + b), 0.0)
    m = np.ones(r.shape, bool)
    if args.circle:
        cx, cy, rad = args.circle
        yy, xx = np.mgrid[: r.shape[0], : r.shape[1]]
        m &= (xx - cx) ** 2 + (yy - cy) ** 2 <= rad ** 2
    if not args.no_auto:
        m &= (s >= args.min_sat) & (i >= args.min_int) & (i <= args.max_int)
        try:
            from scipy import ndimage
            lab, n = ndimage.label(m)
            if n > 1:
                sizes = ndimage.sum(m, lab, index=np.arange(1, n + 1))
                m = lab == (1 + int(np.argmax(sizes)))
            if args.shrink > 0:
                m = ndimage.binary_erosion(m, iterations=args.shrink)
        except ImportError:
            print("  (scipy missing: no blob selection or edge erosion)")
    return m, s, i


def save_check(path, rgb, mask, h_hsi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import hsv_to_rgb

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    ax[0].imshow(rgb); ax[0].set_title("image"); ax[0].axis("off")
    shown = rgb.copy(); shown[~mask] = 0.0
    ax[1].imshow(shown); ax[1].set_title(f"measured pixels ({int(mask.sum()):,})"); ax[1].axis("off")
    deg = np.degrees(h_hsi)
    counts, edges = np.histogram(deg, bins=72, range=(0, 360))
    centres = 0.5 * (edges[:-1] + edges[1:])
    cols = hsv_to_rgb(np.stack([centres / 360.0, np.full_like(centres, 0.85), np.full_like(centres, 0.9)], 1))
    ax[2].bar(centres, counts / counts.sum() * 100, width=4.6, color=cols, edgecolor="none")
    ax[2].set_xlim(0, 360); ax[2].set_xticks(range(0, 361, 60))
    ax[2].set_xlabel("HSI hue (deg)   0 red, 60 yellow, 120 green, 180 cyan, 240 blue, 300 magenta")
    ax[2].set_ylabel("% of measured pixels"); ax[2].set_title("hue histogram")
    for sp in ("top", "right"):
        ax[2].spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="+")
    p.add_argument("--circle", type=float, nargs=3, metavar=("CX", "CY", "R"))
    p.add_argument("--no-auto", action="store_true", help="measure every pixel in the circle (or image)")
    p.add_argument("--min-sat", type=float, default=0.15, help="drop pixels less saturated than this (0..1)")
    p.add_argument("--min-int", type=float, default=0.08, help="drop pixels darker than this (0..1)")
    p.add_argument("--max-int", type=float, default=0.97, help="drop pixels brighter than this (0..1)")
    p.add_argument("--shrink", type=int, default=3, help="erode the blob edge by this many pixels")
    args = p.parse_args()

    sds = []
    for path in args.images:
        rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0
        mask, s, i = measure_mask(rgb, args)
        n = int(mask.sum())
        print(f"\n{os.path.basename(path)}: {rgb.shape[1]} x {rgb.shape[0]} px, {n:,} measured")
        if n < 50:
            print("  too few pixels measured: check --circle / --min-sat"); continue
        r, g, b = rgb[..., 0][mask], rgb[..., 1][mask], rgb[..., 2][mask]
        rows = {}
        for name, fn in (("HSI", hue_hsi), ("HSV", hue_hsv)):
            h = fn(r, g, b)
            h = h[np.isfinite(h)]
            rows[name] = (h, circ_stats(h))
        print(f"  {'':22s}{'fraction of wheel':>18s}{'radians':>10s}{'degrees':>10s}")
        for name, (h, (mean, R, csd, adev)) in rows.items():
            print(f"  {name} Ch 0 Average     {mean / TWO_PI:18.4f}{mean:10.4f}{np.degrees(mean):10.1f}"
                  f"   (nearest 8-bit step {round(mean / TWO_PI * 255)}/255 = {round(mean / TWO_PI * 255) / 255:.5f})")
            print(f"  {name} Ch 0 St. Dev.    {csd / TWO_PI:18.4f}{csd:10.4f}{np.degrees(csd):10.1f}"
                  f"   R = {R:.3f};  angular dev. sqrt(2(1-R)) = {adev / TWO_PI:.4f} / {adev:.4f} / {np.degrees(adev):.1f}")
        hv = viewgum_hue(np.stack([r, g, b], 1))
        if np.isnan(hv).any():
            vg_sd = np.nan
            print(f"  ViewGum Ch 0: NAN ({int(np.isnan(hv).sum()):,} pure white pixels measured)")
        else:
            mean, R, _, _ = circ_stats(hv)
            vg_avg, vg_sd = viewgum_numbers(mean, R)
            print(f"  ViewGum Ch 0 Average {vg_avg:.5f}   Ch 0 St. Dev. {vg_sd:.5f}   (VOH = St. Dev.^2 = {vg_sd ** 2:.5f})")
        print(f"  Ch 1 (saturation) average {s[mask].mean():.4f}, SD {s[mask].std():.4f}")
        print(f"  Ch 2 (intensity)  average {i[mask].mean():.4f}, SD {i[mask].std():.4f}")
        sds.append(vg_sd)
        out = os.path.splitext(path)[0] + "_viewgum_check.png"
        save_check(out, rgb, mask, rows["HSI"][0])
        print(f"  check image: {out}")
    if len(sds) > 1:
        m = float(np.mean(sds))
        print(f"\nmean ViewGum St. Dev. over the {len(sds)} images (e.g. both sides): {m:.5f}")


if __name__ == "__main__":
    sys.exit(main())
