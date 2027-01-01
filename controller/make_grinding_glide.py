"""Writes patterns/grinding_glide.csv, a grinding cycle that slides sideways while the jaw is on the food, and
patterns/grinding_glide_up.csv, the same idea with the jaw landing only slightly out of line and still closing while it
slides in (up and in, as the human closing stroke ends, guided by the tooth slopes).

Why: with the recorded cycle (healthy_human_grinding) on 5 mm pieces the jaw meets the food only within ~0.1 mm of the
top of the cycle, and the sideways stroke happens while it is open: under load the jaw slides only 0.5-0.6 mm, and the
sideways force is no larger than in crushing.

Shape (sample 0 = opening onset, as the human files; working side = -x; x in mm at sideways scale 1):
- opens from the middle, swings out to -W at ~60 % of the cycle (as the human grinding cycle, widest sideways
  point in early closing),
- lands on the top at -G, still moving towards the middle, and keeps sliding to the middle on the top
  (the human closing glide into the bite, made longer),
- holds the top for HOLD of the cycle (human teeth-together share: 16-25 %); the slide takes the first 60 % of it,
  because the force reflex lowers the jaw while it is loaded, so the load is highest just after landing.
With the Healthy human profile (sideways scale 3.35 on grinding patterns) the cycle is 8.9 mm wide and lands at -4.0 mm.
z: sin^2 opening, widest at ~45 % of the cycle; y: back 2.29 mm at the widest opening, in step with z (as
healthy_human_grinding).
"""
import os
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

PATTERN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "patterns")
OUT = os.path.join(PATTERN_DIR, "grinding_glide.csv")
OUT_UP = os.path.join(PATTERN_DIR, "grinding_glide_up.csv")
N = 85            # samples at 120 Hz (0.71 s, as healthy_human_grinding; the controller only uses the shape)
OPEN = 15.0       # mm, widest opening (normalised by the controller)
W = 2.66          # mm at scale 1: widest sideways point (x 3.35 = 8.9 mm, the Healthy human profile)
G = 1.2           # mm at scale 1: where the jaw lands on the top (x 3.35 = 4.0 mm on the working side)
HOLD = 0.25       # share of the cycle on the top
SLIDE_END = 0.6   # the slide ends at this share of the hold
SKEW = 1.36       # widest opening at 0.5 ** (1 / SKEW) of the open part
Y_PER_Z = 2.29 / 15.0
# grinding_glide_up: lands G_UP out (x 3.35 = 2 mm) and RISE_MM below the top (at the Healthy human 16 mm span; it
# scales with the span), then rises to the top while it slides to the middle, in the first SLIDE_END of the hold.
G_UP = 0.6
RISE_MM = 0.5


def main():
    u = np.arange(N) / N
    z = np.zeros(N)
    out = u < 1 - HOLD
    s = u[out] / (1 - HOLD)
    z[out] = -OPEN * np.sin(np.pi * s ** SKEW) ** 2
    land = 1 - HOLD
    knots_u = [-0.05, 0.0, 0.12, 0.6, land, land + SLIDE_END * HOLD, 1.0, 1.05]
    knots_x = [0.0, 0.0, -0.25 * W, -W, -G, 0.0, 0.0, 0.0]
    x = PchipInterpolator(knots_u, knots_x)(u)
    d = pd.DataFrame(dict(x_mm=x, y_mm=Y_PER_Z * z, z_mm=z, roll_rad=0.0, pitch_rad=0.0, yaw_rad=0.0))
    d.to_csv(OUT, index=False, float_format="%.4f")
    print(f"{OUT}: x {x.min():.2f}..{x.max():.2f} mm, z min {z.min():.2f} mm, on the top {(z == 0).mean() * 100:.0f} %")
    up()


def up():
    u = np.arange(N) / N
    land = 1 - HOLD
    end = land + SLIDE_END * HOLD
    rise = RISE_MM * OPEN / 16.0                         # pattern units: opening 15 = the 16 mm span of Healthy human
    u_w = 0.5 ** (1 / SKEW) * land                       # widest opening, where grinding_glide has it
    z = np.zeros(N)
    a = u < u_w
    z[a] = -OPEN * np.sin(np.pi / 2 * u[a] / u_w) ** 2
    z[~a] = np.minimum(0.0, PchipInterpolator([u_w, land, end, 1.0, 1.05], [-OPEN, -rise, 0.0, 0.0, 0.0])(u[~a]))
    x = PchipInterpolator([-0.05, 0.0, 0.12, 0.6, land, end, 1.0, 1.05], [0.0, 0.0, -0.25 * W, -W, -G_UP, 0.0, 0.0, 0.0])(u)
    d = pd.DataFrame(dict(x_mm=x, y_mm=Y_PER_Z * z, z_mm=z, roll_rad=0.0, pitch_rad=0.0, yaw_rad=0.0))
    d.to_csv(OUT_UP, index=False, float_format="%.4f")
    print(f"{OUT_UP}: x {x.min():.2f}..{x.max():.2f} mm, lands {G_UP * 3.35:.1f} mm out (x 3.35) and {RISE_MM} mm low")


if __name__ == "__main__":
    main()
