"""The controller as a small simulation, with a spring as food (not a robot run).

Eqs. (1) to (4) of the report: three coupled phase and amplitude oscillators, the recorded human grinding cycle as shape,
contact that slows the vertical phase, force above 1.5 N that lowers the vertical amplitude and, with learn=True, the peak force of a bite that
sets the depth of the next one. The jaw follows its command with a lag of 0.07 s. Only the vertical force is simulated.
"""
import os

import numpy as np
import pandas as pd

from logs import PATTERNS

T0, G, D = 3.75, 13.0, 3.0                                        # healthy preset: period (s), opening (mm), largest bite depth (mm)
C, ALPHA, K, FC = 4.8, 40.0, 0.3, 0.8                             # coupling (rad/s), rate of the amplitudes (1/s), slowing (1/N), contact threshold (N)
GAIN, F_REFLEX, LAG, WIDTH = 0.15, 1.5, 0.07, 3.35                # lowering of the top (mm/s per N) and its threshold (N), lag (s), sideways scale
W = 2 * np.pi / T0


def cycle():
    """phase, height c from 0 (open) to 1 (closed), sideways and front-back position in mm, 0 at the top of the bite; 8 harmonics as in the controller"""
    d = pd.read_csv(os.path.join(PATTERNS, "healthy_human_grinding.csv")); n = len(d); th = 2 * np.pi * np.arange(n) / n; g = np.linspace(0, 2 * np.pi, 3601)
    B = lambda a: np.stack([np.ones_like(a)] + [f(k * a) for k in range(1, 9) for f in (np.cos, np.sin)], axis=-1); fit = lambda v: B(g) @ np.linalg.lstsq(B(th), v, rcond=None)[0]
    cz = 1 + np.minimum(0, fit(d.z_mm.values / -d.z_mm.min())); cx = WIDTH * fit(d.x_mm.values); cy = (G + D) * fit(d.y_mm.values / -d.z_mm.min()); top = np.argmax(cz)
    return g, cz, cx - cx[top], cy - cy[top]


def simulate(bites, stiff, touch, food=lambda i: True, learn=False, limit=20.0, dt=0.002):
    """one row per 2 ms: phases counted from the widest opening, amplitude r of the vertical oscillator, jaw position, force, depth in use b, bite number,
    slowing factor s, pull = what the two others add to the vertical phase speed, as a share of the free speed, and the commanded position zc, xc, yc"""
    g, cz, cx, cy = cycle(); opened, closed = g[np.argmin(cz)], g[np.argmax(cz)]; at = lambda c, a: np.interp(a % (2 * np.pi), g, c)
    th = np.full(3, opened); r, b, refl, rtop, peak, F, bite, done, t = 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0; z, x, y = -G, at(cx, opened), at(cy, opened); out, peaks = [], []
    while bite < bites:
        S = G + b * D; h = at(cz, th[0]); opening = (th[0] - closed) % (2 * np.pi) < (opened - closed) % (2 * np.pi)
        if opening:
            refl = rtop * h
        else:
            refl = min(refl + GAIN * max(0.0, F - F_REFLEX) * dt, 0.6 * S); rtop = refl / max(h, 0.2)
        r += ALPHA * ((1 - refl / S) ** 2 - r * r) * r * dt
        zc, xc, yc = -G + r * S * h, at(cx, th[1]), at(cy, th[2]); z += (zc - z) * dt / LAG; x += (xc - x) * dt / LAG; y += (yc - y) * dt / LAG
        F = stiff * max(0.0, z - touch) if food(bite) else 0.0; peak = max(peak, F); s = 1 / (1 + K * max(0.0, F - FC))
        pull = C * (np.sin(th[1] - th[0]) + np.sin(th[2] - th[0])); v = np.array([W * s + pull, W + C * r * np.sin(th[0] - th[1]), W + C * r * np.sin(th[0] - th[2])])
        th = th + v * dt; done += v[0] * dt; t += dt; out.append((t, *(th - opened), r, z, x, y, F, b, bite, s, pull / W, zc, xc, yc))
        if done >= 2 * np.pi:
            done -= 2 * np.pi; bite += 1; peaks.append(peak)
            if learn:
                b = float(np.clip(b - np.clip((peak - limit) / (stiff * D * 0.9), -0.2, 0.2), -1, 1))
            peak = 0.0
    return pd.DataFrame(out, columns=["t", "pz", "px", "py", "r", "z", "x", "y", "F", "b", "bite", "s", "pull", "zc", "xc", "yc"]), peaks


if __name__ == "__main__":                                        # check: does the cycle lengthen by a third of the delay, as in Eq. (4)?
    for name, a in (("food that stays in contact for three bites", dict(bites=7, stiff=5.0, touch=-3.0, food=lambda i: i in (2, 3, 4))), ("stiff food, with the rule from bite to bite", dict(bites=6, stiff=14.0, touch=-1.0, learn=True))):
        d, peaks = simulate(**a); print(name)
        for i, k in d.groupby("bite"):
            A = np.sum(1 - k.s.values) * 0.002; T = len(k) * 0.002; c = k[k.F > FC]
            print(f"  bite {i + 1}: cycle {T:.2f} s, delay {A:.2f} s, longer by {(T - T0) / A if A > 0.01 else 0:.2f} of it; peak {peaks[i]:5.1f} N; contact {len(c) * 0.002:.2f} s; depth {3 * k.b.iloc[0]:.1f} mm; top {k.z.max():.1f} mm; "
                  f"smallest amplitude {k.r.min():.2f}; lag of the vertical phase {np.degrees((k.px - k.pz).max()):.1f} deg; ranges {np.ptp(k.z):.1f} {np.ptp(k.x):.1f} {np.ptp(k.y):.1f} mm")
