"""Figures of the report, drawn at print size (text width 6.5 in) from results/.

    python run_tables.py; python analysis.py; python rule_pair.py; python overview_curves.py     # first: numbers and tables
    python make_figures.py        # all figures; or only some: make_figures.py overview adaptation ...

Writes results/figures/*.pdf and *.png. One colour per meaning: dark grey = crushing, blue = grinding along the human-based path,
orange = grinding along the redesigned path, green = protection. The human-based path is also dashed or hatched, so that the
figures can be read in a black-and-white print.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
import matplotlib.patches
import matplotlib.transforms
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image

from logs import FIGURES, OUT, PIECES, ROOT, TABLES

CRUSH, RECORDED, SLIDE, PROTECT = "#454c57", "#2b7fd4", "#e0580f", "#0a8f7a"
INK, MUTED, FAINT, BAND = "#1d1f23", "#666b73", "#c9ccd1", "#eef0f2"
W = 6.5
DASH, MARK, HATCH = {RECORDED: (0, (3, 1.2))}, {RECORDED: "s"}, {CRUSH: "", RECORDED: "/////", SLIDE: "...."}     # for a print in grey
tint = lambda c: 1 - 0.28 * (1 - np.array(matplotlib.colors.to_rgb(c)))
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "mathtext.fontset": "cm",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "legend.frameon": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.labelcolor": INK, "text.color": INK, "lines.linewidth": 1.4, "pdf.fonttype": 42, "hatch.linewidth": 0.5, "axes.titlelocation": "left", "axes.titlepad": 5,
})
csv = lambda f: pd.read_csv(os.path.join(OUT, f))
N = lambda: json.load(open(os.path.join(OUT, "numbers.json")))


def title(ax, letter, text, x=0.0, y=1.0, pad=5):
    """panel letter in bold and what the panel shows"""
    ax.annotate(letter, (x, y), xycoords="axes fraction", xytext=(0, pad), textcoords="offset points", fontsize=9, va="bottom", fontweight="bold")
    ax.annotate(text, (x, y), xycoords="axes fraction", xytext=(10, pad), textcoords="offset points", fontsize=8.5, va="bottom")


def save(fig, name):
    fig.savefig(os.path.join(FIGURES, name + ".pdf"), dpi=400); fig.savefig(os.path.join(FIGURES, name + ".png"), dpi=220); plt.close(fig)


# ── Fig. 1: the robot, and the controller ────────────────────────────────
def overview():
    H = 2.25; fig = plt.figure(figsize=(W, H)); ph = 1.371                     # the photograph, and its labels
    im = Image.open(os.path.join(ROOT, "docs", "robot.jpg")); iw, ih = im.size; s = H / ih; assert abs(iw * s - ph) < 0.02
    ax = fig.add_axes([0.13 / W, 0, 2.39 / W, 1]); ax.imshow(im, extent=(0, ph, 0, H), interpolation="lanczos"); ax.set(xlim=(0, 2.39), ylim=(0, H)); ax.axis("off")
    for t, q, y in (("three load cells:\nbite force $F$", (0.81, 1.893), 2.06), ("fixed upper jaw", (0.81, 1.76), 1.77), ("place of the food", (0.634, 1.618), 1.61), ("lower jaw", (0.81, 1.483), 1.45),
                    ("moving\nplatform", (0.972, 1.118), 1.17), ("six electric\nactuators", (0.931, 0.606), 0.82)):
        ax.plot([q[0], ph + 0.03], [q[1], y], color="white", lw=2.0, solid_capstyle="round", clip_on=False); ax.plot([q[0], ph + 0.05], [q[1], y], color=INK, lw=0.7); ax.plot(*q, "o", ms=2.6, mfc=INK, mec="white", mew=0.5)
        ax.text(ph + 0.08, y, t, fontsize=7.8, va="center", ha="left", linespacing=1.05)
    o = np.array([ph + 0.36, 0.27])                                          # axes as marked on the platform: x to the right, y towards the viewer
    for d, n in (((0.25, 0.0), "$x$"), ((0.0, 0.25), "$z$"), ((-0.14, -0.11), "$y$")):
        ax.annotate("", o + d, o, arrowprops=dict(arrowstyle="-|>", lw=0.9, color=INK, mutation_scale=7, shrinkA=0, shrinkB=0)); ax.text(*(o + 1.33 * np.array(d)), n, ha="center", va="center", fontsize=9)
    # the controller, in inches: from the rhythm to the movement (top), and what the bite force changes (bottom)
    d = fig.add_axes([2.52 / W, 0, 3.98 / W, 1]); d.set(xlim=(-0.012, 3.968), ylim=(0, H)); d.axis("off"); d.set_aspect("equal"); GREY, TEAL = "#e9edf2", "#d5ece8"
    block = lambda x, y, w, h, fc: d.add_patch(matplotlib.patches.FancyBboxPatch((x + 0.04, y + 0.04), w - 0.08, h - 0.08, boxstyle="round,pad=0.04,rounding_size=0.05", fc=fc, ec=MUTED, lw=0.7, zorder=3))
    text = lambda x, y, t, size=7.5, **k: d.text(x, y, t, **{**dict(fontsize=size, ha="center", va="center", zorder=6, linespacing=1.08), **k})

    def arrow(p, c=INK, lw=1.0, st="-|>"):
        p = np.array(p, float)
        if len(p) > 2:
            d.plot(*p[:-1].T, color=c, lw=lw, solid_joinstyle="miter", solid_capstyle="butt", zorder=2)
        d.annotate("", p[-1], p[-2], arrowprops=dict(arrowstyle=st, color=c, lw=lw, mutation_scale=7.5, shrinkA=0, shrinkB=0), zorder=5)
    yt, ht = 1.10, 1.08; X = [(0.0, 1.22), (1.36, 0.94), (2.44, 1.46)]
    for (x, w), t in zip(X, ("Rhythm", "Path", "Jaw and food")):
        block(x, yt, w, ht, GREY); text(x + w / 2, yt + ht - 0.12, t, 8.5, fontweight="bold")
    yo, r = 1.60, 0.135                                                      # rhythm: z in the middle, coupled with x and with y, as in Eq. (1)
    for x, n, q in ((0.21, "x", 62), (0.61, "z", 40), (1.01, "y", 62)):
        d.add_patch(plt.Circle((x, yo), r, fc="white", ec=MUTED, lw=1.1, zorder=4)); q = np.deg2rad(q); d.plot(x + r * np.cos(q), yo + r * np.sin(q), "o", ms=3.6, color=INK, zorder=6); text(x, yo - 0.005, rf"$\theta_{n}$", 8.5)
    for x in (0.41, 0.81):
        arrow([(x - 0.058, yo), (x + 0.058, yo)], st="<|-|>", lw=0.8); text(x, yo + 0.12, "$C$")
    text(0.61, 1.27, "three oscillators,\ncoupled through $z$")
    p = csv("paths.csv"); x0, y0, sx, sz = 2.10, 1.87, 0.062, 0.027           # path: the two recorded cycles, front view
    for k, c in (("crushing", CRUSH), ("recorded", RECORDED)):
        v, z = p[k + "_x"].values, p[k + "_z"].values; v = v - np.median(v[z >= z.max() - 0.05]); d.plot(x0 + sx * v, y0 + sz * (z - z.max()), color=c, lw=1.3, zorder=5)
    text(1.83, 1.33, "stored cycles:"); text(1.60, 1.205, "grind", color=RECORDED, fontweight="bold"); text(2.05, 1.205, "crush", color=CRUSH, fontweight="bold"); arrow([(1.765, 1.205), (1.875, 1.205)], lw=0.7, st="<|-|>")
    q = csv("overview_curves.csv"); a, f = q[q.curve == "food"], q[q.curve == "free"]; x0, x1, t1 = 2.62, 3.72, a.t_s.max(); f = f[f.t_s <= t1]; tx = lambda t: x0 + (x1 - x0) * t / t1     # height and force, simulated
    hz = lambda z: 1.60 + 0.30 * (z + 13) / 16; hf = lambda F: 1.21 + 0.25 * F / a.F_N.max()
    d.plot(tx(f.t_s), hz(f.z_mm), color="#a9aeb6", lw=0.9, zorder=4); d.plot(tx(a.t_s), hz(a.z_mm), color=INK, lw=1.2, zorder=5); d.plot(tx(a.t_s), hf(a.F_N), color=PROTECT, lw=1.1, zorder=5)
    d.plot([x0, x1], [hf(20)] * 2, color=INK, lw=0.6, ls=(0, (4, 2)), zorder=4); text(2.545, 1.75, "$z$", 8.5); text(2.545, 1.25, "$F$", 8.5, color=PROTECT); text(3.79, hf(20), "$F^*$", 8)
    yb, hb = 0.21, 0.70                                                      # bottom row: what the bite force changes
    for x, w, t, l in ((0.0, 1.22, "Within a bite", "force slows $\\theta_z$, lowers\nthe top; a sudden loss\nstops the closing"), (1.36, 1.10, "Bite to bite", "peak force, compared\nwith the target $F^*$,\nsets the depth"), (2.60, 1.22, "Food to food", "stiffness moves the\npath from crushing to\ngrinding, or back")):
        block(x, yb, w, hb, TEAL); text(x + w / 2, yb + hb - 0.125, t, 8.5, fontweight="bold"); text(x + w / 2, yb + 0.265, l)
    arrow([(1.22, 1.64), (1.36, 1.64)], lw=1.5); arrow([(2.30, 1.64), (2.44, 1.64)], lw=1.5)
    arrow([(0.61, yb + hb), (0.61, yt)]); text(0.66, 1.005, "$s_z,\\ r_z$", 8.5, ha="left"); arrow([(1.62, yb + hb), (1.62, yt)]); text(1.67, 1.005, "$b$", 8.5, ha="left")
    arrow([(2.80, yb + hb), (2.80, 1.005), (2.10, 1.005), (2.10, yt)]); text(2.055, 1.0, "$m$", 8.5, ha="right")
    e = 3.945; d.plot([3.60, 3.60, e, e, 0.61], [yt, 1.005, 1.005, 0.12, 0.12], color=PROTECT, lw=1.2, zorder=1)
    for x in (0.61, 1.91, 3.21):
        arrow([(x, 0.12), (x, yb)], PROTECT, 1.2)
    text(1.26, 0.055, "bite force $F$", color=PROTECT)
    fig.text(0.0, 0.985, "a", fontsize=9, fontweight="bold", va="top"); fig.text(2.40 / W, 0.985, "b", fontsize=9, fontweight="bold", va="top"); save(fig, "fig_overview")


# ── Fig. 2: the chewing follows the food ─────────────────────────────────
def adaptation():
    fig = plt.figure(figsize=(W, 2.08)); L = [0.066, 0.395, 0.76]; w = 0.25; b, h = 0.185, 0.66
    ax = fig.add_axes([L[0], b, w, h]); q = csv("law_cycles.csv")
    ax.plot(q.A, q.stretch, "o", ms=1.7, mec="none", mfc="#7b8492", alpha=0.35, rasterized=True); x = np.array([0, 3.75])
    ax.plot(x, x / 3, color=INK, lw=1.5); ax.plot(x, x, color=MUTED, lw=1.0, ls=(0, (4, 2)))
    ax.set(xlim=(0, 3.75), ylim=(-0.1, 1.6), xlabel="delay without coupling, $A$ (s)", ylabel="cycle longer by (s)", xticks=[0, 1, 2, 3], yticks=[0, 0.5, 1, 1.5])
    ax.text(1.68, 1.44, "no coupling:\nslope 1", fontsize=7.5, color=MUTED, ha="left", va="center"); ax.annotate("predicted:\nslope 1/3", (2.55, 2.55 / 3), (3.0, 0.40), fontsize=7.5, ha="center", va="center", arrowprops=dict(arrowstyle="-", lw=0.6, color=INK, shrinkB=1))
    title(ax, "a", "Within a bite", x=-0.13)
    ax = fig.add_axes([L[1], b, w, h]); r = pd.read_csv(os.path.join(TABLES, "force_regulation_runs.csv")); r = r[r.included]; x = np.array([1.5, 130])     # one dot per run
    ax.fill_between(x, 0.8 * x, 1.2 * x, color="#dfe3e7", lw=0); ax.plot(x, x, color=INK, lw=0.7); ax.plot(r.limit, r.ratio * r.limit, "o", ms=3.2, mfc="none", mec=PROTECT, mew=0.6, alpha=0.8)
    ax.set(xscale="log", yscale="log", xlim=x, ylim=x, xticks=[2, 5, 10, 30, 100], xticklabels=["2", "5", "10", "30", "100"], yticks=[2, 5, 10, 30, 100], yticklabels=["2", "5", "10", "30", "100"], xlabel="target force $F^*$ (N)", ylabel="median of last 5 peaks (N)"); ax.minorticks_off()
    ax.text(1.8, 112, f"{100 * (abs(r.ratio - 1) <= 0.2).mean():.0f} % of {len(r)} runs\nwithin \u00b120 %", fontsize=7.5, va="top", ha="left")
    title(ax, "b", "From bite to bite", x=-0.13)
    s = pd.read_csv(os.path.join(TABLES, "adaptation_run_20261215-171430_bites.csv")); i = np.arange(1, len(s) + 1); e1, e2 = [np.where(np.diff(s.phase))[0][j] + 1.5 for j in (0, 1)]
    w = 0.235; a1, a2 = fig.add_axes([L[2], b + 0.315, w, 0.345]), fig.add_axes([L[2], b, w, 0.25])
    for a in (a1, a2):
        a.axvspan(e1, e2, color="#e6e9ed", lw=0); a.set_xlim(0.3, len(s) + 0.7)
    a1.set_yscale("log"); a1.axhline(15, color=INK, lw=0.7, ls=(0, (4, 2))); a1.plot(i, s.k_read, "o", ms=3.6, color=CRUSH)
    a1.set(ylim=(3.6, 150), yticks=[5, 15, 50], yticklabels=["5", "15", "50"], xticklabels=[], ylabel="stiffness\n(N/mm)"); a1.minorticks_off(); a1.tick_params(axis="x", length=0)
    for x0, t in (((0.3 + e1) / 2, "wax"), ((e1 + e2) / 2, "silicone"), ((e2 + len(s) + 0.7) / 2, "wax")):
        a1.text(x0, 145, t, fontsize=7.5, ha="center", va="top")
    a2.step(i, s["mix"], where="mid", color=RECORDED, lw=1.4); a2.plot(i, s["mix"], "o", ms=3, color=RECORDED); a2.set(ylim=(-0.14, 1.14), yticks=[0, 1], yticklabels=["crush", "grind"], xticks=[1, 5, 10, 15, 20], xlabel="bite of the run", ylabel="blend $m$")
    a1.yaxis.set_label_coords(-0.15, 0.5); a2.yaxis.set_label_coords(-0.245, 0.5)
    title(a1, "c", "From food to food", x=-0.13); save(fig, "fig_adaptation")


# ── Fig. 3: real food, and the jaw when food gives way ───────────────────
FOODS = [("crisps", 10, "crisps"), ("biscuit", 70, "biscuit"), ("cheese", 60, "cheese"), ("carrot", 20, "carrot")]     # name in the table, largest tick (N), label


def protection():
    n = N(); fig = plt.figure(figsize=(W, 2.35)); b, h = 0.167, 0.70; tr = csv("food_traces.csv"); gap = 0.034; hh = (h - 3 * gap) / 4; axes = []
    for i, (food, top, name) in enumerate(FOODS):
        ax = fig.add_axes([0.062, b + (3 - i) * (hh + gap), 0.285, hh]); g = tr[(tr.food == food) & (tr.t <= 40)]; F = n["food"]["traces"][food]; axes.append(ax)
        if F["limit"] <= 20:
            ax.axhline(F["limit"], color=INK, lw=0.7, ls=(0, (4, 2)))
        ax.fill_between(g.t, 0, g.force.clip(lower=0), color=CRUSH, alpha=0.18, lw=0); ax.plot(g.t, g.force, color=CRUSH, lw=0.9)
        for t0, _ in F["events"]:
            if t0 <= 40:
                ax.plot([t0], [top * 1.30], "v", ms=4.2, color=PROTECT, clip_on=False)
                ax.text(t0 + 1.1, top * 1.31, "unloading rule" if i == 0 else "", fontsize=7.5, color=PROTECT, va="center")
        ax.text(40, top * 1.62, f"{name}, limit {F['limit']:.0f} N", fontsize=7.5, ha="right", va="top"); ax.set(xlim=(0, 40.5), ylim=(-0.04 * top, top * 1.62), yticks=[0, top], xticks=[0, 10, 20, 30, 40])
        if i < 3:
            ax.set_xticklabels([]); ax.tick_params(axis="x", length=0)
    axes[-1].set_xlabel("time (s)"); fig.text(0.0085, b + h / 2, "bite force (N)", fontsize=8, rotation=90, va="center", ha="left"); title(axes[0], "a", "Force on real food", x=-0.12)
    u = n["unloading"]; t = csv("unloading_traces.csv"); fall, rule, turn = u["fall_s"]["median"], u["rule_s"]["median"], u["turn_s"]["median"]
    a1, a2 = fig.add_axes([0.435, b + 0.395, 0.235, h - 0.395]), fig.add_axes([0.435, b, 0.235, 0.345])
    for a in (a1, a2):
        a.axvspan(0, fall, color="#d5ece8", lw=0); a.axvspan(fall, rule, color="#b3dcd5", lw=0); a.axvspan(rule, turn, color="#8fcbc1", lw=0); a.set_xlim(-0.2, 0.6)
    a1.fill_between(t.t, t.force_q1, t.force_q3, color=CRUSH, alpha=0.2, lw=0); a1.plot(t.t, t.force_med, color=CRUSH); a1.set(ylim=(0, 118), yticks=[0, 50, 100], xticklabels=[], ylabel="force\n(% of peak)"); a1.tick_params(axis="x", length=0)
    a2.plot(t.t, t.plan_med, color=MUTED, ls=(0, (4, 2)), lw=1.2); a2.fill_between(t.t, t.jaw_q1, t.jaw_q3, color=PROTECT, alpha=0.22, lw=0); a2.plot(t.t, t.jaw_med, color=PROTECT, lw=1.6)
    a2.set(ylim=(-2.4, 5.0), yticks=[-2, 0, 2, 4], xticks=[-0.2, 0, 0.2, 0.4, 0.6], xlabel="time after the force peak (s)", ylabel="jaw height\n(mm)"); a2.text(0.59, 4.75, "planned", fontsize=7.5, ha="right", va="top", color=MUTED); a2.text(0.59, 0.95, "measured", fontsize=7.5, ha="right", va="bottom", color=PROTECT)
    for a in (a1, a2):
        a.yaxis.set_label_coords(-0.20, 0.5)
    for x, s in ((fall / 2, "1"), ((fall + rule) / 2, "2"), ((rule + turn) / 2 + 0.002, "3")):
        a1.text(x, 117, s, fontsize=7.5, ha="center", va="top", fontweight="bold")
    title(a1, "b", "Food gives way: median event", x=-0.27)
    ax = fig.add_axes([0.745, b, 0.245, h]); e = csv("unloading_events.csv").sort_values("planned_mm").reset_index(drop=True); y = np.arange(1, len(e) + 1); c = e.carrot.values.astype(bool)
    ax.hlines(y, e.rise_mm, e.planned_mm, color=FAINT, lw=0.9); ax.plot(e.planned_mm, y, "o", ms=3.2, mfc="white", mec=MUTED, mew=0.9); ax.plot(e.rise_mm[~c], y[~c], "o", ms=3.4, color=PROTECT); ax.plot(e.rise_mm[c], y[c], "D", ms=3.9, mfc=INK, mec=INK)
    ax.set(xlim=(-0.3, 10.8), ylim=(0, 32.5), yticks=[1, 10, 20, 31], xticks=[0, 2, 4, 6, 8, 10], xlabel="rise after the force peak (mm)", ylabel="event"); ax.yaxis.set_label_coords(-0.13, 0.5)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.2, mfc="white", mec=MUTED, mew=0.9, label="planned"), Line2D([], [], ls="", marker="o", ms=3.4, color=PROTECT, label="measured"), Line2D([], [], ls="", marker="D", ms=3.9, color=INK, label="on carrot")], loc="lower right", bbox_to_anchor=(1.03, 0.0), handlelength=0.8, handletextpad=0.4, labelspacing=0.25, borderpad=0)
    title(ax, "c", "31 events in mid-closing", x=-0.12); save(fig, "fig_protection")


# ── Appendix: the probe ──────────────────────────────────────────────────
def app_probe():
    n = N(); fig = plt.figure(figsize=(W, 2.15)); b, h = 0.185, 0.665; L = [0.066, 0.395, 0.74]; w = 0.25
    ax = fig.add_axes([L[0], b, w, h]); r = csv("rigid_object.csv"); ax.axhline(100, color=INK, lw=0.8); ax.text(2.95, 96, "limit", fontsize=7.5, ha="center", va="top")
    for run, g in r.groupby("run"):
        kind = g.group.iloc[0]; g = g[g.bite <= (3 if run == "20261109-143837" else 9)]
        st = dict(color=MUTED, marker="s", ms=3.3, lw=1.0) if kind == "no probe" else dict(color=PROTECT, marker="o", ms=3.4, lw=1.2) if kind == "probe and ramp" else dict(color=PROTECT, marker="o", ms=3.4, lw=0.9, mfc="white", ls=(0, (3, 1.5)))
        ax.plot(g.bite, g.peak, **st)
    ax.set(xlim=(0.5, 9.6), ylim=(0, 252), yticks=[0, 50, 100, 150], xticks=range(1, 10), xlabel="bite of the run", ylabel="peak force (N)")
    ax.legend(handles=[Line2D([], [], color=MUTED, marker="s", ms=3.3, lw=1, label="full depth from bite 1"), Line2D([], [], color=PROTECT, marker="o", ms=3.4, lw=1.2, label="probe, then capped steps"), Line2D([], [], color=PROTECT, marker="o", ms=3.4, mfc="white", lw=0.9, ls=(0, (3, 1.5)), label="first version of the probe")], loc="upper right", bbox_to_anchor=(1.03, 1.04), handlelength=1.9, labelspacing=0.2, borderpad=0)
    title(ax, "a", "Metal, firmware as received", x=-0.13)
    ax = fig.add_axes([L[1], b, w, h]); q = csv("bite_convergence.csv"); q = q[q.probe & (q.bite <= 9)]; ax.axhspan(0.8, 1.2, color=BAND, lw=0); ax.axhline(1, color=INK, lw=0.7)
    for _, g in q.groupby("run"):
        fast = g.feedforward.iloc[0]; ax.plot(g.bite, g.ratio, color=PROTECT if fast else MUTED, ls="-" if fast else (0, (3, 1.5)), lw=0.8, alpha=0.7)
    m = q.groupby("bite").ratio.median(); ax.plot(m.index, m.values, "o-", color=INK, ms=3.8, lw=1.6)
    ax.set(xlim=(0.4, 9.6), ylim=(0, 1.75), xticks=range(1, 10), yticks=[0, 0.5, 1, 1.5], xlabel="bite of the run", ylabel="peak force / limit")
    ax.legend(handles=[Line2D([], [], color=MUTED, lw=1, ls=(0, (3, 1.5)), label="as received"), Line2D([], [], color=PROTECT, lw=1, label="present"), Line2D([], [], color=INK, marker="o", ms=3.8, lw=1.6, label="median")], loc="lower right", bbox_to_anchor=(1.0, 0.02), handlelength=1.6, labelspacing=0.2, borderpad=0)
    title(ax, "b", f"{q.run.nunique()} runs with the probe", x=-0.13)
    ax = fig.add_axes([L[2], b, w, h]); s = csv("overshoot_bites.csv"); s = s[(s.ratio >= 0.5) & s.travel_mm.notna()]; o = n["overshoot"]["travel"]; ax.axhspan(0.8, 1.2, color=BAND, lw=0); ax.axhline(1, color=INK, lw=0.7)
    for v in (1, 2):
        ax.plot([v, v], [0.4, 2.12], color=MUTED, lw=0.7, ls=(0, (3, 2)))
    hi = s.ratio > 1.2; ax.plot(s.travel_mm[~hi], s.ratio[~hi], "o", ms=2.4, mec="none", mfc="#7b8492", alpha=0.45, rasterized=True); ax.plot(s.travel_mm[hi], s.ratio[hi], "o", ms=2.8, mec="none", mfc=INK, alpha=0.85, rasterized=True)
    ax.set_xscale("log"); ax.set(xlim=(0.22, 60), ylim=(0.4, 2.45), xticks=[0.3, 1, 2, 5, 20], xticklabels=["0.3", "1", "2", "5", "20"], yticks=[0.5, 1, 1.5, 2], xlabel="travel to the limit (mm)", ylabel="peak force / limit"); ax.minorticks_off()
    for x, k in ((0.47, "0-1"), (1.414, "1-2"), (11, "2-1000")):
        ax.text(x, 2.43, f"{100 * o[k]['share']:.0f}\u2009%", fontsize=7.5, ha="center", va="top", fontweight="bold")
    ax.text(58, 2.2, "of bites above 1.2", fontsize=7.5, ha="right", va="top", color=MUTED)
    title(ax, "c", "No probe, present firmware", x=-0.13); save(fig, "fig_app_probe")


def app_pair():
    fig = plt.figure(figsize=(W, 1.95)); b, h = 0.205, 0.625; tr = csv("rule_pair_traces.csv"); e = csv("rule_pair_events.csv"); e = e[e.run.isin(["20261102-151344", "20261102-155225"])]
    a1, a2, a3 = (fig.add_axes([x, b, w, h]) for x, w in ((0.065, 0.25), (0.400, 0.25), (0.745, 0.245))); ls = dict(off=(0, (4, 1.5)), on="-"); col = dict(off=CRUSH, on=PROTECT)
    for r in ("off", "on"):
        g = tr[tr.rule == r]; t0 = e[(e.rule == r) & (e.cycle == 1)].t.iloc[0]
        a1.plot(g.t, g.force, color=col[r], lw=1.4, ls=ls[r]); a2.plot(g.t, g.target, color=col[r], lw=1.4, ls=ls[r]); a2.plot(g.t, g.plan, color=col[r], lw=0.7, ls=(0, (1.5, 1.5)))
        a1.plot([t0], [92], "v", ms=4.2, color=col[r], clip_on=False); a2.plot([t0], [g.target[(g.t - t0 + 0.02).abs().idxmin()] + 1.0], "v", ms=4.2, color=col[r])
        q = e[(e.rule == r)]; a3.plot(q.planned_mm, q.rise_mm, "o" if r == "on" else "s", ms=4.2, color=col[r], mec="white", mew=0.4, clip_on=False, zorder=3)
    a1.set(xlim=(1.2, 3.4), ylim=(-3, 95), yticks=[0, 25, 50, 75], xlabel="time (s)", ylabel="bite force (N)"); a2.set(xlim=(1.2, 3.4), ylim=(384.5, 396), yticks=[386, 390, 394], xlabel="time (s)", ylabel="target height (mm)")
    a3.plot([0, 5.2], [0, 5.2], color=MUTED, lw=0.7, ls=(0, (4, 2))); a3.axvline(2, color=FAINT, lw=0.7); a3.set(xlim=(0, 5.4), ylim=(-0.12, 5.2), xticks=[0, 1, 2, 3, 4, 5], yticks=[0, 1, 2, 3, 4, 5], xlabel="planned rise left (mm)", ylabel="further rise (mm)")
    title(a1, "a", "Force, first bite", x=-0.2); title(a2, "b", "Target height, first bite", x=-0.22); title(a3, "c", "All breaks of the two runs", x=-0.2)
    fig.legend(handles=[Line2D([], [], color=col[r], lw=1.6, ls=ls[r], marker="s" if r == "off" else "o", ms=4, label=t) for r, t in (("off", "without the unloading rule"), ("on", "with the unloading rule"))], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), columnspacing=2.2, handlelength=2.6, borderpad=0.1)
    save(fig, "fig_app_pair")


PATHS = [("crushing", "crushing", CRUSH, "H crush soft 5"), ("recorded", "human-based grinding path", RECORDED, "H recorded soft 5"), ("redesigned", "redesigned grinding path", SLIDE, "H slide soft 5")]


# ── Fig. 4: a grinding path that slides under load ───────────────────────
SOFT_BAR = "20261218-202219"      # softer silicone bar than the other four runs
def path():
    fig = plt.figure(figsize=(W, 2.2)); b, h = 0.18, 0.61; p = csv("paths.csv"); s = csv("slide_bites.csv"); s = s[s.peak_N >= 1.5]
    ax = fig.add_axes([0.06, b, 0.225, h]); ax.axhspan(-1, 0.45, color=BAND, lw=0); ax.text(-9.1, -0.93, "last 1 mm", fontsize=7.5, color=MUTED, ha="left", va="bottom")
    for k, _, c, _ in PATHS:
        x, z = p[k + "_x"].values, p[k + "_z"].values; ax.plot(x - np.median(x[z >= z.max() - 0.05]) * (k != "redesigned"), z - z.max(), color=c, lw=1.6, ls=DASH.get(c, "-"))
        x = x - np.median(x[z >= z.max() - 0.05]) * (k != "redesigned"); up = np.gradient(z) > 0; q = np.where(up & (z - z.max() < dict(crushing=-2.6, recorded=-3.6, redesigned=-2.4)[k]))[0][-1]
        ax.annotate("", (x[q + 40], z[q + 40] - z.max()), (x[q], z[q] - z.max()), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.8, mutation_scale=9, shrinkA=0, shrinkB=0))
    ax.set(xlim=(-9.3, 1.6), ylim=(-7, 0.45), yticks=[0, -2, -4, -6], xticks=[-8, -6, -4, -2, 0], xlabel="lateral position $x$ (mm)", ylabel="height below top (mm)")
    title(ax, "a", "Three jaw paths", x=-0.22)
    ax = fig.add_axes([0.345, b, 0.15, h]); rng = np.random.default_rng(1)
    for i, (_, _, c, k) in enumerate(PATHS):
        v = s[s.condition == k].slide_mm.values; ax.plot(i + rng.uniform(-0.27, 0.27, len(v)), v, "o", ms=1.7, mec="none", mfc=c, alpha=0.4, rasterized=True); ax.hlines(np.median(v), i - 0.36, i + 0.36, color=c, lw=2.2); ax.text(i, 8.05, f"{np.median(v):.1f}", ha="center", va="center", fontsize=8, fontweight="bold", color=c)
    ax.set(xlim=(-0.55, 2.55), ylim=(0, 8.4), xticks=[0, 1, 2], xticklabels=["crush", "\nhuman-based", "redesigned"], yticks=[0, 2, 4, 6, 8], ylabel="slide under load (mm)"); ax.tick_params(axis="x", length=0, pad=2, labelsize=7); title(ax, "b", "Slide on food", x=-0.3)
    ax = fig.add_axes([0.565, b, 0.16, h]); q = csv("silicone_bites.csv")
    for k, _, c, _ in PATHS[1:]:
        v = q[(q.path == k) & (q.run != SOFT_BAR)]; ax.plot(v.peak_N, v.side_N, MARK.get(c, "o"), ms=3.6, mfc=c, mec="white", mew=0.4)
        v = q[(q.path == k) & (q.run == SOFT_BAR)]; ax.plot(v.peak_N, v.side_N, MARK.get(c, "o"), ms=3.4, mfc="white", mec=c, mew=0.9)
    ax.text(45, 11.4, "softer\nbar", fontsize=7, color=SLIDE, ha="center", va="bottom", linespacing=1.0)
    ax.set(xlim=(0, 92), ylim=(0, 24), xticks=[0, 40, 80], yticks=[0, 5, 10, 15, 20], xlabel="bite force (N)", ylabel="sideways force (N)"); title(ax, "c", "Sideways force", x=-0.3)
    ax = fig.add_axes([0.80, b, 0.19, h]); mx = csv("mixing.csv")
    for k, _, c, cond in PATHS:
        g = mx[(mx.condition == cond) & (mx.cycles <= 50)]; full = g.groupby("cycles").piece.nunique(); g = g[g.cycles.isin(full[full >= 4].index)].groupby("cycles").viewgum; x = np.r_[0, g.mean().index]
        ax.fill_between(x, np.r_[0, g.min()], np.r_[0, g.max()], color=c, alpha=0.13, lw=0); ax.plot(x, np.r_[0, g.mean()], color=c, ls=DASH.get(c, "-")); ax.plot(x, np.r_[0, g.mean()], MARK.get(c, "o"), ms=2.6, color=c)
    ax.set(xlim=(0, 51), ylim=(0, 82), xticks=[0, 10, 20, 30, 40, 50], yticks=[0, 20, 40, 60, 80], xlabel="chewing cycles", ylabel="mixing (%)"); title(ax, "d", "Mixing of soft food", x=-0.26)
    fig.legend(handles=[Line2D([], [], color=c, lw=2, ls=DASH.get(c, "-"), label=t) for _, t, c, _ in PATHS], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.005), columnspacing=2.2, handlelength=2.0, borderpad=0.1)
    save(fig, "fig_path")


# ── Fig. 5: the mixing test ──────────────────────────────────────────────
CELLS = [("H crush stiff 15", "healthy", CRUSH, "stiff\nthick"), ("H crush stiff 5", "healthy", CRUSH, "stiff\nthin"), ("H crush soft 5", "healthy", CRUSH, "soft\nthin *"), ("H recorded soft 5", "healthy", RECORDED, "soft\nthin *"),
         ("H slide soft 5", "healthy", SLIDE, "soft\nthin"), ("H slide soft 15", "healthy", SLIDE, "soft\nthick"),
         ("E crush stiff 15", "elderly", CRUSH, "stiff\nthick\n(ridge)"), ("E slide stiff 15", "elderly", SLIDE, "stiff\nthick"), ("E slide soft 5", "elderly", SLIDE, "soft\nthin"), ("T crush stiff 5", "TMD", CRUSH, "stiff\nthin"), ("T crush soft 5", "TMD", CRUSH, "soft\nthin")]
XPOS = [0, 1, 2, 3, 4, 5, 6.35, 7.35, 8.35, 9.7, 10.7]
CHANGES = [("Food", [("stiff \u2192 soft", "healthy, crushing", "H crush stiff 5", "H crush soft 5"), ("stiff \u2192 soft", "TMD, crushing", "T crush stiff 5", "T crush soft 5")]),
           ("Path", [("crushing \u2192 human-based grinding", "healthy, soft", "H crush soft 5", "H recorded soft 5"), ("crushing \u2192 redesigned grinding", "healthy, soft", "H crush soft 5", "H slide soft 5"), ("human-based \u2192 redesigned grinding", "healthy, soft", "H recorded soft 5", "H slide soft 5")]),
           ("Preset", [("healthy \u2192 TMD", "crushing, stiff", "H crush stiff 5", "T crush stiff 5"), ("healthy \u2192 TMD", "crushing, soft", "H crush soft 5", "T crush soft 5"), ("healthy \u2192 elderly", "redesigned grinding, soft", "H slide soft 5", "E slide soft 5")])]   # thin pieces; one thing changes in each row; all comparisons with their intervals: Table A5


def feeding():
    H = 3.92; fig = plt.figure(figsize=(W, H)); mx = csv("mixing.csv")
    ax = fig.add_axes([0.088, 0.622, 0.904, 0.212]); ax.set(xlim=(-0.6, 11.3), ylim=(0, 100)); at = lambda x: 0.088 + 0.904 * (x + 0.6) / 11.9
    for (k, _, c, lab), x in zip(CELLS, XPOS):                    # a photograph of the median piece, and the five scores
        g = mx[(mx.condition == k) & (mx.cycles == 50)].sort_values("viewgum"); v = g.viewgum.values; med = g.iloc[len(g) // 2].label
        ax.bar(x, v.mean(), 0.62, fc=tint(c), ec=c, hatch=HATCH[c], lw=0); ax.hlines(v.mean(), x - 0.31, x + 0.31, color=c, lw=1.8); ax.plot(x + np.linspace(-0.18, 0.18, 5), v, "o", ms=3.2, color=c, mec="white", mew=0.4)
        ax.text(x, v.max() + 4, f"{v.mean():.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        im = Image.open(os.path.join(PIECES, f"{med}_50_A.png")).convert("RGBA"); im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB")
        ia = fig.add_axes([at(x) - 0.037, 0.842, 0.074, 0.105]); ia.imshow(im); ia.axis("off")
    ax.set(xticks=XPOS, xticklabels=[c[3] for c in CELLS], yticks=[0, 25, 50, 75, 100], ylabel="mixing after\n50 cycles (%)"); ax.tick_params(axis="x", length=0, pad=2)
    for x0, x1, t in ((-0.4, 5.4, "healthy preset"), (5.95, 8.75, "elderly preset"), (9.25, 11.15, "TMD preset")):
        fig.text(at((x0 + x1) / 2), 0.968, t, ha="center", va="bottom", fontsize=8.5); fig.add_artist(Line2D([at(x0), at(x1)], [0.962, 0.962], color=MUTED, lw=0.7))
    fig.text(0.006, 0.968, "a", fontsize=9, fontweight="bold", va="bottom")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=tint(c), ec=c, hatch=HATCH[c], lw=0, label=t) for c, t in ((CRUSH, "crushing"), (RECORDED, "human-based grinding"), (SLIDE, "redesigned grinding"))], loc="upper left", bbox_to_anchor=(-0.006, 1.06), fontsize=7, handlelength=0.9, handletextpad=0.4, handleheight=0.8, labelspacing=0.2, borderpad=0)
    ct = csv("contrasts.csv"); ct = ct[ct.score == "viewgum"].set_index(["a_cond", "b_cond"]); x0, w = 0.458, 0.152; a = fig.add_axes([x0, 0.089, w, 0.400]); y = 0
    tr = matplotlib.transforms.blended_transform_factory(fig.transFigure, a.transData); lab = lambda x, y, t, **k: a.text(x, y, t, transform=tr, va="center", **{"fontsize": 7.5, **k})
    for g, rows in CHANGES:
        if y < 0:
            fig.add_artist(Line2D([0.006, x0 + w + 0.055], [y + 0.36] * 2, transform=tr, color=FAINT, lw=0.5)); y -= 0.3
        lab(0.006, y, g, fontweight="bold")
        for what, where, p, q in rows:                            # an arrow from the mean before to the mean after; coloured if the 95 % interval of the difference excludes zero
            r = ct.loc[(p, q)]; clear = r.lo * r.hi > 0; c = (PROTECT if r["diff"] > 0 else "#b3261e") if clear else "#9a9fa7"; up = 1 if r["diff"] > 0 else -1
            a.annotate("", (r.b, y), (r.a, y), arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.2", color=c, lw=2.0 if clear else 1.3, shrinkA=0, shrinkB=0), zorder=3)
            a.plot(r.a, y, "o", ms=3.6, color=c, mec="white", mew=0.4, zorder=4)
            for v, d in ((r.a, -up), (r.b, up)):
                a.annotate(f"{v:.0f}", (v, y), xytext=(4 * d, 0), textcoords="offset points", ha="left" if d > 0 else "right", va="center", fontsize=7, color=INK if clear else MUTED)
            lab(0.066, y, what); lab(0.447, y, where, color=MUTED, fontsize=7, ha="right")
            lab(x0 + w + 0.055, y, f"{r['diff']:+.0f}".replace("-", "\u2212"), ha="right", color=c if clear else MUTED, fontweight="bold" if clear else "normal"); y -= 1
    a.set(ylim=(y + 0.4, 0.6), yticks=[], xlim=(-6, 82), xticks=[0, 25, 50, 75], xlabel="mixing after 50 cycles (%)"); a.spines["left"].set_visible(False)
    for v in (0, 25, 50, 75):
        a.axvline(v, color=BAND, lw=0.7, zorder=0)
    fig.text(0.006, 0.512, "b", fontsize=9, fontweight="bold", va="bottom"); fig.text(0.030, 0.512, "What changes the mixing (thin pieces)", fontsize=8.5, va="bottom")
    fig.text(x0 + w + 0.055, 0.496, "points", fontsize=7, color=MUTED, ha="right", va="bottom")
    f = csv("force_mixing.csv"); a = fig.add_axes([0.752, 0.089, 0.24, 0.400])
    for k, c, mk, t in (("H crush stiff 15", CRUSH, "o", "healthy, thick"), ("H crush stiff 5", CRUSH, "s", "healthy, thin"), ("T crush stiff 5", "#8E44AD", "D", "TMD, thin"),
                        ("E crush stiff 15", CRUSH, "^", "elderly, ridge"), ("E slide stiff 15", SLIDE, "o", "elderly, grinding")):
        g = f[f.condition == k]; a.plot(g.peak_N, g.viewgum, mk, ms=4.4, mfc="white" if mk == "^" else c, mec=c if mk == "^" else "white", mew=0.9 if mk == "^" else 0.5, zorder=4 if mk == "^" else 3, label=t)
    a.legend(loc="lower left", bbox_to_anchor=(-0.235, 0.80), ncol=2, fontsize=7, handlelength=0.8, handletextpad=0.35, columnspacing=0.7, labelspacing=0.25, borderpad=0)
    a.set(xlim=(0, 84), ylim=(0, 62), xlabel="peak force per bite (N)", ylabel="mixing (%)", xticks=[0, 20, 40, 60, 80], yticks=[0, 10, 20, 30, 40, 50]); a.spines["left"].set_bounds(0, 50); a.yaxis.set_label_coords(-0.15, 0.40)
    fig.text(0.700, 0.512, "c", fontsize=9, fontweight="bold", va="bottom"); fig.text(0.724, 0.512, "Stiff food: mixing and force", fontsize=8.5, va="bottom")
    save(fig, "fig_feeding")


# ── appendix ─────────────────────────────────────────────────────────────
def app_adaptation():
    """the first bites with the present firmware; force and movement of the jaw in the switching run"""
    import analysis as an
    n = N(); fig = plt.figure(figsize=(W, 2.75))
    ax = fig.add_axes([0.07, 0.15, 0.27, 0.745]); R, k = n["first_bite"]["same_limits"], np.arange(1, 10); ax.axhspan(0.8, 1.2, color=BAND, lw=0); ax.axhline(1, color=INK, lw=0.7)
    for key, c, dx, st in (("after", PROTECT, 0, dict(mfc=PROTECT)),):
        g = lambda s: np.array([R[key]["by_bite"][str(i)][s] for i in k]); ax.vlines(k + dx, g("q1"), g("q3"), color=c, lw=2.6, alpha=0.33); ax.plot(k + dx, g("median"), "o-", color=c, ms=3.8, lw=1.2, **st)
    ax.set(xlim=(0.4, 9.6), ylim=(0, 1.75), xticks=k, yticks=[0, 0.5, 1, 1.5], xlabel="bite of the run", ylabel="peak force / $F^*$")
    ax.text(0.55, 0.89, "±20 %", fontsize=7, color=MUTED, va="center", ha="left"); ax.text(9.5, 0.3, f"{R['after']['runs']} runs", fontsize=7.5, color=PROTECT, va="center", ha="right")
    title(ax, "a", "First bites", x=-0.13)
    d = an.log(an.SWITCH); t, F = d.t_wall_s.values - d.t_wall_s.values[0], an.mean5(d.F_N.values); b = pd.read_csv(os.path.join(TABLES, "adaptation_run_20261215-171430_bites.csv"))
    cut = [(b.t1[k], b.t0[k + 1]) for k in range(len(b) - 1) if b.t0[k + 1] - b.t1[k] > 3]; g = lambda u: u - sum((q - p) * (u > (p + q) / 2) for p, q in cut); keep = ~np.any([(t > p) & (t < q) for p, q in cut], axis=0)     # the two pauses are cut out
    a1, a2, a3 = (fig.add_axes([0.43, y, 0.56, h]) for y, h in ((0.655, 0.24), (0.40, 0.215), (0.15, 0.215))); s0, s1 = [g(p + 1e-6) for p, _ in cut]; end = g(b.t1.iloc[-1])     # the force: mean of five samples, as the controller reads it
    for a in (a1, a2, a3):
        a.axvspan(s0, s1, color="#e6e9ed", lw=0); a.set_xlim(0, end)
    a1.axhline(50, color=INK, lw=0.7); a1.plot(g(t[keep]), F[keep], color=CRUSH, lw=0.8); a1.set(ylim=(-3, 96), yticks=[0, 50], xticklabels=[], ylabel="bite force\n(N)"); a1.tick_params(axis="x", length=0)
    for x0, s in ((s0 / 2, "wax"), ((s0 + s1) / 2, "silicone"), ((s1 + end) / 2, "wax")):
        a1.text(x0, 95, s, fontsize=7.5, ha="center", va="top")
    m = lambda c: pd.to_numeric(d[c], errors="coerce").values[keep]     # measured from the actuator lengths; height above the widest opening, sideways distance from the midline
    lo = d.z_mm.values[keep].min(); a2.plot(g(t[keep]), m("z_meas_mm") - lo, color=PROTECT, lw=1.0); a2.plot(g(t[keep]), d.z_mm.values[keep] - lo, color=INK, lw=0.6); a2.set(ylim=(-1, 14), yticks=[0, 5, 10], xticklabels=[], ylabel="height\n(mm)"); a2.tick_params(axis="x", length=0)
    a3.plot(g(t[keep]), -m("x_meas_mm"), color=PROTECT, lw=1.0); a3.plot(g(t[keep]), -d.x_mm.values[keep], color=INK, lw=0.6); a3.set(ylim=(-2.5, 12), yticks=[0, 5, 10], xlabel="time without the two pauses (s)", ylabel="sideways\n(mm)")
    a3.text(1.5, 8.3, "measured", fontsize=7.5, color=PROTECT, va="center"); a3.text(16.5, 8.3, "target", fontsize=7.5, color=INK, va="center")
    title(a1, "b", "The run of Fig. 2c over time ($F^*$ = 50 N)", x=-0.075); save(fig, "fig_app_adaptation")


def app_tracking():
    import analysis as an
    fig = plt.figure(figsize=(W * 0.82, 1.75))
    for k, (run, name) in enumerate((("20261116-173138", "Without feed-forward"), ("20261116-183440", "With feed-forward"))):
        d = an.log(run); t = d.t_s.values - 18.6; ax = fig.add_axes([0.085 + 0.50 * k, 0.215, 0.40, 0.63]); lo = d.z_sent_mm[(t > 0) & (t < 4.6)].min()
        ax.plot(t, d.z_sent_mm - lo, color=FAINT, lw=1.6, label="command sent"); ax.plot(t, d.z_mm - lo, color=INK, lw=1.0, ls=(0, (4, 2)), label="target height"); ax.plot(t, pd.to_numeric(d.z_meas_mm, errors="coerce") - lo, color=PROTECT, lw=1.1, label="measured")
        ax.set(xlim=(0, 4.6), ylim=(-1, 17.5), xlabel="time (s)", ylabel="jaw height (mm)"); title(ax, "ab"[k], name, x=-0.1)
        if k == 1:
            ax.legend(loc="upper right", bbox_to_anchor=(1.02, 1.08), handlelength=1.6, labelspacing=0.2, borderpad=0)
    save(fig, "fig_app_tracking")


ROWS = [("H crush stiff 15", "healthy, crushing, stiff thick"), ("H crush stiff 5", "healthy, crushing, stiff thin"), ("H slide soft 15", "healthy, redesigned grinding, soft thick"), ("H slide soft 5", "healthy, redesigned grinding, soft thin"),
        ("E crush stiff 15", "elderly, crushing on ridge, stiff thick"), ("E slide stiff 15", "elderly, redesigned grinding, stiff thick"), ("E slide soft 5", "elderly, redesigned grinding, soft thin"),
        ("T crush stiff 5", "TMD, crushing, stiff thin"), ("T crush soft 5", "TMD, crushing, soft thin"), ("H crush soft 5", "healthy, crushing, soft thin *"), ("H recorded soft 5", "healthy, human-based grinding, soft thin *"), ("T crush soft 5, 17 Dec", "TMD, crushing, soft thin *")]


def app_mixing():
    """mixing against cycles, every piece of every condition"""
    fig, axs = plt.subplots(3, 4, figsize=(W, 3.75), sharex=True, sharey=True); fig.subplots_adjust(0.075, 0.098, 0.985, 0.925, 0.16, 0.44); mx = csv("mixing.csv")
    for a, (k, name) in zip(axs.ravel(), ROWS):
        c = SLIDE if "slide" in k else RECORDED if "recorded" in k else CRUSH; g = mx[mx.condition == k]
        for _, v in g.groupby("piece"):
            v = v.sort_values("cycles"); a.plot(np.r_[0, v.cycles], np.r_[0, v.viewgum], color=c, lw=0.7, alpha=0.45)
        m = g.groupby("cycles").viewgum.agg(["mean", "size"]); m = m[m["size"] >= 4]; a.plot(np.r_[0, m.index], np.r_[0, m["mean"]], color=c, lw=1.8)
        a.text(0, 1.03, name.replace("redesigned grinding, ", "redesigned grinding,\n").replace("human-based grinding, ", "human-based grinding,\n").replace("crushing on ridge, ", "crushing on ridge,\n").replace("crushing, ", "crushing,\n"), transform=a.transAxes, fontsize=7.5, va="bottom", linespacing=1.05); a.axhline(50, color=FAINT, lw=0.6)
        a.set(xlim=(0, 100), ylim=(-6, 100), xticks=[0, 25, 50, 75, 100], yticks=[0, 50, 100])
    for a in axs[-1]:
        a.set_xlabel("chewing cycles")
    for a in axs[:, 0]:
        a.set_ylabel("mixing (%)")
    save(fig, "fig_app_mixing")


def app_pieces():
    """both faces of all 60 pieces after 50 cycles, and the reference pieces"""
    import analysis as an
    mx = csv("mixing.csv"); x0, s, gap, P = 1.62, 0.445, 0.09, 0.505; H = 0.24 + P * 13.45; fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, W), ylim=(0, H)); ax.axis("off")

    def put(f, x, y):
        if os.path.exists(f):
            im = Image.open(f).convert("RGBA"); im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB"); im.thumbnail((190, 190), Image.LANCZOS); k = 0.43 / max(im.size); w, h = im.size[0] * k, im.size[1] * k
            ax.imshow(im, extent=(x + s / 2 - w / 2, x + s / 2 + w / 2, y - h / 2, y + h / 2), zorder=2, interpolation="none")
    for j in range(5):
        ax.text(x0 + j * (2 * s + gap) + s, H - 0.10, f"piece {j + 1}", fontsize=7.5, ha="center", va="center")
    for i, (k, name) in enumerate(ROWS):
        y = H - 0.24 - P * (i + 0.5) + 0.03; a, b = name.split(", ", 1); ax.text(0, y, a + ",\n" + (b.replace("redesigned grinding, ", "redesigned grinding,\n") if "redesigned" in b else b.replace("human-based grinding, ", "human-based grinding,\n").replace("crushing on ridge, ", "crushing on ridge,\n").replace("crushing, ", "crushing,\n")), fontsize=7.5, va="center", linespacing=1.05)
        for j, lab in enumerate(an.COND[k][0]):
            for q, side in enumerate("AB"):
                put(os.path.join(PIECES, f"{lab}_50_{side}.png"), x0 + j * (2 * s + gap) + q * s, y)
            v = mx[(mx.label == lab) & (mx.cycles == 50)].viewgum.iloc[0]; ax.text(x0 + j * (2 * s + gap) + s, y - 0.232, f"{v:.0f} %", fontsize=7, ha="center", va="center", zorder=3, bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.85))
        ax.plot([0, W], [y - 0.285] * 2, color=FAINT, lw=0.4)
    y = H - 0.24 - P * 12.55; ax.text(0, y, "references:\n0 % and 100 %", fontsize=7.5, va="center")
    for j, (f, t) in enumerate((("unchewed-plan-batch-5mm", "stiff, unchewed"), ("mixed-plan-batch", "stiff, hand-mixed"), ("unchewed-soft-plan", "soft, unchewed"), ("mixed-soft-plan", "soft, hand-mixed"))):
        for q, side in enumerate("AB"):
            put(os.path.join(PIECES, f"{f}_0_{side}.png"), x0 + j * (2 * s + gap) + q * s, y)
        ax.text(x0 + j * (2 * s + gap) + s, y - 0.30, t, fontsize=7, ha="center", va="center")
    fig.savefig(os.path.join(FIGURES, "fig_app_pieces.pdf"), dpi=300); fig.savefig(os.path.join(FIGURES, "fig_app_pieces.png"), dpi=200); plt.close(fig)


ALL = dict(overview=overview, adaptation=adaptation, protection=protection, path=path, feeding=feeding, app_adaptation=app_adaptation, app_probe=app_probe, app_pair=app_pair, app_tracking=app_tracking, app_mixing=app_mixing, app_pieces=app_pieces)
if __name__ == "__main__":
    os.makedirs(FIGURES, exist_ok=True); names = sys.argv[1:] or list(ALL)
    if len(names) == 1:
        ALL[names[0]]()
    else:
        with ProcessPoolExecutor(min(5, len(names))) as ex:
            [f.result() for f in [ex.submit(ALL[n]) for n in names]]
    print("drawn:", ", ".join(names))
