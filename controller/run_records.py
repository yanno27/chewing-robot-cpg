"""Shared run records for the force-driven controllers (cpg_control, force_control):
one plot layout and one CSV format, so runs of different controllers compare
directly. Called from the controllers' background threads, so the figure is built
with Figure + FigureCanvasAgg, never pyplot (pyplot's global state belongs to the
Qt backend on the GUI thread)."""
import os
import time

import numpy as np

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

RESULTS_DIR = "force_run_results"


def new_stem(prefix):
    """Path without extension for this run's files, e.g. force_run_results/cpg_force_run_<time>."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return os.path.join(RESULTS_DIR, f"{prefix}_{time.strftime('%Y%m%d-%H%M%S')}")


def save_run_plot(stem, title, t, F, retreat, z, z_plan, x, force_limit_n, z_start_mm,
                  retreat_label, z_label, plan_label, contact_n=None, z_min=None,
                  events=None, contact_label="force > contact", Fx=None, lat_contact_n=None, retreat_x=None,
                  reflex_n=None, mix=None, mix_label="pattern mix", y=None, Fy=None, fb_threshold=None):
    """Left, sharing a time axis: force, retreat (how far the jaw was kept below its
    plan), jaw height (sent/target vs plan). Right: frontal view (x vs z) coloured by
    force. State changes are marked on the time plots: contact (shaded), each bite-
    depth update (grey line + old -> new depth), pattern blends (purple band) and a
    hard stop (red line). events: list of (t, kind, label), kind in bite / blend /
    pattern / stop. Fx / retreat_x (optional): tared sideways force and how far
    the sideways sweep was narrowed, for controllers with sideways feedback.
    Returns the saved path."""
    fig = Figure(figsize=(17, 9.5))
    canvas = FigureCanvasAgg(fig)
    has_y = y is not None and len(y) == len(t)
    gs = fig.add_gridspec(3, 3, width_ratios=[1.55, 0.72, 0.72], wspace=0.28, hspace=0.32)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax3 = fig.add_subplot(gs[2, 0], sharex=ax1)
    if has_y:
        ax4 = fig.add_subplot(gs[:, 1]); ax5 = fig.add_subplot(gs[:, 2], sharey=ax4)   # frontal | sagittal
    else:
        ax4 = fig.add_subplot(gs[:, 1:]); ax5 = None
    t = np.asarray(t); F = np.asarray(F)

    # ── force panel ──
    ax1.plot(t, F, color="#BC5227", lw=1.2, label="vertical Fz" if Fx is not None else "measured force")
    if Fx is not None:
        ax1.plot(t, np.abs(Fx), color="#2E5C8A", lw=0.9, label="sideways |Fx|")
        if lat_contact_n is not None:
            ax1.axhline(lat_contact_n, color="#2E5C8A", lw=0.8, ls=":", label=f"|Fx| threshold {lat_contact_n:.1f} N")
    if Fy is not None:
        ax1.plot(t, np.abs(Fy), color="#7D3C98", lw=0.9, label="front-back |Fy|")
        if fb_threshold is not None:
            ax1.plot(t, fb_threshold, color="#7D3C98", lw=0.8, ls=":", label="|Fy| threshold (1 N + 0.15 Fz)")
    f_data = max(max(F), 1.0)
    limit_off_scale = force_limit_n > 1.6 * f_data          # a far-off limit would flatten the force trace
    ax1.axhline(force_limit_n, color="#8A1E1E", lw=1.0, ls="--",
                label=f"limit {force_limit_n:.1f} N" + (" (above this scale)" if limit_off_scale else ""))
    if contact_n is not None:
        if reflex_n is None or abs(reflex_n - contact_n) < 1e-6:
            ax1.axhline(contact_n, color="#C98A3A", lw=0.8, ls=":", label=f"contact / reflex {contact_n:.2f} N")
        else:
            ax1.axhline(contact_n, color="#C98A3A", lw=0.8, ls=":", label=f"contact {contact_n:.2f} N")
            ax1.axhline(reflex_n, color="#0F6E63", lw=0.8, ls=":", label=f"reflex start {reflex_n:.2f} N")
    top = 1.3 * f_data if limit_off_scale else max(f_data, force_limit_n) * 1.08
    ax1.set_ylim(min(-0.5, float(np.min(F))), top * 1.42)              # headroom for the legend band
    ax1.set_ylabel("force (N)")
    ax1.set_title(title, fontsize=11)
    ax1.grid(True, alpha=0.3)

    ax2.plot(t, retreat, color="#0F6E63", lw=1.4, label=retreat_label)
    if retreat_x is not None:
        ax2.plot(t, retreat_x, color="#2E5C8A", lw=1.2, label="sideways sweep narrowed (via mu_x)")
    ax2.set_ylabel("reflex (mm)")
    ax2.grid(True, alpha=0.3)

    ax3.plot(t, z_plan, color="#9A9A96", lw=1.0, ls="--", label=plan_label)
    ax3.plot(t, z, color="#2E5C8A", lw=1.2, label=z_label)
    ax3.set_xlabel("t (s)")
    ax3.set_ylabel("z (mm)")
    ax3.grid(True, alpha=0.3)

    _mark_states(fig, (ax1, ax2, ax3), t, F, contact_n, events or [], contact_label)
    if mix is not None and len(mix) == len(t) and max(mix) > 0:
        ax3.fill_between(t, 0, mix, transform=ax3.get_xaxis_transform(), color="#AF7AC5", alpha=0.22, lw=0,
                         step="mid", label=f"{mix_label} (shaded height: 0-100 %)")
    ax1.legend(fontsize=7.5, loc="upper left", ncol=4, frameon=False, columnspacing=1.2, handlelength=1.8)
    ax2.legend(fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, 0.84), frameon=False)
    lo, hi = ax3.get_ylim(); ax3.set_ylim(lo, hi + 0.30 * (hi - lo))
    ax3.legend(fontsize=7.5, loc="upper left", ncol=3, frameon=False)

    # ── trajectories: frontal | sagittal, same z axis, tight equal-scale limits ──
    fmax = f_data if limit_off_scale else max(max(F), force_limit_n)
    z_all = np.r_[np.asarray(z), np.asarray(z_plan)]
    z_lo, z_hi = np.nanmin(z_all) - 1.0, np.nanmax(z_all) + 1.0     # nan: a break in the line (merged runs)
    def frame(ax, h, label, view):
        h = np.asarray(h); zz = np.asarray(z); zp = np.asarray(z_plan); c = 0.5 * (np.nanmin(h) + np.nanmax(h))
        half = max(0.5 * (np.nanmax(h) - np.nanmin(h)) + 1.0, 3.0)                          # at least +-3 mm so small motions stay readable
        ax.plot(h, zp, color="#7A7A76", lw=1.0, ls="--", zorder=1, label=plan_label)
        ax.plot(h, zz, color="#D5D3CE", lw=0.6, zorder=2)
        sc = ax.scatter(h, zz, c=F, cmap="Oranges", vmin=-0.25 * fmax, vmax=fmax, s=9, edgecolors="none",
                        zorder=3, label="target (colour = force)")
        ax.axhline(z_start_mm, color="#6B6B67", lw=0.8, ls=":", label=f"z_start {z_start_mm:.1f} mm")
        if z_min is not None and z_lo < z_min:
            ax.axhline(z_min, color="#8A1E1E", lw=1.0, ls="--", label=f"Z_MIN {z_min:.1f} mm")
        ax.set_xlim(c - half, c + half); ax.set_ylim(z_lo, z_hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(label); ax.set_title(view, fontsize=11); ax.grid(True, alpha=0.3)
        return sc
    sc = frame(ax4, x, "x, sideways (mm)", "Frontal view (x vs z)")
    ax4.set_ylabel("z (mm)  (+ = bite, up)")
    ax4.legend(fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5 if ax5 is None else 1.1, -0.16), ncol=3, frameon=False)
    if ax5 is not None:
        frame(ax5, y, "y, front-back (mm, + forward)", "Side view (y vs z)")
        ax5.tick_params(labelleft=False)
    cb = fig.colorbar(sc, ax=[ax4] if ax5 is None else [ax4, ax5], fraction=0.035, pad=0.02)
    cb.set_label("force (N)")
    cb.ax.set_ylim(0, fmax)
    cb.ax.axhline(force_limit_n, color="#8A1E1E", lw=1.2, ls="--")
    path = stem + ".png"
    canvas.print_figure(path, dpi=150, bbox_inches="tight")
    return path


def _mark_states(fig, axes, t, F, contact_n, events, contact_label):
    ax1, ax2, ax3 = axes
    if contact_n is not None and len(t):
        on = F > contact_n
        for ax in axes:
            ax.fill_between(t, 0, 1, where=on, transform=ax.get_xaxis_transform(), color="#F0B27A",
                            alpha=0.18, lw=0, step="mid", label=contact_label if ax is ax1 else None)
    # retreat panel: room above the curve for the bite-depth labels
    lo, hi = ax2.get_ylim(); ax2.set_ylim(lo, hi + 0.9 * (hi - lo))
    first = {"bite": True, "pattern": True, "stop": True, "break": True}
    bite_t = [e[0] for e in events if e[1] == "bite"]
    span = (t[-1] - t[0]) if len(t) > 1 else 1.0
    spacing = np.mean(np.diff(bite_t)) / span if len(bite_t) > 1 else 1.0
    show_bite_text = spacing > 0.035                  # else even short labels overlap
    short_bite_text = spacing <= 0.14                 # dense: show only the new depth
    blend_t = None
    label_rows = []                                   # (x0, x1) of blend labels already placed
    for te, kind, label in events:
        if kind == "bite":
            for ax in axes:
                ax.axvline(te, color="#7F8C8D", lw=0.7, ls="-", alpha=0.7,
                           label="bite-depth update" if (ax is ax2 and first["bite"]) else None)
            first["bite"] = False
            if show_bite_text:
                ax2.text(te, 0.97, label.split("\u2192")[-1] if short_bite_text else label, transform=ax2.get_xaxis_transform(), ha="center", va="top",
                         fontsize=7, color="#4D5656",
                         bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        elif kind in ("blend", "mix"):
            if kind == "blend":
                blend_t = (te, label)
            late = te > t[-1] - 0.15 * span                       # near the end: write it leftwards
            width = 0.012 * span * len(label)                     # rough text extent
            x0, x1 = (te - width, te) if late else (te, te + width)
            row = 0
            while any(a < x1 and x0 < b for a, b, r in label_rows if r == row):
                row += 1                                          # overlaps a label: next row down
            label_rows.append((x0, x1, row))
            ax3.text(te, 0.97 - 0.09 * row, (label + " ") if late else (" " + label), transform=ax3.get_xaxis_transform(),
                     ha="right" if late else "left", va="top",
                     fontsize=7.5, color="#6C3483", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
        elif kind == "pattern":
            t0 = blend_t[0] if blend_t else te
            for ax in axes:
                ax.axvspan(t0, te, color="#AF7AC5", alpha=0.25, lw=0,
                           label="pattern blend (one cycle)" if (ax is ax3 and first["pattern"]) else None)
            first["pattern"] = False
            blend_t = None
        elif kind == "break":                          # food gave way: unloading reflex
            for ax in axes:
                ax.axvline(te, color="#117A65", lw=1.3, ls="--",
                           label="sudden unloading (break or slip): reflex" if (ax is ax1 and first["break"]) else None)
            first["break"] = False
            ax1.text(te, 0.68, " " + label, transform=ax1.get_xaxis_transform(), ha="left", va="top",
                     fontsize=7, color="#117A65", bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
        elif kind == "stop":
            for ax in axes:
                ax.axvline(te, color="#C0392B", lw=1.6, label=label if ax is ax1 else None)
    if blend_t is not None:                           # run ended mid-blend
        for ax in axes:
            ax.axvspan(blend_t[0], t[-1], color="#AF7AC5", alpha=0.25, lw=0,
                       label="pattern blend (one cycle)" if (ax is ax3 and first["pattern"]) else None)


def save_run_csv(stem, columns):
    """columns: list of (name, values) with equal-length value lists. Returns the path."""
    path = stem + ".csv"
    names = [n for n, _ in columns]
    n_rows = len(columns[0][1])
    with open(path, "w") as fh:
        fh.write(",".join(names) + "\n")
        for i in range(n_rows):
            fh.write(",".join(f"{v[i]:.4f}" if isinstance(v[i], float) else str(v[i]) for _, v in columns) + "\n")
    return path


def save_position_plot(stem, title, t, sent, target, meas, F=None, fit_rms=None):
    """Measured jaw position (firmware position report, jaw_code_v5) against what was commanded.
    sent / target / meas: dicts with "x", "y", "z" arrays in mm (meas may hold NaN where no report came).
    target = where the controller wants the jaw now; sent = the command (the target, a look-ahead later).
    Saved as <stem>_position.png. Returns the path, and the lag of the measured height behind the target."""
    t = np.asarray(t, float); M = {k: np.asarray(v, float) for k, v in meas.items()}
    S = {k: np.asarray(v, float) for k, v in sent.items()}; T = {k: np.asarray(v, float) for k, v in target.items()}
    ok = np.isfinite(M["z"])
    lag, rms0 = float("nan"), float("nan")
    if ok.sum() > 200:                                    # lag of the measured height behind the target: best time shift
        g = np.arange(t[ok][0] + 1.0, t[ok][-1] - 1.0, 0.01); best = (1e9, 0.0)
        for sh in np.arange(-0.30, 0.50, 0.01):
            e = np.sqrt(np.nanmean((np.interp(g, t[ok], M["z"][ok]) - np.interp(g - sh, t, T["z"])) ** 2))
            if e < best[0]: best = (e, sh)
        lag = best[1]; rms0 = float(np.sqrt(np.nanmean((M["z"] - T["z"]) ** 2)))
    fig = Figure(figsize=(15, 8.5)); FigureCanvasAgg(fig); gs = fig.add_gridspec(3, 3, width_ratios=[2.2, 1, 1], hspace=0.35, wspace=0.28)
    c_t, c_s, c_m = "#4a5a6a", "#b0b8c0", "#c2410c"
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(t, S["z"], color=c_s, lw=1.0, label="sent (command)"); ax.plot(t, T["z"], color=c_t, lw=1.4, label="target (where the jaw should be now)")
    ax.plot(t, M["z"], color=c_m, lw=1.0, label="measured (from the six actuator lengths)")
    ax.set_ylabel("z (mm)"); ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False); ax.grid(alpha=0.3)
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax)
    ax2.axhline(0, color="#888", lw=0.8); ax2.plot(t, M["z"] - T["z"], color=c_m, lw=0.9, label="measured - target")
    ax2.plot(t, M["z"] - S["z"], color=c_s, lw=0.9, label="measured - sent")
    ax2.set_ylabel("height error (mm)"); ax2.legend(fontsize=8, ncol=2, loc="upper right", frameon=False); ax2.grid(alpha=0.3)
    ax2.set_title(f"measured height behind the target by {lag:+.2f} s (negative = it leads); error {rms0:.2f} mm rms", fontsize=9)
    ax3 = fig.add_subplot(gs[2, 0], sharex=ax)
    if F is not None:
        ax3.plot(t, F, color="#b5492c", lw=1.0); ax3.set_ylabel("vertical force (N)")
    if fit_rms is not None:
        a4 = ax3.twinx() if F is not None else ax3
        a4.plot(t, fit_rms, color="#7a8794", lw=0.7, alpha=0.7); a4.set_ylabel("fit residual of the 6 lengths (mm)", color="#7a8794", fontsize=8)
    ax3.set_xlabel("t (s)"); ax3.grid(alpha=0.3)
    for col, (h, name) in enumerate((("x", "Frontal view (x vs z)"), ("y", "Side view (y vs z)"))):
        a = fig.add_subplot(gs[:, col + 1])
        n = max(1, int(round(0.3 / max(np.nanmedian(np.diff(t)), 1e-3))))          # 0.3 s mean: the sensor noise is ~1 mm per reading
        def sm(v):                                      # nan (a break, e.g. between merged runs) stays a break
            ok_v = np.isfinite(v); k = np.ones(n)
            s = np.convolve(np.where(ok_v, v, 0.0), k, "same") / np.maximum(np.convolve(ok_v.astype(float), k, "same"), 1e-9)
            return np.where(ok_v, s, np.nan)
        a.plot(M[h], M["z"], color=c_m, lw=0.4, alpha=0.18); a.plot(T[h], T["z"], color=c_t, lw=1.4, label="target")
        a.plot(sm(M[h])[n:-n], sm(M["z"])[n:-n], color=c_m, lw=1.0, label="measured (0.3 s mean; raw in light)")
        a.set_title(name, fontsize=10); a.set_xlabel(f"{h} (mm)"); a.grid(alpha=0.3); a.set_aspect("equal", adjustable="datalim")
        if col == 0: a.set_ylabel("z (mm)"); a.legend(fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10)
    path = stem + "_position.png"; fig.savefig(path, dpi=110)
    return path, lag


def save_position_plot_from_csv(csv_path):
    """The same plot from a saved run CSV that has the measured columns (x_meas_mm, ...)."""
    import csv as _csv
    rows = list(_csv.DictReader(open(csv_path)))
    if not rows or "z_meas_mm" not in rows[0]:
        return None
    col = lambda n: np.array([float(r[n]) if r[n] not in ("", None) else np.nan for r in rows])
    stem = csv_path[:-4]
    return save_position_plot(stem, os.path.basename(stem) + " -- measured position against the command", col("t_s"),
                              sent=dict(x=col("x_sent_mm"), y=col("y_sent_mm"), z=col("z_sent_mm")),
                              target=dict(x=col("x_mm"), y=col("y_mm"), z=col("z_mm")),
                              meas=dict(x=col("x_meas_mm"), y=col("y_meas_mm"), z=col("z_meas_mm")), F=col("F_N"), fit_rms=col("pose_fit_rms_mm"))
