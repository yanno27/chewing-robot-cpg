"""Per-cycle and per-run tables, computed from the robot logs. Run this before analysis.py (about ten seconds).

    python run_tables.py          # writes results/tables/*.csv

  phase_slowing_cycles.csv       lengthening of each cycle against its delay A (Eq. (4), Fig. 2a)
  force_regulation_runs.csv      peak force of the last five bites against the force limit (Fig. 2b)
  tracking_runs.csv              lag and error of the measured jaw height
  unloading_events.csv           every event of the unloading rule
  unloading_closing_events.csv   those that fired in mid-closing (Fig. 3b,c)
  real_food_runs.csv             runs on real food (Table A3)
  plan_pieces.csv                the 45 pieces of the mixing test: runs, force, timing, scores
  adaptation_run_20261215-171430_bites.csv   bites of the run in which the food was switched (Fig. 2c)
"""
import os
import re
import warnings

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from logs import INDEX, SCORES, TABLES, cached_log as log, development_runs, events

CFG = development_runs()
save = lambda d, name: d.to_csv(os.path.join(TABLES, name), index=False)


# ── reading a run ────────────────────────────────────────────────────────
def openings(d):
    """rows of the widest openings (minima of the planned height): a bite runs from one to the next"""
    return find_peaks(-d.z_plan_mm.values, distance=40, prominence=2.0)[0]


def mean5(F):
    """mean of five samples, the controller's own peak filter"""
    return pd.Series(F).rolling(5, min_periods=1).mean().values


def bite_table(d):
    """peak force, bite depth b and pattern mix m of each bite"""
    F, m, rows = mean5(d.F_N.values), openings(d), []
    for i, (a, b) in enumerate(zip(m[:-1], m[1:])):
        rows.append(dict(bite=i + 1, peak=float(F[a:b].max()), b=float(d.bite_depth.values[(a + b) // 2]),
                         mix=float(d.pattern_mix.values[(a + b) // 2]) if "pattern_mix" in d else np.nan))
    return pd.DataFrame(rows, columns=["bite", "peak", "b", "mix"])


# ── development runs ─────────────────────────────────────────────────────
def phase_table():
    """lengthening of each cycle and its delay A, the integral of 1 - s_z"""
    rows = []
    for run in CFG.run:
        d = log(run)
        if len(d) < 300 or "t_wall_s" not in d:
            continue
        t, F, m = d.t_s.values, d.F_N.values, openings(d); T = np.diff(t[m])
        if len(T) < 4:
            continue
        real = "period_now_s" in d                              # from 16 November the controller time is real time
        if real:
            T0 = float(d.period_now_s.median())
            if d.period_now_s.std() > 1e-6:                     # the period was varied, or followed the opening
                continue
        else:
            T0 = 3.0                                            # s of the controller clock, for the runs set to 3.0 s
            if not 2.9 < T.min() < 3.1:
                continue
        dt = np.diff(t, append=t[-1] + np.median(np.diff(t)))
        s = 1 / (1 + 0.3 * np.maximum(0, F - 0.8))              # slowing factor of the vertical oscillator, Eq. (3)
        ev = events(run); special = ev[ev.kind.isin(["probe", "pause"])].t_s.values
        for i, (a, b) in enumerate(zip(m[:-1], m[1:])):
            if i == 0 or T[i] > 1.5 * T0:                       # first cycle; probe cycles, which slow all three oscillators
                continue
            if len(special) and ((special >= t[a] - 0.5) & (special <= t[b] + 0.5)).any():     # a probe inside, or a pause next to it
                continue
            mix = d.pattern_mix.values[a:b + 1] if "pattern_mix" in d else np.zeros(2)
            rows.append(dict(run=run, real_clock=int(real), T_nominal=T0, T=T[i], stretch=T[i] - T0, A=float(np.sum((1 - s[a:b]) * dt[a:b])),
                             F_peak=float(F[a:b].max()), mix_change=float(np.nanmax(mix) - np.nanmin(mix))))
    save(pd.DataFrame(rows), "phase_slowing_cycles.csv")


def regulation_table():
    """median peak force of the last five bites of each run of at least eight bites, and whether the bite depth was regulating it"""
    rows = []
    for c in CFG[CFG.limit_N.notna()].itertuples():
        b = bite_table(log(c.run))
        if len(b) < 8:
            continue
        last = b.tail(5)
        rows.append(dict(run=c.run, limit=c.limit_N, feedforward=int(c.feedforward == 1), bites=len(b), peak_median=float(last.peak.median()), peak_sd=float(last.peak.std(ddof=1)),
                         peak_min=float(last.peak.min()), depth_max=float(last.b.max()), peaks_last5=" ".join(f"{v:.2f}" for v in last.peak)))
    r = pd.DataFrame(rows)
    r["touched"] = r.peak_min > 0.8                             # every one of the last five bites met something
    r["memory_active"] = r.depth_max < 0.98                     # the bite depth was not at its upper bound
    r["included"] = r.touched & r.memory_active; r["ratio"] = r.peak_median / r.limit
    save(r, "force_regulation_runs.csv")


def best_lag(t, measured, reference):
    """shift (s) of the reference that fits the measured height best"""
    ok = np.isfinite(measured); g = np.arange(t[ok][0] + 1.0, t[ok][-1] - 1.0, 0.01); M = np.interp(g, t[ok], measured[ok])
    shifts = np.arange(-0.3, 0.6, 0.005)
    return shifts[np.argmin([np.sqrt(np.mean((M - np.interp(g - s, t, reference)) ** 2)) for s in shifts])]


def tracking_table():
    """lag and error of the measured height, for the runs without moves outside the cycle (pauses, loading pose)"""
    rows = []
    for c in CFG[(CFG.position_logged == 1) & (CFG.commands >= 800)].itertuples():
        if c.pause_every > 0 or c.opens_for_food == 1 or c.loading_mm > 0:
            continue
        d = log(c.run); t = d.t_s.values; z = pd.to_numeric(d.z_meas_mm, errors="coerce").values
        rows.append(dict(run=c.run, limit=c.limit_N, feedforward=c.feedforward, friction_comp=c.friction_comp, lag_behind_target_s=best_lag(t, z, d.z_mm.values),
                         lag_behind_command_s=best_lag(t, z, d.z_sent_mm.values), rms_z_mm=float(np.sqrt(np.nanmean((z - d.z_mm.values) ** 2)))))
    save(pd.DataFrame(rows), "tracking_runs.csv")


def break_table():
    """every event of the unloading rule: force peak, delay, and whether the jaw was still closing"""
    rows = []
    for run in CFG.run:
        ev = events(run); ev = ev[ev.kind == "break"]
        if not len(ev):
            continue
        d = log(run); t, F, zp = d.t_s.values, d.F_N.values, d.z_plan_mm.values
        for te in ev.t_s:
            i = int(np.argmin(np.abs(t - te))); a = max(0, i - 60); ip = a + int(np.argmax(F[a:i + 1])); high = np.where(F[ip:i + 1] >= 0.9 * F[ip])[0]
            j = i
            while j > 0 and zp[j - 1] >= zp[j]:                 # back to the top of the cycle if the plan is already going down
                j -= 1
            rows.append(dict(run=run, t=te, peak=F[ip], delay_s=te - t[ip + (high[-1] if len(high) else 0)], after_top_s=float(te - t[j]) if j < i else 0.0, closing=int(j == i)))
    b = pd.DataFrame(rows); save(b, "unloading_events.csv")
    return b


def closing_events(breaks, left_mm=2.0):
    """the events that fired while the planned cycle still had at least left_mm to rise, in the runs that logged the jaw height"""
    rows = []
    for run, g in breaks[breaks.closing == 1].groupby("run"):
        d = log(run); t, F, zt, zp = d.t_s.values, d.F_N.values, d.z_mm.values, d.z_plan_mm.values
        if "z_meas_mm" not in d:
            continue
        zm = pd.to_numeric(d.z_meas_mm, errors="coerce").values
        for e in g.itertuples():
            i = int(np.argmin(np.abs(t - e.t))); w = max(0, i - 12); ip = w + int(np.argmax(F[w:i + 1])); j = min(len(t), i + 30)
            if np.isfinite(zm[ip:j]).sum() < 10 or not np.isfinite(zm[ip]):
                continue
            k = int(np.nanargmax(zm[ip:j])); top = ip + int(np.argmax(zp[ip:min(len(zp), ip + 80)]))
            if zp[top] - zp[ip] < left_mm:
                continue
            rows.append(dict(run=run, t=e.t, peak=float(F[ip]), force_at_rule=float(F[i]), delay_s=float(t[i] - t[ip]), plan_left_mm=float(zp[top] - zp[ip]),
                             rise_mm=float(zm[ip + k] - zm[ip]), top_after_s=float(t[ip + k] - t[ip]), target_step_mm=float(zt[i] - zt[min(len(zt) - 1, i + 6)])))
    save(pd.DataFrame(rows), "unloading_closing_events.csv")


# ── real food ────────────────────────────────────────────────────────────
def food_table():
    """one row per run on real food: limit, options, peak force of every bite, pattern, unloading events, hard stop"""
    rows = []
    for c in INDEX[INDEX.group == "real_food"].itertuples():
        d = log(c.run); b = bite_table(d); ev = events(c.run); brk = ev[ev.kind == "break"]; grind = b.bite[b.mix > 0.95]; n = len(b) > 0; day = {"1116": "16 Nov", "1127": "27 Nov", "1207": "7 Dec"}[c.run[4:8]]
        rows.append(dict(day=day, food=c.food, run=c.run, limit=c.limit_N, feedforward=c.feedforward, ramp_off=c.fast_start, patterns=c.patterns, plan_top=float(d.z_plan_mm.max()), bites=len(b),
                         peak_min=float(b.peak.min()) if n else np.nan, peak_median=float(b.peak.median()) if n else np.nan, peak_max=float(b.peak.max()) if n else np.nan, force_max=float(d.F_N.max()),
                         first_grinding_bite=int(grind.iloc[0]) if len(grind) else 0, crushing_after_grinding=int(len(grind) > 0 and (b.mix[b.bite > grind.iloc[0]] < 0.05).any()),
                         depth_min=float(b.b.min()) if n else np.nan, bites_over_limit=int((b.peak > c.limit_N).sum()), breaks=len(brk), hard_stop=int((ev.kind == "stop").any()),
                         peaks=" ".join(f"{v:.1f}" for v in b.peak), mix=" ".join(f"{v:.2f}" for v in b.mix)))
    save(pd.DataFrame(rows), "real_food_runs.csv")


# ── mixing test ──────────────────────────────────────────────────────────
CELLS = (  # preset, pattern, food, thickness (mm), label of the pieces, label after 50 cycles (None: the same), last cycle
    ("healthy", "crushing", "stiff", 15, "healthy-crush-stiff-15mm", None, 50), ("healthy", "crushing", "stiff", 5, "healthy-crush-stiff-5mm", None, 50),
    ("healthy", "grinding", "soft", 15, "healthy-grind-soft-15mm", None, 50), ("healthy", "grinding", "soft", 5, "healthy-grind-soft-5mm", None, 50),
    ("elderly", "crushing", "stiff", 15, "elderly-crush-stiff-15mm", None, 50), ("elderly", "grinding", "stiff", 15, "elderly-control-grind-stiff-15mm", None, 100),
    ("elderly", "grinding", "soft", 5, "elderly-control-food-grind-soft-5mm", None, 100),
    ("TMD", "crushing", "stiff", 5, "tmd-food-crush-stiff-5mm", "tmd-control-food-crush-stiff-5mm", 60), ("TMD", "crushing", "soft", 5, "tmd-food-crush-soft-5mm", "tmd-control-food-crush-soft-5mm", 60))


def piece_bites(run):
    """duration, peak force, contact time and highest jaw position of each bite"""
    d = log(run); t, F, Fs = d.t_s.values, d.F_N.values, mean5(d.F_N.values); z = pd.to_numeric(d.z_meas_mm, errors="coerce").values; m = openings(d); rows = []
    for a, b in zip(m[:-1], m[1:]):
        dt, on = np.diff(t[a:b + 1]), F[a:b] > 0.8
        rows.append(dict(run=run, T=float(t[b] - t[a]), peak=float(Fs[a:b].max()), contact_s=float(dt[on].sum()), top=float(np.nanmax(z[a:b])),
                         opening=float(d.opening_now_mm.values[(a + b) // 2]), period=float(d.period_now_s.values[(a + b) // 2])))
    return pd.DataFrame(rows), int((events(run).kind == "break").sum())


def plan_pieces():
    """one row per piece of the mixing test: its runs, bites over all its cycles, and scores after 50 cycles and at the end"""
    sc = pd.read_csv(os.path.join(SCORES, "piece_scores.csv")); ph = pd.read_csv(os.path.join(SCORES, "photos.csv")); rows = []

    def score(label, cycles, column):
        q = sc[(sc.specimen == label) & (sc.cycles == cycles)]
        return float(q[column].iloc[0]) if len(q) == 1 else np.nan
    for i, (preset, pattern, food, size, label, label_end, last) in enumerate(CELLS):
        for n in sorted({int(k) for k in ph.specimen.str.extract(rf"^{re.escape(label)}-R(\d+)$")[0].dropna()}):
            first, end = f"{label}-R{n}", f"{label_end or label}-R{n}"
            runs = sorted(set(ph[ph.specimen.isin({first, end})].run.dropna().astype(str).str[:15]))
            b, breaks = zip(*(piece_bites(r) for r in runs)); b = pd.concat(b, ignore_index=True)
            rows.append(dict(cell=i + 1, profile=preset, pattern=pattern, food=food, size_mm=size, repeat=n, limit=150 if preset == "healthy" else 100, runs=" ".join(runs), bites=len(b), breaks=sum(breaks),
                             peak_median=float(b.peak.median()), peak_max=float(b.peak.max()), T_median=float(b["T"].median()), contact_median=float(b.contact_s.median()), top_median=float(b.top.median()),
                             opening=float(b.opening.median()), period=float(b.period.median()), viewgum_50=score(first, 50, "viewgum_pct"), viewgum_end=score(end, last, "viewgum_pct") if last > 50 else np.nan,
                             corrected_50=score(first, 50, "corrected_pct"), corrected_end=score(end, last, "corrected_pct") if last > 50 else np.nan))
    save(pd.DataFrame(rows), "plan_pieces.csv")


# ── the run in which the food was switched ───────────────────────────────
def switch_table(run="20261215-171430"):
    """the bites as the controller counted them (lines 'bite' and 'reading' of the events file): start and end on the wall clock, peak force, bite depth
    before and after, stiffness reading, and the mix it asked for; phase: 0 before the first pause, 1 between the pauses, 2 after"""
    d, ev = log(run), events(run); ts = d.t_s.values; tw = d.t_wall_s.values - d.t_wall_s.values[0]; read = {round(r.t_s, 4): r.label for r in ev[ev.kind == "reading"].itertuples()}
    rows, prev = [], None
    for k, r in enumerate(ev[ev.kind == "bite"].itertuples(), start=1):
        i0 = 0 if prev is None else int(np.searchsorted(ts, prev, side="right")); i1 = int(np.searchsorted(ts, r.t_s, side="right")) - 1
        b0, b1 = (float(v) for v in re.findall(r"-?\d+\.\d+", r.label)); text = read[round(r.t_s, 4)]; stiff = re.search(r"read ([\d.]+) N/mm", text)
        rows.append(dict(bite=k, t0=float(tw[i0]), t1=float(tw[i1]), peak=float(re.search(r"peak ([\d.]+) N", text).group(1)), b_from=b0, b=b1, k_read=float(stiff.group(1)) if stiff else np.nan,
                         hard=" hard;" in text, target=float(re.search(r"target (\d+) %", text).group(1)) / 100, mix=float(d.pattern_mix.values[(i0 + i1) // 2])))
        prev = r.t_s
    b = pd.DataFrame(rows); pauses = tw[:-1][np.diff(tw) > 1.0]
    save(b.assign(phase=np.searchsorted(pauses, b.t0.values + 1e-6)), f"adaptation_run_{run}_bites.csv")


if __name__ == "__main__":
    warnings.filterwarnings("ignore"); os.makedirs(TABLES, exist_ok=True)
    phase_table(); regulation_table(); tracking_table(); closing_events(break_table()); food_table(); plan_pieces(); switch_table()
    print("written:", ", ".join(sorted(f for f in os.listdir(TABLES) if f.endswith(".csv"))))
