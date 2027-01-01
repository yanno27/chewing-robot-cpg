"""The numbers of the report, computed from the robot logs and the mixing scores.

    python run_tables.py          # first
    python analysis.py            # about half a minute; writes results/data/*.csv and results/data/numbers.json

Reads data/ (robot logs, mixing scores), controller/patterns/ (chewing cycles) and results/tables/ (run_tables.py).
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import find_peaks

from logs import OUT, PATTERNS as CYCLES, SCORES, TABLES, development_runs, events, log

FC, K = 0.8, 0.3                                                   # contact threshold (N), slowing gain (1/N) of Eq. (3)
STEP_LAG = 0.07                                                    # s: actuator lag with the feed-forward (tracking_runs.csv)

# ── runs ─────────────────────────────────────────────────────────────────
RIGID = [("no probe", "20261109-143837"), ("no probe", "20261109-144213"), ("probe and ramp", "20261109-152606"),
         ("probe and ramp", "20261109-153105"), ("probe and ramp", "20261109-154137"), ("probe, first version", "20261109-153728")]
SWITCH = "20261215-171430"
# real food of Fig. 3a: crisps, biscuit and cheese with the firmware as received, carrot with the feed-forward; no probe
FOOD = [("crisps", "20261116-153230"), ("biscuit", "20261116-154157"), ("cheese", "20261116-160320"), ("carrot", "20261127-151738")]
# the five runs on silicone that close from the side whose shear the load cells can read; 20261218-202219 on a softer bar than the others
SILICONE = [("recorded", "20261218-202619"), ("redesigned", "20261218-200911"), ("redesigned", "20261218-201850"), ("redesigned", "20261218-202005"), ("redesigned", "20261218-202219")]
# mixing pieces: condition -> (labels up to 50 cycles, labels after 50 or None, material)
R = lambda s, ks=range(1, 6): [s % k for k in ks]
COND = {
    "H crush stiff 15": (R("healthy-crush-stiff-15mm-R%d"), None, "stiff"),
    "H crush stiff 5": (R("healthy-crush-stiff-5mm-R%d"), None, "stiff"),
    "H slide soft 15": (R("healthy-grind-soft-15mm-R%d"), None, "soft"),
    "H slide soft 5": (R("healthy-grind-soft-5mm-R%d"), None, "soft"),
    "E crush stiff 15": (R("elderly-crush-stiff-15mm-R%d"), None, "stiff"),
    "E slide stiff 15": (R("elderly-control-grind-stiff-15mm-R%d"), None, "stiff"),
    "E slide soft 5": (R("elderly-control-food-grind-soft-5mm-R%d"), None, "soft"),
    "T crush stiff 5": (R("tmd-food-crush-stiff-5mm-R%d"), R("tmd-control-food-crush-stiff-5mm-R%d"), "stiff"),
    "T crush soft 5": (R("tmd-food-crush-soft-5mm-R%d"), R("tmd-control-food-crush-soft-5mm-R%d"), "soft"),
    # soft 5 mm pieces chewed before the mixing test, healthy preset: 16-17 Dec crushing; recorded grinding path, 10 and 17 Dec
    "H crush soft 5": (["healthy-crush-5mm"] + R("healthy-crush-5mm-R%d", (1, 3, 4, 5)), None, "soft"),
    "H recorded soft 5": (["seq5"] + R("healthy-grind-5mm-R%d", (1, 3, 4, 5)), None, "soft"),
    "T crush soft 5, 17 Dec": (R("tmd-crush-5mm-R%d"), None, "soft"),
}
LEFT_OUT = "healthy-grind-5mm-R2"      # a surplus repeat of the recorded path, not part of the group
SLIDE_RUNS = {"H crush soft 5": ["20261216-203117", "20261217-152704", "20261217-154912", "20261217-160426", "20261217-161604"],
              "H recorded soft 5": ["20261217-162833", "20261217-163921", "20261217-165039", "20261217-172739"],      # the piece of 10 Dec is not in the log format of the others
              "T crush soft 5, 17 Dec": ["20261217-174024", "20261217-175249", "20261217-182132", "20261217-182820", "20261217-184620"]}


# ── reading ──────────────────────────────────────────────────────────────
def probed(run):
    """True if the run started with the slow probe bite (written in its events file)"""
    return events(run).label.astype(str).str.lower().str.contains("probe").any() or (events(run).kind == "probe").any()


def openings(d):
    """rows of the widest openings: a bite runs from one to the next"""
    return find_peaks(-d.z_plan_mm.values, distance=40, prominence=2.0)[0]


def mean5(v):
    return pd.Series(v).rolling(5, min_periods=1).mean().values      # the controller's own peak filter


# ── one worker per kind of result ────────────────────────────────────────
def bites_of(a):
    """peak force per bite over the limit, for the convergence of the depth memory"""
    run, limit = a
    d = log(run); F = mean5(d.F_N.values); m = openings(d)
    return [dict(run=run, limit=limit, bite=i + 1, peak=F[p:q].max(), ratio=F[p:q].max() / limit) for i, (p, q) in enumerate(zip(m[:-1], m[1:]))]


def stiff_bites(a):
    """peak force over the limit and stiffness of each bite: peak force divided by the measured rise of the jaw since the force set in"""
    run, limit = a
    d = log(run)
    if "z_meas_mm" not in d:
        return []
    F = mean5(d.F_N.values); z = pd.to_numeric(d.z_meas_mm, errors="coerce").interpolate(limit_direction="both").rolling(3, center=True, min_periods=1).mean().values; m = openings(d); out = []
    for i, (p, q) in enumerate(zip(m[:-1], m[1:])):
        f, h = F[p:q], z[p:q]; k = int(np.argmax(f)); off = np.where(f[:k + 1] < FC)[0]; rise = h[k] - h[off[-1]] if f[k] >= 2 and len(off) else 0
        out.append(dict(run=run, limit=limit, bite=i + 1, peak=f[k], ratio=f[k] / limit, stiffness=f[k] / rise if rise > 0.2 else np.nan))
    return out


def early_rise(a):
    """rate at which the force rises in the first bite between 1 N and a quarter of the limit (N/s), before the controller can react"""
    run, limit = a
    d = log(run); p, q = openings(d)[:2]; t, F = d.t_s.values[p:q], mean5(d.F_N.values)[p:q]; k = int(np.argmax(F)); at = []
    for v in (1.0, 0.25 * limit):
        j = np.where(F[:k + 1] < v)[0][-1]; at.append(t[j] + (v - F[j]) / (F[j + 1] - F[j]) * (t[j + 1] - t[j]))
    return (0.25 * limit - 1) / max(at[1] - at[0], 0.013)


def event_of(e):
    """one unloading event, aligned at the force peak"""
    run, t_rule, left, grid = e
    d = log(run); t, F = d.t_s.values, d.F_N.values
    zm = pd.to_numeric(d.z_meas_mm, errors="coerce").interpolate(limit_direction="both").rolling(3, center=True, min_periods=1).mean().values
    w = np.where((t >= t_rule - 0.3) & (t <= t_rule + 1e-6))[0]; ip = w[np.argmax(F[w])]; tp = t[ip]
    drop = np.where((t >= tp) & (F <= 0.7 * F[ip]))[0]
    k = np.where((t >= tp) & (t <= tp + 1.0))[0]; it = k[np.nanargmax(zm[k])]
    row = dict(run=run, t_peak=tp, peak=F[ip], left_at_rule=float(np.interp(t_rule, t, F) / F[ip]), fall_s=t[drop[0]] - tp if len(drop) else np.nan, rule_s=t_rule - tp, turn_s=t[it] - tp,
               rise_mm=zm[it] - zm[ip], planned_mm=left)
    f = lambda v, r: np.interp(tp + grid, t, v) - r
    return row, 100 * f(F, 0) / F[ip], f(d.z_plan_mm.values, d.z_plan_mm.values[ip]), f(zm, zm[ip])


def slides_of(a):
    """lateral travel under load (commanded, shifted by the actuator lag), peak force and time under load, per bite"""
    key, run, last = a
    d = log(run); t, F = d.t_s.values, d.F_N.values; m = openings(d); fs = mean5(F)
    x = np.interp(t - STEP_LAG, t, d.x_sent_mm.values); out = []
    for i, (p, q) in enumerate(zip(m[:-1], m[1:])):
        on = F[p:q] > FC; both = on[1:] & on[:-1]
        out.append(dict(condition=key, run=run, bite=i + 1, slide_mm=np.abs(np.diff(x[p:q]))[both].sum(), peak_N=fs[p:q].max(),
                        contact_s=np.diff(t[p:q])[both].sum(), T_s=t[q] - t[p], stroke_mm=np.nanmax(d.z_sent_mm.values[p:q]) - np.nanmin(d.z_sent_mm.values[p:q]),
                        top_mm=np.nanmax(mean5(pd.to_numeric(d.z_meas_mm, errors="coerce").interpolate().values)[p:q])))
    return out[:last]


def feeding_run(a):
    """measured stroke and period, time near the top, and whether the food is thick again after each pause (folded)"""
    key, run = a
    d = log(run); t, F = d.t_s.values, d.F_N.values; m = openings(d); z = pd.to_numeric(d.z_meas_mm, errors="coerce").interpolate(limit_direction="both").rolling(5, center=True, min_periods=1).mean().values
    b = np.arange(1, len(m)); st, T, near, touch = [], [], [], []
    for p, q in zip(m[:-1], m[1:]):
        f, h = F[p:q], z[p:q]; st.append(h.max() - h.min()); T.append(t[q] - t[p]); near.append((np.diff(t[p:q]) * (h[1:] >= h.max() - 0.25)).sum())
        k = int(np.argmax(f)); off = np.where(f[:k + 1] < FC)[0]; touch.append(h[off[-1]] if f[k] >= 1.5 and len(off) else np.nan)     # height at which the force began its rise
    touch = np.array(touch); by = lambda r: np.nanmedian(touch[b % 5 == r]) if np.isfinite(touch[b % 5 == r]).any() else np.nan
    level = [by(r) for r in range(5)]; r = int(np.nanargmin(level))                               # the bite of five that meets the food lowest
    return dict(condition=key, run=run, bites=len(b), stroke_mm=np.median(st), period_s=np.median(T), near_top_s=np.median(near), first_after_fold=r, refold_mm=level[(r - 1) % 5] - level[r])


# ── cycle shapes ─────────────────────────────────────────────────────────
def shape(name, G=13.0, D=3.0, lam=3.35, n=4001):
    """x and z (mm, z = 0 at the top of the bite) of one cycle with the healthy preset, eight harmonics as in the controller"""
    d = pd.read_csv(os.path.join(CYCLES, name + ".csv")); N = len(d)
    B = lambda th: np.stack([np.ones_like(th)] + [f(k * th) for k in range(1, 9) for f in (np.cos, np.sin)], axis=-1)
    th = 2 * np.pi * np.arange(N) / N; g = np.linspace(0, 2 * np.pi, n)
    cz = np.linalg.lstsq(B(th), d.z_mm.values / -d.z_mm.min(), rcond=None)[0]; cx = np.linalg.lstsq(B(th), d.x_mm.values, rcond=None)[0]
    return (1.0 if "crushing" in name else lam) * (B(g) @ cx), (G + D) * np.minimum(0, B(g) @ cz)


PATTERNS = {"crushing": "healthy_human_crushing", "recorded": "healthy_human_grinding", "redesigned": "grinding_glide"}


# ── mixing scores ────────────────────────────────────────────────────────
class Scores:
    """ViewGum (faces pooled), colour-share corrected and rebalanced scores of a piece at a cycle count, in % (0: unchewed, 100: hand-mixed)."""

    def __init__(self):
        p = lambda f: os.path.join(SCORES, f)
        self.ph = pd.read_csv(p("photo_scores.csv")); self.ph = self.ph[self.ph.side.isin(["A", "B"])]
        self.sp = pd.read_csv(p("specimen_scores.csv"))
        self.rb = pd.read_csv(p("piece_scores_rebalanced.csv"))
        self.ref = {m: (self.sd(u, 0), self.sd(h, 0), float(self.sp[self.sp.specimen == u].sd_balanced_mean.iloc[0]))
                    for m, u, h in (("stiff", "unchewed-plan-batch-5mm", "mixed-plan-batch"), ("soft", "unchewed-soft-plan", "mixed-soft-plan"))}

    def faces(self, label, cycles):
        return self.ph[(self.ph.specimen == label) & (self.ph.cycles == cycles)]

    def sd(self, label, cycles):
        f = self.faces(label, cycles)
        return float(np.sqrt(1 - abs((f.pixels * f.R * np.exp(1j * np.radians(f.mean_hue_deg))).sum() / f.pixels.sum())))

    def get(self, label, cycles, material):
        s0, s100, c0 = self.ref[material]
        if self.faces(label, cycles).empty:
            return None
        r = self.rb[(self.rb.specimen == label) & (self.rb.cycles == cycles)]; c = self.sp[(self.sp.specimen == label) & (self.sp.cycles == cycles)]
        return dict(viewgum=100 * (s0 - self.sd(label, cycles)) / (s0 - s100), faces=len(self.faces(label, cycles)),
                    rebalanced=float(r.rebalanced_pct.iloc[0]) if len(r) else np.nan, green=100 * float(r.mixed.iloc[0]) if len(r) else np.nan,
                    corrected=100 * (c0 - float(c.sd_balanced_mean.iloc[0])) / c0 if len(c) else np.nan)


def contrast(a, b):
    """difference of the means b - a with Welch's 95 % interval, exact rank test, and whether the two groups overlap"""
    a, b = np.asarray(a, float), np.asarray(b, float); a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); d = b.mean() - a.mean()
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); h = stats.t.ppf(0.975, df) * np.sqrt(va + vb)
    return dict(a=a.mean(), b=b.mean(), diff=d, lo=d - h, hi=d + h, p=stats.mannwhitneyu(a, b, alternative="two-sided", method="exact").pvalue,
                apart=bool(max(a.min(), b.min()) > min(a.max(), b.max())), na=len(a), nb=len(b))


CONTRASTS = [   # what changes, from, to, everything else that also changes
    ("food", "stiff to soft food", "TMD, crushing, 5 mm", "T crush stiff 5", "T crush soft 5", ""),
    ("food", "stiff to soft food", "healthy, crushing, 5 mm", "H crush stiff 5", "H crush soft 5", "sessions"),
    ("path", "recorded to redesigned grinding", "healthy, soft, 5 mm", "H recorded soft 5", "H slide soft 5", "sessions"),
    ("path", "crushing to redesigned grinding", "healthy, soft, 5 mm", "H crush soft 5", "H slide soft 5", "sessions"),
    ("path", "crushing to recorded grinding", "healthy, soft, 5 mm", "H crush soft 5", "H recorded soft 5", ""),
    ("path", "crushing on ridge to redesigned grinding on teeth", "elderly, stiff, 15 mm", "E crush stiff 15", "E slide stiff 15", "surface"),
    ("preset", "healthy to TMD preset", "crushing, stiff, 5 mm", "H crush stiff 5", "T crush stiff 5", ""),
    ("preset", "healthy to TMD preset", "crushing, soft, 5 mm", "H crush soft 5", "T crush soft 5", "sessions"),
    ("preset", "healthy to elderly preset", "redesigned grinding, soft, 5 mm", "H slide soft 5", "E slide soft 5", ""),
    ("preset", "healthy to elderly preset on ridge", "crushing, stiff, 15 mm", "H crush stiff 15", "E crush stiff 15", "surface"),
    ("size", "15 to 5 mm pieces", "healthy, crushing, stiff", "H crush stiff 15", "H crush stiff 5", ""),
    ("size", "15 to 5 mm pieces", "healthy, redesigned grinding, soft", "H slide soft 15", "H slide soft 5", ""),
    ("repeat", "same condition, two days later", "TMD, crushing, soft, 5 mm", "T crush soft 5, 17 Dec", "T crush soft 5", "sessions"),
    ("other", "healthy crushing to elderly redesigned grinding", "stiff, 15 mm", "H crush stiff 15", "E slide stiff 15", "preset and path"),
]


def main():
    N = {}; os.makedirs(OUT, exist_ok=True)
    save = lambda df, f: df.to_csv(os.path.join(OUT, f), index=False, float_format="%.5g")
    # 1. contact lengthens the cycle: the network law, Eq. (4)
    c = pd.read_csv(os.path.join(TABLES, "phase_slowing_cycles.csv")); q = c[c.A > 0.05]; save(q[["run", "A", "stretch", "T_nominal", "F_peak"]], "law_cycles.csv")
    N["law"] = dict(slope=(q.A * q.stretch).sum() / (q.A ** 2).sum(), r=np.corrcoef(q.A, q.stretch)[0, 1], cycles=len(q), runs=q.run.nunique(),
                    longest_pct=float((100 * c[c.F_peak > FC].stretch / c[c.F_peak > FC].T_nominal).max()))
    with ProcessPoolExecutor(6) as ex:
        # 2. bite to bite: peak force over the limit
        reg = pd.read_csv(os.path.join(TABLES, "force_regulation_runs.csv")); inc = reg[reg.included]
        b = pd.DataFrame([r for rows in ex.map(bites_of, list(zip(inc.run, inc.limit)), chunksize=8) for r in rows]); b["probe"] = b.run.map({r: probed(r) for r in inc.run}); save(b, "bite_convergence.csv")
        by = lambda q: {int(k): dict(median=v.median(), q1=v.quantile(.25), q3=v.quantile(.75), above=float((v > 1.2).mean()), n=len(v)) for k, v in q[q.bite <= 9].groupby("bite").ratio}
        N["regulation"] = dict(runs=len(inc), runs_all=len(reg), missed=int((~reg.touched).sum()), at_bound=int((reg.touched & ~reg.memory_active).sum()),
                               last5_median=inc.ratio.median(), last5_q=list(inc.ratio.quantile([.25, .75])), within20=float((abs(inc.ratio - 1) <= .2).mean()),
                               limits={str(k): int(v) for k, v in pd.cut(inc.limit, [0, 6, 30, 60, 100]).value_counts().sort_index().items()},
                               runs_probe=int(b[b.probe].run.nunique()), by_bite=by(b), by_bite_no_probe=by(b[~b.probe]), by_bite_probe=by(b[b.probe]))
        # the same without the probe, before and after the change of the firmware (options of each run: read only)
        cfg = development_runs().rename(columns=dict(limit_N="limit", reflex_gain="gain", feedforward="ff")); cfg["probe"] = [probed(r) for r in cfg.run]; ff = dict(zip(cfg.run, cfg.ff == 1))
        cfg["lowering"] = cfg.gain * (cfg.limit - 1.5)                    # speed at which the top of the bite is lowered when the force is at the limit (mm/s)
        b["feedforward"] = b.run.map(ff); save(b, "bite_convergence.csv"); np_ = b[~b.probe]; same = np_[(np_.limit >= 12) & (np_.limit <= 30)]
        part = lambda q: dict(runs=int(q.run.nunique()), limits=[float(q.limit.min()), float(q.limit.max())], first=q[q.bite == 1].ratio.median(), first_above=int((q[q.bite == 1].ratio > 1.2).sum()), by_bite=by(q),
                              lowering=float(cfg[cfg.run.isin(q.run)].lowering.median()))
        N["first_bite"] = {k: dict(before=part(q[~q.feedforward]), after=part(q[q.feedforward])) for k, q in (("same_limits", same), ("all_limits", np_))}
        # part of the difference comes from the objects: first peak against the firmware at equal early rise of the force (regression of the logarithms)
        one = same[same.bite == 1].copy(); one["early"] = list(ex.map(early_rise, list(zip(one.run, one.limit)))); X = np.c_[np.ones(len(one)), np.log(one.early / one.limit), one.feedforward.astype(float)]; y = np.log(one.ratio.values)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]; res = y - X @ beta; dof = len(y) - 3; se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * float(res @ res) / dof); h = stats.t.ppf(.975, dof) * se[2]
        N["first_bite"]["equal_rise"] = dict(runs=len(one), factor=np.exp(beta[2]), lo=np.exp(beta[2] - h), hi=np.exp(beta[2] + h), p=2 * stats.t.sf(abs(beta[2] / se[2]), dof), early_before=one[~one.feedforward].early.median(), early_after=one[one.feedforward].early.median())
        N["probe_use"] = dict(runs=int(cfg.probe.sum()), of=len(cfg), before=int(cfg[cfg.probe & ~(cfg.run >= "20261116-1726")].shape[0]))
        N["lowering"] = {k: float(q.lowering.median()) for k, q in (("until 2 Nov", cfg[cfg.run < "20261103"]), ("9 to 16 Nov", cfg[(cfg.run > "20261103") & (cfg.ff == 0)]), ("feed-forward", cfg[cfg.ff == 1]))}
        # overshoot against the travel in which the force reaches the limit (limit / stiffness), without the probe, after the change of the firmware
        s = cfg[~cfg.probe & (cfg.ff == 1) & (cfg.limit >= 12)]; sb = pd.DataFrame([r for rows in ex.map(stiff_bites, list(zip(s.run, s.limit)), chunksize=8) for r in rows])
        sb["travel_mm"] = sb.limit / sb.stiffness; sb["previous_mm"] = sb.limit / sb.groupby("run").stiffness.shift(1); save(sb, "overshoot_bites.csv")      # previous: stiffness of the bite before, which does not contain the present peak
        sb = sb[(sb.ratio >= 0.5) & sb.stiffness.notna()]; over = lambda q: dict(bites=len(q), runs=int(q.run.nunique()), above=int((q.ratio > 1.2).sum()), share=float((q.ratio > 1.2).mean()), largest=q.ratio.max())
        N["overshoot"] = dict(all=over(sb), **{name: {f"{lo}-{hi}": over(sb[(sb[col] > lo) & (sb[col] <= hi)]) for lo, hi in ((0, 1), (1, 2), (2, 1000))} for name, col in (("travel", "travel_mm"), ("previous", "previous_mm"))},
                              stiff_low_limit=over(sb[(sb.stiffness > 30) & (sb.limit <= 30)]), stiff_high_limit=over(sb[(sb.stiffness > 30) & (sb.limit > 30)]))
        # 3. protection: rigid object, unloading events
        rows = [dict(r, group=grp) for (grp, run), rs in zip(RIGID, ex.map(bites_of, [(run, 100.0) for _, run in RIGID])) for r in rs]; save(pd.DataFrame(rows), "rigid_object.csv")
        N["rigid"] = {f"{grp} {run}": [round(r["peak"], 1) for r in rows if r["run"] == run] for grp, run in RIGID}
        u = pd.read_csv(os.path.join(TABLES, "unloading_closing_events.csv")); grid = np.arange(-0.4, 0.801, 0.02)
        ev = list(ex.map(event_of, [(r.run, r.t, r.plan_left_mm, grid) for r in u.itertuples()], chunksize=4)); E = pd.DataFrame([e[0] for e in ev]); save(E, "unloading_events.csv")
        tr = {n: np.array([e[i] for e in ev]) for i, n in ((1, "force"), (2, "plan"), (3, "jaw"))}
        save(pd.DataFrame(dict(t=grid, **{f"{n}_{s}": np.nanpercentile(v, p, axis=0) for n, v in tr.items() for s, p in (("q1", 25), ("med", 50), ("q3", 75))})), "unloading_traces.csv")
        N["unloading"] = dict(events=len(E), runs=E.run.nunique(), **{k: dict(median=E[k].median(), q1=E[k].quantile(.25), q3=E[k].quantile(.75), min=E[k].min(), max=E[k].max())
                                                                      for k in ("peak", "left_at_rule", "fall_s", "rule_s", "turn_s", "rise_mm", "planned_mm")},
                              confirm_s=float((E.rule_s - E.fall_s).median()), actuator_s=float((E.turn_s - E.rule_s).median()))
        # real food: force traces of Fig. 3a (mean of five samples, as the controller reads it) and the peaks of all runs
        fd = pd.read_csv(os.path.join(TABLES, "real_food_runs.csv")); pk = lambda q: [np.array(s.split(), float) for s in q.peaks]; tr = []
        for food, run in FOOD:
            d = log(run); tr.append(pd.DataFrame(dict(food=food, run=run, t=d.t_s.values, force=mean5(d.F_N.values))))
        save(pd.concat(tr), "food_traces.csv")
        ev = lambda run: [[float(r.t_s), r.label] for r in events(run).itertuples() if r.kind == "break"]
        N["food"] = {f"{food}, {day}": dict(runs=len(q), bites=int(sum(map(len, pk(q)))), largest=max(p.max() for p in pk(q)), events=int(q.breaks.sum()), last3_first3=[float(p[-3:].mean() / p[:3].mean()) for p in pk(q) if len(p) >= 8]) for (day, food), q in fd.groupby(["day", "food"])}
        for key, q in (("carrot 20 N, after", fd[(fd.day == "27 Nov") & (fd.limit == 20)]), ("carrot 100 N, after", fd[(fd.day == "27 Nov") & (fd.limit == 100)]), ("carrot 100 N, before", fd[(fd.day == "16 Nov") & (fd.food == "carrot") & (fd.limit == 100)])):
            v = np.concatenate(pk(q)); N["food"][key] = dict(runs=len(q), bites=len(v), median=float(np.median(v)), largest=v.max(), smallest=v.min(), above_limit=int((v > q.limit.iloc[0]).sum()), first=[float(p[0]) for p in pk(q)], plan_top=[q.plan_top.min(), q.plan_top.max()])
        N["food"]["traces"] = {food: dict(run=run, limit=float(fd[fd.run == run].limit.iloc[0]), events=ev(run)) for food, run in FOOD}
        carrot = E.run.str[:15].isin(fd[fd.food == "carrot"].run); N["unloading"]["carrot"] = dict(events=int(carrot.sum()), rise=[E[carrot].rise_mm.min(), E[carrot].rise_mm.max()], planned=[E[carrot].planned_mm.min(), E[carrot].planned_mm.max()])
        E["carrot"] = carrot; save(E, "unloading_events.csv")
        # 4. the grinding path: geometry, slide on the robot, sideways force on silicone
        P = {k: shape(v) for k, v in PATTERNS.items()}; save(pd.DataFrame({f"{k}_{a}": v[i] for k, v in P.items() for i, a in enumerate("xz")}), "paths.csv")
        near = np.r_[0.05:3.01:0.05]; sl = {}
        for k, (x, z) in P.items():
            up = [z >= z.max() - d for d in near]; sl[k] = [np.abs(np.diff(x))[m[1:] & m[:-1]].sum() for m in up]
        save(pd.DataFrame(dict(depth_mm=near, **sl)), "slide_geometry.csv")
        N["geometry"] = {k: dict(top_mm=float(P[k][1].max()), slide_half_mm=float(np.interp(0.5, near, sl[k])), slide_1mm=float(np.interp(1.0, near, sl[k])), width_mm=float(np.ptp(P[k][0])),
                                 time_near_top=float((P[k][1] >= P[k][1].max() - 0.25).mean())) for k in P}
        pieces = pd.read_csv(os.path.join(TABLES, "plan_pieces.csv")); names = dict(zip(range(1, 10), list(COND)[:9]))
        jobs = [(names[p.cell], r.split("_")[0], None) for p in pieces.itertuples() for r in str(p.runs).split()] + [(k, r, None) for k, rs in SLIDE_RUNS.items() for r in rs]
        S = pd.DataFrame([r for rows in ex.map(slides_of, jobs, chunksize=4) for r in rows]); save(S, "slide_bites.csv")
        L = S[S.peak_N >= 1.5].groupby("condition")
        N["slide"] = {k: dict(slide_median=v.slide_mm.median(), q1=v.slide_mm.quantile(.25), q3=v.slide_mm.quantile(.75), bites=len(v), contact_s=v.contact_s.median()) for k, v in L}
        N["motion"] = {k: dict(peak=v.peak_N.median(), peak_max=v.peak_N.max(), T=v.T_s.median(), stroke=v.stroke_mm.median(), top=v.top_mm.median(), contact_s=v.contact_s.median(), bites=len(v)) for k, v in S.groupby("condition")}
        W = pd.DataFrame(ex.map(feeding_run, [(k, r) for k, r, _ in jobs], chunksize=4)); save(W, "feeding_runs.csv"); plan = W[W.condition.isin(list(COND)[:9])]
        N["presets_measured"] = {k: dict(stroke=v.stroke_mm.median(), period=v.period_s.median()) for k, v in plan.groupby(plan.condition.str[0])}
        N["near_top_s"] = {k: v.near_top_s.median() for k, v in W.groupby("condition")}
        N["folding"] = dict(runs=len(plan), runs_thick_again=int((plan.refold_mm > 0.5).sum()), min_mm=plan.refold_mm.min(), max_mm=plan.refold_mm.max(), pieces=len(pieces), cycles=int(plan.bites.sum()))
        rows = []
        for path, run in SILICONE:
            d = log(run); F, Fy = d.F_N.values, d.Fy_tared_N.values; m = openings(d); m = m if len(m) > 1 else np.array([0, len(d) - 1])
            for i, (p, q_) in enumerate(zip(m[:-1], m[1:])):
                if F[p:q_].max() > 30:
                    on = F[p:q_] > 5; rows.append(dict(path=path, run=run, bite=i + 1, peak_N=F[p:q_].max(), side_N=np.abs(Fy[p:q_][on]).max(), first_contact_z=d.z_sent_mm.values[p:q_][np.argmax(F[p:q_] > 1)]))
        sil = pd.DataFrame(rows); save(sil, "silicone_bites.csv")
        N["silicone"] = {k: dict(bites=len(v), peak=v.peak_N.median(), side=v.side_N.median(), side_min=v.side_N.min(), side_max=v.side_N.max(), ratio=(v.side_N / v.peak_N).median(),
                                 runs={r: dict(bites=len(w), peak=[w.peak_N.min(), w.peak_N.max()], side=[w.side_N.min(), w.side_N.max()], ratio=(w.side_N / w.peak_N).median()) for r, w in v.groupby("run")}) for k, v in sil.groupby("path")}
    # 5. mixing
    sc = Scores(); rows = []
    for key, (labs, more, mat) in COND.items():
        for i, lab in enumerate(labs):
            for l in [lab] + ([more[i]] if more else []):
                for cy in sorted(sc.ph[sc.ph.specimen == l].cycles.unique()):
                    rows.append(dict(condition=key, piece=i + 1, label=l, cycles=int(cy), **sc.get(l, cy, mat)))
    mx = pd.DataFrame(rows); save(mx, "mixing.csv")
    at50 = {k: v for k, v in mx[mx.cycles == 50].groupby("condition")}
    N["mixing"] = {k: {str(cy): {s: dict(mean=v[s].mean(), sd=v[s].std(), n=int(v[s].notna().sum()), min=v[s].min(), max=v[s].max()) for s in ("viewgum", "rebalanced", "corrected", "green")}
                       for cy, v in mx[(mx.condition == k) & mx.cycles.isin([20, 50, 60, 100])].groupby("cycles")} for k in COND}
    half = {}                                                       # cycles at which the mean of the pieces reaches 50 %
    for k in COND:
        g = mx[mx.condition == k].groupby("cycles").viewgum.agg(["mean", "size"]); g = g[g["size"] >= 4]; x, y = np.r_[0, g.index], np.r_[0, g["mean"]]; i = np.argmax(y >= 50)
        half[k] = float(np.interp(50, y[i - 1:i + 1], x[i - 1:i + 1])) if (y >= 50).any() else None
    N["half_mixed_after"] = half
    extra = sc.get(LEFT_OUT, 50, "soft"); N["left_out_piece"] = dict(label=LEFT_OUT, viewgum=extra["viewgum"], mean_with_it=float(np.r_[at50["H recorded soft 5"].viewgum, extra["viewgum"]].mean()))
    rows = []
    for kind, what, where, a, b_, also in CONTRASTS:
        for s in ("viewgum", "rebalanced", "corrected"):
            rows.append(dict(kind=kind, what=what, where=where, a_cond=a, b_cond=b_, also=also, score=s, **contrast(at50[a][s], at50[b_][s])))
    ct = pd.DataFrame(rows); save(ct, "contrasts.csv")
    # force against mixing, stiff pieces: median peak over the first 50 cycles of each piece
    rows = []
    for p in pieces.itertuples():
        k = names[p.cell]; s_ = S[(S.condition == k) & S.run.isin([r.split("_")[0] for r in str(p.runs).split()])]
        rows.append(dict(condition=k, piece=p.repeat, viewgum=float(at50[k][at50[k].piece == p.repeat].viewgum.iloc[0]), peak_N=s_.peak_N.iloc[:50].median(), slide_mm=s_.slide_mm.iloc[:50].median()))
    fp = pd.DataFrame(rows); save(fp, "force_mixing.csv"); st = fp[fp.condition.str.contains("crush stiff")]
    hp = st[st.condition.str.startswith("H")]; cen = st[["peak_N", "viewgum"]] - st.groupby("condition")[["peak_N", "viewgum"]].transform("mean")
    N["force_mixing"] = dict(stiff_crushing_pieces=len(st), spearman=float(stats.spearmanr(st.peak_N, st.viewgum)[0]),
                             spearman_healthy=float(stats.spearmanr(hp.peak_N, hp.viewgum)[0]), spearman_centred=float(stats.spearmanr(cen.peak_N, cen.viewgum)[0]),
                             **{k: dict(peak=v.peak_N.median(), viewgum=v.viewgum.mean()) for k, v in fp.groupby("condition")})
    N["references"] = {m: dict(sd_unchewed=v[0], sd_hand_mixed=v[1]) for m, v in sc.ref.items()}
    json.dump(N, open(os.path.join(OUT, "numbers.json"), "w"), indent=1, default=float)
    return N, ct


if __name__ == "__main__":
    N, ct = main()
    print(json.dumps({k: N[k] for k in ("law", "regulation", "unloading", "geometry", "slide", "silicone", "force_mixing", "left_out_piece")}, indent=0, default=lambda v: round(float(v), 3))[:6500])
    print(ct[ct.score == "viewgum"].drop(columns=["score", "a_cond", "b_cond"]).round(2).to_string())
