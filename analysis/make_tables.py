"""The two large LaTeX tables of the appendix, from results/data/*.csv: results/table_conditions.tex and results/table_contrasts.tex"""
import os

import pandas as pd

from logs import OUT, RESULTS

D = lambda f: pd.read_csv(os.path.join(OUT, f))
mx, sl, fr, ct = D("mixing.csv"), D("slide_bites.csv"), D("feeding_runs.csv"), D("contrasts.csv")
NAMES = [("healthy, limit 150\\unit{N}", [("H crush stiff 15", "crushing, stiff thick"), ("H crush stiff 5", "crushing, stiff thin"), ("H slide soft 15", "redesigned path, soft thick"), ("H slide soft 5", "redesigned path, soft thin")]),
         ("elderly, limit 100\\unit{N}; end: 100 cycles", [("E crush stiff 15", "crushing on ridge, stiff thick"), ("E slide stiff 15", "redesigned path, stiff thick"), ("E slide soft 5", "redesigned path, soft thin")]),
         ("TMD, limit 100\\unit{N}; end: 60 cycles", [("T crush stiff 5", "crushing, stiff thin"), ("T crush soft 5", "crushing, soft thin")]),
         ("chewed between 10 and 17 December", [("H crush soft 5", "healthy, crushing, soft thin"), ("H recorded soft 5", "healthy, human-based, soft thin"), ("T crush soft 5, 17 Dec", "TMD, crushing, soft thin")])]
pm = lambda v: f"${v.mean():.1f}\\pm{v.std():.1f}$" if v.notna().sum() > 2 else "--"
out = []
for head, rows in NAMES:
    earlier = head.startswith("chewed"); out.append(("\\addlinespace[3pt]\n" if out else "") + f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{head}}}}} \\\\")
    for k, name in rows:
        s = sl[sl.condition == k]; g = mx[(mx.condition == k)]; a = g[g.cycles == 50]; last = g.cycles.max(); e = g[g.cycles == last] if last > 50 else None
        food = s[s.peak_N >= 1.5].slide_mm; q = s.peak_N.quantile([.5, .25, .75]).values
        bites = f"{len(s)}" if len(s) else "--"; n = lambda x: f"{x:.0f}" if x >= 10 else f"{x:.1f}"
        peak = "--" if earlier else f"{n(q[0])} [{n(q[1])}, {n(q[2])}]"; con = "--" if earlier else f"{s.contact_s.median():.2f}"; slide = f"{food.median():.1f}" if len(food) else "--"
        out.append(f"{name} & {bites} & {peak} & {con} & {slide} & {pm(a.viewgum)} & {pm(e.viewgum) if e is not None else ''} & {pm(a.corrected)} & {pm(a.rebalanced)} \\\\")
open(os.path.join(RESULTS, "table_conditions.tex"), "w").write("\n".join(out) + "\n")

LAB = {"T crush stiff 5|T crush soft 5": "stiff to soft food: TMD, crushing, thin", "H crush stiff 5|H crush soft 5": "stiff to soft food: healthy, crushing, thin$^{*}$", "H recorded soft 5|H slide soft 5": "human-based to redesigned path: healthy, soft thin$^{*\\#}$",
       "H crush soft 5|H slide soft 5": "crushing to redesigned path: healthy, soft thin$^{*\\#}$", "H crush soft 5|H recorded soft 5": "crushing to human-based path: healthy, soft thin", "E crush stiff 15|E slide stiff 15": "crushing on ridge to redesigned path: elderly, stiff thick$^{\\dagger}$",
       "H crush stiff 5|T crush stiff 5": "healthy to TMD: crushing, stiff thin", "H crush soft 5|T crush soft 5": "healthy to TMD: crushing, soft thin$^{*}$", "H slide soft 5|E slide soft 5": "healthy to elderly: redesigned path, soft thin$^{\\#}$",
       "H crush stiff 15|E crush stiff 15": "healthy to elderly on ridge: crushing, stiff thick$^{\\dagger}$", "H crush stiff 15|H crush stiff 5": "thick to thin: healthy, crushing, stiff", "H slide soft 15|H slide soft 5": "thick to thin: healthy, redesigned path, soft$^{\\#}$",
       "T crush soft 5, 17 Dec|T crush soft 5": "repeated after two days: TMD, crushing, soft thin$^{*}$", "H crush stiff 15|E slide stiff 15": "healthy crushing to elderly redesigned path: stiff thick$^{\\ddagger}$"}
sg = lambda x: f"{x:+.1f}".replace("-", "$-$").replace("+", "$+$"); rows = []
for key, name in LAB.items():
    a, b = key.split("|"); g = ct[(ct.a_cond == a) & (ct.b_cond == b)].set_index("score"); v = g.loc["viewgum"]
    rows.append(f"{name} & {v.a:.0f} & {v.b:.0f} & {sg(v['diff'])} [{sg(v.lo)}, {sg(v.hi)}] & {v.p:.3f} & {sg(g.loc['corrected']['diff'])} & {sg(g.loc['rebalanced']['diff'])} \\\\")
open(os.path.join(RESULTS, "table_contrasts.tex"), "w").write("\n".join(rows) + "\n")
print(open(os.path.join(RESULTS, "table_conditions.tex")).read()); print(open(os.path.join(RESULTS, "table_contrasts.tex")).read())
