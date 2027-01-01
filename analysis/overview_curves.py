"""Curves of the box "Jaw and food" in Fig. 1b: writes results/data/overview_curves.csv.

They come from the simulation in cpg_model.py (phase and amplitude equations and the rule from bite to bite, with a spring as food), not from a robot run.
"""
import os

import pandas as pd

from cpg_model import simulate
from logs import OUT

LIMIT = 20.0                                                                 # F* (N)
food, peaks = simulate(bites=5, stiff=11.0, touch=-1.0, learn=True, limit=LIMIT, food=lambda i: i >= 1)   # the first bite is empty
free, _ = simulate(bites=5, stiff=0.0, touch=9.0)
rows = [pd.DataFrame(dict(curve=name, t_s=d.t, z_mm=d.z, F_N=d.F)).iloc[::5] for name, d in (("food", food), ("free", free))]
pd.concat(rows).round(4).to_csv(os.path.join(OUT, "overview_curves.csv"), index=False)
print("peaks (N):", [round(p, 1) for p in peaks])
