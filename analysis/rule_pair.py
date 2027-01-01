"""The unloading rule off and on with the same settings, 2 November: results/data/rule_pair_events.csv and rule_pair_traces.csv.

    python rule_pair.py

The rule (its first version) is off in the first four runs and on in the last.
In the runs without it the script applies its test to the log: within three commands (60 ms) of the closing, the force falls by
30 % and at least 3 N from at least 5 N while the target height does not go down; first time in a cycle. In the run with it
the times are those of the logged events. Heights are target heights; the jaw height was not logged on that day.
"""
import os

import numpy as np
import pandas as pd

from logs import OUT, events, log

RUNS = [("20261102-150617", "off"), ("20261102-151344", "off"), ("20261102-151816", "off"), ("20261102-152104", "off"), ("20261102-155225", "on")]
PAIR = {"20261102-151344": "off", "20261102-155225": "on"}


def lows(zp):
    """indices of the widest openings (minima of the planned height)"""
    k = [0]
    for i in range(1, len(zp) - 1):
        if zp[i] <= zp[max(0, i - 60):i + 61].min() + 1e-9 and i - k[-1] > 40:
            k.append(i)
    return k + [len(zp)]


def fires(F, z, zp, cuts):
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        for i in range(max(a, 3), a + int(np.argmax(zp[a:b])) + 1):
            top = F[i - 3:i].max()
            if top >= 5 and top - F[i] >= max(0.3 * top, 3) and z[i] >= z[i - 3] - 0.05 and zp[i] >= zp[i - 3]:
                out.append(i); break
    return out


ev, tr = [], []
for run, rule in RUNS:
    d = log(run); t, F, z, zp = (d[c].values for c in ("t_s", "F_N", "z_mm", "z_plan_mm")); cuts = lows(zp)
    if rule == "off":
        at = fires(F, z, zp, cuts)
    else:
        e = events(run); at = [int(np.argmin(np.abs(t - x))) for x in e[e.kind == "break"].t_s]
    for i in at:
        a = max(c for c in cuts if c <= i); b = min(c for c in cuts if c > i); j = i - 1                 # j: last command before the rule
        lo = i + int(np.argmin(F[i:min(b, i + 11)]))
        ev.append(dict(run=run, rule=rule, cycle=cuts.index(a), t=t[i], peak_N=F[a:i + 1].max(), planned_mm=zp[j:b].max() - zp[j], rise_mm=max(0, z[i:b].max() - z[j]), low_N=F[lo], again_N=F[lo:b].max()))
    if run in PAIR:
        k = t <= 4.2; tr.append(pd.DataFrame(dict(rule=rule, t=t[k], force=F[k], target=z[k], plan=zp[k])))
ev = pd.DataFrame(ev); ev.to_csv(os.path.join(OUT, "rule_pair_events.csv"), index=False, float_format="%.4g"); pd.concat(tr).to_csv(os.path.join(OUT, "rule_pair_traces.csv"), index=False, float_format="%.5g")
print(ev.round(2).to_string())
