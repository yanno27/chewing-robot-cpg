# Analysis of the report

The scripts run in this order; the first lines of each say what it reads and writes.

| Script | Writes (in `results/`) |
|---|---|
| `run_tables.py` | `tables/`: one row per cycle, run, unloading event or piece |
| `analysis.py` | `data/*.csv` behind the figures, and `data/numbers.json`, the numbers of the text |
| `rule_pair.py` | `data/rule_pair_*.csv`: the same food with and without the unloading rule |
| `overview_curves.py` | `data/overview_curves.csv`: simulated curves of Fig. 1b (model in `cpg_model.py`) |
| `make_tables.py` | `table_conditions.tex`, `table_contrasts.tex` |
| `make_figures.py` | `figures/`: all figures, as PDF and PNG |

`logs.py` finds a run in `data/` from its name: `log("20261215-171430")`, `events("20261215-171430")`.

| Figure | File | Data |
|---|---|---|
| 1 | `fig_overview` | `overview_curves.csv` (simulation) |
| 2 | `fig_adaptation` | `law_cycles.csv`, `tables/force_regulation_runs.csv`, `tables/adaptation_run_20261215-171430_bites.csv` |
| 3 | `fig_protection` | `food_traces.csv`, `unloading_traces.csv`, `unloading_events.csv` |
| 4 | `fig_path` | `paths.csv`, `slide_bites.csv`, `silicone_bites.csv`, `mixing.csv` |
| 5 | `fig_feeding` | `mixing.csv`, `contrasts.csv`, `force_mixing.csv`, the photographs |
| A1 to A6 | `fig_app_adaptation`, `_tracking`, `_probe`, `_pair`, `_mixing`, `_pieces` | `bite_convergence.csv`, two runs of 16 November, `rigid_object.csv` and `overshoot_bites.csv`, `rule_pair_*.csv`, `mixing.csv`, the photographs |

**Short names of the conditions.** H, E, T: healthy, elderly and TMD preset; `slide`: redesigned grinding path; `recorded`:
human-based grinding path; then food and thickness in mm. `H slide soft 5` is a soft piece of 5 mm ground on the redesigned path
with the healthy preset.
