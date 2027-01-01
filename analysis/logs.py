"""Where the data are, and how a run is read."""
import os
from functools import lru_cache

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")                       # the sorted data folder
SCORES = os.path.join(DATA, "mixing_scores")
PIECES = os.path.join(DATA, "piece_photos")
PATTERNS = os.path.join(ROOT, "controller", "patterns")
RESULTS = os.path.join(HERE, "results")                 # everything the scripts of this folder write
TABLES = os.path.join(RESULTS, "tables")                # run_tables.py
OUT = os.path.join(RESULTS, "data")                     # analysis.py, rule_pair.py, overview_curves.py
FIGURES = os.path.join(RESULTS, "figures")              # make_figures.py

INDEX = pd.read_csv(os.path.join(DATA, "runs.csv"))     # one row per run: file, conditions, settings (data/README.md)
FILE = dict(zip(INDEX.run, INDEX.file))


def log(run):
    """the log of a run, one row per position command"""
    return pd.read_csv(os.path.join(DATA, FILE[run]))


def events(run):
    """what the controller noted during the run (probe, bites, breaks, stops, pauses); empty for the runs without events"""
    f = os.path.join(DATA, FILE[run][:-4] + "_events.csv")
    return pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=["t_s", "kind", "label"])


@lru_cache(maxsize=None)
def cached_log(run):
    """as log(), kept in memory; do not change the table it returns"""
    return log(run)


def development_runs():
    """the 352 runs of 15 October to 11 December 2026, recorded while the controller was being developed"""
    return INDEX[INDEX.development_set == 1].reset_index(drop=True)
