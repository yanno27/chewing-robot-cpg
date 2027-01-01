"""Mixing of every piece at every photograph, in % between an unchewed and a hand-mixed piece of the same material.

    python piece_scores.py            # reads and writes data/mixing_scores/: -> piece_scores.csv

Main score, ViewGum: M = 100 (s0 - s) / (s0 - s100), with s = sqrt(1 - R) the hue spread of the piece, s0 that of the
unchewed piece and s100 that of a piece mixed by hand until uniform, photographed in the same light box. The pixels of
the two faces are pooled, as if the piece were one photo: R = |sum n_i R_i exp(i h_i)| / sum n_i over the faces, from the
pixel count n_i, the resultant length R_i and the mean hue h_i of photo_scores.csv. The mean of the two face scores would
read too high when a folded piece shows one colour on each face.

Corrected score: the same scale with sd_balanced (score_specimens.py), which gives both colour sides half the weight.
Its 100 % is a spread of zero, and it is the mean of the faces, because it cannot be pooled from the saved columns.
On unmixed pieces that show more of one colour ViewGum reads too high; on well-mixed, green pieces the corrected
score reads too low.
"""
import os

import numpy as np
import pandas as pd

SCORES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "mixing_scores")
REFERENCES = {"plasticine": ("unchewed-plan-batch-5mm", "mixed-plan-batch"), "play-dough": ("unchewed-soft-plan", "mixed-soft-plan")}   # 0 %, 100 %


def pooled_spread(faces):
    """ViewGum's spread over the pooled pixels of the faces (rows of photo_scores.csv)"""
    v = (faces.pixels * faces.R * np.exp(1j * np.radians(faces.mean_hue_deg))).sum() / faces.pixels.sum()
    return float(np.sqrt(max(0.0, 1 - abs(v))))


def main():
    read = lambda f: pd.read_csv(os.path.join(SCORES, f))
    pieces, photos, both = read("pieces.csv"), read("photo_scores.csv"), read("specimen_scores.csv")
    face = lambda label, cycles: photos[(photos.specimen == label) & (photos.cycles == cycles)]
    balanced = both.set_index(["specimen", "cycles"]).sd_balanced_mean
    rows = []
    for p in pieces[pieces.condition != "reference"].itertuples():
        unchewed, mixed = REFERENCES[p.material]
        s0, s100, c0 = pooled_spread(face(unchewed, 0)), pooled_spread(face(mixed, 0)), balanced[unchewed, 0]
        for cycles in sorted(photos[photos.specimen == p.specimen].cycles.unique()):
            f = face(p.specimen, cycles); s = pooled_spread(f)
            rows.append(dict(condition=p.condition, piece=p.piece, specimen=p.specimen, material=p.material, cycles=cycles, faces=len(f), viewgum_sd=round(s, 5),
                             viewgum_pct=round((s0 - s) / (s0 - s100) * 100, 2), corrected_pct=round((c0 - balanced[p.specimen, cycles]) / c0 * 100, 2)))
    d = pd.DataFrame(rows); d["piece"] = d.piece.astype("Int64"); d.to_csv(os.path.join(SCORES, "piece_scores.csv"), index=False)
    t = d[d.cycles.isin([50, 60, 100]) & d.piece.notna()].groupby(["condition", "cycles"])
    print(t.agg(pieces=("piece", "nunique"), viewgum=("viewgum_pct", "mean"), sd=("viewgum_pct", "std"), corrected=("corrected_pct", "mean")).round(1).to_string())


if __name__ == "__main__":
    main()
