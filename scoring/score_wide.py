"""Run score_specimens.main() unchanged, except for one case: when the FIRST outline (found on the unbalanced photo,
only used to locate the background ring for the white balance) runs into the frame edge, it is replaced by the
strongly coloured piece (seed pixels, closed and filled, the largest group). Everything else - white balance from the
ring around it, the outline on the balanced copy, the score on the raw pixels with --no-wb - is the script's own.
Photos whose first outline does not touch the edge are scored exactly as by the script.

Used for the photos taken from further away.

    python score_wide.py PHOTO_FOLDER --map specimens.csv --out OUT_FOLDER --no-wb
"""
import sys
import numpy as np
from scipy import ndimage

import score_specimens as ss

_orig = ss.specimen_mask
_state = {"n": 0}
REPLACED = []


def _touches_edge(region):
    """The first outline spread over the background: more than 20 % of the frame (a piece covers < 1 %). The
    script's own erosion keeps even a frame-wide outline a few pixels off the edge, so the edge itself is no test."""
    return bool(region.mean() > 0.20)


def _piece(rgb):
    s, i = ss.sat_int(rgb)
    seed = ndimage.binary_opening((s >= ss.MIN_SAT) & (i >= ss.MIN_INT) & (i <= ss.MAX_INT), iterations=2)
    r0 = max(5, int(0.004 * np.hypot(*s.shape)))
    lab, n = ndimage.label(ndimage.binary_dilation(seed, iterations=r0))
    if n == 0:
        return np.zeros(s.shape, bool)
    sizes = ndimage.sum(seed, lab, index=np.arange(1, n + 1))
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    order = [k for k in np.argsort(sizes)[::-1] + 1 if k not in edge]
    k = order[0] if order else int(np.argmax(sizes)) + 1
    return ndimage.binary_fill_holes(ndimage.binary_erosion(lab == k, iterations=r0))


def patched(rgb):
    _state["n"] += 1
    core, region, others, trim = _orig(rgb)
    if _state["n"] % 2 == 1 and _touches_edge(region):        # first pass of score(): the unbalanced photo
        REPLACED.append(_state["n"] // 2 + 1)
        return core, _piece(rgb), others, trim
    return core, region, others, trim


ss.specimen_mask = patched
sys.argv = ["score_specimens.py"] + sys.argv[1:]
ss.main()
print("first outline replaced for photo numbers (1-based, in file order):", REPLACED)
