# Chewing cycles

One cycle per file: `x_mm` (sideways, + = the subject's left), `y_mm` (front-back, + = forward), `z_mm` (vertical,
0 = teeth together, negative = open), and three rotations that are 0. Sampled at 120 Hz, starting and ending with the
teeth together. The working (chewing) side is -x; "mirrored" in the dialog flips it. The controller fits each file with
eight harmonics of the oscillator's phase and scales it with the opening, so only the shape is used, not the speed.

| File | What it is |
|---|---|
| `healthy_human_crushing` | mean of the 20 crushing-like cycles of a recording of human gum chewing (used in the report) |
| `healthy_human_grinding` | mean of its 16 grinding-like cycles: the human-based path of the report |
| `grinding_glide` | the redesigned path of the report: lands beside the middle and slides in while the jaw is on the food. Written by `../make_grinding_glide.py` |
| `grinding_glide_up` | variant that still closes while it slides in |
| `crushing_human`, `grinding_human` | the first 8 cycles, and 21 later one-sided cycles, of the same recording |
| `crushing`, `grinding`, `crushing_updown`, `grinding_ellipse` | parametric templates used in the early tests |

**Source.** One healthy adult chewing gum for 30 s (36 cycles), recorded in the lab at 120 Hz with OptiTrack from a skin
marker on the chin and low-pass filtered at 6 Hz; the recording comes from De Groot's thesis (see the main README). Only the averaged cycles are
in this repository.

**Classes.** For the two `healthy_human_*` files the cycles were sorted by their shape (principal components of the
sideways motion), not by their place in the sequence.

**Limits.** One subject and one food. The marker sits on the skin of the chin, with a calibration error of about 0.3 mm.
The class means are averaged on normalised time without aligning landmarks, which smears the closed phase into a sharp
top: the teeth are together for 4 % of the cycle, against 16 to 25 % in the literature. The sideways amplitude is at the
low end of the literature; the profiles scale it.
