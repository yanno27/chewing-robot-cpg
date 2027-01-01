"""Settings of the coupled CPG controller (cpg_coupled.py) and of its dialog (cpg_dialog.py).

Lengths in mm, times in s (real time), forces in N, motor power in PWM units. The values that change from run to run
(force limit, period, opening, patterns, ...) are set in the dialog; those below are fixed for every run.
"""
import re

import cpg_control as cc

# ── Chewing cycles ────────────────────────────────────────────────────────
# Files in patterns/, in the order of the dialog (crushing | grinding pairs) and of the crushing -> grinding ramp.
PATTERNS       = ["crushing_human", "grinding_human", "healthy_human_crushing", "healthy_human_grinding",
                  "crushing_updown", "grinding_ellipse", "crushing", "grinding", "grinding_glide",
                  "grinding_glide_up"]
PATTERN_NOTES  = {         # one line each for the "i" next to the patterns in the dialog
    "crushing_human": "mean of the first 8 cycles of the lab gum recording; x = 0 (up and down)",
    "grinding_human": "mean of 21 later cycles of the same recording, chewed on one side",
    "healthy_human_crushing": "class mean of the 20 crushing-like cycles (PCA, same recording)",
    "healthy_human_grinding": "class mean of the 16 grinding-like cycles (PCA, same recording)",
    "crushing_updown": "parametric crushing with x = 0",
    "grinding_ellipse": "parametric grinding with an elliptic frontal path (+-4.5 mm at 1x)",
    "crushing": "parametric template",
    "grinding": "parametric template",
    "grinding_glide": "redesigned grinding: slides to the middle on the top",
    "grinding_glide_up": "lands 2 mm out, 0.5 mm low; rises while it slides in",
}

# ── Time base and look-ahead ──────────────────────────────────────────────
REAL_TIME_CLOCK = True     # each command advances the controller by the time measured since the last one ...
STEP_CLAMP     = (0.5, 2.0)    # ... kept within this range x dt, so a late command cannot make the jaw jump
STEP_ASSUMED   = 1.25      # REAL_TIME_CLOCK off: every command counts as this x dt (25 ms at dt = 20 ms)
LOOKAHEAD_S    = 0.25      # the command is the target this far ahead, for the ~0.23 s lag without the feed-forward
LEAD_PHASE_SPEED = True    # the look-ahead uses the phase speed the cycle is running at, not the unloaded one
LEAD_FILTER_S  = 0.25      # smoothing of that phase speed (unsmoothed, the command chatters under load)
LEAD_REFLEX    = True      # the look-ahead also leads the amplitude (the reflex lowering the top):
                           # sent = target + look-ahead x rate of change of the target, not only of its phase
LEAD_RATE_FILTER_S = 0.125 # smoothing of the amplitude rate
LEAD_REFLEX_MAX_MM = 2.0   # most that the amplitude part may add or remove

# ── Oscillators and phase law ─────────────────────────────────────────────
ALPHA          = 40.0      # 1/s: how fast each amplitude follows its target
COUPLING       = 4.8       # rad/s: how strongly the oscillators pull towards their phase offset
PHASE_FEEDBACK = 0.3       # 1/N: closing slows by 1 / (1 + k (F - contact)) while in contact
EXPLICIT_PHASE_LAW = False # Off: contact slows only the z oscillator; x and y pull it along through the two-way coupling,
PHASE_SHARE    = 1.0 / 3   # so the cycle slows by about a third of the law and never below 2/3 of its speed. On: all three
                           # are slowed by PHASE_SHARE of the law directly (same cycle length, but z no longer falls a few
                           # degrees behind x and y while the force rises, which makes an unexpected hard bite worse).

# ── Contact and force sensing ─────────────────────────────────────────────
CONTACT_N      = 0.8       # touch (phase slowing, learning): 4 x the 0.19 N noise per command, on the re-zeroed force
ZERO_BAND_MM   = (-4.0, -1.5)  # planned height below the start at which the force zero is re-measured in every cycle
ZERO_TAU_S     = 0.625     # how fast the zero follows the drift there
PEAK_SMOOTH_S  = 0.125     # averaged before taking a bite's peak: the raw maximum of a noisy signal reads too high
LAT_CONTACT_N  = 1.0       # sideways load that slows the x phase (vertical bites alone put up to ~0.65 N on Fx)
FB_CONTACT_N   = 1.0       # front-back load that slows the y phase: this + FB_CROSSTALK x |Fz|,
FB_CROSSTALK   = 0.15      # since vertical bites alone put up to ~0.13 Fz on Fy

# ── Reflex (within a bite) ────────────────────────────────────────────────
REFLEX_V_REF   = 3.2       # mm/s: how fast the reflex lowers the jaw when the force is at the limit. The gain is
                           # REFLEX_V_REF / (limit - reflex start), so that it stops the force near any limit
REFLEX_RELEASE = 4.0       # 1/s: release of what is left of the reflex before the food
SCHED_RELEASE  = True      # release the reflex in step with the opening (item 2a of cpg_coupled.py)
CONTACT_CAP    = False     # never back above the height where contact was lost within a cycle (item 2b); off: adds a corner
GRIND_REFLEX_FROM = 0.3    # on grinding cycles the reflex starts at this share of the force limit instead of at contact,
                           # with its gain raised so that it still lowers the jaw at the same speed at the limit. Below that
                           # force the jaw holds its height, so the load stays on the food while the jaw slides sideways.
                           # Grinding = a pattern whose name has no "crushing"; in a blend the start moves with the share.

# ── Bite depth memory (from bite to bite) ─────────────────────────────────
FIRST_BITE_DEPTH = 0.5     # bite depth of the first bite without the probe (cautious: the food may be rigid)
SLOPE_MEMORY   = 3         # bites of force-depth slope kept
BITE_BELOW_START = 0.6     # the top of the bite may go this fraction of the opening below the start height
STEP_FORCE_FRACTION = 0.3  # a step deeper may raise the force by at most this fraction of the limit (from the stiffness)
# The depth follows the reflex. On thick stiff food the reflex, not the bite depth, stops the jaw, and the memory alone
# would lower the top by only a few tenths of a millimetre per bite. While the force F is over the limit F*, the depth b
# therefore takes over what the reflex rho (mm) is holding, with D the bite depth setting (mm):
#     D db/dt = -rho (F - F*) / (F* DEPTH_REFLEX_TAU_S)        drho/dt = [reflex] - rho (F - F*) / (F* DEPTH_REFLEX_TAU_S)
# The target of the bite under way does not move, and the next bite starts from the lower top.
DEPTH_REFLEX_TAU_S = 0.2   # at 2 x the limit the depth takes over the reflex's hold with this time constant

# ── Probe (slow first closing) ────────────────────────────────────────────
PROBE_SPEED_MMS = 0.8      # mm/s: how fast the jaw rises in the first closing
PROBE_BELOW_START_MM = 3.0 # ... from this far below the start height (moving steadily before contact)
PROBE_FRACTION = 0.3       # ... until the force reaches this fraction of the limit
PROBE_LOOKAHEAD_S = 0.4375 # the probe stops when the force projected this far ahead reaches its target (the jaw keeps
                           # moving for its lag after the stop, plus the force averaging)
PROBE_NEXT_MM  = 0.3       # the bite after the probe goes this far past where the probe stopped
PROBE_SMOOTH   = True      # no jump at either end of the probe: the slowing comes in over PROBE_ENTRY_S, and the height
PROBE_ENTRY_S  = 0.15      # where the probe stopped on force is held for the rest of the closing
PROBE_AFTER_MISS = False   # probe again after a bite that touched nothing (makes the depth alternate)
LEAD_RAMP_S    = 0.375     # after the probe the look-ahead comes back to normal over this time

# ── Unloading reflex (the food gives way) ─────────────────────────────────
UNLOAD_WINDOW_S = 0.125    # time over which a loss of force is looked for
UNLOAD_DROP    = 0.3       # fraction of the recent peak the force must lose, and at least ...
UNLOAD_MIN_DROP_N = 3.0    # ... this much
UNLOAD_MIN_N   = 5.0       # a recent peak below this is not a break (noise, light touches)
UNLOAD_CONFIRM_S = 0.075   # the force must stay down this long before the reflex acts
UNLOAD_MM      = 1.0       # the top of the cycle goes this far below the break height
UNLOAD_AFTER_TOP_S = 0.375 # breaks still looked for this long after the top (unload_closing_only off)
JAW_LAG_S      = 0.30      # how far back in the sent commands the jaw is taken to be, without the feed-forward
UNLOAD_STILL_FROM_PEAK = True  # with the feed-forward: a loss of force is a break only if the jaw is also no more than
UNLOAD_PEAK_TOL_MM = 0.15  # this lower than when the force of this bite was highest (else the reflex itself unloaded it)
UNLOAD_FAST_DROP = 0.35    # with the feed-forward: a break must also lose this fraction of its peak ...
UNLOAD_FAST_S  = 0.05      # ... within this time. A crack is sudden; a soft food relaxing under a still jaw fades. 0: off
UNLOAD_HOLD_AT_PEAK = True # with unload_hold: hold at the height of this bite's highest force, not at the height when
                           # the break is confirmed (the jaw has closed on by then)
UNLOAD_PLAN_RISE_MM = 0.03 # with unload_plan_closing ("not on a flat top"): breaks are looked for only while the planned
                           # height still rises by at least this much per command. grinding_glide holds its top flat for
                           # 25 % of the cycle, and there the force of a soft layer fades as fast as after a crack.

# ── From crushing to grinding ─────────────────────────────────────────────
# What counts as hard food (the dialog's "Grinding when"). The value replaces the limit in the softness s, which is 0 at
# the value and 1 at RAMP_LOW x it:
#   "limit"     : the hardness reading against 0.9 x the force limit;
#   "force"     : the hardness reading against grind_threshold (N), whatever the limit;
#   "stiffness" : peak force / how far the jaw rose after touching, the stiffer of the last RAMP_BITES bites, against
#                 grind_threshold (N/mm), whatever the force.
# Once the memory is at full depth the peak is set by how far the jaw may close, not by the food, and hard food can read
# as soft against the limit; the stiffness still separates them (about 24-63 N/mm against 6-9 N/mm on the robot).
GRIND_RULES    = ("limit", "force", "stiffness")
RAMP_LOW       = 0.3       # x limit: hardness at or below which the food counts as fully soft (s = 1)
RAMP_STEP      = 0.5       # per bite: target advance towards grinding for fully soft food (x softness)
RAMP_BACK      = 0.5       # per bite: target step back towards crushing while the food is hard
RAMP_BITES     = 2         # bites for the hardness reading (the harder one counts)
RAMP_RATE      = 0.5       # largest change of the mix per cycle (fraction of the whole ramp)
RAMP_EST_CAP   = 3.0       # x limit: cap on the full-depth estimate (only keeps the log readable)
RAMP_TRUST     = 0.5       # x limit: a peak below this is a hardness reading even while the memory is still climbing

# ── Cycle-to-cycle variability ────────────────────────────────────────────
CYCLE_VAR_TAU  = 0.25      # x period: time constant with which period and opening move to each cycle's new draw
CYCLE_VAR_CLIP = 2.0       # draws are clipped to +-2 CV
VARIABILITY_SEED = None    # None: a new seed each run (logged, so a run can be repeated)

# ── Firmware position-loop options (firmware/jaw_code_v5.2) ───────────────
# Switched on for the run and off again at its end. With the feed-forward the jaw follows its command with a much shorter
# lag, so the look-ahead and the other times that stand for that lag follow from the lag measured with it on
# (robot_tests/firmware_loop_test.py, then checked on runs with the position report).
FW_FF_LAG_S    = 0.07      # lag with the feed-forward. None = not measured: the feed-forward is refused
FW_FF_LAG_NOFRIC_S = 0.15  # the same without the friction compensation
FW_LAG_V4_S    = 0.23      # lag without the feed-forward, on which LOOKAHEAD_S, JAW_LAG_S and PROBE_LOOKAHEAD_S are tuned
FW_REFLEX_V_REF = 6.0      # mm/s: REFLEX_V_REF with the feed-forward (shorter lag: the reflex can be faster)
FW_FF_GAIN     = 8.0       # PWM per mm/s: feed-forward gain
FW_FRIC_PWM    = 20.0      # PWM of the friction push (lower = softer switching when the jaw is almost still)
FW_ERR_ON_MM   = 0.60      # friction compensation, still target: correct again above this error ...
FW_ERR_OFF_MM  = 0.25      # ... and stop below this one (about 2.5 x and 1 x the position noise)
FW_CONFIRM_S   = 1.5       # wait for the firmware to confirm the options

# ── Heights, loading the food, thick food ─────────────────────────────────
TEETH_TOGETHER_Z = 403.0   # commanded z at which the teeth just touch with no food, at TEETH_AT_XY; measured by touch.
                           # MEASURE IT AGAIN after any change of the teeth or of the mounting. None: not measured.
TEETH_AT_XY = (0.0, 14.0)  # start X, Y at which TEETH_TOGETHER_Z was measured
TEETH_MIN_GAP_MM = 1.0     # a smaller gap at full depth is flagged
PROFILE_BITE_MM = 3.0      # the bite above Start Z in the patient profiles (opening = vertical amplitude - this)
START_OPEN_GUARD_N = 3.0   # with start_open, a force above this on the way to the lowest point stops the run before it
                           # starts: the food is thicker than the opening allows
LOAD_APPROACH_MM_S = 10.0  # mm/s: mean speed of the approach ramp from the loading pose to the cycle
LOAD_MOVE_MM_S = 20.0      # mm/s: assumed speed of the move to the loading pose (lengthens the hold before the tare)
THICK_MARGIN_MM = 2.0      # thick_food: the widest opening goes this far below where the food was touched in the bite
                           # before, up to the maximum opening. The period grows with the opening (same closing speed)
THICK_MIN_PEAK_N = 3.0     # thick_food: a bite whose force never reaches this did not meet the food

# ── Patient profiles ──────────────────────────────────────────────────────
# period, opening, limit: multipliers on the dialog's values (which stand for healthy); add_cycles; cv: variability.
# set: fixed values (period s, opening mm, lat = sideways scale) and patterns: the patterns to tick.
# top_at_teeth: the start position follows from the teeth (TEETH_AT_XY, Start Z = TEETH_TOGETHER_Z - TEETH_MIN_GAP_MM -
# PROFILE_BITE_MM, "up to the teeth" ticked). max_open: maximum mouth opening, where the food is loaded.
# run: tick boxes, numbers and working side (0 as recorded, 1 mirrored) set after everything else.
# Opening = vertical amplitude - 3 mm; sideways scale = lateral amplitude / 2.66 mm (the width of
# healthy_human_grinding); period = human cycle x 4.8, since the actuators cannot follow the human speed.
# Going back to "Healthy" restores what the dialog held before.
_HEIGHTS_NOTE = ((f" Heights (the same for every table profile): X {TEETH_AT_XY[0]:.0f}, Y {TEETH_AT_XY[1]:.0f}, Start Z "
                  f"{TEETH_TOGETHER_Z - TEETH_MIN_GAP_MM - PROFILE_BITE_MM:.0f} mm, bite depth {PROFILE_BITE_MM:.0f} mm "
                  f"(\"up to the teeth\"): the top of the cycle is {TEETH_MIN_GAP_MM:.0f} mm under the teeth "
                  f"({TEETH_TOGETHER_Z:.0f} mm), where a human closing stroke ends; the opening sets how far below it the "
                  f"jaw goes; the run starts at the widest opening (\"start open\"), as Start Z is above the food. "
                  f"Food: pieces up to about 5 mm thick ({TEETH_TOGETHER_Z:.0f} minus the height where the jaw "
                  f"first touches them). Thicker food is touched before the probe starts ({PROBE_BELOW_START_MM:.0f} mm "
                  "under Start Z) and the first bites overshoot.")
                 if TEETH_TOGETHER_Z is not None else
                 " Heights: the teeth-together height is not measured (TEETH_TOGETHER_Z), so Start Z and the bite depth "
                 "stay as set.")
PROFILES = {
    "Healthy": dict(period=1.0, opening=1.0, limit=1.0, add_cycles=0, cv=0.0,
                    note="Robot baseline: the values in the dialog."),
    "Healthy human": dict(period=1.0, opening=1.0, limit=1.0, add_cycles=0, cv=0.0,
        set=dict(period=3.75, opening=13.0, lat=3.35), patterns=("healthy_human_crushing", "grinding_glide"),
        top_at_teeth=True, max_open=55.0,
        note="Healthy adult. Vertical chewing amplitude 15.9 mm (median of "
             "Pasinato 2017, Foster 2006, Gomes 2010): opening 13 mm, the bite adding about 3 mm above Start Z. Lateral "
             "amplitude 8.9 mm: sideways scale 3.35. Cycle 0.78 s (1.28 Hz, Gomes 2010): not "
             "reachable at this size (the actuators would need 86 mm/s and have about 30), so the period is 3.75 s, "
             "4.8 x slower. Working force 360 N (40 % of 900 N): beyond the robot (150 N), so the force limit is left as "
             "set. No counterpart on this robot: mouth-opening and lateral range (55 / 10 mm), number of teeth, tongue "
             "pressure, muscle activation gains." + _HEIGHTS_NOTE),
    "Natural aging": dict(period=1.0, opening=1.0, limit=0.26, add_cycles=0, cv=0.0,
        set=dict(period=4.57, opening=9.8, lat=3.35), patterns=("healthy_human_crushing", "grinding_glide"),
        top_at_teeth=True, max_open=44.0,
        run=dict(boxes=dict(to_teeth=False, probe=False, ramp_up=False, start_open=True, lat_grind=True,
                            load_open=True, thick_food=True),
                 spins=dict(load_open_mm=20.0, pause_every=5), side=1),     # the settings of the elderly mixing runs
        note="Natural ageing. Vertical chewing amplitude 12.8 mm "
             "(0.29 x the 44 mm maximum opening, itself assumed 0.8 x healthy): opening 9.8 mm, the bite adding about "
             "3 mm above Start Z. Lateral amplitude 8.9 mm, as healthy (muscle activation unchanged, Ishii 2024): "
             "sideways scale 3.35. Cycle 0.95 s (1.05 Hz, Imagawa 2020; 82 % of healthy): period 4.57 s, the same "
             "4.8 x slowing as Healthy human. Force limit x 0.26: working force 93 N against 360 N healthy (233 N "
             "maximum, median of 41 people aged 65 or more; x 0.17 for the denture and disease subset). No "
             "counterpart on this robot: mouth-opening and lateral range (44 / 8 mm), 14 of 28 teeth, tongue "
             "pressure 24 kPa." + _HEIGHTS_NOTE),
    "TMD": dict(period=1.0, opening=1.0, limit=0.42, add_cycles=0, cv=0.0,
        set=dict(period=3.75, opening=3.7, lat=2.0), patterns=("healthy_human_crushing", "grinding_glide"),
        top_at_teeth=True, max_open=33.0,
        note="Temporomandibular disorder. Vertical chewing amplitude 6.7 mm (healthy "
             "15.9 mm x temporalis activation 0.42, Ginszt & Zielinski 2021): opening 3.7 mm, the bite adding about "
             "3 mm above Start Z. Lateral amplitude 5.3 mm (0.16 x the 33 mm maximum opening, Mokhtar 2022): "
             "sideways scale 2.0. Cycle 0.78 s, as healthy (Marcelino 2023): period 3.75 s. Force limit x 0.42: "
             "working force 152 N on the strong side against 360 N healthy (Mokhtar 2022; weak side 121 N, x 0.34). "
             "No counterpart on this robot: mouth-opening and lateral range (33 / 6 mm), tongue pressure 40 kPa."
             + _HEIGHTS_NOTE),
}


def clean_run_tag(tag):
    """Run name for the file names: letters, digits, - and _ only (spaces and others become _)."""
    return re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_-]", "_", str(tag or "").strip())).strip("_")


def teeth_gap_text(z_start_mm, bite_depth_mm):
    """(text, ok) for the top of the bite at full depth against the teeth-together height."""
    top = z_start_mm + bite_depth_mm
    if TEETH_TOGETHER_Z is None:
        return f"{top:.1f} mm  (teeth-together height not measured: TEETH_TOGETHER_Z in cpg_settings.py)", True
    gap = TEETH_TOGETHER_Z - top
    if gap >= TEETH_MIN_GAP_MM:
        return f"{top:.1f} mm  (teeth {gap:.1f} mm apart at full depth; they touch at {TEETH_TOGETHER_Z:.1f} mm)", True
    what = f"only {gap:.1f} mm apart" if gap >= 0 else f"{-gap:.1f} mm PAST contact"
    return (f"{top:.1f} mm  -- teeth {what} at full depth (they touch at {TEETH_TOGETHER_Z:.1f} mm): "
            f"Start Z at most {TEETH_TOGETHER_Z - TEETH_MIN_GAP_MM - bite_depth_mm:.1f} mm for a {TEETH_MIN_GAP_MM:.0f} mm gap"), False


def auto_reflex_gain(force_limit_n, reflex_start_n=cc.CONTACT_N):
    return REFLEX_V_REF / max(1.0, force_limit_n - reflex_start_n)
