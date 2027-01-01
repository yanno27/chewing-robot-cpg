"""Coupled-oscillator CPG chewing controller (x, y and z).

One Hopf oscillator per degree of freedom (vertical z, lateral x, front-back y), phase-coupled.
Each oscillator only produces a rhythm; the shape of the chewing cycle is fitted
to a recorded human cycle (patterns/*.csv) as a sum of harmonics of the
oscillator's phase -- a "programmable CPG" (Righetti & Ijspeert 2006): the fit is
an exact least-squares problem, so the oscillators stay clean limit cycles.

Force feedback, from inside to outside:
  1. contact slows the z oscillator's phase by 1 / (1 + k (F - contact)) (longer
     closing on food, as in human chewing). The x and y oscillators are not slowed by
     the vertical force and pull z along through the two-way coupling: the cycle as a
     whole slows by about a third of that law and never below 2/3 of its speed, while
     z falls a few degrees behind x and y as long as the force lasts;
  2. force above contact lowers the z oscillator's amplitude target mu (the
     reflex, inside the oscillator). The cycle is scaled about its widest
     opening, so a smaller amplitude always lowers the jaw (releases) and never
     closes it, in the opening half too. The lowering is held while closing
     (released there, the top came back up and hit the food again);
  2a. release in step with the opening: from the top of the bite the lowering
     is z_top * closure(theta)^k, so it is gone at the widest opening and the
     jaw comes down in one movement. Height above the bottom ~ span c - z_top
     c^(k+1) only falls if z_top < span / (k + 1): k is chosen per cycle to keep
     that (k = 0: held, then released in the next closing before the food);
  2c. unloading reflex: when the food gives way under the jaw (the force falls by
     UNLOAD_DROP of its recent peak within UNLOAD_WINDOW_S, after a touch,
     while the jaw itself is not retreating: judged on the commands sent JAW_LAG_S
     earlier, which is where the jaw is, since the reflex changes the plan at once
     but the jaw follows one lag later), and stays down for UNLOAD_CONFIRM_S
     (a stick-slip that loads up again is not a loss of load),
     the top of the cycle is set UNLOAD_MM below the height where it broke, so the
     jaw does not close on through the gap. In humans a sudden unloading silences
     the jaw-closing muscles within tens of ms (Hannam, Matthews & Yemm 1968).
     From the force alone a break and a slip off the teeth look the same (both
     are a sudden loss of load, as for the human reflex), so it reacts to both.
     Marked as a "break" event (sudden unloading: break or slip).
     With unload_hold ("hold the height") the jaw is instead held at the height where
     it broke until the top of the cycle, with no step down, and opens with the cycle;
  2b. contact cap: after a touch, once the force drops below contact, the jaw
     may not go back above the height where contact was lost until the widest
     opening (now, and in the command sent ahead while it is still in this
     cycle): whatever the food does, no second hit within a cycle;
  2d. a third oscillator drives the front-back axis y, coupled to z like x. The
     recorded front-back motion is normalised by the recorded opening and scaled
     like the vertical cycle (span G + D b, amplitude r_z), since in humans it
     follows the opening. |Fy| above FB_CONTACT_N slows the y phase;
  2e. the sideways force |Fx| slows the x phase above LAT_CONTACT_N (the
     occlusal phase slows on hard food: Anderson et al. 2002). Its amplitude is
     left alone: harder food gives wider, not narrower, sideways strokes
     (Komino & Shiga 2017) and the periodontal receptors set force, not
     amplitude (Grigoriadis et al. 2019). Each oscillator is driven by its own
     force component; the coupling shares the effect;
  3. the bite-depth memory learns how far to close from bite to bite (as in
     cpg_control), with a robust stiffness: the force-depth slope of the last
     SLOPE_MEMORY bites is kept, and a step deeper uses the steepest of them
     (a step shallower the median). Two noisy light bites can then not make the
     food look soft and send the jaw deep into it. A bite that touched nothing
     clears the slopes (the food changed or moved) and searches deeper. The
     depth b may go below 0 (the top of the bite below the start height, down to
     BITE_BELOW_START of the opening), so a start height set inside the food is
     corrected instead of leaving the force to the reflex alone.
     The memory also adapts to how rigid the food is, by itself: after each
     bite that touched, the apparent stiffness k = peak force / height the jaw
     rose after first touch is kept (last 2 bites), and a step deeper may raise
     the force by at most STEP_FORCE_FRACTION of the limit: step <= that / k.
     On soft food the cap is far above any step and changes nothing; on rigid
     food (metal ~100 N/mm) it builds the force up bite by bite. The first bite,
     before anything is known, starts at FIRST_BITE_DEPTH;
  3a. force ramp-up (GUI, on by default): the cautious first bite and the capped
     steps of item 3, with the start just past the probe of item 3b, are what
     builds the bite force up from below over the first bites. Off: the bites
     start at full depth (after the probe bite, if there is one), a step deeper
     is not capped by the stiffness (it keeps cpg_control's 2 x proportional cap)
     and the probe's stiffness does not seed the memory's slope. The reflex and
     the memory then bring the force down to the limit from above: on metal the
     first bites were 1.6-1.7 x the limit;
  3b. probe (GUI, on by default): the first closing, from PROBE_BELOW_START_MM
     under the start height, runs slowly (the jaw rises at PROBE_SPEED_MMS; the
     look-ahead sent to the robot is scaled down with it, else it would run
     ahead into the food). Once in contact, force against height is recorded
     with the reflex paused (unless above the limit); at PROBE_FRACTION of the
     limit the probe stops there (that height becomes the top of the bite).
     Moving steadily, the jaw trails its command by a constant (the robot's
     ~0.7 mm deadband), so the slope is the food's stiffness k even though the
     deadband blurs any single position. On rigid food that slope turned out
     not to be repeatable (22-185 N/mm on the same metal, and 1 N/mm on a food
     that behaved like >10 N/mm at chewing speed), so it never sets a depth: the
     next bite goes PROBE_NEXT_MM past where the probe stopped and the capped
     steps build the force up from there (fast on soft food, where the stiffness
     cap allows big steps). k, fitted only after the force last stood below a
     quarter of its final value, seeds the stiffness memory (cautiously).
     After the probe the look-ahead returns to normal over LEAD_RAMP_S. After a bite that
     touched nothing (the food moved or changed) the next contact is probed again;
  4. hard stop and Z_MIN floor (as in cpg_control).

Pattern library with a sequence ramp: the cycle shape is a mix of the patterns,
in the order given. Every food goes from crushing to grinding over the chewing
sequence (crushing on the premolars, then grinding on the molars; cycles change
gradually over early, middle and late stages), and the food's hardness sets how
fast. Each bite that touched gives a hardness reading: its peak force when the
memory is at full depth or the peak is under RAMP_TRUST * F* (clearly soft, even
if the memory is still climbing); otherwise the force the food would reach at full
depth, peak + k * (1 - b) * D with the bite's apparent stiffness k (N/mm, see item
3), or else peak + slope * (1 - b) with the slope from this bite and the previous one. With no slope it is at least
F* (the memory holds the jaw back: the food reaches the limit before full depth).
The estimate matters after a food change: the memory then climbs back from a
depth learned on harder food, and the limit would read a soft food as hard. The harder of the last
RAMP_BITES readings counts, so one low bite from the memory undershooting is not
taken for softening. Its softness s runs from 0 at F* to 1 at RAMP_LOW * F*.
  - food at the limit (reading >= 0.9 F*): the target steps back RAMP_BACK
    towards crushing (hard food stays in crushing; a new hard piece brings
    crushing back);
  - otherwise the target advances RAMP_STEP * s towards grinding (soft food
    reaches grinding in a few bites, food just under the limit takes many).
Bites that touched nothing (no food) do not move it. The mix follows the target
by at most RAMP_RATE of the ramp per cycle, along the phase, so the jaw never
jumps. With a single pattern the shape is fixed.

Contact is detected at CONTACT_N, on a force re-zeroed once per cycle: while the
jaw passes 1.5-4 mm below the start height (nothing can touch there), the zero
follows the sensor's slow drift (up to -0.5 N after loading). The reflex starts at
cpg_control's 1.5 N, or on grinding cycles at GRIND_REFLEX_FROM of the limit.

Time. Each command advances the controller by the time measured since the last one
(REAL_TIME_CLOCK), so every period, speed and window in this file is in real seconds.

Look-ahead. The command sent is the target one actuator lag ahead (FW_FF_LAG_S with the
firmware's feed-forward, LOOKAHEAD_S without), because the jaw follows its command that
much later. The phase is read ahead at the speed it is actually running
at (LEAD_PHASE_SPEED), and the amplitude's rate of change is led too (LEAD_REFLEX), so
the reflex's lowering is not one actuator lag late.

The constants named in capitals are in cpg_settings.py, the dialog is in cpg_dialog.py.
Force sensing, safety, run loop and run records are inherited from cpg_control.
"""
import os
import threading

import numpy as np

import cpg_control as cc
from cpg_control import CPGController, Z_MIN
from cpg_patterns import Pattern
from cpg_settings import (
    ALPHA, BITE_BELOW_START, CONTACT_CAP, CONTACT_N, COUPLING, CYCLE_VAR_CLIP, CYCLE_VAR_TAU, DEPTH_REFLEX_TAU_S,
    EXPLICIT_PHASE_LAW, FB_CONTACT_N, FB_CROSSTALK, FIRST_BITE_DEPTH, FW_CONFIRM_S, FW_ERR_OFF_MM, FW_ERR_ON_MM,
    FW_FF_GAIN, FW_FF_LAG_NOFRIC_S, FW_FF_LAG_S, FW_FRIC_PWM, FW_LAG_V4_S, FW_REFLEX_V_REF, GRIND_REFLEX_FROM,
    GRIND_RULES, JAW_LAG_S, LAT_CONTACT_N, LEAD_FILTER_S, LEAD_PHASE_SPEED, LEAD_RAMP_S, LEAD_RATE_FILTER_S,
    LEAD_REFLEX, LEAD_REFLEX_MAX_MM, LOAD_APPROACH_MM_S, LOAD_MOVE_MM_S, LOOKAHEAD_S, PEAK_SMOOTH_S, PHASE_FEEDBACK,
    PHASE_SHARE, PROBE_AFTER_MISS, PROBE_BELOW_START_MM, PROBE_ENTRY_S, PROBE_FRACTION, PROBE_LOOKAHEAD_S,
    PROBE_NEXT_MM, PROBE_SMOOTH, PROBE_SPEED_MMS, RAMP_BACK, RAMP_BITES, RAMP_EST_CAP, RAMP_LOW, RAMP_RATE,
    RAMP_STEP, RAMP_TRUST, REAL_TIME_CLOCK, REFLEX_RELEASE, REFLEX_V_REF, SCHED_RELEASE, SLOPE_MEMORY,
    START_OPEN_GUARD_N, STEP_ASSUMED, STEP_CLAMP, STEP_FORCE_FRACTION, TEETH_AT_XY, TEETH_TOGETHER_Z,
    THICK_MARGIN_MM, THICK_MIN_PEAK_N, UNLOAD_AFTER_TOP_S, UNLOAD_CONFIRM_S, UNLOAD_DROP, UNLOAD_FAST_DROP,
    UNLOAD_FAST_S, UNLOAD_HOLD_AT_PEAK, UNLOAD_MIN_DROP_N, UNLOAD_MIN_N, UNLOAD_MM, UNLOAD_PEAK_TOL_MM,
    UNLOAD_PLAN_RISE_MM, UNLOAD_STILL_FROM_PEAK, UNLOAD_WINDOW_S, VARIABILITY_SEED, ZERO_BAND_MM, ZERO_TAU_S,
    auto_reflex_gain, clean_run_tag, teeth_gap_text)


class CoupledCPGController(CPGController):
    """Three phase-coupled Hopf oscillators (z, x, y) with fitted cycle shapes (see the top of this file)."""

    RECORD_PREFIX = "coupled_cpg_run"     # run records: force_run_results/coupled_cpg_run_<time>.*

    def __init__(self, log_callback, stop_callback, send_command,
                 x_start_mm, y_start_mm, z_start_mm,
                 opening_mm, bite_depth_mm, lateral_scale, side, patterns,
                 period_s, max_cycles, dt,
                 data_lock=None, force_samples_callback=None,
                 force_limit_n=5.0, tare_samples=10, reflex_gain=None, hard_stop_n=20.0,
                 lateral_feedback=True, fb_scale=1.0, tare_margin_mm=cc.TARE_MARGIN_MM,
                 unloading_reflex=True, probe_first_bite=True, cycle_cv=0.0, profile="Healthy",
                 force_ramp_up=True, run_tag="", position_callback=None, fw_config_callback=None,
                 fw_report=True, fw_friction=True, fw_feedforward=True, grind_rule="limit", grind_threshold=0.0,
                 start_open=False, lateral_grinding_only=False, unload_hold=False, load_open_mm=0.0, thick_food=False,
                 unload_closing_only=True, pause_every=0, pause_callback=None, reflex_depth_step=True,
                 stiffness_last_rise=True, grind_reflex_late=True, grind_reflex_from=None, unload_plan_closing=True):
        # The parent's gape / depth / lateral fields keep their meaning for the hard
        # stop and the bite-depth memory: gape = opening, depth = bite beyond start.
        super().__init__(log_callback, stop_callback, send_command,
                         x_start_mm, y_start_mm, z_start_mm,
                         gape_mm=opening_mm, occ_depth_mm=bite_depth_mm, lat_amp_mm=lateral_scale,
                         period_s=period_s, duty_occlusal=0.5, amplitude_scale=1.0,
                         max_cycles=max_cycles, dt=dt, data_lock=data_lock,
                         force_samples_callback=force_samples_callback, force_limit_n=force_limit_n,
                         tare_samples=tare_samples, reflex_gain=1.0 if reflex_gain is None else reflex_gain,
                         hard_stop_n=hard_stop_n, tare_margin_mm=tare_margin_mm, position_callback=position_callback)
        # firmware options for this run (jaw_code_v5), and the lag the controller counts on
        self.fw_config_callback = fw_config_callback
        self.fw_report, self.fw_friction, self.fw_feedforward = bool(fw_report), bool(fw_friction), bool(fw_feedforward)
        self.grind_rule = grind_rule if grind_rule in GRIND_RULES else "limit"   # what counts as hard food
        self.grind_threshold = float(grind_threshold or 0.0)  # N (force) or N/mm (stiffness)
        if self.grind_threshold <= 0:
            self.grind_rule = "limit"
        # load_open_mm: start and end the run at the maximum mouth opening, load_open_mm below the teeth, to put the
        # food in there (LOAD_APPROACH_MM_S). Never above the usual tare pose; the cycle then starts open.
        self.load_open_mm = float(load_open_mm or 0.0) if TEETH_TOGETHER_Z is not None else 0.0
        if self.load_open_mm > 0:
            self.z_tare_mm = min(self.z_tare_mm, max(TEETH_TOGETHER_Z - self.load_open_mm, cc.Z_MIN))
            self.approach_speed_mm_s = LOAD_APPROACH_MM_S
            self.tare_settle_s = cc.TARE_SETTLE_S + max(0.0, self.z_start_mm - self.z_tare_mm) / LOAD_MOVE_MM_S
            start_open = True
        # thick_food (needs load_open_mm: the maximum opening is its cap): see THICK_MARGIN_MM
        self.thick_food = bool(thick_food) and self.load_open_mm > 0
        self._gape_profile, self._period_profile = float(opening_mm), float(period_s)
        self._gape_cap = self.z_start_mm - self.z_tare_mm          # widest opening allowed: down to the maximum opening
        self._thick_max_g = float(opening_mm)            # and never wider than the approach found the food to need
        self._bite_zf = []                               # (height, force) of this bite's closing, for thick_food
        self.start_open = bool(start_open)     # start the cycle at its widest opening (see the start phase below)
        # lateral_grinding_only: the sideways scale applies to the grinding patterns only; a crushing pattern (name
        # with "crushing") keeps its recorded sideways motion (x 1), and a blend scales in proportion. The table's
        # lateral amplitude (8.9 mm healthy) describes the wide chewing cycles; scaled with it, healthy_human_crushing
        # would go 3.1 mm sideways instead of its recorded 0.9 mm, which blurs the switch to grinding.
        self.lat_grind_only = bool(lateral_grinding_only)
        if self.fw_feedforward and FW_FF_LAG_S is None:
            raise ValueError("firmware feed-forward asked for, but FW_FF_LAG_S (the lag measured with it) is not set")
        lag = (FW_FF_LAG_S if self.fw_friction else FW_FF_LAG_NOFRIC_S) if self.fw_feedforward else None
        self.lookahead_s = LOOKAHEAD_S if lag is None else lag
        # where the jaw is, for the unloading reflex: with the feed-forward the measured lag itself, with no margin (with
        # one, the commands looked at are still at the top while the jaw already opens, and the normal fall of the force
        # after a bite reads as a break). The commands kept for this are one command old when they are read, so one
        # command is taken off; and breaks are looked for after the top only while the jaw is really still up.
        self.jaw_lag_s = JAW_LAG_S if lag is None else max(0.0, lag - self.dt * STEP_ASSUMED)
        self.unload_after_top_s = UNLOAD_AFTER_TOP_S if lag is None else lag
        self.probe_lookahead_s = PROBE_LOOKAHEAD_S if lag is None else lag + (PROBE_LOOKAHEAD_S - FW_LAG_V4_S)
        if reflex_gain is None:                      # from the limit (see REFLEX_V_REF)
            self.reflex_gain = auto_reflex_gain(self.force_limit_n, self.reflex_start_n)
            if self.fw_feedforward and FW_REFLEX_V_REF is not None:
                self.reflex_gain *= FW_REFLEX_V_REF / REFLEX_V_REF
            self.log_callback(f"   [reflex] gain {self.reflex_gain:.2f} mm/s/N from the {self.force_limit_n:.1f} N limit "
                              f"({REFLEX_V_REF:.1f} mm/s at the limit)")
        self.grind_reflex_late = bool(grind_reflex_late)     # see GRIND_REFLEX_FROM
        self.grind_reflex_from = float(np.clip(GRIND_REFLEX_FROM if grind_reflex_from is None else grind_reflex_from, 0.0, 0.95))
        self._grind_share = 0.0                              # share of grinding in the current shape (_set_shape)
        if self.grind_reflex_late:
            self.log_callback(f"   [reflex] on grinding cycles from {self._grind_reflex_n():.1f} N "
                              f"({self.grind_reflex_from * 100:.0f} % of the limit), same speed at the limit")
        self.step_s = self.dt * STEP_ASSUMED         # controller time advanced by the current command
        self._dt_avg = self.step_s                   # its running mean: turns windows given in seconds into commands
        self._n_win = max(2, int(round(UNLOAD_WINDOW_S / self._dt_avg)))
        self._steplog = []                           # per step: (step_s, phase speed), for the records
        self.force_ramp_up = bool(force_ramp_up)     # build the bite force up over the first bites (module doc, item 3a)
        self.run_tag = clean_run_tag(run_tag)        # added to the record file names: ..._<time>_<tag>.csv
        if self.run_tag:
            self.log_callback(f"   [records] run name: {self.run_tag}")
        self.log_callback(f"   [time] {self._config_tag()}")
        if TEETH_TOGETHER_Z is not None:
            text, ok = teeth_gap_text(float(z_start_mm), float(bite_depth_mm))
            self.log_callback(f"   [teeth] top of the bite at full depth: {text}" if ok else f"Warning: top of the bite {text}")
        if not self.force_ramp_up:
            self.log_callback("   [ramp-up] off: full depth from the first bite, steps deeper not capped by the stiffness "
                              "(the reflex and the memory bring the force down to the limit)")
        self.side = 1.0 if side >= 0 else -1.0                       # -1 mirrors the sideways motion
        self.library = [Pattern(p) for p in patterns]
        if self._rule_tag():                             # the pattern rule, kept in the events file (logging only)
            self.log_callback(f"   [pattern] {self._rule_tag()}")
            self.events.append((0.0, "rule", self._rule_tag()))
        self.mix = 0.0                     # position along the library: 0 = first, n-1 = last pattern
        self._mix_target = 0.0
        self._hard_hist = []                # last RAMP_BITES hardness readings
        self._dominant = 0                  # pattern with the largest share, for the log and plot
        self._mixlog = []                   # per step: share along the ramp (0..1), for the records
        self._set_shape()
        self.omega = 2 * np.pi / self.period_s
        self._phase_speed = self.omega      # rad/s: smoothed speed of the z phase, for the look-ahead
        self._r_rate = 0.0                  # 1/s: smoothed rate of change of the z amplitude, for the look-ahead
        # cycle-to-cycle variability: each cycle draws its own period and opening around the set ones
        self.profile = profile
        self.cycle_cv = max(0.0, float(cycle_cv))
        seed = VARIABILITY_SEED if VARIABILITY_SEED is not None else int(np.random.SeedSequence().entropy % 2 ** 32)
        self._rng = np.random.default_rng(seed)
        self._period_base, self._gape_base = self.period_s, float(opening_mm)
        self._period_now = self._period_goal = self.period_s
        self._gape_goal = self.gape_mm
        self._varlog = []                   # per step: (period, opening) in use, for the records
        self.period_spare = 1.0 + CYCLE_VAR_CLIP * self.cycle_cv   # the run's time budget allows the longest draws
        if self.thick_food:                              # and the longest period thick food can ask for (_thick_for)
            self.period_spare *= (self._gape_cap + self.occ_depth_mm) / (self._gape_profile + self.occ_depth_mm)
        if profile != "Healthy" or self.cycle_cv > 0:
            self.log_callback(f"   [profile] {profile}: period {self.period_s:.2f} s, opening {self.gape_mm:.1f} mm, "
                              f"limit {force_limit_n:.1f} N, {max_cycles} cycles, cycle-to-cycle CV {self.cycle_cv:.2f}"
                              + (f" (seed {seed})" if self.cycle_cv > 0 else ""))
        # oscillators: z leads, x follows with phase offset 0 (the fitted shapes already
        # encode the x-z timing of the recorded cycle)
        # z starts on the limit cycle: with the cycle scaled about its widest opening,
        # a small r_z would drop the jaw to the bottom. x is scaled about the centre,
        # so a small r_x grows the sideways sweep in from the start pose (no jump).
        self.r_z = np.sqrt(cc.MU)
        self.r_x = 0.1
        self.r_y = 0.1                      # front-back: grows in from the start pose like x
        self.fb_scale = float(fb_scale)     # GUI multiplier on the front-back motion (1 = as recorded)
        self.mu_z = cc.MU                   # z amplitude target, lowered by force
        self.lateral_feedback = bool(lateral_feedback)
        self._xlog = []                     # per step: tared Fx, for the run records
        self._ylog = []                     # per step: tared Fy
        self.theta = 0.0                    # z phase (the parent's run loop reads self.theta)
        self.theta_x = 0.0
        self.theta_y = 0.0
        self._first_window = True       # start pose -> first widest opening: not a bite
        self.contact_n = CONTACT_N          # touch; the reflex keeps the parent's 1.5 N start
        self._zero = 0.0                    # N: slow drift of the tared Fz, re-measured each cycle
        self._phase_since_bite = 2 * np.pi  # z phase travelled since the last bite boundary (the first one counts)
        self._f_recent = []                 # last PEAK_SMOOTH_S of forces, for the bite's peak
        self._slopes = []                   # recent force-depth slopes (N per unit of bite depth)
        self._slopes_seeded = False         # the slopes are the probe's estimate, not yet measured
        self._touched = False               # touched while closing in this cycle
        self.unloading_reflex = bool(unloading_reflex)
        # After a break, hold the height where the food broke until the top of the cycle (then open with it), instead
        # of lowering the top of the cycle UNLOAD_MM below it. Lowering it steps the command down while the planned
        # cycle is still rising, so the command climbs back: with the firmware feed-forward the jaw follows that climb
        # and stays at the break height, 2-6 mm above the command. A human jaw stops
        # within 30-40 ms of a break and then opens on its usual schedule (Turker 2002; Slager et al. 1998).
        self.unload_hold = bool(unload_hold)
        self.reflex_depth_step = bool(reflex_depth_step)   # see DEPTH_REFLEX_TAU_S
        self._depth_adapted = False         # the depth followed the reflex in this bite
        # stiffness_last_rise: a bite's stiffness is its peak / how far the target rose in contact, counted from where the
        # force began the rise that holds the peak; else from the first command over contact_n, which can be a blip of
        # about 1 N at the bottom of the cycle and then makes a hard piece read as soft.
        self.stiffness_last_rise = bool(stiffness_last_rise)
        self._h_rise, self._f_rise, self._h_rise_peak = None, -np.inf, None   # start of the current rise; the
                                            # bite's highest force so far and the start of the rise that holds it
        # unload_closing_only: look for breaks only while the cycle is still closing. Past the top the jaw opens anyway,
        # and a soft food releases its force there as fast as a crack. A drop still being confirmed at the top is
        # dropped with it, so a real crack in the last ~UNLOAD_CONFIRM_S before the top is not recorded either; the
        # jaw pulls back then anyway. Always on in the dialog.
        self.unload_closing_only = bool(unload_closing_only)
        # unload_plan_closing: and only while the planned height still rises (see UNLOAD_PLAN_RISE_MM). Acts only with
        # unloading_reflex.
        self.unload_plan_closing = bool(unload_plan_closing)
        self._plan_h_prev = None            # planned height at the previous command (unload_plan_closing)
        # pause_every: after every pause_every bites the run stops with the jaw at its widest opening (at the loading
        # height if there is one, so there is room) until resume() -- to fold or turn the food by hand, standing in for
        # the tongue. request_pause() pauses at the next widest opening. pause_callback(True / False) is told when the
        # jaw is held / running again (the GUI's Pause / Resume button).
        self.pause_every = max(0, int(pause_every or 0))
        self.pause_callback = pause_callback
        self._pause_request = self._pause_manual = self._paused = False
        self._resume_event = threading.Event()
        self._paused_total, self._bites_done = 0.0, 0
        self.probe_first_bite = bool(probe_first_bite)
        self._probing = self.probe_first_bite       # the next closing is a slow probe
        self._probe_pts = []                         # (height above the bottom mm, force N) in contact
        self._probe_result = None                    # (next bite depth, stiffness N/mm) for the memory
        self._lead_scale = 1.0                       # look-ahead factor (slowed with the probe)
        self._probe_slow = 1.0                       # phase-speed factor of the probe, as applied (smoothed in)
        self._hold_h = None                          # height above the bottom held after the probe stopped on force
        self.bite_depth = 1.0 if self.probe_first_bite or not self.force_ramp_up else FIRST_BITE_DEPTH
        self._b_bite_start = self.bite_depth         # depth at the start of this bite (reflex_depth_step: for the records)
        self._k_hist = []                   # apparent stiffness of the last bites (N/mm)
        self._k_bites, self._k_last = [], None   # the same from bites only (grind_rule stiffness), and this bite's
        self._h_touch, self._h_top = None, -np.inf   # heights above the bottom at first touch / highest after
        self._unload_hist = []              # last forces, for break detection
        self._sent_hist = []                # heights sent to the robot (mm from z_start), for where the jaw is
        self._t_top = -np.inf               # when the cycle last passed its top
        self._unloaded = False              # a break already handled in this cycle
        self._unload_pending = None         # (peak, commands left) while a drop is being confirmed
        self._unl_peak = (0.0, -np.inf)     # this bite's highest force and the jaw height then (UNLOAD_STILL_FROM_PEAK)
        self.breaks = 0
        self._was_opening = False
        self._z_top, self._k = 0.0, 1.0     # reflex lowering at the top, release exponent
        self._h_lost = None                 # height above the bottom where contact was lost (mm)
        if len(self.library) == 1:
            self.log_callback(f"   [pattern] only {self.library[0].name} selected: pattern switching is off")
        # The recorded cycles start closed (top of the bite). Start instead where the
        # cycle passes the start height on its way down, so the first move is opening,
        # not an uncontrolled bite.
        grid = np.linspace(0.0, self.theta_open, 500)
        heights = np.array([self._shape_dz(1.0, th) for th in grid])
        self.theta = self.theta_x = self.theta_y = float(grid[np.argmin(np.abs(heights))])
        if self.start_open:
            # start_open: at the widest opening instead (just before it, so the first boundary still closes an
            # empty window and the first bite is a whole one, as above). The approach then goes to the lowest
            # point of the cycle, below the food, and the first closing is a controlled bite. Needed when Start Z
            # is above the food, as with the profiles' heights near the teeth: the approach to Start Z would
            # press the food with nothing but the hard stop watching.
            self.theta = self.theta_x = self.theta_y = max(0.0, self.theta_open - 1e-3)

    # ── Shape ────────────────────────────────────────────────────────────
    def _z_norm(self, th):
        return float(self.library[0].z(th, self._cz)[0])

    def _span_mm(self, bite_depth=None):
        """Height of the cycle at r = 1: widest opening to top of the bite."""
        b = self.bite_depth if bite_depth is None else bite_depth
        return self.gape_mm + self.occ_depth_mm * b

    def _shape_dz(self, r, theta, bite_depth=None):
        """Jaw height (mm, from z_start): the fitted cycle opened to opening_mm and
        its closed part lifted by the learned bite depth, scaled by the amplitude r
        about the widest opening. closure = 1 + z_norm is 1 when closed and 0 at
        the widest opening, so the bite depth and the amplitude act on the top of
        the cycle only: the opening stays fixed and a smaller r always lowers the
        jaw. At r = 1: gape * z_norm + depth * b * closure."""
        zn = min(0.0, self._z_norm(theta))
        return -self.gape_mm + r * self._span_mm(bite_depth) * (1.0 + zn)

    def _plan_dz(self, r, theta):
        """Recorded plan: full bite depth and the unforced amplitude."""
        return self._shape_dz(np.sqrt(cc.MU), theta, bite_depth=1.0)

    def _shape_dx(self, r_x, theta_x):
        scale = 1.0 if self.lat_grind_only else self.lat_amp_mm    # (lateral_grinding_only: scaled in _cx)
        return self.side * scale * r_x * float(self.library[0].x(theta_x, self._cx)[0])

    def _shape_dy(self, r_y, theta_y, r_z, bite_depth=None):
        """Front-back (mm, from y_start): recorded motion per mm of opening, times the
        cycle's vertical span and the z amplitude (it follows the opening)."""
        yn = float(self.library[0].y(theta_y, self._cy)[0])
        return self.fb_scale * r_y * r_z * self._span_mm(bite_depth) * yn

    def _dy(self, r, theta, sent=False):
        th = self.theta_y + (self._lead_phase() if sent else 0.0)
        return self._shape_dy(self.r_y, th % (2 * np.pi), self.r_z)

    # ── Firmware options (jaw_code_v5) ───────────────────────────────────
    def _fw_options(self):
        """The option commands of this run; the fast position filter goes with the friction compensation
        (in simulation the slow filter let it overshoot and correct back)."""
        want = dict(report=2 if self.fw_report else 0, friction=int(self.fw_friction),
                    filter=int(self.fw_friction or self.fw_feedforward), ff=int(self.fw_feedforward))
        if not any(want.values()):
            return {}
        if self.fw_friction:                            # err_on first: the firmware refuses err_off >= err_on
            want["err_on"] = f"{FW_ERR_ON_MM:.2f}"; want["err_off"] = f"{FW_ERR_OFF_MM:.2f}"
            want["fric_pwm"] = f"{FW_FRIC_PWM:.1f}"
        if self.fw_feedforward:
            want["ff_gain"] = f"{FW_FF_GAIN:.2f}"         # as the firmware prints it back
        return want

    def _fw_confirmed(self, want, since):
        """Has the firmware reported these settings since `since` (PC time)?"""
        got = self.fw_config_callback() if self.fw_config_callback else None
        if not got or got[1] < since:
            return False
        return all(f" {k}={v} " in got[0].replace("Config:", "Config: ") + " " for k, v in want.items())

    def run(self):
        want = self._fw_options()
        if not want:
            return super().run()
        t0 = cc.time.monotonic()
        self.send_command("config:reset=1")
        for k, v in want.items():
            self.send_command(f"config:{k}={v}")
        while not self._fw_confirmed(want, t0) and cc.time.monotonic() - t0 < FW_CONFIRM_S and self._running:
            cc.time.sleep(0.05)
        try:
            if self._fw_confirmed(want, t0):
                self.log_callback("   [firmware] options on for this run: " + ", ".join(f"{k}={v}" for k, v in want.items())
                                  + (f" | look-ahead {self.lookahead_s:.2f} s (lag measured with the feed-forward)" if self.fw_feedforward else ""))
            elif self.fw_feedforward or self.fw_friction:
                # not confirmed: jaw_code_v4, or the link is down. With the feed-forward the look-ahead above
                # would be wrong for a v4 loop, so the run does not start.
                self.log_callback("Error: the firmware did not confirm the position-loop options (is jaw_code_v5 flashed?). "
                                  "Run not started.")
                self.stop_callback()
                return
            else:
                self.log_callback("Warning: the firmware did not confirm the position report (is jaw_code_v5 flashed?): "
                                  "the run goes on without measured positions.")
            super().run()
        finally:
            self.send_command("config:reset=1")          # back to the v4 loop for everything else

    def _rule_tag(self):
        """What counts as soft food (the dialog's "Grinding when"), for the log, the plot title and a "rule" row of the
        events file; empty with one pattern.
        No commas: the events file is written without quoting."""
        if len(getattr(self, "library", [])) < 2:
            return ""
        if self.grind_rule == "force":
            return f"grinding when the peak stays under {self.grind_threshold:g} N"
        if self.grind_rule == "stiffness":
            return f"grinding when the stiffness stays under {self.grind_threshold:g} N/mm"
        return "grinding when the peak stays under 90 % of the limit"

    def _grind_reflex_n(self):
        """Reflex start on a fully grinding cycle with grind_reflex_late (never below the usual start)."""
        return max(self.reflex_start_n, getattr(self, "grind_reflex_from", GRIND_REFLEX_FROM) * self.force_limit_n)

    def _reflex_now(self):
        """(start N, gain mm/s/N) of the reflex at this moment. With grind_reflex_late, the start
        moves towards _grind_reflex_n() with the share of grinding in the shape, and the gain rises so that the reflex
        still lowers the jaw at the same speed when the force is at the limit."""
        start, gain = self.reflex_start_n, self.reflex_gain
        if not getattr(self, "grind_reflex_late", False) or self._grind_share <= 0.0:
            return start, gain
        late = start + self._grind_share * (self._grind_reflex_n() - start)
        return late, gain * max(1e-6, self.force_limit_n - start) / max(1e-6, self.force_limit_n - late)

    def _config_tag(self):
        """Which of the switchable changes are on: logged at the start and written in the plot title."""
        lead = "+".join(n for n, on in (("phase speed", LEAD_PHASE_SPEED), ("reflex", LEAD_REFLEX)) if on) or "fixed phase"
        return (f"clock {'real' if REAL_TIME_CLOCK else f'{STEP_ASSUMED:g} x dt per command'}, look-ahead {lead}, "
                f"phase law {'explicit' if EXPLICIT_PHASE_LAW else 'through the coupling'}"
                + ("" if self.force_ramp_up else ", force ramp-up off")
                + (", depth follows the reflex" if getattr(self, "reflex_depth_step", False) else "")
                + (", stiffness from the last rise" if getattr(self, "stiffness_last_rise", False) else "")
                + (f", grinding: reflex from {getattr(self, 'grind_reflex_from', GRIND_REFLEX_FROM) * 100:.0f} % of the limit"
                   if getattr(self, "grind_reflex_late", False)
                   and any("crushing" not in p.name for p in getattr(self, "library", [])) else "")   # only runs with grinding
                + (", break: hold" if getattr(self, "unload_hold", False) and getattr(self, "unloading_reflex", False) else "")
                + (", breaks: closing only" if getattr(self, "unload_closing_only", False) and getattr(self, "unloading_reflex", False) else "")
                + (", not on a flat top" if getattr(self, "unload_plan_closing", False) and getattr(self, "unloading_reflex", False) else "")
                + (f", pauses every {self.pause_every} bites" if getattr(self, "pause_every", 0) > 0 else "")
                + (f", loaded at {self.load_open_mm:.0f} mm opening" if getattr(self, "load_open_mm", 0) > 0 else "")
                + (", opens wider for thick food" if getattr(self, "thick_food", False) else "")
                + (", firmware friction comp." if getattr(self, "fw_friction", False) else "")
                + (f", firmware feed-forward (look-ahead {self.lookahead_s:.2f} s)" if getattr(self, "fw_feedforward", False) else ""))

    def _step_interval(self, measured_s):
        """Controller time advanced by this command: the time measured since the last one, within
        STEP_CLAMP x dt (REAL_TIME_CLOCK), else a fixed STEP_ASSUMED x dt."""
        if not REAL_TIME_CLOCK or measured_s is None:
            return self.dt * STEP_ASSUMED
        return float(np.clip(measured_s, STEP_CLAMP[0] * self.dt, STEP_CLAMP[1] * self.dt))

    def _lead_phase(self):
        """Phase (rad) the command is read ahead of the oscillators: LOOKAHEAD_S at the unloaded speed, scaled
        down with the probe; with LEAD_PHASE_SPEED, at the speed the phase is actually running at if lower."""
        v = self.omega * self._lead_scale
        if LEAD_PHASE_SPEED:
            v = min(v, self._phase_speed)
        return v * max(0.0, self.lookahead_s)

    def _lead_amplitude(self, r, theta_lead):
        """Height (mm) the look-ahead adds for the amplitude part of the target's motion: the reflex lowers the
        top at some rate, and without this term its effect reaches the jaw one actuator lag late. Bounded, and
        never above the full-size cycle."""
        reach = self._span_mm() * self._closure(theta_lead)
        extra = float(np.clip(self.lookahead_s * self._r_rate * reach, -LEAD_REFLEX_MAX_MM, LEAD_REFLEX_MAX_MM))
        return min(extra, max(0.0, np.sqrt(cc.MU) - r) * reach)

    def _jaw_excursion(self, r, theta, theta_x=None):
        th_x = self.theta_x if theta_x is None else theta_x
        dz = max(self._shape_dz(r, theta), Z_MIN - self.z_start_mm)
        return self._shape_dx(self.r_x, th_x), dz

    def _command_excursion(self, r, theta):
        """The target LOOKAHEAD_S ahead, so the lagging jaw arrives on time."""
        lead = self._lead_phase()
        dx, dz = self._jaw_excursion(r, (theta + lead) % (2 * np.pi), (self.theta_x + lead) % (2 * np.pi))
        if LEAD_REFLEX:
            dz = max(dz + self._lead_amplitude(r, theta + lead), Z_MIN - self.z_start_mm)
        self._sent_hist = (self._sent_hist + [dz])[-80:]       # where the jaw will be, for the unloading reflex
        return dx, dz

    def _tare_and_approach(self):
        """The approach ramp brings the jaw onto the full-size cycle, so x and y start
        at full amplitude instead of growing in (which moved y ~1.5 mm in 0.1 s).
        With start_open the jaw must touch nothing on its way to the lowest point of the cycle: the parent's
        approach stop is lowered to START_OPEN_GUARD_N for the ramp (it goes back to the tare pose and the run
        does not start)."""
        self.r_x = self.r_y = np.sqrt(cc.MU)
        if self.load_open_mm > 0:
            self.log_callback(f"   [load] start and end at the maximum opening: z={self.z_tare_mm:.1f} mm, "
                              f"{TEETH_TOGETHER_Z - self.z_tare_mm:.0f} mm below the teeth (approach at "
                              f"{LOAD_APPROACH_MM_S:.0f} mm/s on average)")
        if not self.start_open:
            return super()._tare_and_approach()
        hard, send, trace = self.hard_stop_n, self.send_command, []
        def send_logged(cmd):                            # the approach, step by step, for a record if refused
            send(cmd)
            if cmd.startswith("set position:"):
                x, y, z = (float(v) for v in cmd.split(":", 1)[1].split(","))
                trace.append((cc.time.monotonic(), x, y, z,
                              self.current_force_n if self._tared else float("nan"),
                              self.force_norm_n if self._tared else float("nan"),
                              self.position_callback() if self.position_callback else None))
        self.hard_stop_n, self.send_command = min(hard, START_OPEN_GUARD_N), send_logged
        log, held = self.log_callback, []
        if self.thick_food:                              # the guard's "HARD STOP ... run not started" is held back:
            self.log_callback = lambda line: (held.append(line) if line.startswith("Error: HARD STOP during the approach")
                                              else log(line))     # with a wider retry it is not an error
        try:
            ok = super()._tare_and_approach()
            self.log_callback = log
            retried = False
            if not ok and self._running and self.thick_food:      # the food is higher than the cycle opens: open wider
                i = self._final_touch(trace)
                if i is not None:
                    z_touch, kind = self._trace_height(trace, i)
                    p, g = self._thick_for(z_touch)
                    if self.z_start_mm - g < z_touch - 0.5 * THICK_MARGIN_MM:   # it fits under the maximum opening
                        self.gape_mm = self._gape_goal = self._gape_base = self._thick_max_g = g
                        self._period_now = self._period_goal = self._period_base = p
                        self.omega = 2 * np.pi / p
                        self.log_callback(f"   [thick] food touched at {z_touch:.1f} mm ({kind}), about "
                                          f"{TEETH_TOGETHER_Z - z_touch:.1f} mm thick: the first bites open to {g:.1f} mm "
                                          f"(lowest point {self.z_start_mm - g:.1f} mm), period {p:.2f} s; trying again")
                        trace.clear()
                        retried = True
                        # Tare again at the loading pose (the jaw is off the food there) and forget the force read at the
                        # food: the parent reads no force while it waits, and a tared controller skips the tare, so the
                        # first step of the new approach would see that old force and stop.
                        self._tared, self._tare_samples = False, []
                        self.current_force_n = self.current_fx_n = self.current_fy_n = self.force_norm_n = 0.0
                        ok = super()._tare_and_approach()
            if not retried:
                for line in held:
                    log(line)
        finally:
            self.hard_stop_n, self.send_command, self.log_callback = hard, send, log
        if not ok and self._running:
            low = self.z_start_mm + self._shape_dz(1.0, self.theta)
            self.log_callback(f"Error: the jaw touched something ({self.force_norm_n:.1f} N) on its way to the lowest point "
                              f"of the cycle ({low:.1f} mm). The food is thicker than this opening allows"
                              + (f" ({TEETH_TOGETHER_Z - low:.1f} mm between the teeth there)" if TEETH_TOGETHER_Z else "")
                              + (f", even opened to the maximum opening ({self.load_open_mm:.0f} mm below the teeth)"
                                 if self.thick_food else "")
                              + ": use a thinner piece, a larger opening or a lower Start Z. Run not started.")
            try:
                self._save_refused(trace, low)
            except Exception as exc:
                self.log_callback(f"   [records] could not save the refused start: {exc!r}")
        return ok

    def _save_refused(self, trace, low):
        """A start refused by the start_open guard, as a record next to the runs (the food does not fit this
        opening, which is a result too): force_run_results/coupled_cpg_refused_<time>[_name].txt (summary),
        .csv (command, force and measured position at each step of the move to the lowest point) and _raw.csv."""
        stem = cc.run_records.new_stem("coupled_cpg_refused") + (f"_{self.run_tag}" if self.run_tag else "")
        t0 = trace[0][0] if trace else 0.0
        meas = [None] * len(trace)
        if any(r[6] is not None for r in trace):         # measured jaw position (firmware position report)
            import platform_kinematics as pk
            L = np.array([r[6]["L"] if r[6] else [np.nan] * 6 for r in trace], float)
            meas = list(pk.forward_series(L)[0])
        cols = [("t_s", [r[0] - t0 for r in trace]), ("x_cmd_mm", [r[1] for r in trace]), ("y_cmd_mm", [r[2] for r in trace]),
                ("z_cmd_mm", [r[3] for r in trace]), ("F_N", [r[4] for r in trace]), ("F_norm_N", [r[5] for r in trace]),
                ("z_meas_mm", ["" if m is None or not np.isfinite(m[2]) else float(m[2]) for m in meas])]
        cc.run_records.save_run_csv(stem, cols)
        if self._raw_samples:
            raw = list(zip(*self._raw_samples))
            cc.run_records.save_run_csv(stem + "_raw", [("fw_time_ms", raw[0]), ("Fx", raw[1]), ("Fy", raw[2]), ("Fz", raw[3])])
        touch = self._final_touch(trace)                 # where the force began its last rise (not a noise blip)
        def height(i):
            m = meas[i] if i is not None else None
            return ((float(m[2]), "measured") if m is not None and np.isfinite(m[2])
                    else (trace[max(i - 1, 0)][3], "commanded"))   # a row's force was read after the command before it
        lines = [f"Refused start, {cc.time.strftime('%Y-%m-%d %H:%M:%S')}" + (f", run name {self.run_tag}" if self.run_tag else ""),
                 "With 'start open' the jaw goes down to the lowest point of the cycle before the run; it touched the "
                 "food on the way, so the food is thicker than this opening allows and the run did not start.",
                 "",
                 f"Profile {self.profile} | opening {self.gape_mm:.1f} mm | Start Z {self.z_start_mm:.1f} mm | bite depth "
                 f"{self.occ_depth_mm:.1f} mm | period {self.period_s:.2f} s | force limit {self.force_limit_n:.1f} N | "
                 f"patterns {', '.join(p.name for p in self.library)}",
                 f"Lowest point of the cycle: {low:.1f} mm"
                 + (f" ({TEETH_TOGETHER_Z - low:.1f} mm between the teeth; they touch at {TEETH_TOGETHER_Z:.1f} mm at "
                    f"X {TEETH_AT_XY[0]:.0f}, Y {TEETH_AT_XY[1]:.0f})" if TEETH_TOGETHER_Z else "")]
        if touch is not None:
            h, kind = height(touch)
            lines.append(f"First touch (force above {self.contact_n:.1f} N): jaw at {h:.1f} mm ({kind})"
                         + (f": the food is about {TEETH_TOGETHER_Z - h:.1f} mm thick" if TEETH_TOGETHER_Z else ""))
        if trace:
            h, kind = height(len(trace) - 1)             # the last row is the move back: its command is the tare pose
            if kind == "commanded" and len(trace) > 1:
                h = trace[-2][3]
            lines.append(f"Stopped at {trace[-1][5]:.1f} N (limit for the move: {START_OPEN_GUARD_N:.1f} N), jaw at "
                         f"{h:.1f} mm ({kind}); back to the tare pose {self.z_tare_mm:.1f} mm.")
        lines += ["", f"Files: {os.path.basename(stem)}.csv (each step of the move: command, force, measured height),",
                  f"       {os.path.basename(stem)}_raw.csv (every force sample, untared)."]
        with open(stem + ".txt", "w") as fh:
            fh.write("\n".join(lines) + "\n")
        self.log_callback(f"-- Refused start saved: {stem}.txt --")

    # ── Oscillators and feedback ─────────────────────────────────────────
    def _read_force(self):
        """Parent's averaged, tared reading, minus the per-cycle zero."""
        seq = self._last_seq
        super()._read_force()
        if self._tared and self._last_seq != seq and self.force_samples_callback is not None:
            raw = self.current_force_n
            lo, hi = ZERO_BAND_MM
            if lo < self._shape_dz(self.r_z, self.theta) < hi and abs(raw - self._zero) < 0.5:
                self._zero += (raw - self._zero) * min(1.0, self.step_s / ZERO_TAU_S)
                self._zero = float(np.clip(self._zero, -1.0, 1.0))
            self.current_force_n = raw - self._zero

    def _cpg_step(self):
        self._read_force()
        dts = self.step_s                                # controller time this command advances (s)
        self._dt_avg += (dts - self._dt_avg) * min(1.0, dts / 1.0)
        n_win = self._n_win = max(2, int(round(UNLOAD_WINDOW_S / self._dt_avg)))      # windows set in seconds, in commands
        n_confirm = max(1, int(round(UNLOAD_CONFIRM_S / self._dt_avg)))
        n_peak = max(1, int(round(PEAK_SMOOTH_S / self._dt_avg)))
        r_before = self.r_z
        if self.cycle_cv > 0 or self.thick_food:         # move smoothly to this cycle's period and opening
            a = min(1.0, dts / (CYCLE_VAR_TAU * self._period_now))
            self._period_now += (self._period_goal - self._period_now) * a
            self.gape_mm += (self._gape_goal - self.gape_mm) * a
            self.omega = 2 * np.pi / self._period_now
        self._varlog.append((self._period_now, self.gape_mm))
        F = self.current_force_n if self._tared else 0.0

        # reflex inside the oscillator: force integrates into how far the top of the
        # bite is lowered (z_reflex, mm, same law and gain as cpg_control), which sets
        # the z amplitude target mu_z; the oscillator then follows within ~1 / (2 ALPHA).
        # It is held while closing and released while opening (2a), or in the next
        # closing before the food is met.
        span = self._span_mm()
        opening = self.theta < self.theta_open           # theta 0 = top of the bite
        c = self._closure(self.theta)
        if not opening and F > self.contact_n:
            self._touched = True
        if self._touched:                                # for the apparent stiffness of this bite
            h_here = self.r_z * span * c
            if self._h_touch is None:
                self._h_touch = h_here
            self._h_top = max(self._h_top, h_here)
            if self.stiffness_last_rise:                 # where the rise that holds the peak began
                if F <= self.contact_n:
                    self._h_rise = None                  # back to no contact: a blip, or the end of the bite
                elif self._h_rise is None:
                    self._h_rise = h_here
                if F > self._f_rise and self._h_rise is not None:
                    self._f_rise, self._h_rise_peak = F, self._h_rise
        if opening and not self._was_opening:            # past the top: plan the release
            self._t_top = self._t_now
            self._z_top = self.z_reflex
            self._k = float(np.clip(0.8 * (span / self._z_top - 1.0), 0.0, 1.0)) if self._z_top > 1e-6 else 1.0
        self._was_opening = opening
        probing_now = self._probing and not opening and self.r_z * span * c >= self.gape_mm - PROBE_BELOW_START_MM
        r_start, r_gain = self._reflex_now()             # later start on grinding cycles (GRIND_REFLEX_FROM)
        if F > r_start and not (probing_now and F < self.force_limit_n):
            room = max(0.0, self.z_start_mm + self._shape_dz(1.0, self.theta) - Z_MIN)
            self.z_reflex = min(room, 0.95 * span,
                                self.z_reflex + r_gain * (F - r_start) * dts)
            if opening:                                  # still pressing while opening: release from here
                self._z_top = self.z_reflex / max(c ** self._k, 1e-3)
        elif opening and SCHED_RELEASE:
            self.z_reflex = min(self.z_reflex, self._z_top * c ** self._k)
        elif opening:
            self.z_reflex *= np.exp(-REFLEX_RELEASE * dts)
        elif not self._touched:                          # next closing, before the food: what is left
            self.z_reflex *= np.exp(-REFLEX_RELEASE * dts)

        # unloading reflex (2c): the food gave way under the closing jaw
        h_now = self.r_z * span * c
        if self.thick_food and not opening:              # this bite's closing: where the food is (_thick_base)
            self._bite_zf.append((self.z_start_mm - self.gape_mm + h_now, F))
        self._unload_hist = (self._unload_hist + [F])[-40:]
        recent = self._unload_hist[-(n_win + 1):]        # the last UNLOAD_WINDOW_S of force, and now
        lag = int(round(self.jaw_lag_s / self._dt_avg))
        near_top = not opening or self._t_now - self._t_top <= self.unload_after_top_s
        if self.unload_closing_only:
            near_top = not opening
            if opening:
                self._unload_pending = None              # a drop still being confirmed at the top: not a break
        if self.unload_plan_closing:                     # and only while the plan still closes (UNLOAD_PLAN_RISE_MM)
            plan_h = self._plan_dz(None, self.theta)
            plan_rising = self._plan_h_prev is not None and plan_h - self._plan_h_prev >= UNLOAD_PLAN_RISE_MM
            self._plan_h_prev = plan_h
            if not plan_rising:
                near_top = False
                self._unload_pending = None              # on a flat top (or past it): a fading load, not a break
        if self._touched and F > self._unl_peak[0] and len(self._sent_hist) > lag:
            self._unl_peak = (F, self._sent_hist[-1 - lag])      # this bite's highest force, and where the jaw was then
        if (self.unloading_reflex and near_top and self._touched and not self._unloaded
                and len(recent) > n_win and len(self._sent_hist) > lag + n_win):
            if self._unload_pending is None:             # look for a drop
                f_max = max(recent[:-1])
                jaw_still = self._sent_hist[-1 - lag] >= self._sent_hist[-1 - lag - n_win] - 0.05
                if UNLOAD_STILL_FROM_PEAK and self.fw_feedforward:          # and not lower than at this bite's peak
                    jaw_still = jaw_still and self._sent_hist[-1 - lag] >= self._unl_peak[1] - UNLOAD_PEAK_TOL_MM
                if f_max >= UNLOAD_MIN_N and f_max - F >= max(UNLOAD_DROP * f_max, UNLOAD_MIN_DROP_N) and jaw_still:
                    self._unload_pending = (f_max, n_confirm)
            elif F > (1.0 - UNLOAD_DROP) * self._unload_pending[0]:
                self._unload_pending = None              # loaded up again: a stick-slip, not a loss of load
            else:
                f_max, left = self._unload_pending
                self._unload_pending = (f_max, left - 1)
            if (self._unload_pending is not None and self._unload_pending[1] <= 0
                    and not self._sudden_drop(recent, self._unload_pending[0])):
                self._unload_pending = None              # a slow fade (a soft food relaxing), not a crack
            if self._unload_pending is not None and self._unload_pending[1] <= 0:
                f_max = self._unload_pending[0]
                self._unload_pending = None
                if self.unload_hold:                     # stop where it broke: held to the top below, no step down
                    if not opening:                      # (while opening the cycle is already taking the jaw down)
                        h_peak = self._unl_peak[1] + self.gape_mm        # where the jaw was at the highest force
                        self._hold_h = min(h_now, h_peak) if UNLOAD_HOLD_AT_PEAK and np.isfinite(h_peak) else h_now
                    what = ("held at the break height until the top of the cycle" if not opening
                            else "already opening: no change")
                else:
                    self.z_reflex = max(self.z_reflex, min(0.95 * span, span - (h_now - UNLOAD_MM)))
                    self.r_z = max(0.05, min(self.r_z, np.sqrt(cc.MU) * (1.0 - self.z_reflex / span)))
                    if opening:                          # keep the release schedule consistent
                        self._z_top = max(self._z_top, self.z_reflex / max(c ** self._k, 1e-3))
                    what = f"top of the cycle {UNLOAD_MM:.1f} mm below the break height"
                self._unloaded = True
                self.breaks += 1
                self.events.append((self._t_now, "break", f"{f_max:.0f}\u2192{F:.0f} N"))
                self.log_callback(f"   [unload] sudden unloading (break or slip): {f_max:.1f} -> {F:.1f} N -> {what}")
        if self._hold_h is not None:                     # after the probe, or a break with unload_hold: stay at that height until the top
            if opening:
                self._hold_h = None
            else:
                self.z_reflex = max(self.z_reflex, min(0.95 * span, span - self._hold_h / max(c, 1e-3)))
                self.r_z = max(0.05, min(self.r_z, np.sqrt(cc.MU) * (1.0 - self.z_reflex / span)))
        self.mu_z = cc.MU * (1.0 - self.z_reflex / span) ** 2

        # sideways force slows the x phase (below)
        Fx = abs(self.current_fx_n) if (self._tared and self.lateral_feedback) else 0.0
        Fy = abs(self.current_fy_n) if (self._tared and self.lateral_feedback) else 0.0
        self._xlog.append(self.current_fx_n); self._ylog.append(self.current_fy_n)

        # coupled Hopf oscillators, contact slowing the phase
        slow = 1.0 / (1.0 + PHASE_FEEDBACK * max(0.0, F - self.contact_n))
        slow_x = 1.0 / (1.0 + PHASE_FEEDBACK * max(0.0, Fx - LAT_CONTACT_N))
        slow_y = 1.0 / (1.0 + PHASE_FEEDBACK * max(0.0, Fy - FB_CONTACT_N - FB_CROSSTALK * abs(F)))
        slow_p = self._probe_step(F, span, c, opening, probing_now)
        if EXPLICIT_PHASE_LAW:                           # contact slows the whole network by a stated share;
            common = 1.0 - PHASE_SHARE * (1.0 - slow)    # x and y keep their own sideways / front-back terms
            slow, slow_x, slow_y = common, common * slow_x, common * slow_y
        slow, slow_x, slow_y = slow * slow_p, slow_x * slow_p, slow_y * slow_p
        n_sub = max(1, int(round(dts / cc.OSC_SUBSTEP_DT)))
        h = dts / n_sub
        th0 = self.theta
        for _ in range(n_sub):
            dz = (self.omega * slow + COUPLING * self.r_x * np.sin(self.theta_x - self.theta)
                  + COUPLING * self.r_y * np.sin(self.theta_y - self.theta))
            dx = self.omega * slow_x + COUPLING * self.r_z * np.sin(self.theta - self.theta_x)
            dy = self.omega * slow_y + COUPLING * self.r_z * np.sin(self.theta - self.theta_y)
            self.r_z += ALPHA * (self.mu_z - self.r_z ** 2) * self.r_z * h
            self.r_x += ALPHA * (cc.MU - self.r_x ** 2) * self.r_x * h
            self.r_y += ALPHA * (cc.MU - self.r_y ** 2) * self.r_y * h
            self.theta = (self.theta + dz * h) % (2 * np.pi)
            self.theta_x = (self.theta_x + dx * h) % (2 * np.pi)
            self.theta_y = (self.theta_y + dy * h) % (2 * np.pi)
        if CONTACT_CAP:
            self._contact_cap(F, span)
        self.r = self.r_z
        # what the look-ahead needs: how fast the phase and the amplitude are really moving (smoothed)
        self._phase_speed += (((self.theta - th0) % (2 * np.pi)) / dts - self._phase_speed) * min(1.0, dts / LEAD_FILTER_S)
        self._r_rate += ((self.r_z - r_before) / dts - self._r_rate) * min(1.0, dts / LEAD_RATE_FILTER_S)
        self._steplog.append((dts, self._phase_speed))

        # reflex_depth_step: while the force is over the limit, the bite depth takes over what the reflex is holding
        # (DEPTH_REFLEX_TAU_S). The span loses what the reflex gives up, so the target does not move now; the reflex
        # is released at the next opening and the depth is not, so the next bite starts from the lower top.
        if (self.reflex_depth_step and self._touched and F > self.force_limit_n and self.z_reflex > 0
                and not self._unloaded and not probing_now and self._hold_h is None and self.occ_depth_mm > 0):
            b_floor = -BITE_BELOW_START * self.gape_mm / self.occ_depth_mm
            moved = min(self.z_reflex * min(1.0, (F / self.force_limit_n - 1.0) * dts / DEPTH_REFLEX_TAU_S),
                        (self.bite_depth - b_floor) * self.occ_depth_mm)                  # mm handed over in this step
            if moved > 0:
                self.bite_depth -= moved / self.occ_depth_mm
                self.z_reflex -= moved
                self._depth_adapted = True

        # bite bookkeeping: a bite runs from one widest opening to the next, so the
        # depth (and a pattern blend) changes where it cannot cause a jump
        self._f_recent = (self._f_recent + [F])[-n_peak:]
        self._bite_peak = max(self._bite_peak, float(np.mean(self._f_recent)))
        self._advance_mix((self.theta - th0) % (2 * np.pi))
        # (the mix moves theta_open by up to ~1 deg; the half-cycle guard stops that from
        # counting one boundary twice)
        self._phase_since_bite += (self.theta - th0) % (2 * np.pi)
        crossed = (th0 - self.theta_open) % (2 * np.pi) > (self.theta - self.theta_open) % (2 * np.pi)
        if crossed and self._phase_since_bite > np.pi:
            self._phase_since_bite = 0.0
            if self._tared and not self._first_window:
                b_used, prev = self.bite_depth, self._last_bite
                if self._h_touch is not None and self._bite_peak >= self.contact_n:
                    h0 = self._h_touch
                    if self.stiffness_last_rise and self._h_rise_peak is not None:
                        h0 = self._h_rise_peak
                        if h0 - self._h_touch > 0.5:
                            self.log_callback(f"   [stiffness] touch taken where the force began its last rise: "
                                              f"travel {self._h_top - h0:.1f} mm, not {self._h_top - self._h_touch:.1f} mm")
                    k = self._bite_peak / max(self._h_top - h0, 0.1)
                    self._k_hist = (self._k_hist + [k])[-2:]
                    self._k_bites = (self._k_bites + [k])[-RAMP_BITES:]   # every bite's own reading (not the probe's fit)
                    self._k_last = k
                probe_bite = self._probe_result is not None
                self._learn_bite(self._bite_peak)
                if self._depth_adapted:                   # no force-depth slope from a bite the reflex shaped
                    self._slopes, self._slopes_seeded, self._last_bite = [], False, None
                if not probe_bite:                        # the probe bite is a measurement, not a hardness reading
                    self._update_mix_target(self._bite_peak, b_used, prev)
            if not self._first_window:                   # a whole bite done: pause here for the food? (pause_every)
                self._bites_done += 1
                if self._pause_manual or (self.pause_every > 0 and self._bites_done % self.pause_every == 0
                                          and self._bites_done < self.max_cycles):
                    self._pause_request, self._pause_manual = True, False
            if self.thick_food and not self._first_window:    # this bite's food height sets the next opening
                self._period_base, self._gape_base = self._thick_base()
            self._first_window = False
            if self.cycle_cv > 0:
                self._period_goal, self._gape_goal = self._draw_cycle()
            elif self.thick_food:
                self._period_goal, self._gape_goal = self._period_base, self._gape_base
            self._bite_peak = 0.0
            self._touched, self._h_lost, self._unloaded = False, None, False
            self._unload_pending = None
            self._bite_zf = []
            self._unl_peak = (0.0, -np.inf)
            self._h_touch, self._h_top = None, -np.inf
            self._h_rise, self._f_rise, self._h_rise_peak = None, -np.inf, None
            self._depth_adapted, self._b_bite_start = False, self.bite_depth
            self._k_last = None
        return self.r_z, self.theta

    def _sudden_drop(self, recent, f_max):
        """At the confirmation of a break (feed-forward runs, UNLOAD_FAST_DROP): did the force lose at least
        UNLOAD_FAST_DROP of its peak within UNLOAD_FAST_S somewhere in the window? The window then still holds the
        drop that started the detection, both halves of it."""
        if not (UNLOAD_FAST_DROP and self.fw_feedforward):
            return True
        n_fast = max(1, int(round(UNLOAD_FAST_S / self._dt_avg)))
        fast = max([recent[i] - min(recent[i + 1:i + 1 + n_fast]) for i in range(len(recent) - 1)] or [0.0])
        return fast >= UNLOAD_FAST_DROP * f_max

    # ── Pause for the food (pause_every, request_pause / resume) ────────
    def request_pause(self):
        """Pause at the next widest opening (the GUI's Pause button)."""
        self._pause_manual = True

    def resume(self):
        """Go on after a pause (the GUI's Resume button)."""
        self._resume_event.set()

    def _drop_force_samples(self):
        """Forget the force samples taken while paused (a hand on the food), so the next reading is fresh."""
        if self.force_samples_callback is not None:
            try:
                old = self.force_samples_callback(self._last_seq)
            except Exception:
                old = None
            if old:
                self._last_seq = old[-1].get("seq")
        self._t_last_force = cc.time.monotonic()

    def _pause_ramp(self, p0, p1, guard=False):
        """Smooth move from p0 to p1 at LOAD_APPROACH_MM_S on average. With guard, stops (False) as soon as the force
        passes START_OPEN_GUARD_N: the food is in the way."""
        dist = float(np.linalg.norm(np.subtract(p1, p0)))
        n = max(1, int(np.ceil(dist / LOAD_APPROACH_MM_S / self.dt)))
        for i in range(1, n + 1):
            if not self._running:
                return False
            s = 0.5 - 0.5 * np.cos(np.pi * i / n)
            x, y, z = (a + s * (b - a) for a, b in zip(p0, p1))
            self.send_command(f"set position:{x:.1f},{y:.1f},{z:.1f}")
            cc.time.sleep(self.dt)
            if guard:
                self._read_force()
                if self._tared and self.force_norm_n > START_OPEN_GUARD_N:
                    return False
        return True

    def _pause_now(self):
        """Hold the run with the jaw at its widest opening (moved down to the loading height if there is one) until
        resume(); then back up to the same point and on. If the food is in the way on the way back up (folded thicker
        than the cycle opens), the jaw goes back down and waits for another Resume."""
        t0 = cc.time.monotonic()
        here = tuple(getattr(self, "_last_cmd", (self.x_start_mm, self.y_start_mm, self.z_start_mm)))
        low = (self.x_start_mm, self.y_start_mm, self.z_tare_mm)
        go_down = self.load_open_mm > 0 and low[2] < here[2]
        self._paused = True; self._resume_event.clear()
        self.events.append((self._t_now, "pause", f"after bite {self._bites_done}"))
        if go_down:
            self._pause_ramp(here, low)
        self.log_callback(f"   [pause] after bite {self._bites_done}: jaw held at {low[2] if go_down else here[2]:.1f} mm. "
                          "Fold or turn the food, then press Resume.")
        if self.pause_callback:
            self.pause_callback(True)
        while self._running:
            while self._running and not self._resume_event.wait(0.1):
                pass
            if not self._running:
                break
            self._resume_event.clear()
            self._drop_force_samples()
            if not go_down or self._pause_ramp(low, here, guard=True):
                break
            self.log_callback(f"   [pause] the food is in the way on the way back up ({self.force_norm_n:.1f} N): it is "
                              "thicker than the cycle opens. Fold it flatter, then press Resume again.")
            self.send_command(f"set position:{low[0]:.1f},{low[1]:.1f},{low[2]:.1f}")
            cc.time.sleep(1.0)
            if self.pause_callback:
                self.pause_callback(True)
        self._drop_force_samples()
        dur = cc.time.monotonic() - t0
        self._paused_total += dur; self._paused = False
        self.events.append((self._t_now, "resume", f"{dur:.0f} s"))
        if self._running:
            self.log_callback(f"   [pause] resumed after {dur:.0f} s")
        if self.pause_callback:
            self.pause_callback(False)

    def _thick_for(self, z_touch):
        """thick_food: (period, opening) for a widest opening THICK_MARGIN_MM below z_touch (None: the profile's),
        never narrower than the profile's and at most down to the maximum opening; the period grows with the cycle's
        height, so the closing speed stays the profile's."""
        g = self._gape_profile
        if z_touch is not None:
            g = max(g, self.z_start_mm - z_touch + THICK_MARGIN_MM)
        g = min(g, self._gape_cap)
        return self._period_profile * (g + self.occ_depth_mm) / (self._gape_profile + self.occ_depth_mm), g

    def _thick_base(self):
        """End of a bite: the next bite's opening from where the food was met in this one: where the force began its
        last rise before the bite's peak (the first command over contact can be noise near the bottom of the cycle,
        which would open the jaw wider every bite). A bite that never
        reaches THICK_MIN_PEAK_N met no food. Never wider than the opening the approach found the food to need."""
        z_touch, pts = None, self._bite_zf
        if pts:
            f = np.array([q[1] for q in pts]); ip = int(np.argmax(f))
            if f[ip] >= THICK_MIN_PEAK_N:
                lows = np.where(f[:ip] <= self.contact_n)[0]
                z_touch = pts[int(lows[-1]) + 1 if len(lows) else 0][0]
        p, g = self._thick_for(z_touch)
        if g > self._thick_max_g:
            p, g = self._thick_for(self.z_start_mm + THICK_MARGIN_MM - self._thick_max_g)
        if abs(g - self._gape_base) > 0.5:
            self.log_callback("   [thick] " + (f"food touched at {z_touch:.1f} mm" if z_touch is not None else "no touch")
                              + f" -> next bite opens to {g:.1f} mm (lowest point {self.z_start_mm - g:.1f} mm), period {p:.2f} s")
        return p, g

    def _final_touch(self, trace):
        """Row of an approach trace where the force began its last rise above contact (after the last row at or
        under it), so a noise blip earlier in the move is not taken for the food. None without a force."""
        f = [r[5] for r in trace]
        last_low = max((i for i, v in enumerate(f) if np.isfinite(v) and v <= self.contact_n), default=None)
        if last_low is None:
            return next((i for i, v in enumerate(f) if np.isfinite(v)), None)
        return last_low + 1 if last_low + 1 < len(f) else None

    def _trace_height(self, trace, i):
        """(height, kind) of the jaw when row i's force was read: measured (position report) if there is one, else
        the command before it (each row's force was read after the previous command; the last row of a refused
        approach is the move back to the tare pose)."""
        pos = trace[i][6]
        if pos is not None:
            import platform_kinematics as pk
            z = float(pk.forward(np.array(pos["L"], float), translation_only=True)[0][2])
            if np.isfinite(z):
                return z, "measured"
        return trace[max(i - 1, 0)][3], "commanded"

    def _draw_cycle(self):
        """Period and opening of the next cycle: normal around the set values, CV cycle_cv, clipped."""
        lo, hi = 1.0 - CYCLE_VAR_CLIP * self.cycle_cv, 1.0 + CYCLE_VAR_CLIP * self.cycle_cv
        f_t, f_a = np.clip(1.0 + self.cycle_cv * self._rng.standard_normal(2), max(lo, 0.5), hi)
        return self._period_base * f_t, self._gape_base * f_a

    def _closure(self, theta):
        """1 at the top of the bite, 0 at the widest opening (the fit can dip just past -1)."""
        return max(0.0, 1.0 + min(0.0, self._z_norm(theta % (2 * np.pi))))

    def _contact_cap(self, F, span):
        """After a touch, once the force has dropped below contact, keep the height above
        the bottom at or below where contact was lost until the widest opening, for the
        jaw and for the command sent ahead while that is still in this cycle."""
        lead = self._lead_phase()
        c_now, c_sent = self._closure(self.theta), self._closure(self.theta + lead)
        if self._touched and self._h_lost is None and F < self.contact_n:
            self._h_lost = self.r_z * span * c_now
        if self._h_lost is None:
            return
        cs = [c_now]
        opening = self.theta < self.theta_open
        if not (opening and self.theta + lead >= self.theta_open):   # sent still in this cycle
            cs.append(c_sent)
        c = max(cs)
        if c > 1e-6 and self.r_z * span * c > self._h_lost:
            self.r_z = max(0.05, self._h_lost / (span * c))
            # the reflex state follows, so the oscillator keeps it
            self.z_reflex = max(self.z_reflex, min(0.95 * span, span * (1.0 - self.r_z / np.sqrt(cc.MU))))
            self.mu_z = cc.MU * (1.0 - self.z_reflex / span) ** 2
            if opening:
                self._z_top = max(self._z_top, self.z_reflex / max(self._closure(self.theta) ** self._k, 1e-3))

    def _probe_step(self, F, span, c, opening, probing_now):
        """Slow probe of the first closing (module doc, item 3b). Returns the phase-speed
        factor for this step (1 when not probing) and sets the look-ahead factor."""
        if not self._probing:                                   # look-ahead back to normal, gradually
            self._lead_scale = min(1.0, self._lead_scale + self.step_s / LEAD_RAMP_S)
            return 1.0
        h_now = self.r_z * span * c
        if probing_now and F > self.contact_n:
            self._probe_pts.append((h_now, F, self._t_now))
        target = PROBE_FRACTION * self.force_limit_n
        projected = F
        if len(self._probe_pts) >= self._n_win:                  # rigid food: stop before the lag overshoots
            p = np.array(self._probe_pts[-self._n_win:])
            rate = (p[-1, 1] - p[0, 1]) / max(p[-1, 2] - p[0, 2], 1e-3)
            projected = F + max(rate, 0.0) * self.probe_lookahead_s
        done_force = probing_now and self._probe_pts and projected >= target
        done_top = opening and self._probe_pts                 # passed the top while in contact
        if done_force or done_top:
            self._finish_probe(h_now, span, hold=done_force)
            slow_end = self._probe_slow if (PROBE_SMOOTH and done_force) else 1.0   # this command still at the probe's speed
            self._probe_slow = 1.0
            return slow_end
        if not probing_now:
            self._lead_scale = min(1.0, self._lead_scale + self.step_s / LEAD_RAMP_S)
            return 1.0
        dc = (self._closure(self.theta + 0.01) - c) / 0.01        # closure per rad
        rate = self.r_z * span * max(dc, 1e-6) * self.omega       # mm/s at normal speed
        slow_p = float(np.clip(PROBE_SPEED_MMS / rate, 0.02, 1.0))
        if PROBE_SMOOTH:                                        # come down to the probe's speed gradually
            self._probe_slow += (slow_p - self._probe_slow) * min(1.0, self.step_s / PROBE_ENTRY_S)
            slow_p = self._probe_slow
        self._lead_scale = slow_p
        return slow_p

    def _finish_probe(self, h_now, span, hold):
        """Stiffness from the probe's force-height record; the next bite's depth from it.
        hold: the probe stopped on force, so that height is the top of this bite."""
        pts = np.array(self._probe_pts)
        self._probing, self._probe_pts = False, []
        if hold and PROBE_SMOOTH:                              # stop here: this height is held up to the top (_cpg_step)
            self._hold_h = h_now
            self._unloaded = True                              # no break detection in the probe bite: the force falling as
                                                               # the held jaw opens is not a loss of load
        elif hold:                                             # stop here: top of this bite
            self.z_reflex = max(self.z_reflex, min(0.95 * span, span - h_now))
            self.r_z = max(0.05, min(self.r_z, np.sqrt(cc.MU) * (1.0 - self.z_reflex / span)))
        # real contact only: the points after the force last stood below a quarter of its
        # final value (an early bump or a slow drift before the food is not the food)
        below = np.where(pts[:, 1] < 0.25 * pts[-1, 1])[0] if len(pts) else np.array([], int)
        use = pts[below[-1] + 1:] if len(below) else pts
        if len(use) < 3:
            use = pts[-3:]
        if len(use) < 3 or np.ptp(use[:, 0]) < 0.02:
            # no stiffness: the next bite starts where the probe stopped, not at full depth
            if len(pts):
                b_here = (float(pts[-1, 0]) - self.gape_mm) / self.occ_depth_mm if self.occ_depth_mm > 0 else 1.0
                self._probe_result = (b_here, None)
            self.log_callback(f"   [probe] too little contact to measure the stiffness ({len(use)} points)")
            return
        k = max(float(np.polyfit(use[:, 0], use[:, 1], 1)[0]), 0.2)  # N per mm of height
        # The stiffness is not repeatable on rigid food (the deadband dominates the slow motion:
        # 22-185 N/mm on the same metal), so it does not set the depth: the next bite goes a little
        # past where the probe stopped, a height known to be safe, and the capped ramp takes over.
        h_stop, h_touch = float(pts[-1, 0]), float(use[0, 0])
        h_next = h_stop + PROBE_NEXT_MM          # always the ramp: the stiffness can be off either way
        b_next = (h_next - self.gape_mm) / self.occ_depth_mm if self.occ_depth_mm > 0 else 1.0
        self._probe_result = (b_next, k)
        self.events.append((self._t_now, "probe", f"k {k:.0f} N/mm"))
        self.log_callback(f"   [probe] food stiffness about {k:.1f} N/mm ({len(use)} points, {h_stop - h_touch:.2f} mm "
                          f"of contact): next bite " + (f"{PROBE_NEXT_MM:.1f} mm past where the probe stopped, then a ramp"
                                                        if self.force_ramp_up else "at full depth (force ramp-up off)"))

    def _learn_bite(self, f_peak):
        """End of a closing half: correct the bite depth for the next bite (the parent's
        rule, with the robust slope and the stiffness cap of the module doc, item 3)."""
        b = self.bite_depth
        target = self.force_limit_n
        if self._probe_result is not None:                     # a probe just measured the food
            b_next, k = self._probe_result
            self._probe_result = None
            b_min = -BITE_BELOW_START * self.gape_mm / self.occ_depth_mm if self.occ_depth_mm > 0 else cc.BITE_MIN
            if not self.force_ramp_up:                         # no ramp-up: the next bite is at full depth
                b_next = 1.0
            self.bite_depth = float(np.clip(b_next, b_min, 1.0))
            if k is not None:
                self._k_hist = [max([k] + self._k_hist)]       # cautious: the stiffer of the estimates
                if self.force_ramp_up:                         # (without the ramp-up the memory waits for a measured
                    self._slopes = [k * self.occ_depth_mm]     # slope: a probe value that is too stiff would slow the
                    self._slopes_seeded = True                 # way back down from a bite over the limit)
            self._last_bite = None
            self.bites_done += 1
            self.events.append((self._t_now, "bite", f"b {b:.2f}\u2192{self.bite_depth:.2f}"))
            self.log_callback(f"   [bite {self.bites_done}] probe bite, peak {f_peak:.1f} N -> bite depth "
                              f"{b:.2f} -> {self.bite_depth:.2f} "
                              f"({'from the probe' if self.force_ramp_up else 'full depth: force ramp-up off'})")
            return
        if f_peak < self.contact_n:
            db = cc.BITE_SEARCH_STEP                    # touched nothing: go deeper, forget the slopes
            self._slopes, self._slopes_seeded = [], False
            if self.probe_first_bite and PROBE_AFTER_MISS:   # the food moved or changed: probe the next contact
                self._probing, self._probe_pts = True, []
        else:
            db = -cc.BITE_FIRST_GAIN * (f_peak - target) / self.force_limit_n
            if self._last_bite is not None:
                b_prev, f_prev = self._last_bite
                if abs(b - b_prev) > 0.02 and f_prev >= self.contact_n:
                    s = (f_peak - f_prev) / (b - b_prev)
                    if s > 1.0:                         # force must rise with depth
                        if self._slopes_seeded:          # a measured slope replaces the probe's seed
                            self._slopes, self._slopes_seeded = [], False
                        self._slopes = (self._slopes + [s])[-SLOPE_MEMORY:]
            if self._slopes:
                slope = max(self._slopes) if db > 0 else float(np.median(self._slopes))
                # deeper: the stiffness cap below limits the step (by the force it can add), so the
                # secant step may go up to BITE_STEP_MAX; shallower keeps the 2x proportional cap
                # (and so does deeper when the force ramp-up is off: there is no stiffness cap then)
                cap = cc.BITE_STEP_MAX if db > 0 and self.force_ramp_up else cc.SECANT_MAX_RATIO * abs(db)
                db = float(np.clip(-(f_peak - target) / slope, -cap, cap))
            if (self.force_ramp_up and db > 0 and self.occ_depth_mm > 0
                    and (self._slopes or self._k_hist)):                              # rigid food: build up gradually
                # stiffness as the memory sees it: the measured bite-to-bite slope once there is one (it
                # includes the robot's deadband and lag), else the probe or the peak/travel estimate
                k_eff = (float(np.median(self._slopes)) / self.occ_depth_mm if self._slopes and not self._slopes_seeded
                         else max(self._k_hist) if self._k_hist else float(np.median(self._slopes)) / self.occ_depth_mm)
                db = min(db, STEP_FORCE_FRACTION * self.force_limit_n / (k_eff * self.occ_depth_mm))
        self._last_bite = (b, f_peak)
        b_min = -BITE_BELOW_START * self.gape_mm / self.occ_depth_mm if self.occ_depth_mm > 0 else cc.BITE_MIN
        self.bite_depth = float(np.clip(b + np.clip(db, -cc.BITE_STEP_MAX, cc.BITE_STEP_MAX), b_min, 1.0))
        self.bites_done += 1
        b_from = self._b_bite_start if self._depth_adapted else b       # reflex_depth_step: the depth the bite began with
        if self._depth_adapted:
            self.log_callback(f"   [depth] over the limit: the bite depth took over from the reflex, {b_from:.2f} -> {b:.2f}")
        self.events.append((self._t_now, "bite", f"b {b_from:.2f}\u2192{self.bite_depth:.2f}"))
        self.log_callback(f"   [bite {self.bites_done}] peak {f_peak:.1f} N"
                          + (f", stiffness {self._k_last:.0f} N/mm" if self._k_last is not None else "") + " -> bite depth "
                          f"{b_from:.2f} -> {self.bite_depth:.2f}")
        # Out of depth: the memory is at full depth and the force still under the limit, so from here the force is
        # set by Start Z + bite depth and not by the limit, and the food reads as soft. Said once.
        if (b >= 0.999 and self.bite_depth >= 0.999 and self.contact_n <= f_peak < 0.9 * target
                and not getattr(self, "_depth_warned", False)):
            self._depth_warned = True
            self.log_callback(f"Warning: the bite depth is at its maximum and the peak ({f_peak:.1f} N) is under the limit "
                              f"({target:.1f} N). The force now depends on Start Z + bite depth, not on the limit, and the "
                              f"food will read as soft. Raise 'Bite depth beyond start', or tick 'up to the teeth'.")

    # ── Pattern ramp ─────────────────────────────────────────────────────
    def _set_shape(self):
        """Shape coefficients and bite boundary for the current mix (linear between
        neighbouring patterns). The oscillators are untouched: only the shape changes."""
        u = float(np.clip(self.mix, 0, len(self.library) - 1))
        i = int(np.floor(u)); j = min(i + 1, len(self.library) - 1); p = u - i
        a, b = self.library[i], self.library[j]
        self._cz = (1 - p) * a.cz + p * b.cz
        if self.lat_grind_only:                          # each pattern's own sideways scale, inside the blend
            sa, sb = (1.0 if "crushing" in q.name else self.lat_amp_mm for q in (a, b))
            self._cx = (1 - p) * sa * a.cx + p * sb * b.cx
        else:
            self._cx = (1 - p) * a.cx + p * b.cx
        self._cy = (1 - p) * a.cy + p * b.cy
        self.theta_open = (1 - p) * a.theta_open + p * b.theta_open
        self._grind_share = (1 - p) * ("crushing" not in a.name) + p * ("crushing" not in b.name)   # (grind_reflex_late)

    def _update_mix_target(self, f_peak, b_used, prev=None):
        """End of a bite: hardness reading -> where along the ramp the shape should be.
        prev = (depth, peak) of the previous bite, for the force-depth slope."""
        lim = self.force_limit_n
        if b_used >= 0.98:
            hardness = f_peak                            # full depth
        elif self._k_hist and self.occ_depth_mm > 0:     # this bite's stiffness: what full depth would give
            hardness = min(f_peak + self._k_hist[-1] * (1.0 - b_used) * self.occ_depth_mm, RAMP_EST_CAP * lim)
        elif f_peak < RAMP_TRUST * lim:
            hardness = f_peak                            # clearly soft at this depth
        else:
            slope = None
            if prev is not None and abs(b_used - prev[0]) > 0.02 and prev[1] >= self.contact_n:
                slope = (f_peak - prev[1]) / (b_used - prev[0])
            if slope is not None and slope > 1.0:        # force rises with depth: extrapolate to full depth
                hardness = min(f_peak + slope * (1.0 - b_used), RAMP_EST_CAP * lim)
            else:
                hardness = max(f_peak, lim)              # memory holding the jaw back: at least the limit
        if len(self.library) == 1 or f_peak < self.contact_n:
            return                                       # one pattern, or nothing touched: no change
        self._hard_hist = (self._hard_hist + [hardness])[-RAMP_BITES:]
        h = float(np.max(self._hard_hist))               # the harder of the last bites: one low bite (the
                                                         # memory undershooting) is not softening
        span = len(self.library) - 1
        k_food = max(self._k_bites) if self._k_bites else None
        rule = self.grind_rule
        if rule == "stiffness" and k_food is None:
            rule = "limit"                               # no stiffness reading yet
        if rule == "force":                              # what is read, against what (see GRIND_RULES)
            val, ref, hard, unit = h, self.grind_threshold, h >= self.grind_threshold, "N"
        elif rule == "stiffness":
            val, ref, hard, unit = k_food, self.grind_threshold, k_food >= self.grind_threshold, "N/mm"
        else:
            val, ref, hard, unit = h, lim, h >= 0.9 * lim, "N"     # at the limit (within its bite-to-bite scatter)
        if hard:
            target = max(0.0, self._mix_target - RAMP_BACK * span)
            why = "at the limit" if rule == "limit" else f"{rule} {val:.0f} {unit}, hard from {ref:.0f}"
        else:
            soft = float(np.clip((ref - val) / ((1.0 - RAMP_LOW) * ref), 0.0, 1.0))
            target = min(float(span), self._mix_target + RAMP_STEP * soft * span)
            why = f"softness {soft:.2f}" + ("" if rule == "limit" else f" from {rule} {val:.0f} {unit} against {ref:.0f}")
        # every bite's reading in the events file (logging only): rule used, peak and depth, value read, verdict, target
        self.events.append((self._t_now, "reading",
                            f"{rule}: peak {f_peak:.1f} N at b {b_used:.2f}; read {val:.1f} {unit}; "
                            + ("hard" if hard else f"softness {soft:.2f}") + f"; target {target / span * 100:.0f} %"))
        if abs(target - self._mix_target) > 0.05:
            self.log_callback(f"   [pattern] hardness {h:.1f} N ({why}) -> target {target / span * 100:.0f} % along "
                              f"{' -> '.join(p.name for p in self.library)}")
        self._mix_target = target

    def _advance_mix(self, dtheta):
        n = len(self.library)
        if n > 1 and self.mix != self._mix_target:
            step = RAMP_RATE * (n - 1) * dtheta / (2 * np.pi)
            self.mix += float(np.clip(self._mix_target - self.mix, -step, step))
            self._set_shape()
            dominant = int(round(self.mix))
            if dominant != self._dominant:
                self._dominant = dominant
                name = self.library[dominant].name
                self.events.append((self._t_now, "mix", f"mostly {name}"))
                self.log_callback(f"   [pattern] now mostly {name} ({self.mix / (n - 1) * 100:.0f} % along the ramp)")
        self._mixlog.append(self.mix / (n - 1) if n > 1 else 0.0)

    def _extra_columns(self, n_rows):
        return [("Fx_tared_N", self._xlog[:n_rows]), ("Fy_tared_N", self._ylog[:n_rows]),
                ("pattern_mix", self._mixlog[:n_rows]),
                ("period_now_s", [v[0] for v in self._varlog[:n_rows]]),
                ("opening_now_mm", [v[1] for v in self._varlog[:n_rows]]),
                ("step_s", [v[0] for v in self._steplog[:n_rows]]),
                ("phase_speed_rad_s", [v[1] for v in self._steplog[:n_rows]])]

    def _save_run_plot(self, stem, rec):
        try:
            n = len(rec["t"])
            xl = self._xlog[:n]
            names = " -> ".join(p.name for p in self.library)
            path = cc.run_records.save_run_plot(
                stem,
                title=f"Coupled CPG ({names}) -- {self.max_cycles} cycles, limit {self.force_limit_n:.1f} N, "
                      f"reflex {self.reflex_gain:.2f} mm/s/N" + (f" | {self._rule_tag()}" if self._rule_tag() else "")
                      + f"\n{self._config_tag()}",
                t=rec["t"], F=rec["F"], retreat=rec["reflex"], z=rec["z"], z_plan=rec["z_plan"], x=rec["x"], y=rec["y"],
                force_limit_n=self.force_limit_n, z_start_mm=self.z_start_mm,
                retreat_label="reflex (top of bite lowered via mu)", z_label="target (learned depth, amplitude)",
                plan_label="plan (full bite depth)", contact_n=self.contact_n, z_min=Z_MIN,
                events=self.events, contact_label="touch: z phase slowed (reflex from 1.5 N)",
                Fx=xl if self.lateral_feedback else None, lat_contact_n=LAT_CONTACT_N,
                Fy=self._ylog[:n] if self.lateral_feedback else None,
                fb_threshold=(FB_CONTACT_N + FB_CROSSTALK * np.abs(np.asarray(rec["F"]))) if self.lateral_feedback else None,
                reflex_n=self.reflex_start_n,
                mix=self._mixlog[:n] if len(self.library) > 1 else None,
                mix_label=f"share of {self.library[-1].name}" if len(self.library) == 2
                          else f"position along {' -> '.join(p.name for p in self.library)}")
            self.log_callback(f"-- Run plot saved: {path} --")
        except Exception as exc:
            self.log_callback(f"   [plot] could not save run plot: {exc!r}")
