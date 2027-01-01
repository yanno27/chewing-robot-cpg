
"""Single-oscillator CPG chewing controller, and the base class of the coupled one (cpg_coupled.py), which inherits the
force sensing and tare, the approach, the run loop, the hard stop and the run records."""
import threading
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

import run_records    # shared plot/CSV format, so runs compare directly with force_control

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QPushButton, QSpinBox, QDoubleSpinBox, QLabel
)


Z0     = 335          # mm
Z_HOME = Z0 + 5       # = 340 mm
Z_MIN  = 325.0        # hard floor on every commanded z (bottom of safe travel)

# ── 1. CPG ────────────────────────────────────────────────────────────────
MU    = 1.0           # r settles at sqrt(MU)
ALPHA = 50.0          # how fast r is pulled back to sqrt(MU)
OSC_SUBSTEP_DT = 0.001  # integration step; the scheme diverges at dt >= 0.05

# Bite-to-bite learning of the bite depth (fraction of occ_depth_mm used, 0..1).
# After each bite the depth is corrected from that bite's peak force. Once two bites
# with contact exist, the correction uses the force-per-depth slope they show (the
# food's effective stiffness), so it needs no rate tuning per food; until then it
# takes a small proportional step. Simulated on the jaw model fitted to the robot
# runs: settles at the force limit within 4-6 bites for 2, 6 and 20 N/mm objects.
BITE_STEP_MAX    = 0.2    # largest change of bite depth per bite
BITE_MIN         = 0.05   # never stop biting entirely
BITE_SEARCH_STEP = 0.1    # a bite that touched nothing goes this much deeper next time
BITE_FIRST_GAIN  = 0.1    # proportional step used until a slope is known
SECANT_MAX_RATIO = 2.0    # a slope step is at most this x the proportional step: two
                          # bites at nearly the same depth give a noisy, too-flat slope

# ── 2. Reflex ─────────────────────────────────────────────────────────────
# Fast protection within a bite: from contact on, the jaw is lowered at
# reflex_gain * (F - CONTACT_N) (only the bottom jaw moves and the sensor is on the
# fixed top jaw, so lowering z relieves force in every phase). It reacts to contact,
# not to the limit -- the limit is the target of the CPG's learning. Starting at
# contact rather than at the limit cut the first bite on a stiff object from 10.4 to
# 8.5 N in simulation; the cost is ~1 mm of reflex on every bite, which the learning
# absorbs. No memory: it releases at REFLEX_RELEASE once force is under contact level.
CONTACT_N      = 1.5      # N: counts as contact (reflex start; learning's "touched" test).
                          # Must sit above the sensor noise -- the tare checks it.
REFLEX_RELEASE = 5.0      # 1/s
# Where the reflex starts, as a fraction of the force limit (never below CONTACT_N).
# 0 = from contact. Starting near the limit
# leaves the force below it to the memory, so the two don't compete: with the reflex
# from contact, the peak depends on how hard the reflex pushes back in that bite, and
# the memory learns from noisy, flattened force-per-depth estimates.
REFLEX_START_FRACTION = 0.0   # 0.8 tried in simulation: memory does the work, but peaks spread more and bite 1 is harder
LOG_MARGIN_N   = 1.0      # hysteresis on the reflex log line only

# ── 3. Output ─────────────────────────────────────────────────────────────
# The jaw reaches a commanded position ~0.23 s after it is sent (firmware P-only
# position loop + position filter + command steps; measured on the robot from force
# peaks lagging target peaks while the force data itself arrived in < 10 ms). Each
# command is therefore the CPG's position ACTUATOR_LAG_S ahead, by advancing its
# phase. Slightly under the measured value so it can't overshoot. 0 disables it.
ACTUATOR_LAG_S = 0.20

# Timing checks (diagnostics only, nothing is corrected): the CPG advances by dt per
# command, so a slow loop runs the chew in slow motion, and stale force data makes
# the reflex answer an old situation. Both happened when the serial link fell behind.
LATE_STEP_FACTOR = 2.0    # a command interval longer than this x dt counts as late
STALE_FORCE_S    = 0.1    # s without new force samples -> warning

# Tare: before the run the jaw goes TARE_MARGIN_MM below the start height (nothing can
# touch there), holds still, tares, then ramps into the cycle. It ends the run there too.
TARE_MARGIN_MM = 8.0      # mm below z_start (GUI)
TARE_SETTLE_S  = 1.0      # s: hold after the move, before the tare samples count
TARE_TIMEOUT_S = 3.0      # s: no tare by then -> warn and tare during the run
APPROACH_S     = 1.0      # s: smooth ramp from the tare pose to the first command


class CPGController(threading.Thread):
    """Chewing controller in three layers.

    1. CPG: a Hopf oscillator (r, theta) generates the rhythm; its state maps to
       the jaw position (gape in the open half, bite depth in the closing half,
       lateral sweep throughout). Force feedback adapts the bite depth from one
       bite to the next.
    2. Reflex: within a bite, force above contact level (CONTACT_N) lowers the
       jaw; released quickly once force drops. No memory.
    3. Output: the position sent is the CPG's position ACTUATOR_LAG_S ahead (to
       absorb the actuator lag), minus the reflex, never below Z_MIN.

    Force feedback is off until the sensor is tared (needs force_samples_callback).
    """

    def __init__(self, log_callback, stop_callback, send_command,
                 x_start_mm, y_start_mm, z_start_mm,
                 gape_mm, occ_depth_mm, lat_amp_mm,
                 period_s, duty_occlusal, amplitude_scale,
                 max_cycles, dt,
                 data_lock=None, force_samples_callback=None,
                 force_limit_n=5.0, tare_samples=10, reflex_gain=2.0, hard_stop_n=20.0,
                 tare_margin_mm=TARE_MARGIN_MM, position_callback=None):
        super().__init__(daemon=True)
        self.position_callback = position_callback   # () -> latest firmware position report, or None (jaw_code_v5)
        self._poslog = []                            # per command: that report, for the run records

        self.log_callback  = log_callback
        self.stop_callback = stop_callback
        self.send_command  = send_command

        self.x_start_mm = float(x_start_mm)
        self.y_start_mm = float(y_start_mm)
        self.z_start_mm = float(z_start_mm)

        self.gape_mm      = float(gape_mm)       # down travel in the open half
        self.occ_depth_mm = float(occ_depth_mm)  # up travel in the closing half
        self.lat_amp_mm   = float(lat_amp_mm)    # half-width of the side sweep

        self.period_s        = float(period_s)
        self.duty_occlusal   = float(duty_occlusal)    # fraction of the cycle spent closing
        self.amplitude_scale = float(amplitude_scale)
        self.max_cycles      = int(max_cycles)
        self.dt              = float(dt)               # seconds between commands
        self.step_s          = self.dt                 # controller time advanced by the current command (see _step_interval)

        # Two phase speeds (rad/s): this is how duty_occlusal is realised.
        self.omega_occlusal = np.pi / (self.duty_occlusal * self.period_s)
        self.omega_open     = np.pi / ((1.0 - self.duty_occlusal) * self.period_s)

        self._running           = True
        self._data_lock         = data_lock or threading.Lock()
        self.force_samples_callback = force_samples_callback   # seq -> samples received after it

        self.force_limit_n = float(force_limit_n)
        self.reflex_gain   = float(reflex_gain)       # mm/s of lowering, per N over the limit
        self.hard_stop_n   = float(hard_stop_n)       # safety: above this force the run ends, jaw opened

        # Sensing
        self._tare_needed    = int(tare_samples)
        self.z_tare_mm       = max(self.z_start_mm - float(tare_margin_mm), Z_MIN)   # tare / end pose
        self._tare_samples   = []
        self._tare           = np.zeros(3)
        self._tared          = False
        # Contact threshold: CONTACT_N, unless the limit is set at or below it.
        self.contact_n       = CONTACT_N if CONTACT_N < self.force_limit_n else 0.5 * self.force_limit_n
        self.reflex_start_n  = max(self.contact_n, REFLEX_START_FRACTION * self.force_limit_n)
        self.current_force_n = 0.0     # tared vertical force: what the control uses
        self.force_norm_n    = 0.0     # tared magnitude, all directions: for the hard stop
        self.current_fx_n    = 0.0     # tared sideways force (sensor x)
        self.current_fy_n    = 0.0     # tared front-back force (sensor y)
        self._last_seq       = None    # number of the last force sample used
        self._raw_samples    = []      # every sample used, for the run records
        self._t_last_force   = None    # monotonic time new samples last arrived
        self._stale_warned   = False
        self._force_meta     = {}      # last raw sample + timing, for diagnostics only

        # 1. CPG state. r starts small but not 0 (0 is a fixed point).
        self.r = 0.1
        self.theta = 0.0
        self._r_dot_prev = 0.0
        self._theta_dot_prev = 0.0
        self.bite_depth  = 1.0         # learned, see _learn_bite
        self._bite_peak  = 0.0         # peak force of the bite in progress
        self._last_bite  = None        # (bite_depth, peak force) of the previous bite
        self.bites_done  = 0
        self.events      = []          # (t, kind, label): state changes, marked on the run plot
        self._t_now      = 0.0         # CPG time of the current step, for self.events

        # 2. Reflex state
        self.z_reflex    = 0.0         # mm, >= 0, subtracted from z
        self._reflex_on  = False       # for the log line only

    def stop(self):
        self._running = False

    # ── Sensing ──────────────────────────────────────────────────────────
    def _read_force(self):
        """Update the force once per command, from every sample the firmware sent
        since the last command (~1 per ms), averaged -- a single sample is about
        twice as noisy. The control force is the tared vertical component: the
        bite pushes along z, and unlike the magnitude its noise averages to zero
        (the magnitude of three noisy axes reads ~1 N with nothing touching).
        The first tare_samples readings set the zero offset; their spread is
        logged against the contact threshold. Both assume nothing touches the
        sensor while taring."""
        if self.force_samples_callback is None:
            return
        try:
            samples = self.force_samples_callback(self._last_seq)
        except Exception:
            samples = None
        now = time.monotonic()
        if not samples:                # nothing new: keep the last value
            if (self._t_last_force is not None and not self._stale_warned
                    and now - self._t_last_force > STALE_FORCE_S):
                self._stale_warned = True
                self.log_callback(f"Warning: no new force data for {(now - self._t_last_force) * 1000:.0f} ms "
                                  f"-- the serial link is behind; force feedback is stale.")
            return
        if self._stale_warned:
            self.log_callback(f"   [force] data back after {(now - self._t_last_force) * 1000:.0f} ms")
            self._stale_warned = False
        self._t_last_force = now
        self._last_seq = samples[-1].get("seq")
        self._raw_samples.extend((s.get("time", ""), s["Fx"], s["Fy"], s["Fz"]) for s in samples)
        v = np.mean([[s["Fx"], s["Fy"], s["Fz"]] for s in samples], axis=0)
        self._force_meta = dict(samples[-1], t_used=time.monotonic(), n_avg=len(samples),
                                Fx=float(v[0]), Fy=float(v[1]), Fz=float(v[2]))
        if not self._tared:
            self._tare_samples.append(v)
            if len(self._tare_samples) >= self._tare_needed:
                arr = np.array(self._tare_samples)
                self._tare = arr.mean(axis=0)
                self._tared = True
                level = float(3.0 * arr[:, 2].std()) if len(arr) >= 3 else 0.0   # 3 std of Fz
                self.log_callback(
                    f"   [force] tare complete ({self._tare_needed} samples): "
                    f"Fx={self._tare[0]:.2f} Fy={self._tare[1]:.2f} Fz={self._tare[2]:.2f} N | "
                    f"noise level {level:.2f} N, contact threshold {self.contact_n:.2f} N"
                )
                if level >= self.contact_n:
                    self.log_callback(f"   [force] Warning: sensor noise ({level:.2f} N) reaches the contact "
                                      f"threshold ({self.contact_n:.2f} N) -- noise alone will trigger the reflex.")
            return
        d = v - self._tare
        self.current_force_n = float(d[2])
        self.current_fx_n    = float(d[0])
        self.current_fy_n    = float(d[1])
        self.force_norm_n    = float(np.linalg.norm(d))

    # ── 1. CPG ───────────────────────────────────────────────────────────
    def _phase_velocity(self, theta):
        return self.omega_open if np.sin(theta) > 0 else self.omega_occlusal

    def _shape_dz(self, r, theta, bite_depth=None):
        """Jaw height (mm, from z_start) produced by the CPG: gape in the open
        half (sin > 0, down), learned bite depth in the closing half (up)."""
        b = self.bite_depth if bite_depth is None else bite_depth
        s = np.sin(theta)
        if s > 0:
            return -self.gape_mm * self.amplitude_scale * r * s
        return -self.occ_depth_mm * self.amplitude_scale * b * r * s

    def _learn_bite(self, f_peak):
        """End of a closing half: correct the bite depth for the next bite."""
        b = self.bite_depth
        if f_peak < self.contact_n:
            db = BITE_SEARCH_STEP                       # touched nothing: go deeper
        else:
            db = -BITE_FIRST_GAIN * (f_peak - self.force_limit_n) / self.force_limit_n
            if self._last_bite is not None:
                b_prev, f_prev = self._last_bite
                if abs(b - b_prev) > 0.02 and f_prev >= self.contact_n:
                    slope = (f_peak - f_prev) / (b - b_prev)   # N per unit of bite depth
                    if slope > 1.0:                            # force must rise with depth
                        cap = SECANT_MAX_RATIO * abs(db)
                        db = float(np.clip(-(f_peak - self.force_limit_n) / slope, -cap, cap))
        self._last_bite = (b, f_peak)
        self.bite_depth = float(np.clip(b + np.clip(db, -BITE_STEP_MAX, BITE_STEP_MAX), BITE_MIN, 1.0))
        self.bites_done += 1
        self.events.append((self._t_now, "bite", f"b {b:.2f}\u2192{self.bite_depth:.2f}"))
        self.log_callback(f"   [bite {self.bites_done}] peak {f_peak:.1f} N -> bite depth "
                          f"{b:.2f} -> {self.bite_depth:.2f}")

    def _step_interval(self, measured_s):
        """Controller time advanced by this command: the nominal dt. A subclass may return the time
        measured since the last command instead (measured_s; None on the first command)."""
        return self.dt

    def _cpg_step(self):
        """Advance everything by one command interval (dt)."""
        self._read_force()
        F = self.current_force_n if self._tared else 0.0

        # 2. Reflex (one update per command)
        trigger = self.reflex_start_n - LOG_MARGIN_N if self._reflex_on else self.reflex_start_n
        on = self._tared and F > trigger
        if on != self._reflex_on:
            self._reflex_on = on
            self.log_callback(f"   [reflex] {F:.2f} N {'>' if on else '<='} {trigger:.1f} N -- "
                              f"{'lowering jaw' if on else 'releasing'}")
        if F > self.reflex_start_n:
            room = max(0.0, self.z_start_mm + self._shape_dz(self.r, self.theta) - Z_MIN)
            self.z_reflex = min(room, self.z_reflex + self.reflex_gain * (F - self.reflex_start_n) * self.dt)
        else:
            self.z_reflex *= np.exp(-REFLEX_RELEASE * self.dt)

        # 1. CPG: Hopf oscillator, sub-stepped for stability. Update rule from the
        # CPG-RL reference: x += (x_dot_prev + x_dot) * step / 2.
        n_sub  = max(1, int(round(self.dt / OSC_SUBSTEP_DT)))
        sub_dt = self.dt / n_sub
        r, theta = self.r, self.theta
        r_dot_prev, theta_dot_prev = self._r_dot_prev, self._theta_dot_prev
        was_closing = np.sin(theta) < 0
        for _ in range(n_sub):
            r_dot = ALPHA * (MU - r ** 2) * r
            theta_dot = self._phase_velocity(theta)
            r = r + (r_dot_prev + r_dot) * sub_dt / 2
            theta = (theta + (theta_dot_prev + theta_dot) * sub_dt / 2) % (2 * np.pi)
            r_dot_prev, theta_dot_prev = r_dot, theta_dot
        self.r, self.theta = r, theta
        self._r_dot_prev, self._theta_dot_prev = r_dot_prev, theta_dot_prev

        # Bite bookkeeping: peak force over the closing half, learn when it ends.
        # The depth only changes at sin(theta) = 0, where it has no effect on z,
        # so the trajectory never jumps.
        if was_closing:
            self._bite_peak = max(self._bite_peak, F)
            if np.sin(theta) >= 0:
                if self._tared:
                    self._learn_bite(self._bite_peak)
                self._bite_peak = 0.0
        return self.r, self.theta

    # ── 3. Output ────────────────────────────────────────────────────────
    def _dy(self, r, theta, sent=False):
        """Front-back excursion from y_start (mm); 0 here, the coupled controller drives y."""
        return 0.0

    def _plan_dz(self, r, theta):
        return self._shape_dz(r, theta, bite_depth=1.0)

    def _jaw_excursion(self, r, theta):
        """(dx, dz) in mm from the start pose: where the jaw should be now."""
        dz = max(self._shape_dz(r, theta) - self.z_reflex, Z_MIN - self.z_start_mm)
        dx = -self.lat_amp_mm * self.amplitude_scale * r * np.cos(theta)
        return dx, dz

    def _command_excursion(self, r, theta):
        """(dx, dz) to send: the CPG ACTUATOR_LAG_S ahead, so the lagging jaw
        arrives at today's target on time (phase advanced with the same
        two-speed rule as the oscillator)."""
        th, left = theta, max(0.0, ACTUATOR_LAG_S)
        while left > 1e-9:
            h = min(0.005, left)
            th = (th + self._phase_velocity(th) * h) % (2 * np.pi)
            left -= h
        return self._jaw_excursion(r, th)

    # ── Tare and approach ────────────────────────────────────────────────
    def _tare_and_approach(self):
        """Tare with the jaw still, below the start height, then ramp to the first
        command so the cycle starts without a jump. False if stopped meanwhile."""
        x0, y0, zt = self.x_start_mm, self.y_start_mm, self.z_tare_mm
        self.log_callback(f"   [tare] moving to the tare pose z={zt:.1f} mm ({self.z_start_mm - zt:.1f} mm below start)")
        self.send_command(f"set position:{x0:.1f},{y0:.1f},{zt:.1f}")
        time.sleep(getattr(self, "tare_settle_s", TARE_SETTLE_S))   # a subclass whose tare pose is far away waits longer
        if self.force_samples_callback is not None:
            try:                                          # drop the samples taken while moving
                old = self.force_samples_callback(self._last_seq)
            except Exception:
                old = None
            if old:
                self._last_seq = old[-1].get("seq")
            deadline = time.monotonic() + TARE_TIMEOUT_S
            while self._running and not self._tared and time.monotonic() < deadline:
                time.sleep(self.dt)
                self._read_force()
            if not self._tared:
                self.log_callback(f"Warning: no tare after {TARE_TIMEOUT_S:.0f} s at the tare pose -- "
                                  f"it will finish during the run, with the jaw moving.")
        if not self._running:
            return False
        # ramp to where the first command will be (the cycle, ACTUATOR_LAG_S ahead)
        r0 = getattr(self, "r_z", self.r)
        dx, dz = self._command_excursion(r0, self.theta)
        x1, y1, z1 = x0 + dx, y0 + self._dy(r0, self.theta, sent=True), self.z_start_mm + dz
        n = max(1, int(round(APPROACH_S / self.dt)))
        v_mean = getattr(self, "approach_speed_mm_s", None)   # set by a subclass whose tare pose is far below the cycle:
        if v_mean:                                            # the ramp then lasts long enough for this mean speed
            n = max(n, int(np.ceil(abs(z1 - zt) / v_mean / self.dt)))
        for i in range(1, n + 1):
            if not self._running:
                return False
            s = 0.5 - 0.5 * np.cos(np.pi * i / n)           # smooth start and end
            self.send_command(f"set position:{x0 + s * (x1 - x0):.1f},{y0 + s * (y1 - y0):.1f},{zt + s * (z1 - zt):.1f}")
            self._read_force()
            if self._tared and self.force_norm_n > self.hard_stop_n:
                self.send_command(f"set position:{x0:.1f},{y0:.1f},{zt:.1f}")
                self.log_callback(f"Error: HARD STOP during the approach -- |F| {self.force_norm_n:.1f} N. "
                                  f"Back at the tare pose; run not started.")
                return False
            time.sleep(self.dt)
        return True

    # ── Main loop ────────────────────────────────────────────────────────
    def run(self):
        self.log_callback("-- CPG controller started --")
        self.log_callback(
            f"   Start: x={self.x_start_mm:.1f} y={self.y_start_mm:.1f} z={self.z_start_mm:.1f} mm  |  "
            f"period={self.period_s:.2f}s duty={self.duty_occlusal:.2f}  |  "
            f"gape={self.gape_mm:.1f} depth={self.occ_depth_mm:.1f} lat={self.lat_amp_mm:.1f} mm x{self.amplitude_scale:.2f}  |  "
            f"cycles={self.max_cycles} dt={self.dt * 1000:.0f}ms  |  "
            f"limit={self.force_limit_n:.1f}N reflex={self.reflex_gain:.1f}mm/s/N from {self.reflex_start_n:.1f}N hard stop={self.hard_stop_n:.1f}N"
        )
        cycles_done = 0
        try:
            if not self._tare_and_approach():
                return

            log_interval = max(1, int(round(0.2 / self.dt)))
            total_steps  = int((self.max_cycles + 2) * self.period_s * getattr(self, "period_spare", 1.0) / self.dt)  # +2 spare; wraps are the real stop
            last_theta   = self.theta
            rec = {k: [] for k in ("t", "t_wall", "F", "F_norm", "reflex", "bite", "x", "y", "z", "z_plan", "x_sent", "y_sent", "z_sent")}
            diag = []
            hard_stopped = False
            t0 = t_prev = time.monotonic()
            late, longest = 0, 0.0

            t_cpg = 0.0                     # controller time: k * dt, unless _step_interval follows the real clock
            for k in range(total_steps):
                self._t_now = t_cpg
                if not self._running:
                    break
                t_now = time.monotonic()
                step = t_now - t_prev
                t_prev = t_now
                longest = max(longest, step)
                if k > 0 and step > LATE_STEP_FACTOR * self.dt:
                    late += 1
                    if late <= 3:
                        self.log_callback(f"Warning: command interval {step * 1000:.0f} ms (dt {self.dt * 1000:.0f} ms) "
                                          f"at t={t_cpg:.2f}s -- the controller loop is running late.")

                self.step_s = self._step_interval(step if k > 0 else None)
                r, theta = self._cpg_step()
                # Safety, outside the control: force above hard_stop_n ends the run at once
                # with the jaw opened (the open-phase extreme), not sent back to start --
                # z_start can still be in contact if the food is thick. Uses the force
                # magnitude, so a large sideways force stops the run too.
                if self._tared and self.force_norm_n > self.hard_stop_n:
                    z_open = max(self.z_start_mm - self.gape_mm * self.amplitude_scale, Z_MIN)
                    self.send_command(f"set position:{self.x_start_mm:.1f},{self.y_start_mm:.1f},{z_open:.1f}")
                    hard_stopped = True
                    self.events.append((self._t_now, "stop", "hard stop"))
                    self.log_callback(f"Error: HARD STOP -- |F| {self.force_norm_n:.1f} N > {self.hard_stop_n:.1f} N "
                                      f"at t={t_cpg:.2f}s. Jaw opened to z={z_open:.1f} mm; run ended.")
                    break
                if theta < last_theta:          # wrapped past 2*pi -> one chew done
                    cycles_done += 1
                last_theta = theta

                dx, dz = self._jaw_excursion(r, theta)       # where the jaw should be now
                x, y, z = self.x_start_mm + dx, self.y_start_mm + self._dy(r, theta), self.z_start_mm + dz
                sdx, sdz = self._command_excursion(r, theta)  # what is sent
                x_sent, z_sent = self.x_start_mm + sdx, self.z_start_mm + sdz
                y_sent = self.y_start_mm + self._dy(r, theta, sent=True)
                self.send_command(f"set position:{x_sent:.1f},{y_sent:.1f},{z_sent:.1f}")
                self._last_cmd = (x_sent, y_sent, z_sent)
                try:
                    self._poslog.append(self.position_callback() if self.position_callback else None)
                except Exception:
                    self._poslog.append(None)

                rec["t"].append(t_cpg);              rec["F"].append(self.current_force_n)
                rec["t_wall"].append(t_now - t0)
                rec["F_norm"].append(self.force_norm_n)
                rec["reflex"].append(self.z_reflex); rec["bite"].append(self.bite_depth)
                rec["x"].append(x);                  rec["z"].append(z)
                rec["y"].append(y);                  rec["y_sent"].append(y_sent)
                rec["z_plan"].append(self.z_start_mm + self._plan_dz(r, theta))
                rec["x_sent"].append(x_sent);        rec["z_sent"].append(z_sent)
                m = self._force_meta
                t_rx, rate = m.get("t_rx", 0.0), m.get("byte_rate", 0.0)
                diag.append(dict(
                    Fx=m.get("Fx", ""), Fy=m.get("Fy", ""), Fz=m.get("Fz", ""), n_avg=m.get("n_avg", ""),
                    fw_time_ms=m.get("time", ""), fw_dt_ms=m.get("fw_dt", ""),
                    queue_ms=(m["t_handled"] - t_rx) * 1000 if t_rx else "",
                    age_at_use_ms=(m["t_used"] - t_rx) * 1000 if t_rx else "",
                    backlog_bytes=m.get("backlog", ""),
                    buffer_ms=(m["backlog"] / rate) * 1000 if t_rx and rate else "",
                ))

                if k % log_interval == 0:
                    phase = "open" if np.sin(theta) > 0 else "closing"
                    self.log_callback(
                        f"t={t_cpg:6.2f}s | cycle {min(cycles_done + 1, self.max_cycles)}/{self.max_cycles} | "
                        f"{phase:7s} | theta={np.degrees(theta):5.0f} deg | "
                        f"F={self.current_force_n:5.2f}N bite={self.bite_depth:.2f} reflex={self.z_reflex:4.1f}mm | "
                        f"x={x:6.1f} z={z:7.1f} mm"
                    )

                if cycles_done >= self.max_cycles:
                    break
                if getattr(self, "_pause_request", False):    # a subclass asked to stop here (cpg_coupled: pause_every)
                    self._pause_request = False
                    self._pause_now()
                    t_prev = time.monotonic()                  # the pause is not a step of the controller
                    if not self._running:
                        break
                t_cpg += self.step_s
                time.sleep(self.dt)

            if rec["t"]:
                ratio = rec["t_wall"][-1] / max(rec["t"][-1], 1e-9)
                self.log_callback(
                    f"   [timing] {len(rec['t'])} commands: {rec['t_wall'][-1]:.1f} s real for {rec['t'][-1]:.1f} s "
                    f"of CPG time (x{ratio:.2f}) | late (>{LATE_STEP_FACTOR:.0f}x dt): {late} | "
                    f"longest interval {longest * 1000:.0f} ms"
                    + (f" | of the real time, {self._paused_total:.0f} s paused" if getattr(self, "_paused_total", 0) > 0 else ""))

            # Move first, save after: saving the plot takes ~1 s.
            if hard_stopped:
                self.log_callback("-- Hard stop: jaw left open, not returned to start --")
            else:
                self.log_callback(f"-- Returning to the tare pose (z={self.z_tare_mm:.1f} mm) --")
                self.send_command(f"set position:{self.x_start_mm:.1f},{self.y_start_mm:.1f},{self.z_tare_mm:.1f}")

            if len(rec["t"]) > 1:
                stem = run_records.new_stem(getattr(self, "RECORD_PREFIX", "cpg_force_run"))
                tag = getattr(self, "run_tag", "")       # optional name from the GUI, e.g. _crispsV1
                if tag:
                    stem += "_" + tag
                self._save_run_plot(stem, rec)
                self._save_run_csv(stem, rec, diag)

            self.log_callback(f"-- CPG controller finished ({cycles_done} cycles{', HARD STOP' if hard_stopped else ''}) --")
        except Exception as exc:  # e.g. serial write failing -- log it, don't leave the GUI button stuck
            self.log_callback(f"Error: CPG controller aborted: {exc!r}")
        finally:
            self.stop_callback()

    # ── Run records ──────────────────────────────────────────────────────
    def _save_run_plot(self, stem, rec):
        """Force, reflex, jaw height (target vs the full-depth plan, so the learned
        bite depth is visible), and the frontal view -- see run_records."""
        try:
            path = run_records.save_run_plot(
                stem,
                title=f"CPG run -- {self.max_cycles} cycles, limit {self.force_limit_n:.1f} N, "
                      f"reflex {self.reflex_gain:.1f} mm/s/N -- force = vertical (Fz), averaged per command",
                t=rec["t"], F=rec["F"], retreat=rec["reflex"], z=rec["z"], z_plan=rec["z_plan"], x=rec["x"],
                force_limit_n=self.force_limit_n, z_start_mm=self.z_start_mm,
                retreat_label="reflex (jaw lowered)", z_label="target (learned depth + reflex)",
                plan_label="plan (full bite depth)", contact_n=self.reflex_start_n, z_min=Z_MIN,
                events=self.events, contact_label="force > contact: reflex on")
            self.log_callback(f"-- Run plot saved: {path} --")
        except Exception as exc:
            # Never let plotting take the hardware run down with it.
            self.log_callback(f"   [plot] could not save run plot: {exc!r}")

    def _extra_columns(self, n_rows):
        """Controller-specific CSV columns, (name, values) with n_rows values."""
        return []

    def _position_columns(self, n_rows):
        """Measured position at each command, from the firmware's position report (jaw_code_v5 with
        "report" on): the jaw pose fitted to the six measured actuator lengths (translations only), the
        fit's residual, the lengths, the PWM values and the report's firmware time. No columns without it."""
        log = (self._poslog + [None] * n_rows)[:n_rows]
        if not any(p is not None for p in log):
            return []
        import platform_kinematics as pk
        L = np.array([p["L"] if p else [np.nan] * 6 for p in log], float)
        U = [p["U"] if p else [""] * 6 for p in log]
        poses, res = pk.forward_series(L)
        blank = lambda a: ["" if not np.isfinite(v) else float(v) for v in a]
        cols = [("x_meas_mm", blank(poses[:, 0])), ("y_meas_mm", blank(poses[:, 1])), ("z_meas_mm", blank(poses[:, 2])),
                ("pose_fit_rms_mm", blank(res)), ("pos_fw_time_ms", [p["time"] if p else "" for p in log])]
        cols += [(f"L{i + 1}_meas_mm", blank(L[:, i])) for i in range(6)]
        cols += [(f"pwm{i + 1}", [u[i] for u in U]) for i in range(6)]
        return cols

    def _save_run_csv(self, stem, rec, diag):
        """Per-step data next to the plot, plus a one-line delay budget for the
        force signal (firmware averaging, serial buffer, Qt queue, sample age).
        Timing columns are blank when the force doesn't come from the GUI."""
        try:
            names = [("t_s", "t"), ("t_wall_s", "t_wall"), ("F_N", "F"), ("F_norm_N", "F_norm"), ("reflex_mm", "reflex"), ("bite_depth", "bite"),
                     ("x_mm", "x"), ("y_mm", "y"), ("z_mm", "z"), ("z_plan_mm", "z_plan"),
                     ("x_sent_mm", "x_sent"), ("y_sent_mm", "y_sent"), ("z_sent_mm", "z_sent")]
            dcols = ["Fx", "Fy", "Fz", "n_avg", "fw_time_ms", "fw_dt_ms", "buffer_ms", "queue_ms",
                     "age_at_use_ms", "backlog_bytes"]
            columns = ([(n, rec[k]) for n, k in names] + self._extra_columns(len(rec["t"]))
                       + self._position_columns(len(rec["t"])) + [(c, [d[c] for d in diag]) for c in dcols])
            path = run_records.save_run_csv(stem, columns)
            self.log_callback(f"-- Run data saved: {path} --")
            if any(n == "z_meas_mm" for n, _ in columns):      # measured position: a comparison plot next to the run plot
                try:
                    res = run_records.save_position_plot_from_csv(path)
                    if res:
                        self.log_callback(f"-- Position plot saved: {res[0]} (measured height {res[1]:+.2f} s behind the target) --")
                except Exception as exc:
                    self.log_callback(f"   [plot] could not save the position plot: {exc!r}")
            if self.events:
                ev = list(zip(*self.events))
                run_records.save_run_csv(stem + "_events", [("t_s", list(ev[0])), ("kind", list(ev[1])),
                                                            ("label", list(ev[2]))])
            if self._raw_samples:      # every firmware sample (~1 kHz), untared
                raw = list(zip(*self._raw_samples))
                path = run_records.save_run_csv(stem + "_raw", [("fw_time_ms", raw[0]), ("Fx", raw[1]),
                                                                ("Fy", raw[2]), ("Fz", raw[3])])
                self.log_callback(f"-- Raw force samples saved: {path} --")

            def med(key):
                vals = [d[key] for d in diag if isinstance(d[key], (int, float))]
                return float(np.median(vals)) if vals else None
            fw_dt, buf, q, age = med("fw_dt_ms"), med("buffer_ms"), med("queue_ms"), med("age_at_use_ms")
            if age is not None:
                fw_avg = 10 * fw_dt / 2 if fw_dt else 0.0      # half of the firmware's 10-sample window
                self.log_callback(
                    f"   [latency] firmware averaging ~{fw_avg:.0f} ms | serial buffer ~{buf or 0:.0f} ms | "
                    f"Qt queue ~{q or 0:.0f} ms | sample age at use ~{age:.0f} ms (medians)"
                )
        except Exception as exc:
            self.log_callback(f"   [csv] could not save run data: {exc!r}")


# ── Preview (no hardware) ─────────────────────────────────────────────────
def simulate_cycle_trace(gape_mm=8.0, occ_depth_mm=2.0, lat_amp_mm=4.5,
                         amplitude_scale=1.0, period_s=0.75, duty_occlusal=0.6,
                         n_cycles=4, dt=0.005):
    """Run the same _cpg_step / _jaw_excursion with no-op callbacks.
    Returns (dx, dz, theta) arrays relative to the start pose."""
    ctrl = CPGController(
        log_callback=lambda *_: None, stop_callback=lambda *_: None, send_command=lambda *_: None,
        x_start_mm=0, y_start_mm=0, z_start_mm=Z_HOME,
        gape_mm=gape_mm, occ_depth_mm=occ_depth_mm, lat_amp_mm=lat_amp_mm,
        period_s=period_s, duty_occlusal=duty_occlusal, amplitude_scale=amplitude_scale,
        max_cycles=n_cycles, dt=dt,
    )
    steps = int(n_cycles * period_s / dt) + 1
    xs, zs, thetas = np.zeros(steps), np.zeros(steps), np.zeros(steps)
    for k in range(steps):
        r, theta = ctrl._cpg_step()
        xs[k], zs[k] = ctrl._jaw_excursion(r, theta)
        thetas[k] = theta
    return xs, zs, thetas


def plot_frontal_plane(gape_mm=8.0, occ_depth_mm=2.0, lat_amp_mm=4.5,
                       amplitude_scale=1.0, period_s=0.75, duty_occlusal=0.6,
                       n_cycles=4, dt=0.005):
    """x (lateral) vs z (down = open) of the commanded loop. Grey = the
    first cycles while r converges, teal = the last full cycle."""
    xs, zs, _ = simulate_cycle_trace(gape_mm, occ_depth_mm, lat_amp_mm,
                                     amplitude_scale, period_s, duty_occlusal, n_cycles, dt)
    n = int(period_s / dt)
    fig, ax = plt.subplots(figsize=(4.3, 4.8))
    ax.plot(xs, zs, color="#B8C4BF", lw=1.0, alpha=0.7, label="settling (first cycles)")
    ax.plot(xs[-n:], zs[-n:], color="#0F6E63", lw=2.2, label="steady-state loop")
    ax.axhline(0, color="#BC5227", lw=1.0, ls="--", alpha=0.8, label="z_start")
    ax.axvline(0, color="#BC5227", lw=0.6, ls=":", alpha=0.5)
    ax.set_xlabel("x -- lateral (mm)")
    ax.set_ylabel("z rel. to z_start (mm)\n− = open (down), + = bite (up)")
    ax.set_title(f"gape={gape_mm:.1f} depth={occ_depth_mm:.1f} lat={lat_amp_mm:.1f} mm (x{amplitude_scale:.2f})", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig, ax


# ── Parameters dialog ─────────────────────────────────────────────────────
class CPGParamsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("CPG Controller Parameters")
        self.setModal(True)

        layout = QVBoxLayout()
        form   = QFormLayout()

        def dspin(lo, hi, val, dec=2, suffix=""):
            w = QDoubleSpinBox()
            w.setRange(lo, hi)
            w.setValue(val)
            w.setDecimals(dec)
            if suffix:
                w.setSuffix(f" {suffix}")
            return w

        self.spin_x = dspin(-20.0, 20.0, 0.0, dec=1, suffix="mm")
        self.spin_y = dspin(-20.0, 20.0, 0.0, dec=1, suffix="mm")
        self.spin_z = dspin(325.0, 400.0, Z_HOME, dec=1, suffix="mm")

        self.spin_gape      = dspin(0.5, 15.0, 8.0, dec=1, suffix="mm")
        self.spin_occ_depth = dspin(0.5, 10.0, 2.0, dec=1, suffix="mm")
        self.spin_lat       = dspin(0.0, 15.0, 4.5, dec=1, suffix="mm")

        self.spin_period = dspin(0.3, 10.0, 3.0, dec=2, suffix="s")
        self.spin_duty   = dspin(0.3, 0.8, 0.60, dec=2, suffix="(occlusal fraction)")

        self.spin_amp_scale = dspin(0.05, 1.0, 0.30, dec=2, suffix="x")
        self.spin_dt        = dspin(0.02, 0.2, 0.02, dec=3, suffix="s")

        self.spin_max_cycles = QSpinBox()
        self.spin_max_cycles.setRange(1, 200)
        self.spin_max_cycles.setValue(5)
        self.spin_max_cycles.setSuffix(" cycles")

        self.spin_force_limit = dspin(0.1, 200.0, 5.0, dec=1, suffix="N")
        self.spin_reflex_gain = dspin(0.0, 50.0, 2.0, dec=2, suffix="mm/s per N")
        self.spin_hard_stop   = dspin(1.0, 200.0, 20.0, dec=1, suffix="N")
        self.spin_tare_samples = QSpinBox()
        self.spin_tare_samples.setRange(1, 200)
        self.spin_tare_samples.setValue(10)
        self.spin_tare_samples.setSuffix(" commands")

        form.addRow("Start X:", self.spin_x)
        form.addRow("Start Y:", self.spin_y)
        form.addRow("Start Z:", self.spin_z)
        form.addRow("Gape (open, down):",   self.spin_gape)
        form.addRow("Bite depth (up):",     self.spin_occ_depth)
        form.addRow("Lateral amplitude:",   self.spin_lat)
        form.addRow("Period:",              self.spin_period)
        form.addRow("Occlusal duty:",       self.spin_duty)
        form.addRow("Amplitude scale:",     self.spin_amp_scale)
        form.addRow("Time step dt:",        self.spin_dt)
        form.addRow("Max cycles:",          self.spin_max_cycles)
        form.addRow("Force limit (force_limit_n):", self.spin_force_limit)
        form.addRow("Reflex gain (reflex_gain):",   self.spin_reflex_gain)
        form.addRow("Hard stop (hard_stop_n):",     self.spin_hard_stop)
        form.addRow("Tare samples:",                self.spin_tare_samples)
        layout.addLayout(form)

        note = QLabel(
            "<i>The CPG adapts its bite depth from one bite to the next so the peak "
            "force settles at the limit (usually within 4-6 bites). Within a bite, "
            "a reflex lowers the jaw from contact on (1.5 N, vertical force) and releases it once "
            "force drops. Force feedback starts after taring: keep the sensor "
            "untouched for the first few commands.<br>"
            "Use a start pose and amplitude you know are feasible.<br>"
            "Hard stop: above that force the run ends and the jaw is opened.<br>"
            "Otherwise auto-returns to the start position when stopped or finished.</i>"
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        preview_btn = QPushButton("Preview shape (no hardware)")
        preview_btn.clicked.connect(self._show_preview)
        layout.addWidget(preview_btn)

        btn_row    = QHBoxLayout()
        ok_btn     = QPushButton("Start Controller")
        cancel_btn = QPushButton("Cancel")
        ok_btn.clicked.connect(self.accept)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(ok_btn)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)

        self.setLayout(layout)
        self.resize(self.sizeHint())
        self._preview_win = None  # keep a reference so it isn't garbage-collected

    def _show_preview(self):
        p = self.get_params()
        fig, _ = plot_frontal_plane(
            gape_mm=p["gape_mm"], occ_depth_mm=p["occ_depth_mm"], lat_amp_mm=p["lat_amp_mm"],
            amplitude_scale=p["amplitude_scale"], period_s=p["period_s"], duty_occlusal=p["duty_occlusal"],
        )
        win = QDialog(self)
        win.setWindowTitle("Frontal-plane preview -- x (lateral) vs z (down = open)")
        win_layout = QVBoxLayout()
        win_layout.addWidget(FigureCanvas(fig))
        win.setLayout(win_layout)
        win.resize(440, 500)
        self._preview_win = win
        win.exec()
        plt.close(fig)

    def get_params(self):
        return dict(
            x_start_mm      = self.spin_x.value(),
            y_start_mm      = self.spin_y.value(),
            z_start_mm      = self.spin_z.value(),
            gape_mm         = self.spin_gape.value(),
            occ_depth_mm    = self.spin_occ_depth.value(),
            lat_amp_mm      = self.spin_lat.value(),
            period_s        = self.spin_period.value(),
            duty_occlusal   = self.spin_duty.value(),
            amplitude_scale = self.spin_amp_scale.value(),
            dt              = self.spin_dt.value(),
            max_cycles      = self.spin_max_cycles.value(),
            force_limit_n   = self.spin_force_limit.value(),
            reflex_gain     = self.spin_reflex_gain.value(),
            hard_stop_n     = self.spin_hard_stop.value(),
            tare_samples    = self.spin_tare_samples.value(),
        )
