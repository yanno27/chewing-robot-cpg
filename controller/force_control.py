"""Force-limited open-loop wave (sine, trapezoid or square): the jaw backs off while the force is over the limit."""
import threading
import time
import numpy as np

import run_records    # same plot/CSV format as cpg_control, for side-by-side comparison

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QPushButton, QSpinBox, QDoubleSpinBox, QLabel, QComboBox
)

Z0     = 335  # mm
Z_HOME = Z0 + 5   # = 340 mm


class ForceController(threading.Thread):

    def __init__(self, log_callback, stop_callback, send_command,
                 x_start_mm, y_start_mm, z_start_mm,
                 amplitude, period, force_limit, backoff_step,
                 dt, max_cycles, waveform="sine", grind_amplitude=0.0, grind_period=0.5,
                 data_lock=None, raw_force_callback=None):

        super().__init__(daemon=True)
        self.log_callback       = log_callback
        self.stop_callback      = stop_callback
        self.send_command       = send_command
        self.x_start_mm         = x_start_mm
        self.y_start_mm         = y_start_mm
        self.z_start_mm         = z_start_mm
        self.amplitude          = amplitude
        self.period             = period
        self.force_limit        = force_limit
        self.backoff_step       = backoff_step
        self.grind_amplitude    = grind_amplitude
        self.grind_period       = grind_period
        self.dt                 = dt
        self.max_cycles         = max_cycles
        self.waveform           = waveform
        self._running           = True
        self.raw_force_callback = raw_force_callback
        self._data_lock         = data_lock or threading.Lock()
        self._tare_fx           = 0.0
        self._tare_fy           = 0.0
        self._tare_fz           = 0.0

    def stop(self):
        self._running = False

    def _get_force(self):
        if self.raw_force_callback is None:
            return 0.0
        try:
            d = self.raw_force_callback()
            if d is None:
                return 0.0
            fx = d["Fx"] - self._tare_fx
            fy = d["Fy"] - self._tare_fy
            fz = d["Fz"] - self._tare_fz
            return (fx**2 + fy**2 + fz**2) ** 0.5
        except Exception:
            return 0.0

    def _square_wave_z(self, t):
        phase = (t % self.period) / self.period
        if phase < 0.5:
            return self.z_start_mm + self.amplitude
        else:
            return self.z_start_mm

    def _sine_wave_z(self, t):
        return self.z_start_mm + self.amplitude * 0.5 * (1 - np.cos(2 * np.pi * t / self.period))

    def _trapezoid_wave_z(self, t):
        phase = (t % self.period) / self.period
        ramp  = 0.2
        if phase < ramp:
            return self.z_start_mm + self.amplitude * (phase / ramp)
        elif phase < 0.5:
            return self.z_start_mm + self.amplitude
        elif phase < 0.5 + ramp:
            return self.z_start_mm + self.amplitude * (1 - (phase - 0.5) / ramp)
        else:
            return self.z_start_mm

    def _waveform_z(self, t):
        """The z the waveform asks for at t, i.e. where the jaw would be with no force."""
        if self.waveform == "sine":
            return self._sine_wave_z(t)
        if self.waveform == "trapezoid":
            return self._trapezoid_wave_z(t)
        return self._square_wave_z(t)

    def _save_run_records(self, rec):
        """Same plot and CSV format as the CPG controller (see run_records). 'Retreat'
        is how far the sent z sits below the waveform: the backoff, then the hold,
        then the jump back onto the waveform."""
        try:
            stem = run_records.new_stem("forcectrl_run")
            retreat = [p - z for p, z in zip(rec["z_plan"], rec["z"])]
            path = run_records.save_run_plot(
                stem,
                title=f"Force control run -- {self.waveform}, {self.max_cycles} cycles, "
                      f"limit {self.force_limit:.1f} N, backoff {self.backoff_step:.2f} mm/step",
                t=rec["t"], F=rec["F"], retreat=retreat, z=rec["z"], z_plan=rec["z_plan"], x=rec["x"],
                force_limit_n=self.force_limit, z_start_mm=self.z_start_mm,
                retreat_label="below the waveform (waveform - sent)", z_label="sent z",
                plan_label="waveform (no force)")
            self.log_callback(f"-- Run plot saved: {path} --")
            path = run_records.save_run_csv(stem, [
                ("t_s", rec["t"]), ("F_N", rec["F"]), ("retreat_mm", retreat), ("state", rec["state"]),
                ("x_mm", rec["x"]), ("z_mm", rec["z"]), ("z_plan_mm", rec["z_plan"])])
            self.log_callback(f"-- Run data saved: {path} --")
        except Exception as exc:
            self.log_callback(f"   [plot] could not save run records: {exc!r}")

    def _do_tare(self, samples=20, interval=0.05):
        """Sample raw force, compute per-axis offsets, store on self."""
        self.log_callback("   Taring force sensor...")
        time.sleep(0.5)  # wait for data to stream after entering admittance state
        fx_samples, fy_samples, fz_samples = [], [], []
        for _ in range(samples):
            d = self.raw_force_callback()
            if d is not None:
                fx_samples.append(d["Fx"])
                fy_samples.append(d["Fy"])
                fz_samples.append(d["Fz"])
            time.sleep(interval)
        if fx_samples:
            self._tare_fx = float(np.mean(fx_samples))
            self._tare_fy = float(np.mean(fy_samples))
            self._tare_fz = float(np.mean(fz_samples))
            self.log_callback(
                f"   Tare complete — "
                f"Fx={self._tare_fx:.3f} N  "
                f"Fy={self._tare_fy:.3f} N  "
                f"Fz={self._tare_fz:.3f} N"
            )
        else:
            self.log_callback("   Warning: No force data for tare — offsets unchanged.")

    def run(self):
        self.log_callback("-- Force controller started --")
        self.log_callback(
            f"   Start position: x={self.x_start_mm:.1f} y={self.y_start_mm:.1f} z={self.z_start_mm:.1f} mm"
        )
        self.log_callback(
            f"   Waveform: {self.waveform}  amplitude={self.amplitude:.1f} mm  "
            f"period={self.period:.1f} s  cycles={self.max_cycles}"
        )
        self.log_callback(
            f"   Force limit={self.force_limit:.1f} N  backoff step={self.backoff_step:.2f} mm/step"
        )
        self.log_callback("-" * 52)

        # Auto-tare before moving
        if self.raw_force_callback is not None:
            self._do_tare()

        # Move to start position
        self.send_command(
            f"set position:{self.x_start_mm:.1f},{self.y_start_mm:.1f},{self.z_start_mm:.1f}"
        )
        time.sleep(1.0)

        log_interval = max(1, int(0.2 / self.dt))
        total_steps  = int(self.max_cycles * self.period / self.dt)
        backing_off  = False
        current_z    = self.z_start_mm
        rec = {k: [] for k in ("t", "F", "z", "z_plan", "x", "state")}   # for the run plot/CSV only

        for k in range(total_steps):
            if not self._running:
                break

            t = k * self.dt
            F = self._get_force()

            if F > self.force_limit:
                if not backing_off:
                    self.log_callback(f"  [FORCE] {F:.2f} N exceeded limit — backing off")
                    backing_off = True
                current_z = max(self.z_start_mm, current_z - self.backoff_step)
            else:
                if backing_off:
                    self.log_callback(f"  [FORCE] Force back below limit — holding at z={current_z:.1f} mm")
                    backing_off = False
                else:
                    if self.waveform == "sine":
                        current_z = self._sine_wave_z(t)
                    elif self.waveform == "trapezoid":
                        current_z = self._trapezoid_wave_z(t)
                    else:
                        current_z = self._square_wave_z(t)

            if current_z > (self.z_start_mm + self.amplitude * 0.8) and self.grind_amplitude > 0:
                current_x = self.x_start_mm + (self.grind_amplitude * np.sin(2 * np.pi * t / self.grind_period))
            else:
                current_x = self.x_start_mm

            self.send_command(
                f"set position:{current_x:.1f},{self.y_start_mm:.1f},{current_z:.1f}"
            )

            rec["t"].append(t); rec["F"].append(F); rec["z"].append(current_z)
            rec["z_plan"].append(self._waveform_z(t)); rec["x"].append(current_x)
            rec["state"].append("backoff" if backing_off else "tracking")

            if k % log_interval == 0:
                self.log_callback(
                    f"t={t:6.2f}s | z={current_z:6.1f}mm | "
                    f"F={F:5.2f}N | {'BACKOFF' if backing_off else 'tracking':7s}"
                )

            time.sleep(self.dt)

        if len(rec["t"]) > 1:
            self._save_run_records(rec)

        # Return to start
        self.log_callback("-- Returning to start position --")
        self.send_command(
            f"set position:{self.x_start_mm:.1f},{self.y_start_mm:.1f},{self.z_start_mm:.1f}"
        )
        self.log_callback("-- Force controller finished --")
        self.stop_callback()


# ── Force Control Parameters Dialog ──────────────────────────────────────────
class ForceControlDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Force Controller Parameters")
        self.setModal(True)
        self.resize(340, 480)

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

        self.waveform_combo = QComboBox()
        self.waveform_combo.addItems(["Sine", "Square", "Trapezoid"])
        form.addRow("Waveform:", self.waveform_combo)

        self.spin_x            = dspin(-20.0,  20.0,   0.0, dec=1, suffix="mm")
        self.spin_y            = dspin(-20.0,  20.0,  15.0, dec=1, suffix="mm")
        self.spin_z            = dspin(325.0, 474.0, 340.0, dec=1, suffix="mm")
        self.spin_amplitude    = dspin(0.1,   30.0,  10.0,  dec=1, suffix="mm")
        self.spin_period       = dspin(0.1,   30.0,   3.0,  dec=1, suffix="s")
        self.spin_force_limit  = dspin(0.1,  200.0,   7.0,  dec=1, suffix="N")
        self.spin_backoff_step = dspin(0.01,   5.0,   5.0,  dec=2, suffix="mm/step")
        self.spin_dt           = dspin(0.005,  1.0,  0.05,  dec=3, suffix="s")
        self.spin_grind_amp    = dspin(0.0,   10.0,   8.0,  dec=1, suffix="mm")
        self.spin_grind_period = dspin(0.1,    5.0,   2.0,  dec=1, suffix="s")
        self.spin_cycles       = QSpinBox()
        self.spin_cycles.setRange(1, 1000)
        self.spin_cycles.setValue(10)
        self.spin_cycles.setSuffix(" cycles")

        form.addRow("Start X:",        self.spin_x)
        form.addRow("Start Y:",        self.spin_y)
        form.addRow("Start Z:",        self.spin_z)
        form.addRow("Amplitude:",      self.spin_amplitude)
        form.addRow("Period:",         self.spin_period)
        form.addRow("Force limit:",    self.spin_force_limit)
        form.addRow("Backoff step:",   self.spin_backoff_step)
        form.addRow("Time step dt:",   self.spin_dt)
        form.addRow("Max cycles:",     self.spin_cycles)
        form.addRow("Grind amplitude:", self.spin_grind_amp)
        form.addRow("Grind period:",    self.spin_grind_period)
        layout.addLayout(form)

        note = QLabel(
            "<i>Auto-tares force sensor before starting.<br>"
            "Follows waveform in z from start position.<br>"
            "Backs off if total force exceeds the limit.<br>"
            "Holds position until next cycle when force clears.</i>"
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        btn_row    = QHBoxLayout()
        ok_btn     = QPushButton("Start Controller")
        cancel_btn = QPushButton("Cancel")
        ok_btn.clicked.connect(self.accept)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(ok_btn)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)

        self.setLayout(layout)

    def get_params(self):
        return dict(
            x_start_mm      = self.spin_x.value(),
            y_start_mm      = self.spin_y.value(),
            z_start_mm      = self.spin_z.value(),
            amplitude       = self.spin_amplitude.value(),
            period          = self.spin_period.value(),
            force_limit     = self.spin_force_limit.value(),
            backoff_step    = self.spin_backoff_step.value(),
            dt              = self.spin_dt.value(),
            max_cycles      = self.spin_cycles.value(),
            waveform        = self.waveform_combo.currentText().lower(),
            grind_amplitude = self.spin_grind_amp.value(),
            grind_period    = self.spin_grind_period.value(),
        )