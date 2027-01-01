"""Parameters dialog of the coupled CPG controller: what is set from one run to the next, and the patient profiles."""
import os

import numpy as np
import pandas as pd
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QPushButton,
                             QDoubleSpinBox, QSpinBox, QLabel, QCheckBox, QComboBox, QGridLayout, QLineEdit,
                             QTabWidget, QWidget, QGroupBox, QMessageBox, QToolButton)

import cpg_control as cc
from cpg_control import Z_HOME
from cpg_patterns import PATTERN_DIR
from cpg_settings import (
    FB_CONTACT_N, FB_CROSSTALK, FW_FF_LAG_S, FW_REFLEX_V_REF, GRIND_REFLEX_FROM, GRIND_RULES, LAT_CONTACT_N,
    LOAD_APPROACH_MM_S, PATTERNS, PATTERN_NOTES, PROFILES, PROFILE_BITE_MM, REFLEX_V_REF, START_OPEN_GUARD_N,
    STEP_FORCE_FRACTION, TEETH_AT_XY, TEETH_MIN_GAP_MM, TEETH_TOGETHER_Z, THICK_MARGIN_MM, UNLOAD_MM,
    UNLOAD_PLAN_RISE_MM, auto_reflex_gain, clean_run_tag, teeth_gap_text)


class CoupledCPGDialog(QDialog):
    _last_run_tag = ""                      # remembered while the GUI is open, so the next run starts from it
    _kept = None                            # the settings of the last run started with "keep" ticked (same lifetime)
    _keep_on = True                         # state of the "keep" box

    # settings that are not on the Run tab, as named in the "other tabs" line
    _OTHER_TABS = dict(lat="Sideways scale", lat_grind="Sideways scale on grinding only", fb="Front-back scale",
                       cv="Variability (CV)", dt="Time step",
                       lat_feedback="Sideways / front-back feedback", unload="Unloading reflex",
                       unload_hold="Unloading reflex: hold the height",
                       tare="Tare samples", tare_margin="Tare height")
    _ABOUT = ("Three coupled oscillators (z, x, y) with cycle shapes fitted to recorded human cycles.\n\n"
              "Contact slows the closing and lowers the oscillator amplitude (reflex); sideways force slows the "
              "sideways oscillator; the bite depth is learned from bite to bite.\n\n"
              "With several patterns, the shape moves from the first towards the last over the sequence: in a few "
              "bites for soft food, slowly for food near the limit, and back when the food is at the limit.\n\n"
              "Hard stop: above that force the run ends and the jaw opens.")

    def __init__(self, parent=None):
        """Three tabs, so the dialog fits a laptop screen. Run: what changes from one run to the next. More settings and Patient
        profile: the rest. A line under the tabs names every setting on the other tabs that is not at its baseline."""
        super().__init__(parent)
        self.setWindowTitle("Coupled CPG Parameters")
        self.setModal(True)
        layout = QVBoxLayout()

        def dspin(lo, hi, val, dec=2, suffix=""):
            w = QDoubleSpinBox(); w.setRange(lo, hi); w.setDecimals(dec); w.setValue(val)
            if suffix: w.setSuffix(suffix)
            return w

        def row(*items):
            """Several fields on one line; a string becomes a label."""
            h = QHBoxLayout()
            for it in items:
                h.addWidget(QLabel(it) if isinstance(it, str) else it)
            h.addStretch(1)
            return h

        # ── the fields, with their ranges and baseline values ──
        self.spin_x = dspin(-50, 50, 0.0, 1, " mm"); self.spin_y = dspin(-50, 50, 0.0, 1, " mm")
        self.spin_z = dspin(300, 420, Z_HOME, 1, " mm")
        self.checks = {}
        pat_grid = QGridLayout()                                 # crushing | grinding pairs, in the order of the ramp
        for i, p in enumerate(PATTERNS):
            c = QCheckBox(p); c.setChecked(p in ("crushing_human", "grinding_human")); self.checks[p] = c
            pat_grid.addWidget(c, i // 2, i % 2)
        info = QToolButton(); info.setText("i"); info.setAutoRaise(False); info.setFixedSize(20, 20)
        info.setStyleSheet("QToolButton { font-style: italic; font-weight: bold; border: 1px solid gray; border-radius: 10px; }")
        info.setToolTip("Show the cycle shape of every pattern (a view only: nothing in the run changes)")
        info.clicked.connect(self._show_patterns)
        pat_grid.addWidget(info, 0, 2, Qt.AlignLeft | Qt.AlignVCenter)
        pat_grid.setColumnStretch(3, 1)
        self.spin_opening = dspin(1, 30, 8.0, 1, " mm")
        self.spin_depth = dspin(0.5, 15, 5.0, 1, " mm")
        # The bite depth is the most the bite memory may use, not the depth it uses. With a small value the memory
        # runs out of depth at any but a low force limit, and the force then depends on the height the run was
        # started at. Ticked, the depth is everything up
        # to TEETH_MIN_GAP_MM under the teeth-together height, whatever Start Z is.
        self.check_to_teeth = QCheckBox("up to the teeth")
        self.check_to_teeth.setEnabled(TEETH_TOGETHER_Z is not None)
        self.check_to_teeth.setToolTip(
            (f"Sets the bite depth to the room there is: teeth-together height ({TEETH_TOGETHER_Z:.1f} mm) minus "
             f"{TEETH_MIN_GAP_MM:.0f} mm, minus Start Z,\nand keeps it there when Start Z changes. The bite memory can then "
             "reach the force limit on soft and medium food, so the force\ndoes not depend on where the run was started. "
             "The probe bite stays ticked with it: it is what keeps the\nfirst bite gentle when the depth is large.\n"
             "On stiff or rigid food the force builds up more slowly with a large depth (in simulation 17 bites\n"
             "instead of 8 at 15 N/mm, over 40 instead of 7 on metal at 100 N): 5 mm is better there.")
            if TEETH_TOGETHER_Z is not None else "The teeth-together height is not measured (TEETH_TOGETHER_Z in cpg_settings.py).")
        self.spin_lat = dspin(0, 5, 1.0, 2, " x")
        self.spin_fb = dspin(0, 5, 1.0, 2, " x")
        self.check_lat_grind = QCheckBox("grinding only")
        self.check_lat_grind.setToolTip(
            "Ticked: the sideways scale applies to the grinding patterns only; the crushing patterns keep their\n"
            "recorded sideways motion (healthy_human_crushing 0.9 mm), and the blend scales in proportion, so the\n"
            "switch from narrow crushing to wide grinding shows. The patient profiles tick it.\n"
            "Unticked: every pattern is scaled.")
        self.combo_side = QComboBox(); self.combo_side.addItems(["as recorded", "mirrored"])
        self.spin_period = dspin(1.0, 10.0, 3.75, 2, " s")
        self.spin_period.setToolTip("Real seconds per cycle.")
        self.spin_cycles = QSpinBox(); self.spin_cycles.setRange(1, 1000); self.spin_cycles.setValue(10)
        self.spin_dt = dspin(0.01, 0.2, 0.02, 3, " s")
        self.spin_limit = dspin(0.5, 150, 5.0, 1, " N")
        self.spin_hard = dspin(1, 200, 20.0, 1, " N")
        self.spin_hard.setToolTip("Above this force the run ends and the jaw opens.")
        self.label_reflex = QLabel()
        self.label_grind_reflex = QLabel(f"on grinding: from {GRIND_REFLEX_FROM * 100:.0f} % of the limit")
        self.label_grind_reflex.setToolTip(
            "Always on: on grinding cycles the reflex only starts at this share of the force limit\n"
            "(and still lowers the jaw at the same speed at the limit), so the jaw keeps its load on the food while it\n"
            "slides sideways on the top (pattern grinding_glide). Crushing cycles keep the reflex from contact;\n"
            "in a crushing -> grinding ramp the start moves with the mix. Set by GRIND_REFLEX_FROM in cpg_settings.py.")
        self.label_top = QLabel(); self.label_top.setWordWrap(True)
        self.label_top.setMinimumHeight(2 * self.label_top.fontMetrics().lineSpacing())   # two lines, never cut
        self.check_lat = QCheckBox("sideways and front-back force slow their sweeps")
        self.check_lat.setToolTip(f"|Fx| > {LAT_CONTACT_N:.1f} N slows the sideways sweep, "
                                  f"|Fy| > {FB_CONTACT_N:.1f} N + {FB_CROSSTALK:.2f} Fz the front-back one.")
        self.check_lat.setChecked(True)
        self.check_unload = QCheckBox("stop closing when the food breaks")
        self.check_unload.setToolTip("Unloading reflex: a fast force drop while the jaw closes lowers the top of the bite.\n"
                                     "Breaks are looked for only while the jaw closes: past the top it opens anyway, and soft food\n"
                                     "lets go of its force there as fast as a crack.")
        self.check_unload.setChecked(True)
        self.check_unload_hold = QCheckBox("hold the height")
        self.check_unload_hold.setToolTip(
            "After a break the jaw stays at the height where the food broke until the top of the cycle, then opens "
            "with the cycle (as in humans: closing stops, no early opening).\nUnticked: the top of the cycle is set "
            f"{UNLOAD_MM:.1f} mm below the break height, which steps the command down; with the firmware feed-forward "
            "the jaw does not follow that step when the break comes while it is still closing.")
        self.check_unload_hold.setChecked(False)
        self.check_unload.toggled.connect(self.check_unload_hold.setEnabled)
        self.check_unload_flat = QCheckBox("not on a flat top")
        self.check_unload_flat.setToolTip(
            "Look for breaks only while the planned path still closes (rises by at least "
            f"{UNLOAD_PLAN_RISE_MM:.2f} mm per command).\ngrinding_glide holds its top flat while it slides inwards; "
            "there the force of a soft layer fades as fast as a crack,\nwhich was counted as a break (9-10 per 50 cycles "
            "on soft playdough). Crushing patterns have no flat top. On by default.")
        self.check_unload_flat.setChecked(True)
        self.check_unload.toggled.connect(self.check_unload_flat.setEnabled)
        self.check_probe = QCheckBox("probe bite")
        self.check_probe.setToolTip("First bite slow, to measure the food's stiffness.")
        self.check_probe.setChecked(True)
        self.check_ramp_up = QCheckBox("force ramp-up")
        self.check_ramp_up.setChecked(True)
        self.check_ramp_up.setToolTip(
            "Build the bite force up over the first bites (off: full depth at once).\n"
            f"On: the bites start low and each step deeper may add at most {STEP_FORCE_FRACTION * 100:.0f} % of the limit.\n"
            "Off: full depth from the first bite (after the probe bite, if ticked); the reflex and the bite memory\n"
            "bring the force down to the limit. On metal that gave 1.6-1.7 x the limit on the first bites.")
        self.check_start_open = QCheckBox("start open")
        self.check_start_open.setToolTip(
            "Start the run at the widest opening of the cycle instead of at Start Z.\n"
            "Needed when Start Z is above the food (the profiles' heights, 4 mm under the teeth): the move to\n"
            "Start Z before the run would press the food with nothing but the hard stop watching (60-105 N on\n"
            "stiff food). Ticked, the jaw goes down to the lowest point and the first closing is a normal bite.\n"
            f"If it touches anything on the way (more than {START_OPEN_GUARD_N:.0f} N: the food is thicker than the opening\n"
            "allows), it goes back and the run does not start. The patient profiles tick it.")
        self.check_load_open = QCheckBox("start and end at the maximum opening")
        self.spin_load_open = dspin(10, 60, 44.0, 0, " mm below the teeth")
        self.check_load_open.setToolTip(
            "Before the run the jaw goes down to the maximum mouth opening (this far below the teeth), tares there and\n"
            "comes back there at the end, so the food can be put between the teeth. The approach from there to the cycle\n"
            f"runs at {LOAD_APPROACH_MM_S:.0f} mm/s on average and starts the cycle open ('start open' is ticked with it).\n"
            "The patient profiles set their maximum opening (55 / 44 / 33 mm) and tick it."
            + ("" if TEETH_TOGETHER_Z is not None else "\nNot available: the teeth-together height is not measured."))
        self.check_load_open.setChecked(False)
        self.check_load_open.setEnabled(TEETH_TOGETHER_Z is not None)
        self.spin_load_open.setEnabled(False)
        self.check_load_open.toggled.connect(self.spin_load_open.setEnabled)
        self.check_load_open.toggled.connect(lambda on: on and self.check_start_open.setChecked(True))
        self.spin_pause = QSpinBox(); self.spin_pause.setRange(0, 50); self.spin_pause.setValue(0)
        self.spin_pause.setSpecialValueText("never"); self.spin_pause.setSuffix(" bites")
        self.spin_pause.setToolTip(
            "After this many bites the run stops with the jaw at its widest opening (at the loading height if\n"
            "'start and end at the maximum opening' is ticked) so the food can be folded or turned by hand, standing in\n"
            "for the tongue. Press Resume (next to the Coupled CPG button) to go on. The Pause button there pauses at the\n"
            "next widest opening at any time. Pauses are saved in the events file.")
        self.check_thick = QCheckBox("open wider for thick food")
        self.check_thick.setToolTip(
            "For food higher than the cycle opens to: if the jaw meets it on the way up from the maximum opening, the\n"
            f"cycle is widened so its lowest point is {THICK_MARGIN_MM:.0f} mm under where the food was touched, and the run\n"
            "starts. After each bite the opening follows the food (where it was first touched) back down to the\n"
            "profile's opening as the food is broken down, never beyond the maximum opening. The period grows with the\n"
            "opening, so the jaw closes no faster than in the profile's cycle. Needs 'start and end at the maximum\n"
            "opening'; the patient profiles tick both.")
        self.check_thick.setChecked(False)
        self.check_thick.setEnabled(False)
        self.check_load_open.toggled.connect(self.check_thick.setEnabled)
        self.spin_tare = QSpinBox(); self.spin_tare.setRange(3, 100); self.spin_tare.setValue(10)
        self.spin_tare_margin = dspin(0, 20, cc.TARE_MARGIN_MM, 1, " mm")
        self.spin_cv = dspin(0, 0.3, 0.0, 2)
        self.combo_grind = QComboBox()
        self.combo_grind.addItems(["the peak stays under 90 % of the limit", "the peak stays under", "the stiffness stays under"])
        self.spin_grind_f = dspin(1, 200, 50.0, 0, " N")
        self.spin_grind_k = dspin(1, 500, 20.0, 0, " N/mm")
        self.combo_grind.setToolTip(
            "What counts as soft food, which moves the pattern towards grinding (the softer, the faster);\n"
            "hard food steps it back towards crushing.\n"
            "- 90 % of the limit: against the force limit. Once the bite memory is at full depth the\n"
            "  peak is set by how far the jaw may close, so hard food can read as soft.\n"
            "- a peak you set: the same, against your value instead of the limit, whatever the limit.\n"
            "- a stiffness you set: peak force / how far the jaw rose from where the force began its last rise (the\n"
            "  [bite] lines of the log give it), whatever the force. Measured: hard food 24-63 N/mm, soft food 6-9 N/mm.")
        def show_grind(i=None):
            i = self.combo_grind.currentIndex()
            self.spin_grind_f.setVisible(i == 1); self.spin_grind_k.setVisible(i == 2)
        self.combo_grind.currentIndexChanged.connect(show_grind); show_grind()
        self.combo_profile = QComboBox(); self.combo_profile.addItems(list(PROFILES))
        self.label_profile = QLabel(PROFILES["Healthy"]["note"]); self.label_profile.setWordWrap(True)
        self.label_profile.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self._healthy = None                # the dialog's values when a patient profile was chosen
        self.combo_profile.currentTextChanged.connect(self._apply_profile)

        def show_reflex(_=None):            # the gain the run will use: stronger with the firmware feed-forward
            g, v = auto_reflex_gain(self.spin_limit.value()), REFLEX_V_REF
            if FW_FF_LAG_S is not None and FW_REFLEX_V_REF is not None:
                g, v = g * FW_REFLEX_V_REF / REFLEX_V_REF, FW_REFLEX_V_REF
            self.label_reflex.setText(f"{g:.2f} mm/s/N  ({v:.1f} mm/s at the limit"
                                      + (", with feed-forward)" if v != REFLEX_V_REF else ")"))
        self.label_reflex.setToolTip("Set from the force limit: the reflex lowers the jaw at this many mm/s when the force is at the limit.")
        self.spin_limit.valueChanged.connect(show_reflex); show_reflex()
        def show_top(_=None):
            text, ok = teeth_gap_text(self.spin_z.value(), self.spin_depth.value())
            self.label_top.setText(text); self.label_top.setStyleSheet("" if ok else "color: #b00020; font-weight: bold;")
        self.spin_z.valueChanged.connect(show_top); self.spin_depth.valueChanged.connect(show_top); show_top()
        def depth_to_teeth(_=None):
            on = self.check_to_teeth.isChecked() and TEETH_TOGETHER_Z is not None
            self.spin_depth.setEnabled(not on); self.check_probe.setEnabled(not on)
            if on:
                room = TEETH_TOGETHER_Z - TEETH_MIN_GAP_MM - self.spin_z.value()
                self.spin_depth.setValue(float(np.clip(room, self.spin_depth.minimum(), self.spin_depth.maximum())))
                self.check_probe.setChecked(True)
        self.check_to_teeth.toggled.connect(depth_to_teeth); self.spin_z.valueChanged.connect(depth_to_teeth)

        # ── always visible: the run name ──
        self.edit_tag = QLineEdit(CoupledCPGDialog._last_run_tag)
        self.edit_tag.setPlaceholderText("optional, e.g. crispsV1")
        self.edit_tag.setMinimumWidth(220)
        self.edit_tag.setToolTip("Added to the file names of this run: coupled_cpg_run_<date-time>_<name>.csv / .png / "
                                 "_events.csv / _raw.csv.\nLetters, digits, - and _ only; anything else becomes _.")
        self.check_keep = QCheckBox("keep these settings for the next run")
        self.check_keep.setChecked(CoupledCPGDialog._keep_on)
        self.check_keep.setToolTip("Ticked: the next time this dialog opens it shows the settings of this run.\n"
                                   "Unticked: every field goes back to the baseline values now, and the dialog opens at the\n"
                                   "baseline next time. Ticking it again brings back the last kept settings.\n"
                                   "Kept while the GUI is open; the run name is always kept.")
        tag_row = QHBoxLayout(); tag_row.addWidget(QLabel("Run name (files):")); tag_row.addWidget(self.edit_tag, 1)
        tag_row.addWidget(self.check_keep)
        layout.addLayout(tag_row)

        # ── tab 1: what changes from one run to the next ──
        self.tabs = QTabWidget()
        run_tab = QWidget(); f = QFormLayout(run_tab)
        f.addRow("Start position:", row("X", self.spin_x, "Y", self.spin_y, "Z", self.spin_z))
        f.addRow("Opening (widest):", row(self.spin_opening, "   Bite depth beyond start:", self.spin_depth, self.check_to_teeth))
        f.addRow("Top of bite (full depth):", self.label_top)
        f.addRow("Force limit:", row(self.spin_limit, "   Hard stop:", self.spin_hard))
        f.addRow("Reflex gain:", row(self.label_reflex, "  ", self.label_grind_reflex))
        f.addRow("Period:", row(self.spin_period, "   Cycles:", self.spin_cycles))
        f.addRow("Patterns (ramp order):", pat_grid)
        f.addRow("Grinding when:", row(self.combo_grind, self.spin_grind_f, self.spin_grind_k))
        f.addRow("First bites:", row(self.check_probe, self.check_ramp_up, self.check_start_open))
        f.addRow("Loading the food:", row(self.check_load_open, self.spin_load_open, self.check_thick))
        f.addRow("Pause for the food:", row("every", self.spin_pause, "(fold or turn it by hand, then Resume)"))
        fw_note = QLabel("feed-forward, friction compensation and position report: always on (needs jaw_code_v5.2)")
        fw_note.setStyleSheet("color: gray;")
        fw_note.setToolTip("The run does not start if the firmware does not confirm them (jaw_code_v4).")
        f.addRow("Firmware v5:", fw_note)
        self.tabs.addTab(run_tab, "Run")

        # ── tab 2: the rest of the motion, the feedback switches, the tare ──
        more_tab = QWidget(); mv = QVBoxLayout(more_tab)
        g_motion = QGroupBox("Motion"); fm = QFormLayout(g_motion)
        fm.addRow("Sideways scale:", row(self.spin_lat, self.check_lat_grind, "   Front-back scale:", self.spin_fb))
        fm.addRow("Working side:", row(self.combo_side))
        fm.addRow("Cycle-to-cycle variability (CV):", row(self.spin_cv))
        fm.addRow("Time step dt:", row(self.spin_dt))
        g_feed = QGroupBox("Feedback"); ff_ = QFormLayout(g_feed)
        ff_.addRow("Sideways / front-back:", self.check_lat)
        ff_.addRow("Unloading reflex:", row(self.check_unload, self.check_unload_hold, self.check_unload_flat,
                                            "(only while closing)"))
        g_tare = QGroupBox("Tare"); ft = QFormLayout(g_tare)
        ft.addRow("Tare samples:", row(self.spin_tare, "   Height below start:", self.spin_tare_margin))
        for g in (g_motion, g_feed, g_tare):
            mv.addWidget(g)
        mv.addStretch(1)
        self.tabs.addTab(more_tab, "More settings")

        # ── tab 3: patient profile ──
        prof_tab = QWidget(); vp = QVBoxLayout(prof_tab)
        vp.addLayout(row("Patient profile:", self.combo_profile))
        vp.addWidget(QLabel("Healthy human, Natural aging and TMD follow chewing data from the literature (notes below): they set the\n"
                            "period, opening, sideways scale and patterns, put the top of the cycle just under the teeth\n"
                            "(X, Y, Start Z, \"up to the teeth\"), and scale the force limit you set (it stands for healthy).\n"
                            "\"Healthy\" puts back the values the dialog held before."))
        vp.addWidget(self.label_profile, 1)             # the source note: the whole width and the height that is left
        self.tabs.addTab(prof_tab, "Patient profile")
        layout.addWidget(self.tabs)

        # ── always visible: what is not at its baseline on the other tabs, and the buttons ──
        self.label_other = QLabel(); self.label_other.setWordWrap(True)
        layout.addWidget(self.label_other)
        brow = QHBoxLayout(); ok = QPushButton("Start"); cancel = QPushButton("Cancel"); about = QPushButton("About")
        ok.setDefault(True)
        ok.clicked.connect(self.accept); cancel.clicked.connect(self.reject)
        about.clicked.connect(lambda: QMessageBox.information(self, "Coupled CPG controller", self._ABOUT))
        brow.addWidget(about); brow.addStretch(1); brow.addWidget(cancel); brow.addWidget(ok); layout.addLayout(brow)
        self.setLayout(layout); self.setMinimumWidth(640); self.resize(self.sizeHint())
        self._baseline = self._snapshot()               # the values above: what "keep" unticked goes back to
        if self.check_keep.isChecked() and CoupledCPGDialog._kept is not None:
            self._restore(CoupledCPGDialog._kept)
        self.check_keep.toggled.connect(self._keep_toggled)
        spins, boxes = self._fields()
        for w in spins.values():
            w.valueChanged.connect(self._show_other)
        for w in boxes.values():
            w.toggled.connect(self._show_other)
        self.combo_side.currentIndexChanged.connect(self._show_other)
        self.combo_profile.currentIndexChanged.connect(self._show_other)
        self._show_other()

    def _show_other(self, *_):
        """Under the tabs: every setting of the other tabs that is not at its baseline value, so a value
        that is out of sight is never forgotten."""
        if not hasattr(self, "_baseline"):
            return
        spins, boxes = self._fields()
        base, diff = self._baseline, []
        for n, title in self._OTHER_TABS.items():
            if n in spins and abs(spins[n].value() - base["spins"][n]) > 1e-9:
                diff.append(f"{title} {spins[n].text().strip()}")
            elif n in boxes and boxes[n].isChecked() != base["boxes"][n]:
                diff.append(f"{title} {'on' if boxes[n].isChecked() else 'off'}")
        if self.combo_side.currentIndex() != base["side"]:
            diff.append(f"Working side {self.combo_side.currentText()}")
        if self.combo_profile.currentText() != base["profile"]:
            diff.append(f"Profile {self.combo_profile.currentText()}")
        self.label_other.setText("Other tabs, not at baseline:  " + "  ·  ".join(diff) if diff
                                 else "Other tabs: every setting at its baseline value.")
        self.label_other.setStyleSheet("font-weight: bold;" if diff else "color: gray;")

    # ── The "i" next to the patterns: what each pattern looks like ───────
    def _show_patterns(self):
        """Every pattern as recorded in patterns/<name>.csv, frontal (x-z) and sagittal (y-z) side by side, the ticked
        ones in colour (orange crushing, blue grinding), the others grey. Opened again, it shows the ticks of that
        moment. "mirrored" flips x as the run will. Only a view: nothing in the dialog or the run changes."""
        import textwrap
        from matplotlib.figure import Figure
        from matplotlib.ticker import MaxNLocator, MultipleLocator
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
        view = getattr(self, "_pattern_view", None)
        if view is not None:
            try:
                view.close()
            except RuntimeError:                                       # already deleted by Qt
                pass
        mirror = self.combo_side.currentIndex() == 1
        data = {}
        for name in PATTERNS:
            try:
                d = pd.read_csv(os.path.join(PATTERN_DIR, name + ".csv"))
                data[name] = ((-1.0 if mirror else 1.0) * d.x_mm.values, d.y_mm.values, d.z_mm.values)
            except (OSError, ValueError, AttributeError) as e:
                data[name] = e.__class__.__name__
        arr = [a for a in data.values() if not isinstance(a, str)]
        # one scale for every pattern, equal on both axes, so the shapes compare in mm
        xr = max([2.0] + [float(np.abs(a[0]).max()) + 1.0 for a in arr])
        y0 = min([-2.0] + [float(a[1].min()) - 1.0 for a in arr]); y1 = max([1.0] + [float(a[1].max()) + 1.0 for a in arr])
        z0 = min([-5.0] + [float(a[2].min()) - 1.0 for a in arr])
        cols = (len(PATTERNS) + 1) // 2                                # each column: a crushing pattern over its grinding pair
        fig = Figure(figsize=(9.8, 4.8), layout="constrained")
        subs = np.array(fig.subfigures(2, cols, wspace=0.02, hspace=0.04), dtype=object).reshape(2, cols)
        for i, name in enumerate(PATTERNS):
            sf, a = subs[i % 2, i // 2], data[name]
            if isinstance(a, str):
                sf.suptitle(f"{name}: cannot read patterns/{name}.csv ({a})", fontsize=7.5)
                continue
            x, y, z = a
            on = name in self.checks and self.checks[name].isChecked()
            col = ("#d9622b" if "crush" in name else "#2b6fd9") if on else "#a0a0a0"
            ax_f, ax_s = sf.subplots(1, 2, gridspec_kw=dict(width_ratios=[2 * xr, y1 - y0]))
            k = max(1, len(z) // 10)                                  # arrow early in the opening
            for ax, h, lab, lim in ((ax_f, x, "sideways x (mm)", (-xr, xr)), (ax_s, y, "front-back y (mm)", (y0, y1))):
                ax.plot(h, z, color=col, lw=1.5 if on else 1.0)
                ax.plot(h[0], z[0], "o", color=col, ms=4)
                ax.annotate("", xy=(h[k + 1], z[k + 1]), xytext=(h[k - 1], z[k - 1]),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, mutation_scale=9))
                ax.set_xlim(*lim); ax.set_ylim(z0, 1.5); ax.set_aspect("equal", adjustable="box"); ax.grid(alpha=0.3)
                ax.xaxis.set_major_locator(MaxNLocator(3, integer=True)); ax.yaxis.set_major_locator(MultipleLocator(5))
                ax.tick_params(labelsize=6.5, pad=1); ax.set_xlabel(lab, fontsize=6.5, labelpad=1)
            ax_f.set_ylabel("z (mm)", fontsize=6.5, labelpad=1); ax_s.tick_params(labelleft=False)
            sf.suptitle(f"{name}{'' if on else '  (not ticked)'}\n"
                        + textwrap.fill(f"opening {-z.min():.1f} mm; {PATTERN_NOTES.get(name, '')}", 36),
                        fontsize=7, color="black" if on else "#707070")
        dlg = QDialog(self); dlg.setWindowTitle("Patterns"); dlg.setAttribute(Qt.WA_DeleteOnClose)
        v = QVBoxLayout(dlg); canvas = FigureCanvasQTAgg(fig); v.addWidget(canvas, 1)
        note = QLabel("Each pattern as recorded, in mm, all on one scale: frontal x-z (left of each pair) and sagittal "
                      "y-z (right); crushing patterns on top, each over the grinding pattern next to it in the list. "
                      "Dot: teeth together, where the cycle starts; arrow: direction. In colour: ticked (orange "
                      "crushing, blue grinding); grey: not ticked. "
                      + ("Shown mirrored, as the run will be: the working side is x > 0, the subject's left.\n" if mirror
                         else "The working side is x < 0, the subject's right (\"mirrored\" flips it).\n") +
                      "In a run, z and y are scaled to the height of the cycle (the opening you set plus the bite depth "
                      "in use), x by the sideways scale (grinding patterns "
                      "only, if \"grinding only\" is ticked), y also by the front-back scale; with several ticked, the "
                      "shape moves from the first towards the last in the order of the list.")
        note.setWordWrap(True); note.setStyleSheet("color: #404040;"); v.addWidget(note)
        close = QPushButton("Close"); close.clicked.connect(dlg.close); v.addWidget(close, 0, Qt.AlignRight)
        dlg.destroyed.connect(lambda *_: setattr(self, "_pattern_view", None))
        h = 640
        scr = self.screen() if hasattr(self, "screen") else None       # a laptop screen is about 900 px high
        if scr is not None:
            h = min(h, scr.availableGeometry().height() - 40)
        dlg.resize(980, h)
        self._pattern_view = dlg
        dlg.show()

    # ── Keeping the settings from one run to the next ────────────────────
    def _fields(self):
        """(number fields, tick boxes) by name: everything "keep" covers besides the profile and the side."""
        spins = dict(x=self.spin_x, y=self.spin_y, z=self.spin_z, opening=self.spin_opening, depth=self.spin_depth,
                     lat=self.spin_lat, fb=self.spin_fb, period=self.spin_period, cycles=self.spin_cycles,
                     cv=self.spin_cv, dt=self.spin_dt, limit=self.spin_limit, hard=self.spin_hard,
                     grind_f=self.spin_grind_f, grind_k=self.spin_grind_k,
                     tare=self.spin_tare, tare_margin=self.spin_tare_margin, load_open_mm=self.spin_load_open, pause_every=self.spin_pause)
        boxes = dict(lat_feedback=self.check_lat, unload=self.check_unload, unload_hold=self.check_unload_hold,
                     unload_flat=self.check_unload_flat, probe=self.check_probe,
                     ramp_up=self.check_ramp_up, to_teeth=self.check_to_teeth,
                     start_open=self.check_start_open, lat_grind=self.check_lat_grind, load_open=self.check_load_open,
                     thick_food=self.check_thick,
                     **{"pattern:" + p: c for p, c in self.checks.items()})
        return spins, boxes

    def _snapshot(self):
        spins, boxes = self._fields()
        return dict(spins={n: w.value() for n, w in spins.items()}, boxes={n: w.isChecked() for n, w in boxes.items()},
                    side=self.combo_side.currentIndex(), profile=self.combo_profile.currentText(),
                    grind=self.combo_grind.currentIndex(), healthy=None if self._healthy is None else list(self._healthy))

    def _restore(self, s):
        """Put a snapshot back. The profile is set without re-applying its multipliers: the snapshot's
        numbers already include them, and its healthy values come back with it (to switch back to Healthy)."""
        spins, boxes = self._fields()
        self.combo_profile.blockSignals(True)
        if s["profile"] in PROFILES:
            self.combo_profile.setCurrentText(s["profile"])
        self.combo_profile.blockSignals(False)
        self.label_profile.setText(PROFILES[self.combo_profile.currentText()]["note"])
        for n in boxes:                                  # boxes first: "up to the teeth" sets the bite depth when it
            if n in s["boxes"] or n == "to_teeth":       # is ticked, and the depth of the snapshot must come after.
                boxes[n].setChecked(s["boxes"].get(n, False))   # (a pattern that is no longer in the list is skipped)
        for n, v in s["spins"].items():
            if n in spins:
                spins[n].setValue(v)
        self.combo_side.setCurrentIndex(s["side"])
        self.combo_grind.setCurrentIndex(s.get("grind", 0))
        self._healthy = None if s["healthy"] is None else list(s["healthy"])
        self._show_other()

    def _keep_toggled(self, on):
        if not on:
            self._restore(self._baseline)
        elif CoupledCPGDialog._kept is not None:
            self._restore(CoupledCPGDialog._kept)

    def accept(self):
        CoupledCPGDialog._keep_on = self.check_keep.isChecked()
        if self.check_keep.isChecked():
            CoupledCPGDialog._kept = self._snapshot()
        super().accept()

    def _apply_profile(self, name):
        """Set period, opening, limit, cycles and CV from the healthy values (kept to switch back); a profile
        with fixed values also sets the sideways scale and the patterns, and one with top_at_teeth the start
        position and the bite depth (top of the cycle TEETH_MIN_GAP_MM under the teeth)."""
        fields = (self.spin_period, self.spin_opening, self.spin_limit, self.spin_cycles, self.spin_cv)
        if self._healthy is None:                       # what the dialog holds now: the values every profile starts from
            self._healthy = ([w.value() for w in fields] + [self.spin_lat.value()]
                             + [[q for q, c in self.checks.items() if c.isChecked()]]
                             + [[self.spin_x.value(), self.spin_y.value(), self.spin_z.value(), self.spin_depth.value(),
                                 self.check_to_teeth.isChecked(), self.check_probe.isChecked(),
                                 self.check_start_open.isChecked(), self.check_lat_grind.isChecked(),
                                 self.check_load_open.isChecked(), self.spin_load_open.value(),
                                 self.check_thick.isChecked(), self.check_ramp_up.isChecked(),
                                 self.spin_pause.value(), self.combo_side.currentIndex()]])
        T, G, F, N, cv = self._healthy[:5]
        lat = self._healthy[5] if len(self._healthy) > 5 else self.spin_lat.value()
        pats = self._healthy[6] if len(self._healthy) > 6 else None
        place = self._healthy[7] if len(self._healthy) > 7 else None
        p = PROFILES[name]
        if p.get("top_at_teeth") and TEETH_TOGETHER_Z is not None:
            self.check_to_teeth.setChecked(True)        # first: it then follows Start Z (depth = the room to the teeth)
            self.check_start_open.setChecked(True)      # Start Z is above the food: start the run open
            self.check_lat_grind.setChecked(True)       # the table's lateral amplitude is for the wide (grinding) cycles
            self.spin_x.setValue(TEETH_AT_XY[0]); self.spin_y.setValue(TEETH_AT_XY[1])
            self.spin_z.setValue(TEETH_TOGETHER_Z - TEETH_MIN_GAP_MM - PROFILE_BITE_MM)
            if p.get("max_open"):                       # load the food at the table's maximum mouth opening
                self.spin_load_open.setValue(p["max_open"]); self.check_load_open.setChecked(True)
                self.check_thick.setChecked(True)       # and open wider for food higher than the cycle, as a person does
        elif place is not None:                         # back to the start position and depth held before
            x, y, z, depth, to_teeth, probe = place[:6]
            self.check_start_open.setChecked(place[6] if len(place) > 6 else False)
            self.check_lat_grind.setChecked(place[7] if len(place) > 7 else False)
            self.check_load_open.setChecked(place[8] if len(place) > 8 else False)
            if len(place) > 9:
                self.spin_load_open.setValue(place[9])
            self.check_thick.setChecked(place[10] if len(place) > 10 else False)
            self.check_to_teeth.setChecked(to_teeth)
            self.spin_x.setValue(x); self.spin_y.setValue(y); self.spin_z.setValue(z)
            if not to_teeth:
                self.spin_depth.setValue(depth); self.check_probe.setChecked(probe)
        fixed = p.get("set", {})
        self.spin_period.setValue(fixed.get("period", T * p["period"]))
        self.spin_opening.setValue(fixed.get("opening", G * p["opening"]))
        self.spin_limit.setValue(F * p["limit"]); self.spin_cycles.setValue(N + p["add_cycles"])
        self.spin_cv.setValue(cv if name == "Healthy" else p["cv"])
        self.spin_lat.setValue(fixed.get("lat", lat))
        wanted = p.get("patterns") or pats
        if wanted is not None:
            for q, c in self.checks.items():
                c.setChecked(q in wanted)
        run = p.get("run")
        if run:                                         # this profile's own run settings (e.g. Natural aging)
            spins, boxes = self._fields()
            for n, v in run.get("boxes", {}).items():
                boxes[n].setChecked(v)
            for n, v in run.get("spins", {}).items():
                spins[n].setValue(v)
            if "side" in run:
                self.combo_side.setCurrentIndex(run["side"])
        elif place is not None and len(place) > 13:     # put back what a profile's "run" may have changed
            self.check_probe.setChecked(place[5]); self.check_ramp_up.setChecked(place[11])
            self.spin_pause.setValue(place[12]); self.combo_side.setCurrentIndex(place[13])
        self.label_profile.setText(p["note"])
        if name == "Healthy":
            self._healthy = None

    def get_params(self):
        patterns = [p for p in PATTERNS if self.checks[p].isChecked()] or ["crushing"]
        return dict(x_start_mm=self.spin_x.value(), y_start_mm=self.spin_y.value(), z_start_mm=self.spin_z.value(),
                    opening_mm=self.spin_opening.value(), bite_depth_mm=self.spin_depth.value(),
                    lateral_scale=self.spin_lat.value(), side=1 if self.combo_side.currentIndex() == 0 else -1,
                    patterns=patterns, period_s=self.spin_period.value(), max_cycles=self.spin_cycles.value(),
                    dt=self.spin_dt.value(), force_limit_n=self.spin_limit.value(),
                    hard_stop_n=self.spin_hard.value(),
                    tare_samples=self.spin_tare.value(), lateral_feedback=self.check_lat.isChecked(),
                    fb_scale=self.spin_fb.value(), tare_margin_mm=self.spin_tare_margin.value(),
                    unloading_reflex=self.check_unload.isChecked(),
                    unload_hold=self.check_unload.isChecked() and self.check_unload_hold.isChecked(),
                    unload_closing_only=True,
                    unload_plan_closing=self.check_unload.isChecked() and self.check_unload_flat.isChecked(),
                    pause_every=self.spin_pause.value(),
                    probe_first_bite=self.check_probe.isChecked(),
                    force_ramp_up=self.check_ramp_up.isChecked(),
                    reflex_depth_step=True, stiffness_last_rise=True,            # always on
                    fw_report=True, fw_friction=True, fw_feedforward=True,       # always on
                    cycle_cv=self.spin_cv.value(), profile=self.combo_profile.currentText(),
                    start_open=self.check_start_open.isChecked(),
                    load_open_mm=self.spin_load_open.value() if self.check_load_open.isChecked() else 0.0,
                    thick_food=self.check_load_open.isChecked() and self.check_thick.isChecked(),
                    lateral_grinding_only=self.check_lat_grind.isChecked(),
                    grind_rule=GRIND_RULES[self.combo_grind.currentIndex()],
                    grind_threshold=(0.0, self.spin_grind_f.value(), self.spin_grind_k.value())[self.combo_grind.currentIndex()],
                    run_tag=self._run_tag())

    def _run_tag(self):
        tag = clean_run_tag(self.edit_tag.text())
        CoupledCPGDialog._last_run_tag = tag
        return tag
