"""PC interface of the chewing robot: serial link to the Teensy, manual commands, and the chewing controllers.

    python jaw_gui.py [--port PORT]

Extended from the GUI of the original robot (Bdg9/RoboticsJawArduino) with the force-limited wave, the CPG and the
coupled CPG controllers. Controller runs are saved in force_run_results/, the plots of "Stop" in gui_results/, both in
the folder the GUI is started from.
"""
import argparse
import sys
import serial
import serial.tools.list_ports
import threading
import collections
import os
import time
import re
import matplotlib.pyplot as plt
import csv
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QPushButton, QComboBox,
    QLabel, QVBoxLayout, QWidget, QHBoxLayout,
    QDialog, QGridLayout, QTextEdit, QFormLayout, QSpinBox
)
from PyQt5.QtCore import Qt, QTimer, QEvent, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QTextCursor
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from force_control import ForceController, ForceControlDialog, Z_HOME
from cpg_control import CPGController, CPGParamsDialog
from cpg_coupled import CoupledCPGController
from cpg_dialog import CoupledCPGDialog

RESULTS_DIR = "gui_results"   # plots and data saved by "Stop"
TEENSY_VID = 0x16C0

FORCE_LINE = re.compile(r"Total Force - X:\s*([^,]+),\s*Y:\s*([^,]+),\s*Z:\s*([^,]+),\s*Time:\s*(\d+)")
# jaw_code_v5 position report: six measured lengths, six targets, six PWM values, firmware time
POS_LINE   = re.compile(r"Pos - L:\s*((?:[-\d.]+,\s*){6})T:\s*((?:[-\d.]+,\s*){6})U:\s*((?:-?\d+,\s*){6})Time:\s*(\d+)")
POSE_LINE  = re.compile(r"Pose:\s*x:\s*([^,]+),\s*y:\s*([^,]+),\s*z:\s*([^,]+),"
                        r"\s*roll:\s*([^,]+),\s*pitch:\s*([^,]+),\s*yaw:\s*([^,]+),\s*time:\s*(\d+)")


def find_serial_port():
    """Port of the connected Teensy, or None."""
    ports = serial.tools.list_ports.comports()
    for p in ports:
        if p.vid == TEENSY_VID:
            return p.device
    for p in ports:
        if "usbmodem" in p.device or "usbserial" in p.device:
            return p.device
    return None


class DynamicCombo(QComboBox):
    popupAboutToBeShown = pyqtSignal()

    def showPopup(self):
        self.popupAboutToBeShown.emit()
        super().showPopup()


class SerialReader(threading.Thread):
    def __init__(self, port, baudrate, callback):
        super().__init__(daemon=True)
        self.serial = serial.Serial(port, baudrate, timeout=1)
        self.callback = callback
        self._running = True

    def run(self):
        # Reads everything waiting in one call and splits it into lines here: the
        # firmware sends several lines per millisecond, and reading them one by one
        # (readline fetches byte by byte) fell behind -- the Teensy then blocks on
        # Serial.print and its loop, including command handling, slows down.
        # The callback runs in this thread, so it must not touch Qt widgets.
        # Latency diagnostics travel with each line: when it was read on the PC,
        # how many bytes were still queued behind it in the OS buffer, and the
        # recent byte rate -- backlog / rate is how old the line already was.
        rate_bytes, rate_t0, byte_rate = 0, time.monotonic(), 0.0
        pending = b""
        while self._running:
            try:
                chunk = self.serial.read(self.serial.in_waiting or 1)   # waits (timeout) only when idle
            except (serial.SerialException, OSError, TypeError, AttributeError):
                if not self._running:
                    break                  # port closed by stop()
                raise
            if not chunk:
                continue
            t_rx = time.monotonic()
            backlog = self.serial.in_waiting
            rate_bytes += len(chunk)
            if t_rx - rate_t0 >= 0.5:
                byte_rate = rate_bytes / (t_rx - rate_t0)
                rate_bytes, rate_t0 = 0, t_rx
            *lines, pending = (pending + chunk).split(b"\n")
            for raw in lines:
                try:
                    self.callback(raw.decode(errors="replace").strip(), t_rx, backlog, byte_rate)
                except ValueError:
                    pass                   # garbled line (e.g. cut at connect): skip it, keep reading

    def write(self, message):
        self.serial.write((message + "\n").encode())

    def stop(self):
        self._running = False
        self.serial.close()


class CalibrationWindow(QDialog):
    def __init__(self, send_command):
        super().__init__()
        self.setWindowTitle("Calibration")
        self.send_command = send_command
        self.setModal(True)

        layout = QVBoxLayout()
        form_layout = QFormLayout()

        self.x_spin = QSpinBox()
        self.x_spin.setRange(-1000, 1000)
        self.x_spin.setValue(0)
        self.x_spin.valueChanged.connect(self.send_position)

        self.y_spin = QSpinBox()
        self.y_spin.setRange(-1000, 1000)
        self.y_spin.setValue(0)
        self.y_spin.valueChanged.connect(self.send_position)

        self.z_spin = QSpinBox()
        self.z_spin.setRange(325, 474)
        self.z_spin.setValue(325)
        self.z_spin.valueChanged.connect(self.send_position)

        form_layout.addRow("X (mm):", self.x_spin)
        form_layout.addRow("Y (mm):", self.y_spin)
        form_layout.addRow("Z (mm):", self.z_spin)

        layout.addLayout(form_layout)

        set_origin_button = QPushButton("Set Origin")
        set_origin_button.clicked.connect(self.set_origin)
        layout.addWidget(set_origin_button)

        self.setLayout(layout)
        self.resize(250, 150)

    def send_position(self):
        x = self.x_spin.value()
        y = self.y_spin.value()
        z = self.z_spin.value()
        self.send_command(f"set position:{x},{y},{z}")

    def set_origin(self):
        x = self.x_spin.value()
        y = self.y_spin.value()
        z = self.z_spin.value()
        self.send_command(f"set origin:{x},{y},{z}")


class RobotGUI(QMainWindow):
    logSignal = pyqtSignal(str)
    coupledPauseSignal = pyqtSignal(bool)      # the coupled CPG run is held (True) / running again (False)

    def __init__(self, port):
        super().__init__()
        self.setWindowTitle("X-Jaw")

        self._data_lock       = threading.Lock()
        self.actuator_data    = []
        self.pose_data        = collections.deque(maxlen=10000)
        self.force_data_total = collections.deque(maxlen=10000)
        self._prev_fw_time    = None   # firmware timestamp of the previous force line (loop period diagnostic)
        self._force_seq       = 0      # running number of force samples, see _get_raw_force_since
        self.position_data    = collections.deque(maxlen=20000)   # firmware position reports (jaw_code_v5)
        self.fw_config        = None   # last "Config: ..." line of the firmware, with the time it came

        self._force_ctrl       = None
        self._cpg_ctrl         = None
        self._coupled_ctrl     = None
        self.last_calibrated_x = 0.0
        self.last_calibrated_y = 15.0
        self.last_calibrated_z = Z_HOME

        main_layout = QVBoxLayout()
        grid_layout = QGridLayout()
        grid_layout.setHorizontalSpacing(20)
        grid_layout.setVerticalSpacing(10)

        self.start_button = QPushButton("Start")
        self.start_button.setFixedSize(100, 50)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setFixedSize(100, 50)

        self.force_button = QPushButton("Force\nControl")
        self.force_button.setFixedSize(100, 50)
        self.force_button.setToolTip("Run the force-limited wave controller")
        self.force_button.setStyleSheet(
            "QPushButton { background-color: #7d3c98; color: white; "
            "border-radius: 4px; font-weight: bold; }"
            "QPushButton:hover { background-color: #6c3483; }"
            "QPushButton:disabled { background-color: #888; }"
        )

        self.cpg_button = QPushButton("CPG\nControl")
        self.cpg_button.setFixedSize(100, 50)
        self.cpg_button.setToolTip("Single-oscillator CPG: reflex within a bite, bite depth learned from bite to bite")
        self.cpg_button.setStyleSheet(
            "QPushButton { background-color: #b9770e; color: white; "
            "border-radius: 4px; font-weight: bold; }"
            "QPushButton:hover { background-color: #9a640c; }"
            "QPushButton:disabled { background-color: #888; }"
        )

        self.coupled_button = QPushButton("Coupled\nCPG")
        self.coupled_button.setFixedSize(100, 50)
        self.coupled_button.setToolTip("Three coupled oscillators (z, x, y) with cycle shapes fitted to recorded human cycles")
        self.coupled_button.setStyleSheet(
            "QPushButton { background-color: #1e8449; color: white; "
            "border-radius: 4px; font-weight: bold; }"
            "QPushButton:hover { background-color: #196f3d; }"
            "QPushButton:disabled { background-color: #888; }"
        )

        self.pause_button = QPushButton("Pause")
        self.pause_button.setFixedSize(100, 50)
        self.pause_button.setToolTip("Coupled CPG: pause at the next widest opening to fold or turn the food by hand;\n"
                                     "Resume goes on. (The dialog can also pause automatically every N bites.)")
        self.pause_button.setEnabled(False)

        self.calibrate_button = QPushButton("Calibrate")

        self.trajectory_label    = QLabel("Trajectory:")
        self.trajectory_dropdown = DynamicCombo()
        self.trajectory_dropdown.addItem("‑‑ click to load from SD card ‑‑")
        self.trajectory_dropdown.view().window().setWindowFlags(
            self.trajectory_dropdown.view().window().windowFlags() | Qt.Popup)

        self.speed_label = QLabel("Time interval between waypoints:")
        self.speed_spin  = QSpinBox()
        self.speed_spin.setRange(0, 5000)
        self.speed_spin.setValue(100)
        self.speed_spin.setFixedSize(80, 25)
        self.speed_spin.setSuffix(" ms")

        self.canvas_3d = FigureCanvas(Figure(figsize=(4, 3)))
        self.ax3d = self.canvas_3d.figure.add_subplot(111, projection='3d')

        self.error_console = QTextEdit()
        self.error_console.setReadOnly(True)
        self.error_console.setFixedHeight(200)
        self.error_console.setPlaceholderText("Console output / errors...")

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.start_button)
        button_layout.addWidget(self.stop_button)
        button_layout.addWidget(self.force_button)
        button_layout.addWidget(self.cpg_button)
        button_layout.addWidget(self.coupled_button)
        button_layout.addWidget(self.pause_button)
        grid_layout.addLayout(button_layout, 0, 0, 2, 1)

        traj_layout = QHBoxLayout()
        traj_layout.addWidget(self.trajectory_label)
        traj_layout.addWidget(self.trajectory_dropdown)
        traj_layout.addStretch()
        traj_layout.addWidget(self.calibrate_button)
        grid_layout.addLayout(traj_layout, 0, 1)

        speed_layout = QHBoxLayout()
        speed_layout.addWidget(self.speed_label)
        speed_layout.addWidget(self.speed_spin)
        speed_layout.addStretch()
        grid_layout.addLayout(speed_layout, 1, 1)

        main_layout.addLayout(grid_layout)
        main_layout.addWidget(self.error_console)

        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

        # Lines are parsed in the reader thread (handle_serial_data only fills the
        # lock-protected buffers): one Qt event per line flooded the GUI thread.
        self.serial = SerialReader(port, 115200, self.handle_serial_data)
        self.serial.start()

        self.start_button.clicked.connect(self.send_start)
        self.stop_button.clicked.connect(self.send_stop)
        self.calibrate_button.clicked.connect(self.open_calibration_window)
        self.force_button.clicked.connect(self.toggle_force_control)
        self.cpg_button.clicked.connect(self.toggle_cpg_control)
        self.coupled_button.clicked.connect(self.toggle_coupled_control)
        self.pause_button.clicked.connect(self.toggle_coupled_pause)
        self.coupledPauseSignal.connect(self._on_coupled_pause)
        self.speed_spin.valueChanged.connect(self.send_speed)
        self.trajectory_dropdown.activated.connect(self.send_trajectory)
        self.trajectory_dropdown.popupAboutToBeShown.connect(self.load_trajectory_files)
        self.logSignal.connect(self._on_controller_log)

        self.data          = []
        self.pending_files = None


    # ── Event filter ──────────────────────────────────────────────────────
    def eventFilter(self, source, event):
        if source == self.trajectory_dropdown.view() and event.type() == QEvent.Show:
            self.load_trajectory_files()
        return super().eventFilter(source, event)

    # ── Trajectory helpers ────────────────────────────────────────────────
    def load_trajectory_files(self):
        self.pending_files = None
        self.serial.write("list_csv_files")
        QTimer.singleShot(500, self.update_trajectory_files)

    def update_trajectory_files(self):
        self.trajectory_dropdown.clear()
        if self.pending_files:
            for filename in self.pending_files:
                self.trajectory_dropdown.addItem(filename)
        else:
            self.trajectory_dropdown.addItem("No files found")

    # ── Motion commands ───────────────────────────────────────────────────
    def send_start(self):
        self.serial.write("start")
        self.log("Sent: start")

    def send_stop(self):
        self.serial.write("stop")
        self.log("Sent: stop")
        self.generate_plots()
        self.generateForcePlots()

    def open_calibration_window(self):
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(False)
        self.calibrate_button.setEnabled(False)

        self.serial.write("calibrate")

        self.cal_window = CalibrationWindow(self.serial.write)
        self.cal_window.setModal(True)
        self.cal_window.exec()

        self.last_calibrated_z = self.cal_window.z_spin.value()
        self.log(f"Calibration complete. Last z position: {self.last_calibrated_z} mm")

        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(True)
        self.calibrate_button.setEnabled(True)

        self.serial.write("stop")

    def send_trajectory(self):
        filename = self.trajectory_dropdown.currentText()
        self.serial.write(f"trajectory:{filename}")
        self.log(f"Sent: trajectory:{filename}")

    def send_speed(self):
        value = self.speed_spin.value()
        self.serial.write(f"set fixed interval:{value}")
        self.log(f"Sent: set fixed interval:{value}")

    # ── Serial data parsing ───────────────────────────────────────────────
    def handle_serial_data(self, line, t_rx=0.0, backlog=0, byte_rate=0.0):
        """Runs in the SerialReader thread: no Qt widget access here."""
        if line.startswith("Total Force - X:"):
            match = FORCE_LINE.match(line)
            if match:
                fw_time = int(match.group(4))
                data = {
                    "Fx":   float(match.group(1)),
                    "Fy":   float(match.group(2)),
                    "Fz":   float(match.group(3)),
                    "time": fw_time,
                    # latency diagnostics (see SerialReader.run)
                    "t_rx":      t_rx,
                    "t_handled": time.monotonic(),
                    "backlog":   backlog,
                    "byte_rate": byte_rate,
                    "fw_dt":     fw_time - self._prev_fw_time if self._prev_fw_time is not None else 0,
                }
                self._prev_fw_time = fw_time
                with self._data_lock:
                    self._force_seq += 1
                    data["seq"] = self._force_seq
                    self.force_data_total.append(data)
            return

        if line.startswith("Pos - L:"):
            match = POS_LINE.match(line)
            if match:
                nums = lambda g: [float(v) for v in match.group(g).split(",") if v.strip()]
                data = {"L": nums(1), "T": nums(2), "U": nums(3), "time": int(match.group(4)), "t_rx": t_rx}
                with self._data_lock:
                    self.position_data.append(data)
            return

        if line.startswith("Config:") or line.startswith("Error: Invalid config"):
            if line.startswith("Config:"):
                self.fw_config = (line, time.monotonic())
            self.logSignal.emit("Firmware " + line if line.startswith("Config:") else line)   # signal: safe from this thread
            return

        if line.startswith("Pose:"):
            match = POSE_LINE.match(line)
            if match:
                data = {
                    "x":     float(match.group(1)),
                    "y":     float(match.group(2)),
                    "z":     float(match.group(3)),
                    "roll":  float(match.group(4)),
                    "pitch": float(match.group(5)),
                    "yaw":   float(match.group(6)),
                    "time":  int(match.group(7))
                }
                with self._data_lock:
                    self.pose_data.append(data)

    # ── Logging ───────────────────────────────────────────────────────────
    def log(self, message):
        timestamp    = time.strftime("[%H:%M:%S] ")
        full_message = timestamp + message
        if message.startswith("Warning"):
            colored = f'<p style="color: orange; margin: 0;">{full_message}</p>'
        elif message.startswith("Error"):
            colored = f'<p style="color: red; margin: 0;">{full_message}</p>'
        else:
            colored = f'<p style="margin: 0;">{full_message}</p>'
        self.error_console.append(colored)
        self.error_console.moveCursor(QTextCursor.End)

    # ── Live force accessors ──────────────────────────────────────────────
    def _get_raw_force(self):
        """Return latest raw force dict {Fx, Fy, Fz}. Acquires lock internally."""
        with self._data_lock:
            if self.force_data_total:
                return dict(self.force_data_total[-1])
        return None

    def _get_position_latest(self):
        """Latest firmware position report {L, T, U, time, t_rx}, or None (jaw_code_v4, or report off)."""
        with self._data_lock:
            if not self.position_data or time.monotonic() - self.position_data[-1]["t_rx"] > 0.5:
                return None            # nothing, or an old report (the report is off now): not a measurement
            return dict(self.position_data[-1])

    def _get_fw_config(self):
        """(last "Config: ..." line of the firmware, PC time it arrived), or None."""
        return self.fw_config

    def _get_raw_force_since(self, seq):
        """Every raw force dict received after sample number seq (oldest first);
        only the latest one when seq is None. Acquires lock internally."""
        with self._data_lock:
            if not self.force_data_total:
                return []
            if seq is None:
                return [dict(self.force_data_total[-1])]
            out = []
            for d in reversed(self.force_data_total):
                if d.get("seq", 0) <= seq:
                    break
                out.append(dict(d))
        return out[::-1]

    @pyqtSlot(str)
    def _on_controller_log(self, message):
        if "CONTACT" in message:
            colored = (
                f'<p style="color: #e67e22; margin: 0; font-family: Menlo, Consolas, monospace;">'
                f'{message}</p>'
            )
        elif message.startswith("──"):
            colored = (
                f'<p style="color: #27ae60; margin: 0; font-family: Menlo, Consolas, monospace;">'
                f'<b>{message}</b></p>'
            )
        else:
            colored = f'<p style="margin: 0; font-family: Menlo, Consolas, monospace;">{message}</p>'
        self.error_console.append(colored)
        self.error_console.moveCursor(QTextCursor.End)

    # ── Force control ─────────────────────────────────────────────────────
    def toggle_force_control(self):
        if self._force_ctrl is not None and self._force_ctrl.is_alive():
            self._force_ctrl.stop()
            self._force_ctrl.join(timeout=2.0)
            self._force_ctrl = None
            self.log("Force controller stopped by user.")
            self._reset_force_button()
        else:
            dlg = ForceControlDialog(self)
            if dlg.exec() != QDialog.Accepted:
                return
            params = dlg.get_params()

            if self._force_ctrl is not None:
                self._force_ctrl.stop()
                self._force_ctrl.join(timeout=2.0)

            with self._data_lock:
                self.force_data_total.clear()

            # the firmware accepts live positions in its admittance state
            self.serial.write("admittance")
            self.log("Sent: admittance")

            self._force_ctrl = ForceController(
                log_callback       = self.logSignal.emit,
                stop_callback      = self._on_force_finished,
                send_command       = self.serial.write,
                raw_force_callback = self._get_raw_force,
                data_lock          = self._data_lock,
                **params
            )
            self._force_ctrl.start()
            self.force_button.setText("Stop\nForce")
            self.force_button.setStyleSheet(
                "QPushButton { background-color: #c0392b; color: white; "
                "border-radius: 4px; font-weight: bold; }"
                "QPushButton:hover { background-color: #96281b; }"
            )

    def _on_force_finished(self):
        self.logSignal.emit("── Force controller loop complete ──")
        self._force_ctrl = None
        QTimer.singleShot(0, self._reset_force_button)

    def _reset_force_button(self):
        self.force_button.setText("Force\nControl")
        self.force_button.setStyleSheet(
            "QPushButton { background-color: #7d3c98; color: white; "
            "border-radius: 4px; font-weight: bold; }"
            "QPushButton:hover { background-color: #6c3483; }"
        )

    # ── CPG control ───────────────────────────────────────────────────────
    def toggle_cpg_control(self):
        if self._cpg_ctrl is not None and self._cpg_ctrl.is_alive():
            self._cpg_ctrl.stop()
            self._cpg_ctrl.join(timeout=3.0)
            self._cpg_ctrl = None
            self.log("CPG controller stopped by user.")
            self._reset_cpg_button()
        else:
            dlg = CPGParamsDialog(self)
            if dlg.exec() != QDialog.Accepted:
                return
            params = dlg.get_params()

            if self._cpg_ctrl is not None:
                self._cpg_ctrl.stop()
                self._cpg_ctrl.join(timeout=3.0)

            with self._data_lock:
                self.force_data_total.clear()

            # Firmware only accepts `set position` in CALIBRATING/ADMITTANCE,
            # and refuses MOVING -> ADMITTANCE, so stop first.
            self.serial.write("stop")
            self.serial.write("admittance")
            self.log("Sent: stop, admittance")

            self._cpg_ctrl = CPGController(
                log_callback       = self.logSignal.emit,
                stop_callback      = self._on_cpg_finished,
                send_command       = self.serial.write,
                force_samples_callback = self._get_raw_force_since,
                data_lock          = self._data_lock,
                **params
            )
            self._cpg_ctrl.start()
            self.cpg_button.setText("Stop\nCPG")
            self.cpg_button.setStyleSheet(
                "QPushButton { background-color: #c0392b; color: white; "
                "border-radius: 4px; font-weight: bold; }"
                "QPushButton:hover { background-color: #96281b; }"
            )

    def _on_cpg_finished(self):
        self.logSignal.emit("── CPG controller loop complete ──")
        self._cpg_ctrl = None
        QTimer.singleShot(0, self._reset_cpg_button)

    def _reset_cpg_button(self):
        self.cpg_button.setText("CPG\nControl")
        self.cpg_button.setStyleSheet(
            "QPushButton { background-color: #b9770e; color: white; "
            "border-radius: 4px; font-weight: bold; }"
            "QPushButton:hover { background-color: #9a640c; }"
        )

    # ── Coupled CPG control ───────────────────────────────────────────────
    def toggle_coupled_control(self):
        if self._coupled_ctrl is not None and self._coupled_ctrl.is_alive():
            self._coupled_ctrl.stop()
            self._coupled_ctrl.join(timeout=3.0)
            self._coupled_ctrl = None
            self.log("Coupled CPG controller stopped by user.")
            self._reset_coupled_button()
            return
        dlg = CoupledCPGDialog(self)
        if dlg.exec() != QDialog.Accepted:
            return
        params = dlg.get_params()
        with self._data_lock:
            self.force_data_total.clear()
        # Firmware only accepts `set position` in CALIBRATING/ADMITTANCE, so stop first.
        self.serial.write("stop")
        self.serial.write("admittance")
        self.log("Sent: stop, admittance")
        self._coupled_ctrl = CoupledCPGController(
            log_callback           = self.logSignal.emit,
            stop_callback          = self._on_coupled_finished,
            send_command           = self.serial.write,
            force_samples_callback = self._get_raw_force_since,
            data_lock              = self._data_lock,
            position_callback      = self._get_position_latest,
            fw_config_callback     = self._get_fw_config,
            pause_callback         = self.coupledPauseSignal.emit,
            **params
        )
        self._coupled_ctrl.start()
        self._on_coupled_pause(False)
        self.pause_button.setEnabled(True)
        self.coupled_button.setText("Stop\nCoupled")
        self.coupled_button.setStyleSheet(
            "QPushButton { background-color: #c0392b; color: white; "
            "border-radius: 4px; font-weight: bold; }"
            "QPushButton:hover { background-color: #96281b; }"
        )

    def _on_coupled_finished(self):
        self.logSignal.emit("── Coupled CPG controller loop complete ──")
        self._coupled_ctrl = None
        QTimer.singleShot(0, self._reset_coupled_button)

    def toggle_coupled_pause(self):
        ctrl = self._coupled_ctrl
        if ctrl is None or not ctrl.is_alive():
            return
        if ctrl._paused:
            ctrl.resume()
            self.pause_button.setText("Resuming...")
        else:
            ctrl.request_pause()
            self.pause_button.setText("Pausing at\nwidest opening")
            self.log("Coupled CPG: pause requested -- the jaw stops at the next widest opening.")

    def _on_coupled_pause(self, paused):
        if paused:
            self.pause_button.setText("Resume")
            self.pause_button.setStyleSheet("QPushButton { background-color: #d35400; color: white; "
                                            "border-radius: 4px; font-weight: bold; }")
        else:
            self.pause_button.setText("Pause")
            self.pause_button.setStyleSheet("")

    def _reset_coupled_button(self):
        self.pause_button.setEnabled(False)
        self._on_coupled_pause(False)
        self.coupled_button.setText("Coupled\nCPG")
        self.coupled_button.setStyleSheet(
            "QPushButton { background-color: #1e8449; color: white; "
            "border-radius: 4px; font-weight: bold; }"
            "QPushButton:hover { background-color: #196f3d; }"
        )

    # ── Plot generation ───────────────────────────────────────────────────
    def _result_path(self, name):
        os.makedirs(RESULTS_DIR, exist_ok=True)
        return os.path.join(RESULTS_DIR, name)

    def generate_plots(self):
        if not self.actuator_data and not self.pose_data:
            self.log("No actuator or pose data captured for plotting.")
            return

        base_filename = self.trajectory_dropdown.currentText().strip()
        base_filename = base_filename.replace(" ", "_")
        filename  = base_filename.replace(".csv", "")
        speed     = self.speed_spin.value()
        timestamp = time.strftime("%Y%m%d-%H%M%S")

        with self._data_lock:
            pose_snapshot = list(self.pose_data)

        fig1, axs1 = plt.subplots(3, 2, figsize=(10, 8))
        axs1 = axs1.flatten()
        for i in range(6):
            act_data = [d for d in self.actuator_data if d["actuator"] == i]
            if act_data:
                t0     = act_data[0]["time"]
                times  = [(d["time"] - t0) / 1000 for d in act_data]
                axs1[i].plot(times, [d["target_length"]  for d in act_data], label="Target Length")
                axs1[i].plot(times, [d["current_length"] for d in act_data], label="Current Length")
                axs1[i].set_title(f"Actuator {i}")
                axs1[i].set_xlabel("Time (s)")
                axs1[i].set_ylabel("Length (mm)")
                axs1[i].legend()
            else:
                axs1[i].text(0.5, 0.5, "No Data", ha="center")
                axs1[i].set_title(f"Actuator {i}")
        fig1.tight_layout()
        lengths_fn = self._result_path(f"{filename}_{speed}_ms_lengths_{timestamp}.png")
        fig1.savefig(lengths_fn)
        self.log(f"Saved lengths plot: {lengths_fn}")

        fig2, axs2 = plt.subplots(3, 2, figsize=(10, 8))
        axs2 = axs2.flatten()
        for i in range(6):
            act_data = [d for d in self.actuator_data if d["actuator"] == i]
            if act_data:
                t0    = act_data[0]["time"]
                times = [(d["time"] - t0) / 1000 for d in act_data]
                axs2[i].plot(times, [d["speed"] for d in act_data], label="Speed", color="green")
                axs2[i].set_title(f"Actuator {i}")
                axs2[i].set_xlabel("Time (s)")
                axs2[i].set_ylabel("Speed")
                axs2[i].legend()
            else:
                axs2[i].text(0.5, 0.5, "No Data", ha="center")
                axs2[i].set_title(f"Actuator {i}")
        fig2.tight_layout()
        speeds_fn = self._result_path(f"{filename}_{speed}_ms_speeds_{timestamp}.png")
        fig2.savefig(speeds_fn)
        self.log(f"Saved speeds plot: {speeds_fn}")

        dims = ["x", "y", "z", "roll", "pitch", "yaw"]
        unit = ["mm", "mm", "mm", "rad", "rad", "rad"]
        fig3, axs3 = plt.subplots(3, 2, figsize=(10, 8))
        axs3 = axs3.flatten()
        for idx, dim in enumerate(dims):
            if pose_snapshot:
                t0    = pose_snapshot[0]["time"]
                times = [(d["time"] - t0) / 1000 for d in pose_snapshot]
                axs3[idx].plot(times, [d[dim] for d in pose_snapshot], label=dim, color="red")
                axs3[idx].set_title(dim)
                axs3[idx].set_xlabel("Time (s)")
                axs3[idx].set_ylabel(f"{dim} ({unit[idx]})")
                axs3[idx].legend()
            else:
                axs3[idx].text(0.5, 0.5, "No Data", ha="center")
                axs3[idx].set_title(dim)
        fig3.tight_layout()
        pose_fn = self._result_path(f"{filename}_{speed}_ms_pose_{timestamp}.png")
        fig3.savefig(pose_fn)
        self.log(f"Saved pose plot: {pose_fn}")

        actuator_csv = self._result_path(f"{filename}_{speed}_ms_actuator_data_{timestamp}.csv")
        with open(actuator_csv, mode='w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=["actuator", "speed", "target_length", "current_length", "time"])
            writer.writeheader()
            writer.writerows(self.actuator_data)
        self.log(f"Saved actuator CSV: {actuator_csv}")

        pose_csv = self._result_path(f"{filename}_{speed}_ms_pose_data_{timestamp}.csv")
        with open(pose_csv, mode='w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=["x", "y", "z", "roll", "pitch", "yaw", "time"])
            writer.writeheader()
            writer.writerows(pose_snapshot)
        self.log(f"Saved pose CSV: {pose_csv}")

        plt.close(fig1)
        plt.close(fig2)
        plt.close(fig3)

        self.actuator_data.clear()
        with self._data_lock:
            self.pose_data.clear()

    def generateForcePlots(self):
        with self._data_lock:
            if not self.force_data_total:
                self.log("No force data captured for plotting.")
                return
            force_snapshot = list(self.force_data_total)

        base_filename = self.trajectory_dropdown.currentText().strip().replace(" ", "_")
        filename  = base_filename.replace(".csv", "")
        speed     = self.speed_spin.value()
        timestamp = time.strftime("%Y%m%d-%H%M%S")

        fig, axs = plt.subplots(3, 1, figsize=(10, 8))
        axs = axs.flatten()
        t0  = force_snapshot[0]["time"]
        for idx, dim in enumerate(["Fx", "Fy", "Fz"]):
            times  = [(d["time"] - t0) / 1000 for d in force_snapshot]
            values = [d[dim] for d in force_snapshot]
            axs[idx].plot(times, values, label=dim, color="blue")
            axs[idx].set_title(f"Total Force - {dim}")
            axs[idx].set_xlabel("Time (s)")
            axs[idx].set_ylabel(f"{dim} (N)")
            axs[idx].legend()
        fig.tight_layout()
        force_fn = self._result_path(f"{filename}_{speed}_ms_force_{timestamp}.png")
        fig.savefig(force_fn)
        self.log(f"Saved total force plot: {force_fn}")

        stable = [d for d in force_snapshot if d["time"] >= 30000]
        max_fz = max((d["Fz"] for d in stable), default=0)
        self.log(f"Max Z Force: {max_fz:.2f} N")

        force_csv = self._result_path(f"{filename}_{speed}_ms_force_data_{timestamp}.csv")
        with open(force_csv, mode='w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=["Fx", "Fy", "Fz", "time"])
            writer.writeheader()
            writer.writerows(force_snapshot)
        self.log(f"Saved force CSV: {force_csv}")

        plt.close('all')

        with self._data_lock:
            self.force_data_total.clear()

    def closeEvent(self, event):
        if self._force_ctrl is not None and self._force_ctrl.is_alive():
            self._force_ctrl.stop()
            self._force_ctrl.join(timeout=2.0)
        if self._coupled_ctrl is not None and self._coupled_ctrl.is_alive():
            self._coupled_ctrl.stop()
            self._coupled_ctrl.join(timeout=2.0)
        self.serial.stop()
        super().closeEvent(event)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PC interface of the chewing robot")
    parser.add_argument("--port", help="serial port of the Teensy (default: found by itself)")
    port = parser.parse_args().port or find_serial_port()
    if port is None:
        sys.exit("No Teensy found: check the USB cable, or give the port with --port.")
    app = QApplication(sys.argv[:1])
    window = RobotGUI(port)
    window.resize(900, 300)
    window.show()
    sys.exit(app.exec())
