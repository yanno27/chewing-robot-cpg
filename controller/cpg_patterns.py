"""Chewing cycles: a recorded cycle (patterns/<name>.csv) fitted as harmonics of the oscillator's phase."""
import os

import numpy as np
import pandas as pd

PATTERN_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "patterns")
RECORD_RATE_HZ = 120.0     # sample rate of the recorded cycles
N_HARMONICS    = 8         # harmonics used to fit each degree of freedom


class Pattern:
    """A recorded cycle, fitted as harmonics of the phase. z is normalised to
    [-1, 0] (0 = closed, -1 = widest open); x is kept in mm."""

    def __init__(self, name):
        d = pd.read_csv(os.path.join(PATTERN_DIR, name + ".csv"))
        self.name = name
        self.duration_s = len(d) / RECORD_RATE_HZ
        th = 2 * np.pi * np.arange(len(d)) / len(d)              # recorded cycles start and end closed
        self.opening_mm = float(-d.z_mm.min())
        self.cz = self._fit(th, d.z_mm.values / self.opening_mm)
        self.cx = self._fit(th, d.x_mm.values)
        self.cy = self._fit(th, d.y_mm.values / self.opening_mm)   # front-back, normalised like z
        # phase of the widest opening: the bite depth only changes there (no jump)
        grid = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
        self.theta_open = float(grid[np.argmin(self.z(grid))])
        self.fit_error_mm = float(np.sqrt(np.mean((self.z(th) * self.opening_mm - d.z_mm.values) ** 2)))

    @staticmethod
    def _basis(th):
        th = np.atleast_1d(th)
        cols = [np.ones_like(th)]
        for k in range(1, N_HARMONICS + 1):
            cols += [np.cos(k * th), np.sin(k * th)]
        return np.stack(cols, axis=-1)

    def _fit(self, th, y):
        return np.linalg.lstsq(self._basis(th), y, rcond=None)[0]

    def z(self, th, coeffs=None):
        return self._basis(th) @ (self.cz if coeffs is None else coeffs)

    def x(self, th, coeffs=None):
        return self._basis(th) @ (self.cx if coeffs is None else coeffs)

    def y(self, th, coeffs=None):
        return self._basis(th) @ (self.cy if coeffs is None else coeffs)
