"""The controller on a simulated jaw: no robot, no window, a run of half a minute takes a few seconds.

    python demo_without_robot.py                            # healthy preset, 10 bites of a stiff food, limit 30 N
    python demo_without_robot.py --preset TMD --stiffness 5 --limit 20 --cycles 15
    python demo_without_robot.py --patterns grinding_glide --break-at 40

The jaw follows each commanded position with a delay (first order, 0.07 s) and the food is a spring of --thickness mm
between the teeth; with --break-at it gives way once in each bite, when the force reaches that value. Only the vertical
force is simulated, the clock is simulated too, and the numbers are not those of a real food. The files are written to
--out (default demo_results/), in the format of the robot runs.
"""
import argparse
import os
import types

import numpy as np

import cpg_control as cc
import cpg_coupled as coupled
import platform_kinematics as pk
import run_records

TEETH_MM = 403.0      # commanded height at which the teeth touch
JAW_LAG_S = 0.07


class SimulatedRobot:
    """Clock, jaw, food and the firmware's answers. Time passes only when the controller sleeps."""

    def __init__(self, stiffness, thickness_mm, break_at_n=None):
        self.stiffness, self.surface, self.break_at = stiffness, TEETH_MM - thickness_mm, break_at_n
        self.t, self.seq, self.broken, self.config, self.sent = 0.0, 0, False, {}, []
        self.pose = np.array([0.0, 14.0, 380.0]); self.target = self.pose.copy(); self.samples = []

    def force(self):
        depth = self.pose[2] - self.surface
        if depth < -2.0:
            self.broken = False                                        # a new piece between the teeth
        F = self.stiffness * max(0.0, depth)
        if self.break_at and F >= self.break_at:
            self.broken = True
        return 0.1 * F if self.broken else F

    def sleep(self, seconds):
        for _ in range(max(1, int(round(seconds * 1000)))):            # 1 ms steps, one force sample each
            self.t += 0.001; self.seq += 1
            self.pose += (self.target - self.pose) * 0.001 / JAW_LAG_S
            self.samples.append(dict(seq=self.seq, time=int(self.t * 1000), Fx=0.0, Fy=0.0, Fz=self.force()))
        del self.samples[:-2000]

    def clock(self):
        """stands in for the time module in cpg_control.py"""
        import time
        return types.SimpleNamespace(monotonic=lambda: self.t, sleep=self.sleep, strftime=time.strftime)

    def write(self, command):
        self.sent.append((round(self.t, 3), command))
        if command.startswith("set position:"):
            self.target = np.array([float(v) for v in command.split(":")[1].split(",")])
        elif command == "config:reset=1":
            self.config = {}
        elif command.startswith("config:"):
            k, v = command[7:].split("="); self.config[k] = v

    def config_line(self):
        return "Config: " + " ".join(f"{k}={v}" for k, v in self.config.items()) + " ", self.t

    def samples_since(self, seq):
        return [s for s in self.samples if seq is None or s["seq"] > seq][-1 if seq is None else 0:]

    def position(self):
        return dict(L=[float(v) for v in pk.inverse(self.pose)], T=[float(v) for v in pk.inverse(self.target)], U=[0] * 6, time=int(self.t * 1000), t_rx=self.t)


def simulate(robot, out, log=print, **settings):
    """one run of the controller on the simulated robot; the run records go to the folder out"""
    cc.time = robot.clock(); run_records.RESULTS_DIR = out; os.makedirs(out, exist_ok=True)
    controller = coupled.CoupledCPGController(log_callback=log, stop_callback=lambda: None, send_command=robot.write, force_samples_callback=robot.samples_since,
                                              position_callback=robot.position, fw_config_callback=robot.config_line, **settings)
    controller.pause_callback = lambda paused: controller.resume() if paused else None       # nobody to change the food: go on at once
    controller.run()                                                    # in this thread: the clock is simulated
    return controller


if __name__ == "__main__":
    from cpg_settings import PROFILES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="Healthy human", choices=[p for p in PROFILES if "set" in PROFILES[p]])
    ap.add_argument("--patterns", nargs="+", default=["healthy_human_crushing"], help="names of files in patterns/; with two, the stiffness of the food chooses")
    ap.add_argument("--limit", type=float, default=30.0, help="force limit (N)")
    ap.add_argument("--cycles", type=int, default=10)
    ap.add_argument("--stiffness", type=float, default=25.0, help="of the food (N/mm)")
    ap.add_argument("--thickness", type=float, default=5.0, help="of the food (mm)")
    ap.add_argument("--break-at", type=float, help="force at which the food breaks (N)")
    ap.add_argument("--out", default="demo_results")
    a = ap.parse_args(); s = PROFILES[a.preset]["set"]
    simulate(SimulatedRobot(a.stiffness, a.thickness, a.break_at), a.out, x_start_mm=0.0, y_start_mm=14.0, z_start_mm=TEETH_MM - 4.0, opening_mm=s["opening"], bite_depth_mm=3.0, lateral_scale=s["lat"],
             side=1, patterns=a.patterns, period_s=s["period"], max_cycles=a.cycles, dt=0.025, force_limit_n=a.limit, hard_stop_n=200.0, probe_first_bite=False, force_ramp_up=False,
             start_open=True, lateral_grinding_only=True, grind_rule="stiffness", grind_threshold=15.0, run_tag="simulated")
