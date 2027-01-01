"""Test of the jaw_code_v5 position-loop options, in free air, from the firmware's own position
report. Run it after flashing jaw_code_v5.x and before the first run of the controller.

What it does (the jaw must be clear of everything: no food, nothing on the teeth):
  1. checks that the firmware is jaw_code_v5 ("config?");
  2. measures the noise of the position reading at rest, with the v4 filter and the fast one;
  3. for each set of options -- all off (= v4), fast filter, friction compensation, and (with
     --ff) the feed-forward -- runs
       a. a staircase: z up 1 mm and down 2 mm in 0.1 mm steps -> the deadband (how far the command
          has to come back before the actuators move), the error left at each step, and whether the
          motors hunt at rest;
       b. a cycle: z up and down by --amp in --period, three times (by default about the speed of a
          chewing cycle: the lag of the v4 loop depends on the speed) -> the lag of the measured length
          behind its target and the tracking error;
  4. estimates the motor's speed per PWM and the PWM at which it starts to move, and from them the
     settings to use (ff_gain, fric_pwm, err_on) and the lag to give the controller (FW_FF_LAG_S).
It ends, whatever happens, with "config:reset=1" (all options off) and the jaw back at the start pose.

Everything is saved in force_run_results/firmware_loop_<date-time>/: serial_log.txt (every line that
is not a force or position line), report.csv (every position report with the test phase), summary.txt.

Usage:
  python firmware_loop_test.py --x 0 --y 14 --z 380            (options off, filter, friction)
  python firmware_loop_test.py --x 0 --y 14 --z 380 --ff       (also the feed-forward)
  python firmware_loop_test.py --x 0 --y 14 --z 380 --ff --ff-gain 4.2 --fric-pwm 25
--z is a SAFE height with at least --amp + 1 mm of free travel above it (11 mm by default) and 2 mm below.
Safety: any vertical force above --max-force (default 15 N; there should be none in free air) sends
the jaw back to the start pose and stops the test. The firmware's own 200 N stop stays active.
"""
import argparse, csv, os, re, sys, threading, time
import numpy as np
import serial, serial.tools.list_ports

TEENSY_VID = 0x16C0
FORCE_LINE = re.compile(r"Total Force - X:\s*([^,]+),\s*Y:\s*([^,]+),\s*Z:\s*([^,]+),\s*Time:\s*(\d+)")
POS_LINE = re.compile(r"Pos - L:\s*((?:[-\d.]+,\s*){6})T:\s*((?:[-\d.]+,\s*){6})U:\s*((?:-?\d+,\s*){6})Time:\s*(\d+)")
V4_FILTER_DELAY_S, FAST_FILTER_DELAY_S = 0.045, 0.010      # how late the reported length is (Config.h filters)
CMD_DT = 0.025                                              # s between positions, as the controllers send them
STEP_MM, HOLD_S = 0.1, 0.7


def find_port():
    ports = serial.tools.list_ports.comports()
    for p in ports:
        if p.vid == TEENSY_VID:
            return p.device
    for p in ports:
        if "usbmodem" in p.device or "usbserial" in p.device:
            return p.device
    sys.exit("No Teensy found: give the port with --port.")


class Link:
    """Serial link: keeps every position report and the latest force; logs the other lines."""
    def __init__(self, port, log_path):
        self.ser = serial.Serial(port, 115200, timeout=0.2)
        self.lock = threading.Lock(); self.pos = []; self.fz = 0.0; self.fz_tare = None; self.lines = []
        self.phase = "start"; self.log = open(log_path, "w"); self.t0 = time.monotonic(); self.running = True
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        pending = b""
        while self.running:
            try:
                chunk = self.ser.read(self.ser.in_waiting or 1)
            except (serial.SerialException, OSError, TypeError):
                break
            *lines, pending = (pending + chunk).split(b"\n")
            for raw in lines:
                line = raw.decode(errors="replace").strip()
                if line.startswith("Pos - L:"):
                    m = POS_LINE.match(line)
                    if m:
                        f = lambda g: [float(v) for v in m.group(g).split(",") if v.strip()]
                        with self.lock:
                            self.pos.append((int(m.group(4)) / 1000.0, f(1), f(2), f(3), self.phase))
                elif line.startswith("Total Force"):
                    m = FORCE_LINE.match(line)
                    if m:
                        try: self.fz = float(m.group(3))
                        except ValueError: pass
                elif line and "Force - X" not in line:
                    with self.lock:
                        self.lines.append(line)
                    self.log.write(f"{time.monotonic() - self.t0:9.3f}  {line}\n")

    def send(self, cmd):
        self.log.write(f"{time.monotonic() - self.t0:9.3f}  > {cmd}\n"); self.ser.write((cmd + "\n").encode())

    def move(self, x, y, z):
        self.send(f"set position:{x:.2f},{y:.2f},{z:.2f}")

    def reply(self, cmd, starts, wait=1.5):
        """Send cmd and return the first new line that starts with `starts` (None if none comes)."""
        with self.lock: n0 = len(self.lines)
        self.send(cmd); t = time.monotonic()
        while time.monotonic() - t < wait:
            with self.lock: new = self.lines[n0:]
            hit = [l for l in new if l.startswith(starts)]
            if hit: return hit[0]
            time.sleep(0.02)
        return None

    def take(self, phase):
        """Start a new phase: reports from now on carry its name. Returns a function giving them."""
        with self.lock: self.phase = phase; n0 = len(self.pos)
        def get():
            with self.lock: rows = self.pos[n0:]
            return (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]),
                    np.array([r[3] for r in rows]))
        return get

    def close(self):
        self.running = False; time.sleep(0.3); self.ser.close(); self.log.close()


class Abort(Exception):
    pass


def wait(link, a, seconds):
    """Sleep, watching the force: in free air there should be none."""
    t = time.monotonic()
    while time.monotonic() - t < seconds:
        if link.fz_tare is not None and abs(link.fz - link.fz_tare) > a.max_force:
            link.move(a.x, a.y, a.z)
            raise Abort(f"vertical force {link.fz - link.fz_tare:.1f} N above {a.max_force:.0f} N: is something touching? Back at the start pose.")
        time.sleep(0.01)


def set_options(link, **opt):
    """config:reset, then the options given; True if the firmware confirms every one."""
    ok = link.reply("config:reset=1", "Config:") is not None
    for k, v in opt.items():
        r = link.reply(f"config:{k}={v}", ("Config:", "Error"))
        want = f"{float(v):.1f}" if k == "fric_pwm" else f"{float(v):.2f}" if k in ("ff_gain", "err_on", "err_off") else str(v)
        ok &= r is not None and f" {k}={want} " in r + " "
    return ok


def staircase(link, a, name, noise):
    get = link.take(name + " staircase")
    zs = [a.z + STEP_MM * i for i in range(1, 11)] + [a.z + 1.0 - STEP_MM * i for i in range(1, 21)]
    marks = []
    for z in zs:
        link.move(a.x, a.y, z); wait(link, a, HOLD_S); marks.append(len(get()[0]))
    link.move(a.x, a.y, a.z); wait(link, a, 1.5)
    t, L, T, U = get()
    if len(t) < 50:
        return None
    # the last quarter of each hold: at least 5 reports, never reaching back into the step before
    k = max(5, int(0.25 * HOLD_S / max(np.median(np.diff(t)), 1e-3)))
    ends = [(max(prev, m - k), m) for prev, m in zip([0] + marks[:-1], marks)]
    if any(i1 - i0 < 3 for i0, i1 in ends):
        return None                                                          # reports missing during a hold
    err = np.array([np.abs(T[i0:i1] - L[i0:i1]).mean(axis=0) for i0, i1 in ends])
    Lm = np.array([L[i0:i1].mean(axis=0) for i0, i1 in ends])
    top = Lm[9]; moved = np.abs(Lm[10:] - top).max(axis=1) > max(0.04, 4 * noise)
    dead = (int(np.argmax(moved)) + 1) * STEP_MM if moved.any() else None
    rev = 0
    for i0, i1 in ends:                                                      # PWM changing sign at rest = hunting
        for k6 in range(6):
            u = U[i0:i1, k6]; u = u[u != 0]
            rev += int((np.diff(np.sign(u)) != 0).sum())
    powered = float(np.mean([np.mean(U[i0:i1] != 0) for i0, i1 in ends]))
    return dict(mean_err=float(err.mean()), max_err=float(err.max()), dead=dead, reversals=rev, powered=powered)


def tracking(link, a, name, filter_delay):
    get = link.take(name + " cycle"); T_cyc = a.period; t0 = time.monotonic()
    while time.monotonic() - t0 < 3 * T_cyc:
        s = time.monotonic() - t0
        link.move(a.x, a.y, a.z + 0.5 * a.amp * (1 - np.cos(2 * np.pi * s / T_cyc))); wait(link, a, CMD_DT)
    link.move(a.x, a.y, a.z); wait(link, a, 1.5)
    t, L, T, U = get()
    if len(t) < 200:
        return None, (t, L, U)
    keep = t - t[0] > 0.5 * T_cyc; grid = np.arange(t[keep][0], t[keep][-1] - 0.5, 0.005)
    best = (1e9, 0.0)
    for shift in np.arange(-0.10, 0.45, 0.005):                              # L(t) against T(t - shift): negative = the jaw leads
        e = np.mean([np.sqrt(np.mean((np.interp(grid, t, L[:, k]) - np.interp(grid - shift, t, T[:, k])) ** 2)) for k in range(6)])
        if e < best[0]: best = (e, shift)
    rms = float(np.sqrt(np.mean((T[keep] - L[keep]) ** 2)))
    return dict(lag_reported=best[1], lag=best[1] - filter_delay, rms=rms, rms_shifted=best[0]), (t, L, U)


def identify(t, L, U):
    """Speed per PWM and the PWM at which the motor moves, from (PWM, measured speed) pairs."""
    v = np.gradient(L, t, axis=0); n = 10
    vs = np.array([np.convolve(v[:, k], np.ones(n) / n, "same") for k in range(6)]).T
    us = np.array([np.convolve(U[:, k], np.ones(n) / n, "same") for k in range(6)]).T
    m = (np.abs(us) > 25) & (np.abs(us) < 200) & (np.sign(us) == np.sign(vs))
    if m.sum() < 100:
        return None
    A = np.vstack([np.abs(us[m]), np.ones(m.sum())]).T
    km, c = np.linalg.lstsq(A, np.abs(vs[m]), rcond=None)[0]
    return dict(km=float(km), u0=float(-c / km) if km > 1e-4 else float("nan"), n=int(m.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port"); ap.add_argument("--x", type=float, default=0.0); ap.add_argument("--y", type=float, default=0.0)
    ap.add_argument("--z", type=float, required=True, help="safe start height, free air above and below")
    ap.add_argument("--amp", type=float, default=10.0, help="mm of the cycle (default 10: with the period, about the speed of a chewing cycle)")
    ap.add_argument("--period", type=float, default=3.75, help="s of the cycle (default 3.75)")
    ap.add_argument("--max-force", type=float, default=15.0)
    ap.add_argument("--ff", action="store_true", help="also test the velocity feed-forward")
    ap.add_argument("--ff-only", action="store_true", help="test the feed-forward WITHOUT the friction compensation (noisy position reading)")
    ap.add_argument("--ff-gain", type=float); ap.add_argument("--fric-pwm", type=float)
    ap.add_argument("--err-on", type=float); ap.add_argument("--err-off", type=float)
    ap.add_argument("--yes", action="store_true", help="do not ask before moving")
    a = ap.parse_args()
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "force_run_results", time.strftime("firmware_loop_%Y%m%d-%H%M%S"))
    os.makedirs(folder)
    link = Link(a.port or find_port(), os.path.join(folder, "serial_log.txt"))
    out = [f"Firmware loop test {time.strftime('%Y-%m-%d %H:%M:%S')}  port {link.ser.port}  start pose {a.x}, {a.y}, {a.z}"]
    say = lambda s: (out.append(s), print(s))
    try:
        time.sleep(1.0)
        cfg = link.reply("config?", "Config:")
        if cfg is None or "fw=jaw_code_v5" not in cfg:
            say("The firmware did not answer 'config?': this is not jaw_code_v5. Nothing tested."); return
        say("Firmware: " + cfg)
        if not a.yes:
            input("\nThe jaw will move in free air around the start pose. Nothing on the teeth, hands clear, then press Enter (Ctrl-C to cancel)... ")
        link.send("stop"); link.send("admittance"); set_options(link, report=1); link.move(a.x, a.y, a.z); time.sleep(5.0)
        link.fz_tare = link.fz

        # 2. noise at rest
        noise = {}
        for flt in (0, 1):
            set_options(link, report=1, filter=flt); wait(link, a, 0.5); get = link.take(f"noise filter={flt}"); wait(link, a, 3.0)
            t, L, T, U = get(); noise[flt] = float(L.std(axis=0).max()) if len(t) > 50 else float("nan")
        say(f"\nNoise of the measured length at rest (largest of the six, 1 sd): v4 filter {noise[0]:.3f} mm, fast filter {noise[1]:.3f} mm")
        err_on = a.err_on if a.err_on is not None else 0.20
        if 5 * noise[1] > err_on:
            say(f"  ** the noise is high for err_on = {err_on:.2f} mm: use --err-on {max(0.25, round(6 * noise[1], 2)):.2f} or the friction compensation may hunt")

        # 3. the options one by one
        fr = dict(friction=1, filter=1)
        if a.fric_pwm is not None: fr["fric_pwm"] = a.fric_pwm
        if a.err_on is not None: fr["err_on"] = a.err_on
        if a.err_off is not None: fr["err_off"] = a.err_off
        cases = [("all off (v4)", {}, V4_FILTER_DELAY_S), ("fast filter", dict(filter=1), FAST_FILTER_DELAY_S), ("friction + filter", fr, FAST_FILTER_DELAY_S)]
        if a.ff_only:                                   # no friction compensation: only the v4 loop plus the feed-forward
            cases = cases[:2]; ff = dict(filter=1, ff=1)
            if a.ff_gain is not None: ff["ff_gain"] = a.ff_gain
            cases.append(("filter + ff", ff, FAST_FILTER_DELAY_S))
        elif a.ff:
            ff = dict(fr, ff=1)
            if a.ff_gain is not None: ff["ff_gain"] = a.ff_gain
            cases.append(("friction + filter + ff", ff, FAST_FILTER_DELAY_S))
        results, ident = {}, None
        say(f"\n{'options':24s} | deadband mm | error left mm (mean / max) | PWM reversals at rest | motor on at rest | lag s (jaw) | cycle error rms mm")
        for name, opt, fdelay in cases:
            if not set_options(link, report=1, **opt):
                say(f"{name:24s} | the firmware did not confirm these options: skipped"); continue
            wait(link, a, 1.0)
            s = staircase(link, a, name, noise[1 if opt.get("filter") else 0]); tr, raw = tracking(link, a, name, fdelay)
            if name == "fast filter": ident = identify(*raw)
            results[name] = (s, tr)
            if s is None or tr is None:
                say(f"{name:24s} | position reports missing during the test: nothing computed (see report.csv)"); continue
            dead = f"{s['dead'] / 2:.2f}" if s["dead"] else "> 1.0"
            say(f"{name:24s} | {dead:>11s} | {s['mean_err']:10.2f} / {s['max_err']:.2f}          | {s['reversals']:21d} | {s['powered'] * 100:14.0f} % | {tr['lag']:11.3f} | {tr['rms']:.2f}")

        # 4. what to use
        say("\nReading the table:")
        say("  deadband = half the command travel after a reversal before the actuators move (v4 source: 0.8 mm).")
        say("  PWM reversals at rest should be 0 and 'motor on at rest' near 0 % with the friction compensation: otherwise it")
        say("  hunts or pushes against friction without moving -> raise --err-on, or lower --fric-pwm.")
        say("  lag = the measured length behind its target, minus the delay of the position filter itself.")
        if ident and not (0 <= ident["u0"] <= 60):
            say(f"\nMotor: the (PWM, speed) fit is not usable here (it puts the start of motion at {ident['u0']:.0f} PWM): the position "
                "reading is too noisy for its speed. Do NOT take a feed-forward gain from it.")
        elif ident:
            say(f"\nMotor, from {ident['n']} (PWM, speed) pairs: {ident['km']:.3f} mm/s per PWM, moving from about {ident['u0']:.0f} PWM")
            say(f"  -> full feed-forward would be ff_gain = {1 / ident['km']:.1f}; start at about {0.75 / ident['km']:.1f} (the default is 3.0)")
            say(f"  -> fric_pwm about {max(5.0, ident['u0']):.0f} (the default is 20)")
        last = results.get("friction + filter + ff") or results.get("filter + ff")
        if last and last[1]:
            lag = last[1]["lag"]
            say(f"\nWith the feed-forward the lag is {lag:.3f} s. For the controller: FW_FF_LAG_S = {max(0.03, lag + 0.02):.2f} in controller/cpg_settings.py")
            say("  (the lag plus 0.02 s, as LOOKAHEAD_S = 0.25 stands to the 0.23 s of v4). A NEGATIVE lag means the jaw leads: lower ff_gain.")
    except Abort as e:
        say(f"\nSTOPPED: {e}")
    except KeyboardInterrupt:
        say("\ncancelled by the user")
    finally:
        try:
            link.send("config:reset=1"); link.move(a.x, a.y, a.z); time.sleep(0.5)
        except Exception:
            pass
        with link.lock: rows = list(link.pos)
        with open(os.path.join(folder, "report.csv"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["fw_time_s"] + [f"L{i}" for i in range(1, 7)] + [f"T{i}" for i in range(1, 7)] + [f"U{i}" for i in range(1, 7)] + ["phase"])
            w.writerows([[r[0]] + r[1] + r[2] + r[3] + [r[4]] for r in rows])
        link.close()
        with open(os.path.join(folder, "summary.txt"), "w") as fh:
            fh.write("\n".join(out) + "\n")
        print(f"\nAll options are off again. Saved in {folder}")


if __name__ == "__main__":
    main()
