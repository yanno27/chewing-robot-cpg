"""Slow approach to the teeth with nothing on them: at what height does a vertical force appear, which of the three
load cells carries it, and is it the same going up and coming down?

What it does (no food, nothing on the teeth, hands clear):
  1. moves to X, Y and --z-start (below the teeth), waits, and tares every force channel there;
  2. climbs to --z-end as a slow ramp (--speed mm/s, sent every 25 ms as the controllers do, so the firmware treats
     the target as moving and follows it closely), pausing every --pause mm for --hold s to read the force at rest;
  3. stops climbing at --z-end, or as soon as the vertical force passes --stop-force, then comes back down the same
     way. A force that depends on the height only is the same up and down; pressing something soft, or a cable
     dragging through a guide, is larger going up;
  4. prints where the force first stood above 1 N and how it is shared between the load cells, and saves everything.
It runs with the firmware options of the CPG runs (friction compensation, fast filter, position report; the
feed-forward is left off: at this speed it adds almost nothing). --v4 runs with every option off except the report.
It ends, whatever happens, with "config:reset=1" and the jaw back at --z-start.

Saved in force_run_results/teeth_approach_<date-time>/:
  stream.csv  every force reading (total and per cell) with the commanded and the measured height;
  pauses.csv  one row per pause (averages at rest); summary.txt; force_vs_height.png; serial_log.txt.

Hold mode (--hold-at Z), to find what causes a force: after the tare the jaw climbs the same slow way (a force that
only appears while going up needs the climb) to Z and stays there, printing the force of each load cell live every
--live-dt s, for --hold-time s or until Ctrl-C. Touch or move cables and parts one at a time and watch which one makes
the force drop. Then it comes back down and asks: Enter = climb and hold again (after changing something),
q + Enter = finish. Saved as above, plus hold.png (the forces against time during the holds).

Usage (close the GUI first: it holds the serial port):
  python teeth_approach_test.py                         X 0, Y 14, 396 -> 403.5 mm at 0.5 mm/s, pauses every 0.5 mm
  python teeth_approach_test.py --z-start 398 --z-end 404 --pause 0.25 --hold 3
  python teeth_approach_test.py --hold-at 401.5         climb to 401.5 mm, hold and print the forces live
Safety: a vertical force above --max-force (default 40 N) sends the jaw straight back to --z-start and stops the
test. The firmware's own 200 N stop stays active.
"""
import argparse, csv, os, re, sys, threading, time
import numpy as np
import serial, serial.tools.list_ports

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "controller"))
import platform_kinematics as pk

TEENSY_VID = 0x16C0
FORCE_LINE = re.compile(r"(Total|Front|Back Right|Back Left) Force - X:\s*([^,]+),\s*Y:\s*([^,]+),\s*Z:\s*([^,]+),\s*Time:\s*(\d+)")
POS_LINE = re.compile(r"Pos - L:\s*((?:[-\d.]+,\s*){6})T:")
CMD_DT = 0.025                 # s between commands during the ramps, as the controllers send them
MIN_SPEED = 0.35               # mm/s: below 0.3 mm/s the firmware counts the target as still (TARGET_MOVING_MMS)
CPG_OPTIONS = dict(report=2, friction=1, filter=1, err_on="0.60", err_off="0.25", fric_pwm="20.0")   # as the GUI's runs


def find_port():
    ports = serial.tools.list_ports.comports()
    for p in ports:
        if p.vid == TEENSY_VID:
            return p.device
    for p in ports:
        if "usbmodem" in p.device or "usbserial" in p.device:
            return p.device
    sys.exit("No Teensy found (is the USB cable in?). Give the port with --port.")


class Abort(Exception):
    pass


class Link:
    """Serial link. Keeps one row per force print (total and the three cells), with the commanded height and the
    last measured height; logs every other line."""
    CELLS = ("Total", "Front", "Back Right", "Back Left")

    def __init__(self, port, log_path):
        self.ser = serial.Serial(port, 115200, timeout=0.2)
        self.lock = threading.Lock(); self.lines = []; self.rows = []
        self.cur = {}; self.z_cmd = float("nan"); self.z_meas = float("nan"); self.phase = "start"
        self.log = open(log_path, "w"); self.t0 = time.monotonic(); self.running = True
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
                m = FORCE_LINE.match(line)
                if m:
                    try:
                        vals = [float(m.group(k)) for k in (2, 3, 4)]
                    except ValueError:
                        continue
                    self.cur[m.group(1)] = vals
                    if m.group(1) == "Back Left" and all(c in self.cur for c in self.CELLS):
                        c = self.cur
                        with self.lock:
                            self.rows.append((time.monotonic() - self.t0, int(m.group(5)), self.phase, self.z_cmd, self.z_meas,
                                              *c["Total"], c["Front"][2], c["Back Right"][2], c["Back Left"][2]))
                        self.cur = {}
                    continue
                if line.startswith("Pos - L:"):
                    m = POS_LINE.match(line)
                    if m:
                        L = np.array([float(v) for v in m.group(1).split(",") if v.strip()])
                        if len(L) == 6:
                            try:
                                self.z_meas = float(pk.forward(L, translation_only=True)[0][2])
                            except Exception:
                                pass
                    continue
                if line:
                    with self.lock:
                        self.lines.append(line)
                    self.log.write(f"{time.monotonic() - self.t0:9.3f}  {line}\n")

    def send(self, cmd):
        self.log.write(f"{time.monotonic() - self.t0:9.3f}  > {cmd}\n"); self.ser.write((cmd + "\n").encode())

    def move(self, x, y, z):
        self.z_cmd = z; self.send(f"set position:{x:.3f},{y:.3f},{z:.3f}")

    def reply(self, cmd, starts, wait=1.5):
        with self.lock: n0 = len(self.lines)
        self.send(cmd); t = time.monotonic()
        while time.monotonic() - t < wait:
            with self.lock: hit = [l for l in self.lines[n0:] if l.startswith(starts)]
            if hit: return hit[0]
            time.sleep(0.02)
        return None

    def since(self, n0):
        with self.lock: return self.rows[n0:]

    def count(self):
        with self.lock: return len(self.rows)

    def close(self):
        self.running = False; time.sleep(0.3); self.ser.close(); self.log.close()


class Test:
    def __init__(self, link, a):
        self.link, self.a = link, a
        self.tare = None                      # (Fx, Fy, Fz, front z, back right z, back left z) at the start height
        self.pauses = []

    def tared(self, row):
        r = np.array(row[5:11], float)
        return r - self.tare if self.tare is not None else r

    def fz(self):
        rows = self.link.since(max(0, self.link.count() - 3))
        return float(np.mean([self.tared(r)[2] for r in rows])) if rows else 0.0

    def watch(self):
        if self.tare is not None and self.fz() > self.a.max_force:
            self.link.move(self.a.x, self.a.y, self.a.z_start)
            raise Abort(f"vertical force {self.fz():.1f} N above --max-force {self.a.max_force:.0f} N: back at {self.a.z_start} mm.")

    def wait(self, seconds):
        t = time.monotonic()
        while time.monotonic() - t < seconds:
            self.watch(); time.sleep(0.01)

    def pause(self, z, direction):
        """Hold still at z; the second half of the hold is averaged."""
        self.link.phase = f"pause {direction}"; n0 = self.link.count(); self.wait(self.a.hold)
        rows = self.link.since(n0); rows = rows[len(rows) // 2:]
        if not rows:
            return
        f = np.array([self.tared(r) for r in rows]); zm = np.array([r[4] for r in rows], float)
        p = dict(direction=direction, z_cmd=z, z_meas=float(np.nanmean(zm)) if np.isfinite(zm).any() else float("nan"),
                 Fx=f[:, 0].mean(), Fy=f[:, 1].mean(), Fz=f[:, 2].mean(), Fz_sd=f[:, 2].std(),
                 front=f[:, 3].mean(), back_right=f[:, 4].mean(), back_left=f[:, 5].mean())
        self.pauses.append(p)
        print(f"  {direction:4s} cmd {z:7.2f} | meas {p['z_meas']:7.2f} | Fz {p['Fz']:6.2f} N (sd {p['Fz_sd']:.2f}) | "
              f"front {p['front']:6.2f}  back R {p['back_right']:6.2f}  back L {p['back_left']:6.2f} | Fx {p['Fx']:5.2f}  Fy {p['Fy']:5.2f}")

    def ramp(self, z0, z1, direction, pauses=True):
        """Ramp from z0 to z1 at --speed, pausing every --pause mm and at the end (pauses=False: no pause at all).
        Returns the height reached (climbing stops early above --stop-force)."""
        a = self.a; step = a.speed * CMD_DT * (1 if z1 > z0 else -1)
        marks = list(np.arange(z0, z1, a.pause if z1 > z0 else -a.pause)[1:]) if a.pause > 0 and pauses else []
        z = z0
        while (z1 - z) * np.sign(step) > 1e-9:
            z = z + step if abs(z1 - z) > abs(step) else z1
            self.link.phase = f"ramp {direction}"; self.link.move(a.x, a.y, z); self.wait(CMD_DT)
            if direction == "up" and self.fz() > a.stop_force:
                print(f"  force {self.fz():.1f} N above --stop-force {a.stop_force:.0f} N at {z:.2f} mm (commanded): stop climbing")
                if pauses:
                    self.pause(z, direction)
                return z
            if marks and (z - marks[0]) * np.sign(step) >= -1e-9:
                self.pause(z, direction); marks.pop(0)
        if pauses:
            self.pause(z, direction)
        return z

    def live_hold(self, seconds, label):
        """Stay where the jaw is, printing the tared forces (averaged over --live-dt) until `seconds` or Ctrl-C.
        Returns (back-right force over the first s, over the last s, lowest, highest), or None."""
        a = self.a; self.link.phase = f"hold {label}"; t0 = time.monotonic(); n = self.link.count(); last = t0
        seen = []
        print(f"    time |  meas z  |   Fz   | front  | back R | back L |   Fx  |   Fy   (N, tared; Ctrl-C ends the hold)")
        try:
            while time.monotonic() - t0 < seconds:
                self.watch(); time.sleep(0.02)
                if time.monotonic() - last >= a.live_dt:
                    rows = self.link.since(n); n += len(rows); last = time.monotonic()
                    if not rows:
                        continue
                    f = np.array([self.tared(r) for r in rows]).mean(axis=0); zm = np.nanmean([r[4] for r in rows])
                    seen.append((last - t0, f[4]))
                    print(f"  {last - t0:6.1f} s | {zm:7.2f}  | {f[2]:6.2f} | {f[3]:6.2f} | {f[4]:6.2f} | {f[5]:6.2f} | {f[0]:5.2f} | {f[1]:5.2f}")
        except KeyboardInterrupt:
            print("    (hold ended)")
        if not seen:
            return None
        t, br = np.array(seen).T
        return float(br[t <= t[0] + 1.0].mean()), float(br[t >= t[-1] - 1.0].mean()), float(br.min()), float(br.max())


def set_options(link, opts):
    ok = link.reply("config:reset=1", "Config:") is not None
    for k, v in opts.items():
        r = link.reply(f"config:{k}={v}", ("Config:", "Error"))
        ok &= r is not None and f" {k}={v} " in r + " "
    return ok


def onset(pauses, direction, level=1.0):
    """Going up: the first pause from which the force stays above `level` (this one and the next). Coming down: the
    last pause still above it."""
    ps = [p for p in pauses if p["direction"] == direction]
    if direction == "down":
        above = [p for p in ps if p["Fz"] >= level]
        return above[-1] if above else None
    for i, p in enumerate(ps):
        if all(q["Fz"] >= level for q in ps[i:i + 2]):
            return p
    return None


def plot(folder, rows, pauses, a, tared):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception:
        return None
    r = np.array([(row[4], *tared(row)) for row in rows if row[2].startswith(("ramp", "pause"))], float)
    ph = [row[2] for row in rows if row[2].startswith(("ramp", "pause"))]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    for d, col in (("up", "#c0392b"), ("down", "#2471a3")):
        m = np.array([p == f"ramp {d}" for p in ph])
        if m.any():
            ax1.plot(r[m, 0], r[m, 3], ".", ms=2, color=col, alpha=0.35, label=f"moving {d} ({a.speed:g} mm/s)")
        ps = [p for p in pauses if p["direction"] == d]
        if ps:
            ax1.plot([p["z_meas"] for p in ps], [p["Fz"] for p in ps], "o-", color=col, label=f"at rest, {d}")
            for key, mk in (("front", "^"), ("back_right", "s"), ("back_left", "D")):
                ax2.plot([p["z_meas"] for p in ps], [p[key] for p in ps], mk + ("-" if d == "up" else "--"), color=col, ms=4,
                         label=f"{key.replace('_', ' ')}, {d}")
    ax1.axhline(1.0, color="gray", lw=0.8, ls=":")
    ax1.set_xlabel("measured height z (mm)"); ax1.set_ylabel("vertical force Fz, tared (N)"); ax1.set_title("Total vertical force")
    ax2.set_xlabel("measured height z (mm)"); ax2.set_ylabel("vertical force per load cell, tared (N)"); ax2.set_title("Per load cell, at rest")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle(f"Slow approach to the teeth, X {a.x:g} Y {a.y:g}, no food ({os.path.basename(folder)})")
    fig.tight_layout(); path = os.path.join(folder, "force_vs_height.png"); fig.savefig(path, dpi=130); plt.close(fig)
    return path


def plot_hold(folder, rows, tared):
    """The tared forces against time during the holds (one panel per hold)."""
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception:
        return None
    labels = sorted({r[2] for r in rows if r[2].startswith("hold ")}, key=lambda s: int(s.split()[1]))
    if not labels:
        return None
    fig, axes = plt.subplots(len(labels), 1, figsize=(12, 3.2 * len(labels)), squeeze=False)
    for ax, lab in zip(axes[:, 0], labels):
        r = [row for row in rows if row[2] == lab]
        t = np.array([row[0] for row in r]); t -= t[0]; f = np.array([tared(row) for row in r])
        k = max(1, int(round(0.1 / max(np.median(np.diff(t)) if len(t) > 1 else 0.01, 1e-3))))   # 0.1 s running mean
        sm = lambda v: np.convolve(v, np.ones(k) / k, "same")
        for j, name, col in ((2, "total Fz", "black"), (3, "front", "#1e8449"), (4, "back right", "#c0392b"), (5, "back left", "#2471a3")):
            ax.plot(t, sm(f[:, j]), color=col, lw=1.2 if j == 2 else 1.0, label=name)
        zm = np.nanmean([row[4] for row in r])
        ax.set_title(f"{lab}: jaw at {zm:.2f} mm measured"); ax.set_xlabel("time in the hold (s)"); ax.set_ylabel("N, tared")
        ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=4)
    fig.tight_layout(); path = os.path.join(folder, "hold.png"); fig.savefig(path, dpi=120); plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port")
    ap.add_argument("--x", type=float, default=0.0); ap.add_argument("--y", type=float, default=14.0)
    ap.add_argument("--z-start", type=float, default=396.0, help="start and end height, clear of everything (default 396)")
    ap.add_argument("--z-end", type=float, default=403.5, help="highest commanded height (default 403.5)")
    ap.add_argument("--speed", type=float, default=0.5, help=f"mm/s of the ramps (default 0.5, at least {MIN_SPEED})")
    ap.add_argument("--pause", type=float, default=0.5, help="mm between pauses at rest (default 0.5; 0 = none)")
    ap.add_argument("--hold", type=float, default=2.0, help="s of each pause (default 2; the second half is averaged)")
    ap.add_argument("--stop-force", type=float, default=20.0, help="N: stop climbing above this (default 20)")
    ap.add_argument("--max-force", type=float, default=40.0, help="N: abort above this (default 40)")
    ap.add_argument("--no-down", action="store_true", help="do not come back down in steps (straight back instead)")
    ap.add_argument("--v4", action="store_true", help="all firmware options off (only the position report)")
    ap.add_argument("--hold-at", type=float, default=None, help="hold mode: climb to this height (mm, commanded) and stay")
    ap.add_argument("--hold-time", type=float, default=180.0, help="s of each hold in hold mode (default 180; Ctrl-C ends it)")
    ap.add_argument("--live-dt", type=float, default=0.5, help="s between the live lines in hold mode (default 0.5)")
    ap.add_argument("--out", default=None, help="folder for the results (default force_run_results/)")
    ap.add_argument("--yes", action="store_true", help="do not ask before moving")
    a = ap.parse_args()
    if a.speed < MIN_SPEED:
        sys.exit(f"--speed must be at least {MIN_SPEED} mm/s: slower, the firmware counts the target as still and moves in jumps.")
    if not a.z_start < a.z_end:
        sys.exit("--z-start must be below --z-end.")
    if a.hold_at is not None and not a.z_start < a.hold_at <= a.z_end:
        sys.exit(f"--hold-at must be above --z-start ({a.z_start}) and at most --z-end ({a.z_end}).")
    base = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "force_run_results")
    folder = os.path.join(base, time.strftime("teeth_approach_%Y%m%d-%H%M%S")); os.makedirs(folder)
    link = Link(a.port or find_port(), os.path.join(folder, "serial_log.txt"))
    test = Test(link, a)
    out = [f"Teeth approach test {time.strftime('%Y-%m-%d %H:%M:%S')}  port {link.ser.port}  X {a.x} Y {a.y}  "
           f"{a.z_start} -> {a.z_end} mm at {a.speed} mm/s, pauses every {a.pause} mm of {a.hold} s"]
    say = lambda s: (out.append(s), print(s))
    try:
        time.sleep(1.0)
        cfg = link.reply("config?", "Config:")
        v5 = cfg is not None and "fw=jaw_code_v5" in cfg
        say("Firmware: " + (cfg or "no answer to 'config?' (not jaw_code_v5): no options, no measured height"))
        if not a.yes:
            input(f"\nThe jaw will go to {a.z_start} mm and then up to at most {a.z_end} mm at X {a.x}, Y {a.y}. "
                  "No food, nothing on the teeth, hands clear, then press Enter (Ctrl-C to cancel)... ")
        link.send("stop"); link.send("admittance")
        if v5:
            ok = set_options(link, dict(report=2) if a.v4 else CPG_OPTIONS)
            say("Firmware options: " + ("report only (v4 loop)" if a.v4 else "friction compensation, fast filter, report (as the CPG runs)")
                + ("" if ok else "  ** not all confirmed: see serial_log.txt"))
        link.phase = "move to start"; link.move(a.x, a.y, a.z_start); time.sleep(5.0)
        if link.count() == 0:
            raise Abort("no force lines from the firmware: is it in the admittance state? (see serial_log.txt)")
        link.phase = "tare"; n0 = link.count(); time.sleep(2.0)
        rows = link.since(n0)
        test.tare = np.mean([np.array(r[5:11], float) for r in rows], axis=0)
        noise = float(np.std([r[7] for r in rows]))
        say(f"Tare at {a.z_start} mm ({len(rows)} readings): Fx {test.tare[0]:.2f}  Fy {test.tare[1]:.2f}  Fz {test.tare[2]:.2f} N | "
            f"cells front {test.tare[3]:.2f}  back R {test.tare[4]:.2f}  back L {test.tare[5]:.2f} N | Fz noise sd {noise:.2f} N")
        if a.hold_at is not None:                    # hold mode: climb, hold with live forces, come down, again?
            rnd = 1
            while True:
                say(f"\nHold {rnd}: climbing to {a.hold_at:.2f} mm (commanded) at {a.speed:g} mm/s ...")
                z = test.ramp(a.z_start, a.hold_at, "up", pauses=False)
                say(f"Holding at {z:.2f} mm commanded for up to {a.hold_time:.0f} s. Touch or move cables and parts one at a time"
                    " and watch which column drops.")
                res = test.live_hold(a.hold_time, str(rnd))
                if res:
                    say(f"Hold {rnd}: back-right cell {res[0]:.1f} N at the start, {res[1]:.1f} N at the end "
                        f"(lowest {res[2]:.1f}, highest {res[3]:.1f} N)")
                say(f"Coming back down to {a.z_start:.2f} mm ...")
                test.ramp(z, a.z_start, "down", pauses=False)
                if a.yes:
                    break
                ans = input("Enter = climb and hold again (e.g. after changing something), q + Enter = finish: ")
                if ans.strip().lower().startswith("q"):
                    break
                rnd += 1
            return
        say("\nClimbing (each line: the average of a pause at rest, tared):")
        test.pause(a.z_start, "up")
        top = test.ramp(a.z_start, a.z_end, "up")
        if a.no_down:
            link.move(a.x, a.y, a.z_start); test.wait(3.0)
        else:
            say("\nComing back down:")
            test.ramp(top, a.z_start, "down")
        # what it shows
        say("")
        for d in ("up", "down"):
            p = onset(test.pauses, d)
            if p is None:
                say(f"{'Going up' if d == 'up' else 'Coming down'}: the force never stood above 1 N at rest.")
            elif d == "up":
                say(f"Going up: the force stands above 1 N from {p['z_meas']:.2f} mm measured ({p['z_cmd']:.2f} mm commanded) on.")
            else:
                say(f"Coming down: the force is still above 1 N at {p['z_meas']:.2f} mm measured ({p['z_cmd']:.2f} mm commanded), "
                    "the lowest pause where it is.")
        hi = max(test.pauses, key=lambda p: p["z_meas"] if np.isfinite(p["z_meas"]) else p["z_cmd"])
        cells = np.array([hi["front"], hi["back_right"], hi["back_left"]])
        if abs(hi["Fz"]) >= 1.0:
            share = 100 * cells / cells.sum() if abs(cells.sum()) > 1e-6 else cells * np.nan
            say(f"At the highest pause ({hi['z_meas']:.2f} mm measured): Fz {hi['Fz']:.1f} N, of which front {share[0]:.0f} %, "
                f"back right {share[1]:.0f} %, back left {share[2]:.0f} % | Fx {hi['Fx']:.1f} N, Fy {hi['Fy']:.1f} N")
        up = sorted((p["z_meas"], p["Fz"]) for p in test.pauses if p["direction"] == "up" and np.isfinite(p["z_meas"]))
        if len(up) >= 2:                              # at rest, up against down at the same measured height
            zu, fu = np.array(up).T
            both = [(p["z_meas"], float(np.interp(p["z_meas"], zu, fu)), p["Fz"]) for p in test.pauses
                    if p["direction"] == "down" and np.isfinite(p["z_meas"]) and zu[0] <= p["z_meas"] <= zu[-1] and p["Fz"] >= 1.0]
            if both:
                say("At rest, same measured height, going up / coming down: "
                    + ", ".join(f"{z:.2f} mm {u:.1f} / {dn:.1f} N" for z, u, dn in both[:6]))
        say("\nReading it: a force that comes in at one height whatever the speed, and stays at rest, is something touching or a"
            "\ncable going taut; if one load cell carries most of it, look on that side. Equal up and down at rest = a spring"
            "\n(cable, rubber); much larger up = something soft being pressed, or a cable dragging.")
    except Abort as e:
        say(f"\nSTOPPED: {e}")
    except KeyboardInterrupt:
        say("\ncancelled by the user")
    finally:
        try:
            link.send("config:reset=1"); link.move(a.x, a.y, a.z_start); time.sleep(0.5)
        except Exception:
            pass
        rows = link.since(0)
        with open(os.path.join(folder, "stream.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_s", "fw_time_ms", "phase", "z_cmd_mm", "z_meas_mm", "Fx", "Fy", "Fz", "Fz_front", "Fz_back_right", "Fz_back_left"]
                       + ([f"{k}_tared" for k in ("Fx", "Fy", "Fz", "Fz_front", "Fz_back_right", "Fz_back_left")] if test.tare is not None else []))
            for r in rows:
                w.writerow([f"{r[0]:.3f}", r[1], r[2], f"{r[3]:.3f}", f"{r[4]:.3f}"] + [f"{v:.3f}" for v in r[5:11]]
                           + ([f"{v:.3f}" for v in test.tared(r)] if test.tare is not None else []))
        if test.pauses:
            with open(os.path.join(folder, "pauses.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(test.pauses[0])); w.writeheader(); w.writerows(test.pauses)
        png = plot(folder, rows, test.pauses, a, test.tared) if test.pauses else None
        if a.hold_at is not None and test.tare is not None:
            png = plot_hold(folder, rows, test.tared) or png
        link.close()
        with open(os.path.join(folder, "summary.txt"), "w") as fh:
            fh.write("\n".join(out) + "\n")
        print(f"\nAll firmware options are off again and the jaw is back at {a.z_start} mm. Saved in {folder}"
              + (f"\nPlot: {png}" if png else ""))


if __name__ == "__main__":
    main()
