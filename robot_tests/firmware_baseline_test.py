"""Firmware baseline test: run it BEFORE flashing the Teensy, keep the folder it writes,
and run it again after flashing to compare.

  1. Fingerprint (the robot does not move): commands the firmware must reject, whose
     replies are compared word for word with the jaw_code_v4 source (main.ino).
  2. Deadband staircase (needs a stiff object on the teeth): in admittance mode the jaw
     is brought to light contact, the commanded z is stepped up by --stair-mm, then back
     down to DOWN_BELOW_MM under the contact height, in STEP_MM steps. Once moving, a
     jaw with a deadband trails the command by about the deadband, so the deadband shows
     at the reversal: the command has to come back about twice the deadband before the
     jaw moves and the force starts to fall. That commanded distance is measured.

Everything is saved in force_run_results/firmware_baseline_<date-time>/:
  serial_log.txt     every line from the Teensy, with PC time
  samples.csv        every force sample with the z commanded at that moment
  steps.csv          one row per staircase step: commanded z, mean vertical force
  summary.txt        fingerprint result and the deadband estimate

Usage:
  python firmware_baseline_test.py --x 0 --y 14 --z 386            (fingerprint + staircase)
  python firmware_baseline_test.py --fingerprint-only
--z is the SAFE start height: the jaw must be clear of the object there.
Safety: the staircase backs off to the start pose as soon as |Fz| exceeds --max-force
(default 40 N), and never goes more than --max-travel mm above the start pose.
The firmware's own 200 N stop stays active.
"""
import argparse, csv, os, re, sys, threading, time
import numpy as np
import serial, serial.tools.list_ports

TEENSY_VID = 0x16C0
FORCE_LINE = re.compile(r"Total Force - X:\s*([^,]+),\s*Y:\s*([^,]+),\s*Z:\s*([^,]+),\s*Time:\s*(\d+)")
STEP_MM = 0.1          # staircase step
HOLD_S = 1.0           # time held at each step (the force is averaged over its second half)
CONTACT_N = 3.0        # light contact that starts the staircase
APPROACH_STEP_MM = 0.1
APPROACH_HOLD_S = 0.4
TARE_S = 2.0
DOWN_BELOW_MM = 1.5   # the staircase comes back down to this far below the contact height

# Expected replies, copied from the source (firmware/jaw_code_v4/main/main.ino)
FINGERPRINT = [
    ("set position:abc", "Error: Invalid parameters for set position. Message received: set position:abc"),
    ("set fixed interval:0", "Error: Invalid fixed interval value. Message received: set fixed interval:0"),
    ("hello_baseline_test", "Unknown command. Available commands: start, stop, calibrate, list_csv_files, "
                            "trajectory:<filename>, set position:<x,y,z>, set origin:<x,y,z>"),
]


def find_port():
    ports = serial.tools.list_ports.comports()
    for p in ports:
        if p.vid == TEENSY_VID:
            return p.device
    for p in ports:
        if "usbmodem" in p.device or "usbserial" in p.device:
            return p.device
    sys.exit("No Teensy found: pass --port.")


class Link:
    """Serial link: a reader thread keeps every text line and every force sample."""

    def __init__(self, port, log_path):
        self.ser = serial.Serial(port, 115200, timeout=0.2)
        self.log = open(log_path, "w")
        self.lines, self.samples = [], []          # (pc time, text) / (pc time, fx, fy, fz)
        self.z_cmd = float("nan")
        self.lock = threading.Lock()
        self.t0 = time.monotonic()
        self._run = True
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        pending = b""
        while self._run:
            try:
                chunk = self.ser.read(self.ser.in_waiting or 1)
            except (serial.SerialException, OSError):
                break
            if not chunk:
                continue
            t = time.monotonic() - self.t0
            *lines, pending = (pending + chunk).split(b"\n")
            for raw in lines:
                s = raw.decode(errors="replace").strip()
                m = FORCE_LINE.match(s)
                with self.lock:
                    if m:
                        try:
                            self.samples.append((t, float(m.group(1)), float(m.group(2)), float(m.group(3)), self.z_cmd))
                        except ValueError:
                            pass
                    elif s:
                        self.lines.append((t, s))
                        self.log.write(f"{t:9.3f}  {s}\n"); self.log.flush()

    def send(self, cmd):
        self.ser.write((cmd + "\n").encode())
        with self.lock:
            self.log.write(f"{time.monotonic() - self.t0:9.3f}  >>> {cmd}\n"); self.log.flush()

    def move(self, x, y, z):
        self.z_cmd = z
        self.send(f"set position:{x:.2f},{y:.2f},{z:.2f}")

    def fz_since(self, t_from):
        with self.lock:
            return [s[3] for s in self.samples if s[0] >= t_from]

    def now(self):
        return time.monotonic() - self.t0

    def close(self):
        self._run = False
        time.sleep(0.3)
        self.ser.close(); self.log.close()


def fingerprint(link, out):
    out.append("== Fingerprint (robot does not move) ==")
    ok_all = True
    for cmd, expected in FINGERPRINT:
        t = link.now(); link.send(cmd); time.sleep(0.8)
        with link.lock:
            got = [s for tt, s in link.lines if tt >= t]
        ok = expected in got
        ok_all &= ok
        out.append(f"  {'OK  ' if ok else 'DIFF'} {cmd!r}")
        if not ok:
            out.append(f"       expected: {expected}")
            out.append(f"       received: {got if got else '(nothing)'}")
    out.append(f"  -> {'all replies match the source' if ok_all else 'SOME REPLIES DIFFER from the source'}")
    return ok_all


def staircase(link, a, out, folder):
    x, y, z0 = a.x, a.y, a.z
    out.append("== Deadband staircase ==")
    # as the GUI does: STOP heads for the home pose, so admittance and the pose follow at once
    link.send("stop"); link.send("admittance"); link.move(x, y, z0); time.sleep(3.0)
    t = link.now(); time.sleep(TARE_S)
    tare = link.fz_since(t)
    if not tare:
        out.append("  no force data in admittance mode: stopped"); return
    base, noise = float(np.mean(tare)), max(0.5, 3 * float(np.std(tare)))
    out.append(f"  tare at the start pose (z = {z0:.2f}): Fz = {base:.2f} N")

    def mean_f(hold):
        t = link.now(); time.sleep(hold)
        f = link.fz_since(t + hold / 2)
        return (float(np.mean(f)) - base) if f else float("nan")

    def safe(f):
        if abs(f) > a.max_force:
            link.move(x, y, z0)
            out.append(f"  ABORT: |Fz| {f:.1f} N > {a.max_force:.0f} N -> back to the start pose")
            return False
        return True

    # approach to light contact
    z = z0
    while True:
        z += APPROACH_STEP_MM
        if z > z0 + a.max_travel:
            link.move(x, y, z0); out.append(f"  no contact within {a.max_travel} mm: is the object in place? stopped"); return
        link.move(x, y, z); f = mean_f(APPROACH_HOLD_S)
        if not safe(f): return
        if f >= CONTACT_N:
            break
    z_contact = z
    out.append(f"  contact ({f:.1f} N) at z = {z_contact:.2f}")
    time.sleep(1.0)

    rows = []
    n = int(round(a.stair_mm / STEP_MM))
    m = int(round((a.stair_mm + DOWN_BELOW_MM) / STEP_MM))
    plan = [z_contact + STEP_MM * i for i in range(1, n + 1)] + [z_contact + STEP_MM * (n - i) for i in range(1, m + 1)]
    plan = [max(zc, z0) for zc in plan]
    for i, zc in enumerate(plan):
        link.move(x, y, zc); f = mean_f(HOLD_S)
        rows.append((i, "up" if i < n else "down", zc, zc - z_contact, f))
        print(f"  step {i + 1:2d}/{len(plan)}  z {zc:.2f}  F {f:6.2f} N")
        if not safe(f):
            break
    link.move(x, y, z0); time.sleep(1.0)

    with open(os.path.join(folder, "steps.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["step", "direction", "z_cmd_mm", "z_above_contact_mm", "Fz_N"]); w.writerows(rows)

    # deadband: commanded distance after the reversal before the force falls by more than the noise
    up = [r for r in rows if r[1] == "up"]; down = [r for r in rows if r[1] == "down"]
    out.append(f"  force change counted above {noise:.2f} N")
    if up and down:
        f_top = up[-1][4]
        k = next((i for i, r in enumerate(down) if f_top - r[4] > noise), None)
        if k is None:
            out.append(f"  the force never fell after the reversal ({f_top:.1f} N at the top): deadband > {len(down) * STEP_MM:.1f} mm / 2")
        else:
            dead = (k + 1) * STEP_MM
            out.append(f"  force at the top {f_top:.1f} N; after the reversal it first fell after {dead:.1f} mm of command")
            out.append(f"  -> deadband about {dead / 2:.2f} mm (half of that: the jaw trails the command by it both ways)")
        out.append(f"  force back at the contact height on the way down: "
                   f"{next((r[4] for r in down if abs(r[3]) < STEP_MM / 2), float('nan')):.1f} N (it was {CONTACT_N:.0f}+ N going up)")
    else:
        out.append("  the staircase did not reach the reversal (aborted): lower --stair-mm or raise --max-force")
    out.append("  source prediction (MIN_SPEED / ACT_KP = 20 / 25): about 0.8 mm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port"); ap.add_argument("--x", type=float, default=0.0); ap.add_argument("--y", type=float, default=0.0)
    ap.add_argument("--z", type=float, help="safe start height (jaw clear of the object)")
    ap.add_argument("--max-force", type=float, default=40.0); ap.add_argument("--max-travel", type=float, default=10.0)
    ap.add_argument("--stair-mm", type=float, default=1.0, help="how far above contact the staircase goes")
    ap.add_argument("--fingerprint-only", action="store_true")
    a = ap.parse_args()
    if not a.fingerprint_only and a.z is None:
        sys.exit("Give the safe start pose with --x --y --z, or use --fingerprint-only.")

    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "force_run_results",
                          time.strftime("firmware_baseline_%Y%m%d-%H%M%S"))
    os.makedirs(folder)
    link = Link(a.port or find_port(), os.path.join(folder, "serial_log.txt"))
    out = [f"Firmware baseline test {time.strftime('%Y-%m-%d %H:%M:%S')}  port {link.ser.port}"]
    try:
        time.sleep(1.0)
        fingerprint(link, out)
        if not a.fingerprint_only:
            input("\nPlace the stiff object on the teeth, keep hands clear, then press Enter (Ctrl-C to cancel)... ")
            staircase(link, a, out, folder)
    except KeyboardInterrupt:
        out.append("  cancelled by the user")
        if a.z is not None:
            link.move(a.x, a.y, a.z)
    finally:
        with link.lock:
            S = list(link.samples)
        with open(os.path.join(folder, "samples.csv"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["t_s", "Fx_N", "Fy_N", "Fz_N", "z_cmd_mm"]); w.writerows(S)
        link.close()
        with open(os.path.join(folder, "summary.txt"), "w") as fh:
            fh.write("\n".join(out) + "\n")
        print("\n".join(out)); print(f"\nSaved in {folder}")


if __name__ == "__main__":
    main()
