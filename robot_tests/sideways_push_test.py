#!/usr/bin/env python3
"""Sideways push test: does the force sensor see a sideways push in both directions, on every load cell, with the
right sign and about the right size?

Why: when the jaw slides on a food the load cells show the sideways force in one direction only. In the firmware (v4 and v5.2):
  - each load cell's x and y reading is clipped at 0 below its tare (constrain(force, 0, 500)), so each cell can only
    show a sideways force one way;
  - the tare is the LOWEST reading seen at boot, not the average;
  - the total is front + back left - back right in x and y; that minus sign has never been checked;
  - x and y use the vertical 500 N scale; they were never calibrated.
This test checks all four by hand. It changes nothing in the robot code or the firmware settings.

The three load cells sit on the fixed UPPER jaw: you push the UPPER teeth. No measuring device is needed. What
matters most is whether each direction shows up at all, on which cells, and with which sign. For the size, the
upward push at the end serves as the reference: the vertical channel is the one the controller trusts, so push
about as hard each time. If you have a kitchen or bathroom scale, press it with a finger first to feel what 1 kg
(about 10 N) is, and aim for that.

What it does:
  1. moves the lower jaw to --x, --y, --z (default 0, 14, 390: about 13 mm below the teeth) and keeps it there;
  2. 5 s with hands off: the rest level of every channel (a channel resting at 0.00 cannot go lower);
  3. shows you the directions: the lower jaw moves --show-mm toward +x and back, then toward +y and back;
  4. one direction at a time, +x, -x, +y, -y, then up: 2 s hands off, then about 3 firm pushes of 2 s on the upper
     teeth within --push-time s, with the forces shown live. Afterwards you can type the force if you measured it,
     and redo the direction;
  5. prints, for each direction, what the total and each load cell read, flags cells that stayed at 0, checks the
     back-right sign, and compares the sideways readings with the upward push.

If the firmware has the option lc_clip (a later firmware than v5.2, not in this repository; seen in the reply to "config?") the test
also switches the clipping off, tares on the mean over 1 s with hands off and reads the nine channels in ADC counts 10 times a
second (counts.csv), and switches the clipping back on at the end. With v5.2 it sends no "config:" command except "config?".

Saved in force_run_results/push_test_<date-time>/: stream.csv (every reading, total and per cell, with the step),
references.csv (the forces you typed, if any), summary.txt, push_test.png, serial_log.txt.

Usage (close the GUI first: it holds the serial port):
  python sideways_push_test.py
  python sideways_push_test.py --z 392 --push-time 15
  python sideways_push_test.py --analyse force_run_results/push_test_<date-time>      (no robot needed)
At the end the jaw stays at the test height in the admittance state.
"""
import argparse, os, re, sys, threading, time
import numpy as np
import pandas as pd

TEENSY_VID = 0x16C0
FORCE_LINE = re.compile(r"(Total|Front|Back Right|Back Left) Force - X:\s*([^,]+),\s*Y:\s*([^,]+),\s*Z:\s*([^,]+),\s*Time:\s*(\d+)")
COUNTS_LINE = re.compile(r"LC (counts|tare) - Front: ([-\d.]+), ([-\d.]+), ([-\d.]+), Back Right: ([-\d.]+), ([-\d.]+), ([-\d.]+), "
                         r"Back Left: ([-\d.]+), ([-\d.]+), ([-\d.]+), Time: (\d+)")
CELLS = ("Total", "Front", "Back Right", "Back Left")
KEYS = ("tot", "front", "br", "bl")
NAME = {"tot": "total", "front": "front", "br": "back right", "bl": "back left"}
CHAN = [f"{k}_{a}" for k in KEYS for a in "xyz"]
COLS = ["t_s", "fw_ms", "step"] + CHAN
CCHAN = [f"{k}_{a}" for k in KEYS[1:] for a in "xyz"]          # the nine channels, ADC counts (v5.3 "lc?")
CCOLS = ["t_s", "fw_ms", "step"] + CCHAN
CMD_DT = 0.025
DIRS = {"+x": ("x", +1), "-x": ("x", -1), "+y": ("y", +1), "-y": ("y", -1), "up": ("z", +1)}
HOW = {
    "+x": "Push the upper teeth sideways toward +x: the way the lower jaw moved FIRST in the demonstration.\n"
          "  Push level, on the side of the teeth or the part holding them, not up or down.",
    "-x": "Push the upper teeth sideways the other way, toward -x.",
    "+y": "Push the upper teeth toward +y: the way the lower jaw moved SECOND in the demonstration.\n"
          "  (For one of the two y directions you may need to hook a finger behind the front teeth and pull.)",
    "-y": "Push the upper teeth the other way, toward -y.",
    "up": "Push the upper teeth straight UP, finger in the gap between the teeth, like a bite.\n"
          "  This is the reference: push about as hard as you did sideways.",
}


def find_port():
    import serial.tools.list_ports
    ports = serial.tools.list_ports.comports()
    for p in ports:
        if p.vid == TEENSY_VID:
            return p.device
    for p in ports:
        if "usbmodem" in p.device or "usbserial" in p.device:
            return p.device
    sys.exit("No Teensy found (is the USB cable in?). Give the port with --port.")


class Link:
    """Serial link. One row per force print (total and the three cells, same firmware time); other lines are logged."""

    def __init__(self, port, log_path):
        import serial
        self.ser = serial.Serial(port, 115200, timeout=0.2)
        self.lock = threading.Lock(); self.rows = []; self.lines = []; self.cur = {}; self.step = "connect"
        self.wlock = threading.Lock(); self.counts = []; self.tare_counts = None; self.polling = False
        self.log = open(log_path, "w"); self.t0 = time.monotonic(); self.running = True
        threading.Thread(target=self._read, daemon=True).start()

    def start_poll(self, every=0.1):
        """v5.3: ask for the ADC counts ("lc?") every `every` s until stop_poll()."""
        self.polling = True
        def loop():
            while self.polling and self.running:
                self.send("lc?", log=False); time.sleep(every)
        threading.Thread(target=loop, daemon=True).start()

    def stop_poll(self):
        self.polling = False; time.sleep(0.15)

    def _read(self):
        import serial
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
                        vals = [float(m.group(k)) for k in (2, 3, 4)]; fw = int(m.group(5))
                    except ValueError:
                        continue
                    if m.group(1) == "Total":
                        self.cur = {}
                    self.cur[m.group(1)] = (vals, fw)
                    if m.group(1) == "Back Left" and all(c in self.cur and self.cur[c][1] == fw for c in CELLS):
                        row = (time.monotonic() - self.t0, fw, self.step, *[v for c in CELLS for v in self.cur[c][0]])
                        with self.lock:
                            self.rows.append(row)
                        self.cur = {}
                    continue
                m = COUNTS_LINE.match(line)
                if m:                                   # v5.3 "lc?" reply: counts.csv, not the log
                    vals = [float(m.group(k)) for k in range(2, 11)]
                    if m.group(1) == "counts":
                        with self.lock:
                            self.counts.append((time.monotonic() - self.t0, int(m.group(11)), self.step, *vals))
                    else:
                        self.tare_counts = vals
                    continue
                if line:
                    with self.lock:
                        self.lines.append(line)
                    with self.wlock:
                        self.log.write(f"{time.monotonic() - self.t0:9.3f}  {line}\n")

    def send(self, cmd, log=True):
        with self.wlock:                        # the "lc?" poll sends from another thread
            if log:
                self.log.write(f"{time.monotonic() - self.t0:9.3f}  > {cmd}\n")
            self.ser.write((cmd + "\n").encode())

    def move(self, x, y, z):
        self.send(f"set position:{x:.3f},{y:.3f},{z:.3f}")

    def reply(self, cmd, starts, wait=1.5):
        with self.lock: n0 = len(self.lines)
        self.send(cmd); t = time.monotonic()
        while time.monotonic() - t < wait:
            with self.lock: hit = [l for l in self.lines[n0:] if l.startswith(starts)]
            if hit: return hit[0]
            time.sleep(0.02)
        return None

    def count(self):
        with self.lock: return len(self.rows)

    def since(self, n0):
        with self.lock: return self.rows[n0:]

    def close(self):
        self.running = False; time.sleep(0.3); self.ser.close(); self.log.close()


def record(link, step, seconds):
    """Label the incoming rows with `step` for `seconds`; returns the mean of every channel over them."""
    link.step = step; n0 = link.count(); time.sleep(seconds)
    rows = link.since(n0)
    return np.array([r[3:] for r in rows], float).mean(axis=0) if rows else np.zeros(len(CHAN))


def ramp(link, a, axis, dist, speed=4.0):
    """Lower jaw from the test pose `dist` mm along `axis` and back, at `speed` mm/s (commands every 25 ms)."""
    n = max(1, int(abs(dist) / (speed * CMD_DT)))
    path = list(np.linspace(0, dist, n + 1)[1:]) + [dist] * int(0.8 / CMD_DT) + list(np.linspace(dist, 0, n + 1)[1:])
    for s in path:
        link.move(a.x + (s if axis == "x" else 0), a.y + (s if axis == "y" else 0), a.z); time.sleep(CMD_DT)


def push_window(link, label, axis, seconds, base):
    """Label the rows `push <label>` for `seconds`, showing the forces (minus `base`) live on one line."""
    link.step = f"push {label}"; t0 = time.monotonic(); n = link.count(); ai = "xyz".index(axis)
    print(f"  PUSH NOW ({seconds:.0f} s: about 3 firm pushes of 2 s, let go fully in between)")
    print("  (live, N, change from hands off: totals | the pushed axis per cell: front, back right, back left | > = 1 N)")
    while (left := seconds - (time.monotonic() - t0)) > 0:
        time.sleep(0.2)
        rows = link.since(n); n += len(rows)
        if not rows:
            continue
        v = np.array([r[3:] for r in rows], float).mean(axis=0) - base
        tot = v[0:3]; c = [v[3 * (i + 1) + ai] for i in range(3)]; val = tot[ai]
        bar = (">" if val > 0 else "<") * int(min(12, abs(val) / 1.0))
        sys.stdout.write(f"\r {left:4.1f}s | Fx {tot[0]:+6.2f} Fy {tot[1]:+6.2f} Fz {tot[2]:+6.2f} | {axis}: "
                         f"front {c[0]:+6.2f} bR {c[1]:+6.2f} bL {c[2]:+6.2f} | {bar:<12s}")
        sys.stdout.flush()
    print("\n  Let go.")


def parse_ref(s):
    """'12' -> 12 N; '1.2 kg' or '1200 g' -> N. Empty or unreadable -> None."""
    s = s.strip().lower().replace(",", ".")
    m = re.match(r"^([\d.]+)\s*(kg|g|n)?$", s)
    if not m:
        return None
    v = float(m.group(1)); u = m.group(2) or "n"
    return v * 9.81 if u == "kg" else v * 9.81 / 1000 if u == "g" else v


def smooth(v, k):
    return np.convolve(v, np.ones(k) / k, "same") if k > 1 and len(v) > k else v


def analyse(df, refs, counts=None):
    """Text lines: the rest levels, one row per push, then what the pushes show (and the ADC counts, v5.3)."""
    out = []
    clip = bool((df[CHAN[3:]] >= 0).all().all())          # v5.2: no cell ever reads below 0; v5.3 with lc_clip=0: some do
    out.append("Readings clipped at 0 per cell (v5.2)." if clip else "Readings not clipped (v5.3, lc_clip=0): every axis reads both ways.")
    dt = np.median(np.diff(df.t_s.values)) if len(df) > 1 else 0.001
    k = max(1, int(round(0.05 / max(dt, 1e-4))))                 # 50 ms running mean for the peaks
    rest = df[df.step == "rest"]
    if len(rest):
        out.append(f"At rest, hands off ({len(rest)} readings, {1 / max(dt, 1e-4):.0f} per s). Mean (sd), share of readings at exactly 0.00:")
        for key in ("front", "br", "bl", "tot"):
            parts = []
            for a in "xyz":
                v = rest[f"{key}_{a}"].values
                parts.append(f"{a} {v.mean():6.2f} ({v.std():.2f}) {100 * np.mean(np.abs(v) < 0.005):3.0f} %")
            out.append(f"  {NAME[key]:10s}  " + "   ".join(parts))
        if clip:
            out.append("  A cell resting at 0.00 most of the time cannot read lower: a push that lowers its reading is lost.")
    res = {}
    steps = [s for s in dict.fromkeys(df.step) if isinstance(s, str) and s.startswith("push ")]
    if not steps:
        out.append("No push steps recorded.")
        return out
    out.append("")
    out.append("Each push (N, change from the 2 s before it; 'at 0' = the cell rested at 0 and stayed there: clipped):")
    out.append("  dir  try | total on the push axis: peak with / against the push | cells at the push moments: "
               "front, back right, back left | other totals | yours")
    for st in steps:
        label = st.split()[1]; d, att = label.split("#"); axis, sign = DIRS[d]
        before = df[df.step == f"before {label}"]
        base = (before if len(before) else rest)[CHAN].mean()
        p = df[df.step == st]
        if len(p) < 5:
            continue
        D = pd.DataFrame({c: smooth(p[c].values, k) - base[c] for c in CHAN})
        cells = [f"{c}_{axis}" for c in ("front", "br", "bl")]
        plane = [f"{c}_{a}" for c in ("front", "br", "bl") for a in ("xy" if axis != "z" else "z")]
        S = D[plane].abs().sum(axis=1).values             # push moments from every in-plane channel (x and y may be swapped)
        mom = S >= 0.5 * S.max() if S.max() > 0 else np.ones(len(S), bool)
        tot = D[f"tot_{axis}"].values
        with_ = tot.max() if sign > 0 else tot.min(); against = tot.min() if sign > 0 else tot.max()
        cm = {c: float(D[c].values[mom].mean()) for c in cells}
        floor = {c: bool(clip and base[c] < 0.3 and p[c].values[mom].mean() < 0.12 and S.max() >= 0.3) for c in cells}
        xy = {c: float(D[c].values[mom].mean()) for c in plane} if axis != "z" else {}
        oth = {b: float(D[f"tot_{b}"].values[mom].mean()) for b in "xyz" if b != axis}
        ref = refs.get(label)
        res[d] = dict(att=att, axis=axis, sign=sign, with_=float(with_), against=float(against), cells=cm, floor=floor,
                      oth=oth, Smax=float(S.max()), tot_mom=float(tot[mom].mean()), ref=ref, xy=xy)
        cs = "  ".join(f"{cm[c]:+6.2f}{' at 0' if floor[c] else '     '}" for c in cells)
        os_ = "  ".join(f"F{b} {v:+5.2f}" for b, v in oth.items())
        out.append(f"  {d:>3s}  {att:>3s} | F{axis} {with_:+6.2f} / {against:+6.2f} | {cs} | {os_} | "
                   + (f"{ref:.1f} N" if ref else "-"))
    out.append("  (A later try of the same direction replaces the earlier one below.)")
    side = [d for d in ("+x", "-x", "+y", "-y") if d in res and res[d]["xy"]]
    if side:
        out.append("")
        out.append("Each sideways push, per cell, its own x and y at the push moments (N). Shows how each cell's axes sit in the robot's:")
        out.append("  dir |  front x  front y | back R x back R y | back L x back L y")
        for d in side:
            v = res[d]["xy"]
            out.append(f"  {d:>3s} | {v['front_x']:+8.2f} {v['front_y']:+8.2f} | {v['br_x']:+8.2f} {v['br_y']:+8.2f} | {v['bl_x']:+8.2f} {v['bl_y']:+8.2f}")
    out.append("")
    out.append("What it shows:")
    for a in "xy":
        P, M = res.get(f"+{a}"), res.get(f"-{a}")
        for r, d in ((P, f"+{a}"), (M, f"-{a}")):
            if r is None:
                continue
            if r["Smax"] < 0.3:
                out.append(f"- Pushing {d}: no load cell moved by more than 0.3 N in {a}. The push did not register at all.")
                continue
            o = "y" if a == "x" else "x"
            if abs(r["oth"][o]) > max(1.0, 2 * abs(r["tot_mom"])):
                out.append(f"- Pushing {d}: it showed in F{o} ({r['oth'][o]:+.2f} N), not in F{a} ({r['tot_mom']:+.2f} N): "
                           f"the cells' x and y do not match the robot's.")
            elif abs(r["against"]) > abs(r["with_"]) and abs(r["against"]) > 0.3:
                out.append(f"- Pushing {d}: the total F{a} went mostly the WRONG way ({r['against']:+.2f} N against "
                           f"{r['with_']:+.2f} N): a reversed sign, or one cell outweighing the others the wrong way.")
            stuck = [NAME[c.split('_')[0]] for c, f in r["floor"].items() if f]
            if stuck:
                out.append(f"- Pushing {d}: {', '.join(stuck)} stayed at 0 in {a} while the other cells moved. It rests at 0, so it "
                           "cannot read lower: probably clipped by the firmware, and that part of the push is lost.")
            f, br, bl = (r["cells"][f"{c}_{a}"] for c in ("front", "br", "bl"))
            m = f + bl
            if abs(br) > 0.3 and abs(m) > 0.3:
                if np.sign(br) == np.sign(m):
                    out.append(f"- Pushing {d}: back right moved the SAME way as front + back left ({br:+.2f} against {m:+.2f} N). "
                               f"The firmware subtracts back right, so it takes away from the total: the sign looks wrong in {a}.")
                else:
                    out.append(f"- Pushing {d}: back right moved the opposite way to front + back left ({br:+.2f} against "
                               f"{m:+.2f} N): it is mounted mirrored, and subtracting it is right in {a}.")
        if P and M and P["Smax"] >= 0.3 and M["Smax"] >= 0.3:
            wp, wm = abs(P["with_"]), abs(M["with_"])
            lo, hi = sorted([(wp, f"+{a}"), (wm, f"-{a}")])
            ratio = hi[0] / max(lo[0], 0.05)
            if max(wp, wm) < 1.0:
                out.append(f"- F{a} hardly moved in either {a} push ({P['with_']:+.2f} / {M['with_']:+.2f} N).")
            else:
                out.append(f"- F{a}: pushing +{a} read {P['with_']:+.2f} N, pushing -{a} read {M['with_']:+.2f} N"
                           + (f": {lo[1]} reads {ratio:.1f} x less. If your pushes were alike, that is the clipping."
                              if ratio >= 1.5 else ": both directions read about the same."))
    U = res.get("up")
    if U and U["Smax"] >= 0.3:
        side = [(d, abs(res[d]["with_"])) for d in ("+x", "-x", "+y", "-y") if d in res]
        out.append(f"- Upward push: Fz {U['with_']:+.2f} N. Shared front {U['cells']['front_z']:+.2f}, back right "
                   f"{U['cells']['br_z']:+.2f}, back left {U['cells']['bl_z']:+.2f} N. It leaked Fx {U['oth']['x']:+.2f}, "
                   f"Fy {U['oth']['y']:+.2f} N at the push moments ({100 * abs(U['oth']['x']) / max(abs(U['tot_mom']), 0.1):.0f} % "
                   f"and {100 * abs(U['oth']['y']) / max(abs(U['tot_mom']), 0.1):.0f} % of Fz).")
        if side:
            out.append("- Sideways readings as a share of the upward one: "
                       + ", ".join(f"{d} {100 * v / max(abs(U['with_']), 0.1):.0f} %" for d, v in side)
                       + ". A hand pushes sideways a bit weaker than upwards, but not 5 x weaker.")
    if counts is not None and len(counts):
        out += [""] + counts_report(counts)
    for d, r in res.items():
        if r["ref"]:
            out.append(f"- {d}: you measured {r['ref']:.1f} N, the sensor read {abs(r['with_']):.2f} N ({100 * abs(r['with_']) / r['ref']:.0f} %).")
    return out


def counts_report(c):
    """v5.3: the nine channels in ADC counts (1 count = 0.49 N): rest level and the largest change in any push."""
    out = ["ADC counts of the nine channels (v5.3 'lc?', about 10 per s; 1 count = 0.49 N):",
           "  channel     rest mean (sd) | largest change in a push (which) | verdict"]
    rest = c[c.step == "rest"]
    for ch in CCHAN:
        r = rest[ch] if len(rest) else c[ch]
        sm = c[ch].rolling(3, center=True, min_periods=1).mean()      # 3 polls, ~0.3 s
        best, which = 0.0, "-"
        for st in dict.fromkeys(c.step):
            if not (isinstance(st, str) and st.startswith("push ")):
                continue
            lab = st.split()[1]; b = c[c.step == f"before {lab}"][ch]
            base = b.mean() if len(b) else r.mean()
            dv = sm[c.step == st] - base
            if len(dv) and abs(dv).max() > abs(best):
                best = float(dv.loc[abs(dv).idxmax()]); which = lab
        rails = r.mean() < 2 or r.mean() > 1021
        thr = max(4.0, 5 * float(r.std()))                            # counts: well above the noise
        verdict = ("at the end of the ADC range: disconnected or saturated" if rails else
                   f"did not move more than {thr:.0f} counts in any push: dead, disconnected or jammed?" if abs(best) < thr else "moves")
        out.append(f"  {NAME[ch.split('_')[0]]:10s} {ch[-1]}  {r.mean():7.1f} ({r.std():4.1f})  | {best:+7.1f} ({which:>5s})"
                   f"                   | {verdict}")
    return out


def plot(df, folder):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception:
        return None
    dt = np.median(np.diff(df.t_s.values)) if len(df) > 1 else 0.001
    k = max(1, int(round(0.05 / max(dt, 1e-4))))
    t = df.t_s.values
    fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True)
    col = {"x": "#c0392b", "y": "#2471a3", "z": "black", "front": "#1e8449", "br": "#c0392b", "bl": "#2471a3"}
    for a in "xyz":
        axes[0].plot(t, smooth(df[f"tot_{a}"].values, k), color=col[a], lw=1, label=f"total F{a}")
    for ax, a in zip(axes[1:], "xyz"):
        for key in ("front", "br", "bl"):
            ax.plot(t, smooth(df[f"{key}_{a}"].values, k), color=col[key], lw=1, label=NAME[key])
        ax.set_ylabel(f"{a} per cell (N)")
    axes[0].set_ylabel("total (N)")
    for st in dict.fromkeys(df.step):
        if isinstance(st, str) and st.startswith("push "):
            tt = df.t_s[df.step == st].values
            for ax in axes:
                ax.axvspan(tt[0], tt[-1], color="gold", alpha=0.18, lw=0)
            axes[0].text((tt[0] + tt[-1]) / 2, 1.02, st.split()[1], transform=axes[0].get_xaxis_transform(), ha="center", fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=3, loc="upper left"); ax.axhline(0, color="gray", lw=0.6)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(f"Sideways push test, by hand ({os.path.basename(folder)}); shaded: pushes. Per-cell readings below 0 are clipped by the firmware.", y=0.995)
    fig.tight_layout(); path = os.path.join(folder, "push_test.png"); fig.savefig(path, dpi=120); plt.close(fig)
    return path


def save_and_report(folder, df, refs, header, counts=None):
    df.to_csv(os.path.join(folder, "stream.csv"), index=False, float_format="%.4f")
    if counts is not None and len(counts):
        counts.to_csv(os.path.join(folder, "counts.csv"), index=False, float_format="%.2f")
    if refs:
        pd.DataFrame(sorted(refs.items()), columns=["push", "force_N"]).to_csv(os.path.join(folder, "references.csv"), index=False)
    lines = header + [""] + analyse(df, refs, counts)
    png = plot(df, folder)
    with open(os.path.join(folder, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines[len(header):]))
    print(f"\nSaved in {folder}" + (f" (plot: {os.path.basename(png)})" if png else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port")
    ap.add_argument("--x", type=float, default=0.0); ap.add_argument("--y", type=float, default=14.0)
    ap.add_argument("--z", type=float, default=390.0, help="height of the lower jaw during the test (default 390, ~13 mm below the teeth)")
    ap.add_argument("--push-time", type=float, default=12.0, help="s for each direction's pushes (default 12)")
    ap.add_argument("--show-mm", type=float, default=4.0, help="mm the lower jaw moves to show +x and +y (default 4; 0 = skip)")
    ap.add_argument("--out", default=None, help="folder for the results (default force_run_results/)")
    ap.add_argument("--analyse", metavar="FOLDER", help="only re-analyse a saved test folder (no robot)")
    a = ap.parse_args()

    if a.analyse:
        df = pd.read_csv(os.path.join(a.analyse, "stream.csv"))
        rp = os.path.join(a.analyse, "references.csv")
        refs = dict(pd.read_csv(rp).itertuples(index=False, name=None)) if os.path.exists(rp) else {}
        cp = os.path.join(a.analyse, "counts.csv")
        counts = pd.read_csv(cp) if os.path.exists(cp) else None
        save_and_report(a.analyse, df, refs, [f"Sideways push test, re-analysed {time.strftime('%Y-%m-%d %H:%M:%S')}"], counts)
        return
    if not 380.0 <= a.z <= 398.0:
        sys.exit("--z should stay between 380 and 398 mm (below the teeth, inside the usual opening).")
    base_dir = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "force_run_results")
    folder = os.path.join(base_dir, time.strftime("push_test_%Y%m%d-%H%M%S")); os.makedirs(folder)
    link = Link(a.port or find_port(), os.path.join(folder, "serial_log.txt"))
    header = [f"Sideways push test {time.strftime('%Y-%m-%d %H:%M:%S')}  port {link.ser.port}  lower jaw at X {a.x} Y {a.y} Z {a.z}"]
    refs = {}; v53 = False
    try:
        time.sleep(1.0)
        cfg = link.reply("config?", "Config:")
        header.append("Firmware: " + (cfg or "no answer to 'config?' (not jaw_code_v5)"))
        print(header[-1])
        v53 = cfg is not None and " lc_clip=" in cfg
        input(f"\nThe lower jaw will go to X {a.x}, Y {a.y}, Z {a.z} mm and stay there (it moves {a.show_mm:g} mm "
              "sideways twice to show you the directions). Nothing on the teeth, hands clear, then press Enter (Ctrl-C to cancel)... ")
        link.send("stop"); link.send("admittance"); link.step = "move"; link.move(a.x, a.y, a.z); time.sleep(4.0)
        if link.count() == 0:
            raise RuntimeError("no force lines from the firmware: is it in the admittance state? (see serial_log.txt)")
        if v53:
            r = link.reply("config:lc_clip=0", ("Config:", "Error"))
            if r is None or " lc_clip=0 " not in r + " ":
                raise RuntimeError(f"the firmware did not confirm lc_clip=0 (reply: {r})")
            input("\nv5.3: readings not clipped now. HANDS OFF the robot for the tare (1 s), then press Enter ... ")
            link.step = "tare"
            if link.reply("tare:1000", "Tare done", wait=4.0) is None:
                raise RuntimeError("no 'Tare done' from the firmware within 4 s (see serial_log.txt)")
            time.sleep(0.2); link.start_poll()
            header.append("v5.3: clipping off (lc_clip=0), mean tare over 1 s with hands off, ADC counts read 10 times a second")
            print(header[-1])
        print("Hands off: 5 s at rest ...")
        record(link, "rest", 5.0)
        rest = pd.DataFrame(link.since(0), columns=COLS); rest = rest[rest.step == "rest"]
        stuck = [f"{NAME[c.split('_')[0]]} {c[-1]}" for c in CHAN[3:] if np.mean(np.abs(rest[c].values) < 0.005) > 0.2]
        print("  rest levels (N): " + "  ".join(f"{NAME[k]} " + "/".join(f"{rest[f'{k}_{x}'].mean():.2f}" for x in "xyz")
                                               for k in ("front", "br", "bl")) + "   (x/y/z)")
        if stuck:
            print(f"  at 0.00 most of the time (cannot read lower): {', '.join(stuck)}")
        if a.show_mm > 0:
            while True:
                for axis in "xy":
                    input(f"\nWatch the LOWER jaw: it moves {a.show_mm:g} mm toward +{axis} and back. Press Enter ... ")
                    link.step = f"show +{axis}"; ramp(link, a, axis, a.show_mm)
                link.step = "between"
                if not input("Enter = go on, s + Enter = show again: ").strip().lower().startswith("s"):
                    break
        for d in ("+x", "-x", "+y", "-y", "up"):
            att = 1
            while True:
                label = f"{d}#{att}"
                print(f"\n[{d}] {HOW[d]}")
                input("  Get ready (hand near, not touching), then press Enter ... ")
                print("  Hands off for 2 s ...")
                base = record(link, f"before {label}", 2.0)
                push_window(link, label, DIRS[d][0], a.push_time, base)
                record(link, f"after {label}", 1.0); link.step = "between"
                v = parse_ref(input("  If you measured the force, type it (N, or e.g. 1.2 kg), else Enter: "))
                if v:
                    refs[label] = v
                if not input("  Enter = next direction, r + Enter = redo this one: ").strip().lower().startswith("r"):
                    break
                att += 1
        link.step = "end"; time.sleep(0.3)
    except KeyboardInterrupt:
        print("\nStopped (Ctrl-C): saving what was recorded.")
    except RuntimeError as e:
        print(f"\n{e}")
    finally:
        if v53:
            link.stop_poll(); link.send("config:lc_clip=1"); time.sleep(0.3)   # back to the v5.2 reading
            header.append("End: config:lc_clip=1 sent (clipping back on, as at boot); the mean tare stays until power off")
        rows = link.since(0)
        with link.lock: crow = list(link.counts)
        link.close()
    if not rows:
        print("Nothing recorded."); return
    if link.tare_counts:
        header.append("Tare (ADC counts, front / back right / back left, x y z): " + "  ".join(f"{v:.1f}" for v in link.tare_counts))
    save_and_report(folder, pd.DataFrame(rows, columns=COLS), refs, header, pd.DataFrame(crow, columns=CCOLS) if crow else None)


if __name__ == "__main__":
    main()
