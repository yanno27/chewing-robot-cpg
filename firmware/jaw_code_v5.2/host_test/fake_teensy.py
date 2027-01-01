"""A stand-in Teensy for testing the PC scripts without the robot: the host simulation (sim_v5 or
sim_v4, built by run.sh) behind a pseudo serial port. Prints the port name; give it to --port.

    python fake_teensy.py [v5|v4] [mm/s-per-PWM friction-start friction-moving adc-noise load]
"""
import os, pty, subprocess, sys, threading, tty

here = os.path.dirname(os.path.abspath(__file__))
ver = sys.argv[1] if len(sys.argv) > 1 else "v5"
master, slave = pty.openpty(); tty.setraw(master); tty.setraw(slave)
proc = subprocess.Popen([os.path.join(here, "sim_" + ver), "serve"] + sys.argv[2:], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
print(os.ttyname(slave), flush=True)

def to_pc():
    while True:
        b = proc.stdout.read(4096)
        if not b: break
        os.write(master, b)
threading.Thread(target=to_pc, daemon=True).start()
try:
    while True:
        b = os.read(master, 4096)
        if not b: break
        proc.stdin.write(b); proc.stdin.flush()
except (OSError, KeyboardInterrupt):
    pass
finally:
    proc.kill()
