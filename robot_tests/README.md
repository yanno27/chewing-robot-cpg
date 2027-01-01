# Tests on the robot

The interface must be closed, because it holds the serial port. Each script finds the Teensy by itself (or use `--port`), writes a folder
in `force_run_results/` here, and explains its steps in its first lines and with `--help`.

| Script | Question | Needs |
|---|---|---|
| `firmware_baseline_test.py` | does the firmware answer as v4, and how large is the dead travel at a reversal? | a stiff object on the teeth; nothing with `--fingerprint-only` |
| `firmware_loop_test.py` | lag, dead travel and noise of the position loop with each option of v5.2 | free air |
| `sideways_push_test.py` | does each load cell see a sideways push, in both directions? | pushing the upper teeth by hand |
| `teeth_approach_test.py` | at what height does a force appear with nothing on the teeth? | free air |

Order after a change of the firmware: baseline with `--fingerprint-only`, loop test, then a run with a low force limit.
