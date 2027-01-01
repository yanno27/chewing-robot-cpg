# Controller

| File | Role |
|---|---|
| `jaw_gui.py` | the interface: serial link to the Teensy, manual commands, start and stop of the controllers |
| `cpg_dialog.py` | the settings window of the coupled controller |
| `cpg_settings.py` | every constant, with its unit and meaning, and the presets (healthy, natural ageing, TMD) |
| `cpg_coupled.py` | **the controller of the report**: coupled oscillators, slowing, lowering, bite depth, pattern blend, unloading rule, probe |
| `cpg_control.py` | its base class: force reading and tare, approach, run loop, hard stop, log files. Also a simpler one-oscillator controller ("CPG Control") |
| `cpg_patterns.py` | reads a chewing cycle and fits it with eight harmonics |
| `patterns/` | the chewing cycles ([README](patterns/README.md)) |
| `make_grinding_glide.py` | writes the redesigned grinding path |
| `force_control.py` | the first controller of the project, a vertical wave with a force limit ("Force Control") |
| `platform_kinematics.py` | jaw position from the six actuator lengths |
| `run_records.py` | format of the log files and plots |
| `demo_without_robot.py` | the controller on a simulated jaw and food |

## How the code follows the report

| Report | Code (`cpg_coupled.py`, `cpg_settings.py`) |
|---|---|
| Eq. (1), phases and amplitudes of the three oscillators | `_cpg_step` |
| Eq. (2), from the oscillators to the jaw position | `_shape_dz`, `_shape_dx`, `_shape_dy`; blend *m*: `_set_shape`, `_advance_mix` |
| Eq. (3), contact slows the phase | `_cpg_step` |
| lowering of the top of the bite | `_reflex_now`, `auto_reflex_gain` |
| bite depth *b* from the peak force | `_learn_bite` |
| choice of the path from the stiffness | `_update_mix_target` |
| unloading rule | `_sudden_drop` and the part of `_cpg_step` that calls it. Off on the flat top of the redesigned path: a switch added after the mixing test and checked on the logs, not on the robot |
| probe (optional) | `_probe_step`, `_finish_probe` |

## Starting a run

![The settings window](../docs/dialog.png)

1. Patient profile tab: choose the preset. It sets the period, the opening and the sideways scale, and proposes the patterns.
2. Run tab: force limit and hard stop, number of cycles, pattern or patterns.
3. With two patterns, set "Grinding when" to the stiffness rule (15 N/mm in the report). With one pattern the jaw keeps to it.
4. For a mixing test: "start and end at the maximum opening" to load the food, and a pause every 5 bites to fold it.

The settings of every recorded run are in [`data/runs.csv`](../data/runs.csv).

A run writes `force_run_results/coupled_cpg_run_<date-time>[_name]` in the folder the interface was started from: `.csv`
(one row per command), `_events.csv`, `_raw.csv` (every force sample, about 1000 per second), `.png` and `_position.png`. The
columns are explained in [`data/README.md`](../data/README.md).

The controller asks the firmware for its feed-forward, friction compensation and position report at the start of a run
and switches them off at the end. It does not start if the firmware does not confirm them (v4 does not know them).
