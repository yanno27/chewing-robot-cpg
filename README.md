# A force-adaptive central pattern generator for a robotic chewing system

Code and data of a master's semester project in the CREATE Lab, EPFL (autumn 2026). A Stewart platform moves the lower
jaw of a chewing robot; three load cells in the fixed upper jaw measure the bite force. Instead of repeating a fixed
trajectory, the jaw follows a central pattern generator: three coupled oscillators give the rhythm, stored chewing cycles
give the path, and the bite force changes the movement.

- **Within a bite**, force slows the rhythm and lowers the top of the bite; a sudden loss of force (the food breaks) stops the closing.
- **From bite to bite**, the bite depth is corrected so that the peak force approaches a target.
- **From food to food**, the measured stiffness moves the jaw between crushing and grinding.

<img src="docs/robot.jpg" height="380" alt="The robot: fixed upper jaw with three load cells, lower jaw on six actuators">

## What is where

| Folder | Content |
|---|---|
| [`controller/`](controller) | PC side: the interface, the controller, its settings, the chewing cycles, and a demo that needs no robot |
| [`firmware/`](firmware) | Teensy 4.1 firmware: v5.2, which the controller needs, and v4, as the robot was received |
| [`robot_tests/`](robot_tests) | bench tests of the firmware, the load cells and the height of the teeth |
| [`scoring/`](scoring) | mixing score of two-colour pieces from photographs |
| [`data/`](data) | 423 robot runs sorted by experiment, the mixing scores and photographs of the pieces |
| [`analysis/`](analysis) | the numbers, tables and figures of the report, computed from `data/` |

Each folder has its own README.

## Start

```
pip install -r requirements.txt
```

**Without the robot**, the controller on a simulated jaw and a spring as food:

```
cd controller
python demo_without_robot.py
```

**With the robot** (firmware v5.2 on the Teensy, USB cable plugged in):

```
cd controller
python jaw_gui.py
```

"Coupled CPG" opens the settings of the controller described in the report. [`controller/README.md`](controller/README.md)
explains them. Keep hands out of the jaw while it moves. The controller ends a run above the hard stop set in the dialog,
and the firmware stops at 200 N.

**The numbers and figures of the report:**

```
cd analysis
python run_tables.py && python analysis.py && python rule_pair.py && python overview_curves.py
python make_tables.py && python make_figures.py
```

This takes about a minute and writes to `analysis/results/`, where the results are already stored.

The code was written with Python 3.13 on macOS.

## Limits to know before using it

- The load cells read the sideways force in one direction only, because the firmware cuts each channel at zero
  (`robot_tests/sideways_push_test.py`). The vertical force is the one the controller relies on.
- The switch that keeps the unloading rule off on the flat top of the redesigned path was added after the mixing test and
  checked on the logs, not in a run on the robot.
- The logs do not say which food was on the robot. `data/runs.csv` gives it where it was noted.

## Credits

The robot, its original firmware (v4) and the first version of the PC interface are by Barbara De Groot
(*Towards replicating the full chewing process: Initial development of a Stewart platform-based chewing robot*, master
thesis, CREATE Lab, EPFL, 2026; [Bdg9/RoboticsJawArduino](https://github.com/Bdg9/RoboticsJawArduino)). The original repository
has no licence, so ask before reusing the firmware or the interface outside the lab. The mixing score follows ViewGum
(Halazonetis et al., *Journal of Oral Rehabilitation*, 2013, [doi:10.1111/joor.12043](https://doi.org/10.1111/joor.12043)).
