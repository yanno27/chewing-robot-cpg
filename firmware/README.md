# Firmware (Teensy 4.1)

| Folder | What it is |
|---|---|
| `jaw_code_v5.2/` | **needed by the controller.** v4 plus feed-forward, friction compensation, a faster position filter and a position report |
| `jaw_code_v4/` | the firmware as the robot was received, from [Bdg9/RoboticsJawArduino](https://github.com/Bdg9/RoboticsJawArduino); the way back |
| `hex/` | both, compiled, for the Teensy Loader |

`checksums.md5` in each folder lists the source files as they were flashed.

**Which firmware a run used:** v4 until 16 November 2026, 17:26; then v5 and v5.1 on that day, two earlier states of v5.2;
v5.2 from 18 November on. See the column `firmware` of `data/runs.csv`.

## Building and flashing

Open `main/main.ino` in the Arduino IDE with Teensyduino and the library CD74HC4067, or load the hex file with the Teensy
Loader. The hex files were built with arduino-cli 1.4.1, Teensy core 1.62.0 (`teensy:avr:teensy41`) and CD74HC4067 1.0.2.
Copy the six `cal_act*.txt` files from the SD card to a computer first: they hold the calibration of the actuators.

After flashing, run `robot_tests/firmware_loop_test.py`, then a first run with a low force limit.

## What v5.2 adds

Every option is off when the robot starts. With all of them off the position loop is that of v4: in the PC simulation
both versions send the same motor commands.

| Option | Command | Effect |
|---|---|---|
| Velocity feed-forward | `config:ff=1` | the commanded speed of each actuator drives its motor directly (`ff_gain` PWM per mm/s); the lag falls from 0.40 to 0.12 s in the free-air test. Ignored above 30 mm/s and when the speed changes by more than 15 mm/s at once, which is a step of the command and not a speed |
| Friction compensation | `config:friction=1` | v4 sends no power below an error of 0.8 mm. Here a push (`fric_pwm`) is added in the direction of motion; the motor stops once a still target is reached within `err_off`, starts again outside `err_on`, and the power is ramped over 0.05 s |
| Fast position filter | `config:filter=1` | 8 readings per update and a window of 30 ms, in place of 1 reading and 100 ms |
| Position report | `config:report=2` | a line with the six measured lengths, the six targets and the six PWM values, 50 times per second |

`config?` prints the settings and the version, `config:reset=1` switches everything off. The tuning values are
`config:fric_pwm=`, `config:ff_gain=`, `config:err_on=` and `config:err_off=`; a value out of range changes nothing. The position
reading is noisy (about 1.25 mm per reading), so the thresholds of the friction compensation must not be too small: the
controller sends 0.60 and 0.25 mm.

One change is always on: the reading buffers of the load cells have 16 bits instead of 8 (`LC_WIDE_BUFFER` in
`LoadCell3Axis.h`). In v4 a reading above about 125 N on one axis of one cell wrapped around to a small value.

## Trying it on the PC (`jaw_code_v5.2/host_test/`)

`./run.sh` compiles the source of both versions against a simulated robot (needs a C++ compiler). `./sim_v5 compare` and
`./sim_v5 sweep` compare the loops, `./sim_v4 hash` and `./sim_v5 hash` check that v5.2 with its options off equals v4.
`python fake_teensy.py` puts the simulation behind a pseudo serial port and prints its name, so the interface can be tried
without the robot (macOS and Linux):

```
python fake_teensy.py                       # prints for example /dev/ttys003
python jaw_gui.py --port /dev/ttys003       # in controller/, in a second terminal
```

The simulated motor is an assumption, tuned so that v4 shows the lag and the dead travel measured on the robot. It shows how
the loops compare, not what the robot will do. Its load cells read no force.
