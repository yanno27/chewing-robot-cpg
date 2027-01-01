# Data

Robot runs of 15 October to 19 December 2026 and the mixing scores, as used in the report. Files of runs are unchanged copies
of what the controller wrote.

```
runs.csv            index: one row per run, with its file, food, settings and firmware
runs/
  development/      306 runs by date, recorded while the controller was being developed
  rigid_object/     6 runs on metal, with and without the probe (9 November)
  unloading_rule/   5 runs before and after the unloading rule was added (2 November)
  real_food/        33 runs by food: crisps, biscuit, cheese, carrot, ... (16 and 27 November, 7 December)
  food_switch/      1 run in which the food was changed twice (15 December)
  sideways_force/   5 runs on silicone (18 December)
  mixing_test/
    main_test/      51 runs: nine conditions of five pieces (18 and 19 December)
    earlier_pieces/ 16 runs: three conditions of five pieces (10 to 17 December)
mixing_scores/      scores of the two-colour pieces
piece_photos/       both faces of every piece after 50 cycles, and the reference pieces (background removed)
```

A run is named by the date and time at which it ended. In `mixing_test/` the number of the piece comes first. A piece that was
chewed in several runs has several files.

## runs.csv

| Column | Meaning |
|---|---|
| `run`, `file` | name of the run; its log, relative to this folder. The events are in the same place, `..._events.csv` |
| `group`, `name` | subfolder; the name typed in the interface. Names were typed by hand; where they differ, `condition` and `food` are correct |
| `food` | where it was noted; empty: not noted |
| `condition`, `piece`, `specimen` | mixing test: condition, piece 1 to 5, label of the piece in `mixing_scores/` |
| `patterns` | files of `controller/patterns/`; "a -> b": the jaw moved between the two. `late_grinding`, used in two early runs, is not in the repository |
| `cycles`, `limit_N` | number of cycles asked for; force limit (target peak force) |
| `reflex_gain`, `limit_checked` | lowering of the top of the bite (mm/s per N); 1 if it agrees with the limit read |
| `firmware` | v4, v5, v5.1 or v5.2, from the dates of flashing, since the logs do not store it |
| `feedforward`, `friction_comp` | firmware options on |
| `fast_start` | 1: the force of the first bites was not capped ("force ramp-up" off) |
| `real_clock` | 0: older runs, whose controller clock ran slower than real time; `t_wall_s` is the real time |
| `loading_mm`, `opens_for_food`, `pause_every` | opening at which the food is loaded (0: none); opens wider for thick food; pause every n bites |
| `unloading_closing_only` | 1: the unloading rule acts only while the jaw closes |
| `position_logged` | 1: the jaw position was measured |
| `probe` | 1: the run started with the slow probe bite |
| `commands`, `events` | rows of the log; 1 if there is an events file |
| `development_set` | 1: one of the 352 runs of 15 October to 11 December behind Fig. 2a and b |

The settings were read from the titles of the saved plots, because the logs do not store them. One run, 20261123-160423, has no readable title.

## Logs, one row per command (about every 26 ms)

| Column | Meaning |
|---|---|
| `t_s`, `t_wall_s` | controller time; real time (s) |
| `F_N`, `F_norm_N` | vertical bite force, which the controller uses; size of the force in all directions (N, tared) |
| `Fx_tared_N`, `Fy_tared_N` | sideways and front-back force (N, tared). Read in one direction only, because the firmware cuts each load-cell channel at zero |
| `reflex_mm` | lowering of the top of the bite by the force |
| `bite_depth`, `pattern_mix` | *b* and *m* of the report |
| `x_mm`, `y_mm`, `z_mm` | target position of the jaw now (mm; z upwards, the teeth touch at 403) |
| `z_plan_mm` | target height without the lowering |
| `x_sent_mm`, `y_sent_mm`, `z_sent_mm` | command sent, ahead of the target by the lag of the actuators |
| `x_meas_mm`, `y_meas_mm`, `z_meas_mm` | measured position, from the actuator lengths; `pose_fit_rms_mm`: residual of that fit |
| `L1_meas_mm` ... `L6_meas_mm`, `pwm1` ... `pwm6`, `pos_fw_time_ms` | actuator lengths, motor power, time of the report on the Teensy |
| `period_now_s`, `opening_now_mm`, `phase_speed_rad_s`, `step_s` | period and opening in use, speed of the vertical phase, duration of the step |
| `Fx`, `Fy`, `Fz`, `n_avg` | force before the tare, mean of the `n_avg` samples since the last command |
| `fw_time_ms`, `fw_dt_ms`, `buffer_ms`, `queue_ms`, `age_at_use_ms`, `backlog_bytes` | timing of the force signal |
| `x_reflex_mm` | two runs of 15 October only: sideways correction by the force |

Older logs have fewer columns; the measured position starts on 16 November, 17:29.

**Events** (`t_s, kind, label`): `bite` (depth *b* before → after), `break` (the unloading rule fired: force before → after), `probe`
(stiffness read), `mix`, `blend`, `pattern` (the path changed), `reading` (stiffness and decision of a bite), `rule` (pattern rule of the run), `pause`, `resume`, `stop`
(hard stop).

## mixing_scores/

| File | One row per |
|---|---|
| `pieces.csv` | piece: condition, number, material, thickness |
| `photos.csv` | photograph: piece, cycles, face, run; `crop`: part of the frame used, if not all (x0 x1 y0 y1, as shares) |
| `photo_scores.csv` | photograph: hue spread (`viewgum_sd`), mean hue, resultant length `R`, pixels, and the spread with both colours weighted equally (`sd_balanced`) |
| `specimen_scores.csv` | piece and cycle count, mean of the faces |
| `piece_scores.csv` | piece and cycle count, in %: score of the report (`viewgum_pct`: hue-spread formula of ViewGum) and corrected score (`corrected_pct`) |
| `piece_scores_rebalanced.csv` | the same for the rebalanced score, with the shares of unmixed yellow, unmixed blue and mixed pixels |

One face was photographed every five cycles, both faces after 50, 60 and 100. Stiff pieces are plasticine, soft ones play-dough.
`scoring/` has the scripts.

`healthy-grind-5mm-R2` is a surplus sixth piece of its condition. It is not part of the group of five.

## Not in the repository

Raw force samples (about 1000 per second, 1.3 GB), the plots saved with each run, 97 runs not used in the report, and the 816
original photographs.
