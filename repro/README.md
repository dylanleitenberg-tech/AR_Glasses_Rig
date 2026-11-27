# Reproduce the results table

Shared so the reported numbers can be checked. The rest of the code is private. All rights reserved.

## The data

`data/samples_20260818.db` (SQLite, one table `samples`) holds 33 alignments from one wearer, recorded on 18 Aug 2026 with the glasses in follow display mode (a virtual screen about 22 deg across). For each alignment the wearer moved the overlay dot until it sat on a real target. Each row has:

- `features`: 8 numbers from the world cameras (the target's normalised position in the left and right world-camera frames, then 4 fixed eye-position values)
- `pixel_x`, `pixel_y`: where the wearer put the dot, normalised 0..1 on the display (the ground truth)
- `seat`: 0..5, one ID per program restart (6 seat IDs)
- `weight`, `ts`, `note` (`note` only records the display mode)

`data/display_session.json` holds the display constants tuned live during the session (FOV 22.0 deg, centre offset -0.006, -0.466).

`software/` is `calibrator.py`, `geometry.py` and the modules they import (`rig.py`, `optics.py`, `anatomy.py`, `world_mesh.py`), unchanged from the commit that produced the results.

## Run

```
pip install numpy
python3 reproduce.py
```

Only numpy is needed (`requirements.txt` pins the tested version, 2.0.2, on Python 3.9). It takes a few seconds and opens the database read-only. The folds and seeds are fixed, so the output is the same on every run.

## What it compares

The same folds are used for every model: leave-one-out (33 folds), leave-one-seat-out (6 folds), and 5-fold (a fixed shuffle).

- **residual**: geometry with the live-tuned constants, plus the gated learned residual from `calibrator.py`
- **geometry, live**: geometry only, with the live-tuned constants
- **geometry, run**: geometry only, with the constants the run started with (21.75 deg, 0, -0.5)
- **geometry, refit**: geometry only, with FOV and centre refit by least squares on each training fold
- **geo refit+aspect**: as above, plus the world cameras' vertical aspect (`geometry.py` assumes 16:10 sensors)
- **geo refit+aspect+roll**: as above, plus a roll of the virtual screen about its centre; the strongest geometry-only baseline here

The aspect and roll terms are added in `reproduce.py`; `software/` is unchanged. For leave-one-out and leave-one-seat-out it also prints how many of the 33 samples the residual gets closer than two of the geometry baselines, with a bootstrap 95% interval for the difference in medians (4000 resamples, fixed seed).

## Units

- px@1080 = normalised error x 1080
- true px = error measured on the 1920x1080 display of each eye

## Expected output

```
33 alignments, 6 seats (program restarts), features per sample: 8

== leave-one-out (33 folds) ==
                           median      p90 |   median      p90
                                   px@1080 |           true px
  residual                   3.22     6.22 |     4.19     6.70
  geometry, live            10.17    22.52 |    12.96    25.98
  geometry, run             32.90    47.39 |    34.08    49.42
  geometry, refit            9.16    22.12 |    14.53    25.74
  geo refit+aspect           7.91    17.30 |    11.35    21.81
  geo refit+aspect+roll      4.48    11.55 |     5.27    11.59
  residual kept by its gate on 33 of 33 folds
  refit FOV 22.26 .. 22.46 deg; aspect 0.597 .. 0.603; roll -2.20 .. -1.88 deg
  paired vs geometry, refit:      residual better on 28/33; median gap (it - residual) 95% CI 4.14 .. 9.67 px@1080
  paired vs geo refit+aspect+roll: residual better on 21/33; median gap (it - residual) 95% CI -0.13 .. 2.87 px@1080

== leave-one-seat-out (6 folds) ==
                           median      p90 |   median      p90
                                   px@1080 |           true px
  residual                   3.19     7.94 |     3.98     8.01
  geometry, live            10.17    22.52 |    12.96    25.98
  geometry, run             32.90    47.39 |    34.08    49.42
  geometry, refit            9.07    20.94 |    13.17    26.19
  geo refit+aspect           7.87    16.92 |    10.80    20.45
  geo refit+aspect+roll      5.09    10.59 |     5.75    10.77
  residual kept by its gate on 6 of 6 folds
  refit FOV 22.26 .. 22.41 deg; aspect 0.598 .. 0.603; roll -2.21 .. -1.73 deg
  paired vs geometry, refit:      residual better on 27/33; median gap (it - residual) 95% CI 3.59 .. 9.35 px@1080
  paired vs geo refit+aspect+roll: residual better on 22/33; median gap (it - residual) 95% CI -0.40 .. 3.12 px@1080

== 5-fold (5 folds) ==
                           median      p90 |   median      p90
                                   px@1080 |           true px
  residual                   3.87     7.37 |     4.87     8.27
  geometry, live            10.17    22.52 |    12.96    25.98
  geometry, run             32.90    47.39 |    34.08    49.42
  geometry, refit           10.20    22.47 |    14.09    26.31
  geo refit+aspect           9.45    17.02 |    11.37    21.75
  geo refit+aspect+roll      5.78    11.72 |     6.17    12.09
  residual kept by its gate on 5 of 5 folds
  refit FOV 22.16 .. 22.48 deg; aspect 0.595 .. 0.605; roll -2.40 .. -1.71 deg
```

The code was written with AI coding agents under Dylan's direction.
