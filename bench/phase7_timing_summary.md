# Phase 7 stage 6, check B1: the time cost of the burn-in hold

Brief: `docs/briefs/phase7_flip_brief.md`, part B1 (its adopted plan critique supersedes). Input: `bench/phase7_timing.csv` (24 runs). Arms: D = `burnin_hold = 0`, F = `burnin_hold = 500`; chain 1 of each rep, M = 6000 sweeps (dpm! calls of 500 and 5500 sweeps on one RNG stream), thin 3, 6d's settings; one process, one thread; ABBA order (D, F, F, D) per rep. The two runs per arm and rep measure only machine noise, so the effective sample is the reps per cell.

## mixture n = 2000 r2 = 0.95 (cell 5; reps 1, 2, 3)

| Arm | Runs | ms/sweep, sweeps 1–500 | ms/sweep, sweeps 501–6000 | Fit (s) | Fit / D chain | Chain (s) | dpm_init (s) | mean J, 1–500 | mean J, 501–6000 |
|---|---|---|---|---|---|---|---|---|---|
| D | 6 | 5.834 | 4.720 | 0.37 | 1.27% | 28.9 | 0.002 | 5.97 | 3.27 |
| F | 6 | 5.287 | 4.726 | 0.36 | 1.26% | 29.1 | 0.002 | 4.74 | 3.27 |

Medians over runs. Arm F's sweeps 1–500 exclude the fit (its in-situ time minus the separately timed copy). The fit is timed in every run (it does not depend on the arm); its share is of the median whole 6000-sweep chain under D (28.9 s). Chain = the two dpm! calls (under F, the fit included once).

| Rep | D chain (s) | F chain (s) | F/D whole chain | F/D with dpm_init | F/D per sweep, 1–500 | F/D per sweep, 501–6000 |
|---|---|---|---|---|---|---|
| 1 | 29.4 | 30.0 | 1.020 | 1.020 | 0.943 | 1.014 |
| 2 | 28.6 | 29.1 | 1.017 | 1.017 | 0.971 | 1.008 |
| 3 | 28.9 | 28.9 | 0.999 | 0.999 | 0.855 | 1.001 |
| **median** | | | **1.017** | 1.017 | 0.943 | 1.008 |

## mixture n = 500 r2 = 0.95 (cell 2; reps 1, 2, 3)

| Arm | Runs | ms/sweep, sweeps 1–500 | ms/sweep, sweeps 501–6000 | Fit (s) | Fit / D chain | Chain (s) | dpm_init (s) | mean J, 1–500 | mean J, 501–6000 |
|---|---|---|---|---|---|---|---|---|---|
| D | 6 | 1.377 | 1.201 | 0.09 | 1.25% | 7.3 | 0.001 | 4.45 | 3.24 |
| F | 6 | 1.366 | 1.201 | 0.09 | 1.26% | 7.4 | 0.001 | 4.64 | 3.28 |

Medians over runs. Arm F's sweeps 1–500 exclude the fit (its in-situ time minus the separately timed copy). The fit is timed in every run (it does not depend on the arm); its share is of the median whole 6000-sweep chain under D (7.3 s). Chain = the two dpm! calls (under F, the fit included once).

| Rep | D chain (s) | F chain (s) | F/D whole chain | F/D with dpm_init | F/D per sweep, 1–500 | F/D per sweep, 501–6000 |
|---|---|---|---|---|---|---|
| 1 | 7.3 | 7.3 | 1.008 | 1.008 | 0.969 | 0.998 |
| 2 | 7.3 | 7.4 | 1.016 | 1.016 | 0.989 | 1.005 |
| 3 | 7.3 | 7.4 | 1.011 | 1.011 | 0.990 | 0.999 |
| **median** | | | **1.011** | 1.011 | 0.989 | 0.999 |

## Reading (pre-stated)

- Whole-chain F/D median ratio above 1.10 in either cell (the README then states the cost): **no**.
- A cell median ratio, or any per-rep whole-chain ratio, above 1.5 (report to the user before the flip lands): **no**.
- Nothing else follows from B1.
