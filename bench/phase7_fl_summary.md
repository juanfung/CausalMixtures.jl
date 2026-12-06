# Phase 7 stage 6, check B2: the hold plus 2× M on the reps F leaves stuck

Brief: `docs/briefs/phase7_flip_brief.md`, part B2 (its adopted plan critique supersedes). Arms: F = D with the burn-in hold (the confirmation run), L = D with 2× M (the confirmation run), G = F with 2× M and 2× thin (this run; its sweeps 1–6000 are F's chain). Reps: `bench/phase7_fl_reps.csv` (28; the mixture n = 2000 reps where F is stuck). Inputs: G `bench/phase7_fl*.csv`, F and L `bench/phase7_confirm*.csv`. Stuck: PATE or PATU R-hat > 1.1 (strict).

**Caveats stated before the run.** The reps were selected on F's R-hat, so some of G's fall is regression to the mean; the confirmation run bounds this (F's fresh streams left 17 of 23 of D's slow reps stuck). G's post-burn-in sweeps (3001–12000) overlap F's selection window (1501–6000), which biases G toward staying stuck; L was not selected on its own path.

## Completeness

All 84 rows of each of G, F and L are present, every R-hat finite; no duplicates.

Settings: F hold 500, M 6000, thin 3; G hold 500, M 12000, thin 6; same seeds.

## Window check: G's sweeps 1–6000 are F's chain

- |G-window chain mean − F chain mean| / F chain sd over 336 (rep, chain, estimand): max 0.052 (mixture 2000 r2=0.95 rep 52 PATU), 99th percentile 0.043, 0 above 0.25 or not finite.
- Separated share, |G window − F|: max 0.0021. R-hat, G window − F: median -0.0008, range -0.021 to +0.009 (information).
- (The G window uses every other saved draw of F's window, thin 6 against 3, and its own effects RNG, so the means agree closely but not exactly.)

**Window check (every chain mean within 0.25 sd): pass**

## Per rep

| Cell | Rep | max R-hat F | G | L | Stuck F | G | L | Trapped chains G | max window z |
|---|---|---|---|---|---|---|---|---|---|
| mixture 2000 r2=0.95 | 1 | 1.245 | 1.083 | 1.077 | yes | no | no |  | 0.044 |
| mixture 2000 r2=0.95 | 2 | 1.151 | 1.024 | 1.054 | yes | no | no |  | 0.021 |
| mixture 2000 r2=0.95 | 12 | 1.119 | 1.030 | 1.058 | yes | no | no |  | 0.033 |
| mixture 2000 r2=0.95 | 18 | 1.158 | 1.096 | 1.256 | yes | no | yes |  | 0.030 |
| mixture 2000 r2=0.95 | 19 | 1.142 | 1.052 | 1.020 | yes | no | no |  | 0.028 |
| mixture 2000 r2=0.95 | 20 | 1.145 | 1.069 | 1.468 | yes | no | yes |  | 0.032 |
| mixture 2000 r2=0.95 | 21 | 1.128 | 1.063 | 1.037 | yes | no | no |  | 0.025 |
| mixture 2000 r2=0.95 | 28 | 1.177 | 1.053 | 1.011 | yes | no | no |  | 0.024 |
| mixture 2000 r2=0.95 | 36 | 1.129 | 1.039 | 1.095 | yes | no | no |  | 0.042 |
| mixture 2000 r2=0.95 | 40 | 1.441 | 1.178 | 1.053 | yes | **yes** | no |  | 0.043 |
| mixture 2000 r2=0.95 | 41 | 1.180 | 1.040 | 1.137 | yes | no | yes |  | 0.027 |
| mixture 2000 r2=0.95 | 43 | 1.119 | 1.030 | 1.021 | yes | no | no |  | 0.031 |
| mixture 2000 r2=0.95 | 45 | 1.161 | 1.071 | 1.449 | yes | no | yes |  | 0.038 |
| mixture 2000 r2=0.95 | 50 | 1.195 | 1.034 | 1.033 | yes | no | no |  | 0.031 |
| mixture 2000 r2=0.95 | 51 | 1.382 | 1.219 | 1.087 | yes | **yes** | no |  | 0.042 |
| mixture 2000 r2=0.95 | 52 | 1.607 | 1.140 | 1.006 | yes | **yes** | no |  | 0.052 |
| mixture 2000 r2=0.95 | 57 | 1.116 | 1.027 | 1.037 | yes | no | no |  | 0.025 |
| mixture 2000 r2=0.5 | 2 | 1.161 | 1.082 | 1.065 | yes | no | no |  | 0.020 |
| mixture 2000 r2=0.5 | 5 | 1.142 | 1.061 | 1.137 | yes | no | yes |  | 0.019 |
| mixture 2000 r2=0.5 | 8 | 1.135 | 1.069 | 1.027 | yes | no | no |  | 0.019 |
| mixture 2000 r2=0.5 | 13 | 1.123 | 1.048 | 1.056 | yes | no | no |  | 0.022 |
| mixture 2000 r2=0.5 | 17 | 1.178 | 1.042 | 1.042 | yes | no | no |  | 0.024 |
| mixture 2000 r2=0.5 | 23 | 1.109 | 1.091 | 1.052 | yes | no | no |  | 0.022 |
| mixture 2000 r2=0.5 | 25 | 1.125 | 1.047 | 1.018 | yes | no | no |  | 0.019 |
| mixture 2000 r2=0.5 | 28 | 1.392 | 1.061 | 1.099 | yes | no | no |  | 0.027 |
| mixture 2000 r2=0.5 | 32 | 1.132 | 1.058 | 1.020 | yes | no | no |  | 0.030 |
| mixture 2000 r2=0.5 | 33 | 1.229 | 1.128 | 1.045 | yes | **yes** | no |  | 0.023 |
| mixture 2000 r2=0.5 | 36 | 1.111 | 1.045 | 1.020 | yes | no | no |  | 0.019 |

## Rule (pre-stated): G stuck in at most 14 of 28

| Cell | Reps | Stuck F | Stuck G | Stuck L | median max R-hat F | G | L |
|---|---|---|---|---|---|---|---|
| mixture 2000 r2=0.95 | 17 | 17 | 3 | 4 | 1.158 | 1.053 | 1.054 |
| mixture 2000 r2=0.5 | 11 | 11 | 1 | 1 | 1.135 | 1.061 | 1.045 |
| **all** | 28 | 28 | 4 | 5 | 1.148 | 1.059 | 1.052 |

(Max R-hat: the larger of PATE's and PATU's. F is stuck in every listed rep by construction; the brief expects L stuck in 5 of the 28: 5 here.)

- G stuck in 4 of 28 (bar: ≤ 14).

## Paired G vs L (pre-stated comparison)

| | L stuck | L not stuck |
|---|---|---|
| **G stuck** | 0 | 4 |
| **G not stuck** | 5 | 19 |

Exact one-sided McNemar (alternative: G stuck more often than L): b = 4, c = 5, p = 0.7461.

- p ≥ 0.05: no evidence that G is stuck more often than L on these reps.

## Trapped reps (the confirmation run's definition, each arm's own chains)

- F: 0 of 28.
- G: 0 of 28.
- L: 2 of 28 (mixture 2000 r2=0.95 rep 20 chain 2; mixture 2000 r2=0.95 rep 45 chain 2).

## Rep 52 of mixture n = 2000 r2 = 0.95 (the confirmation run's near-miss: F chain 3, PATT 6.1 sd off, separated share 0.090)

| Arm | Estimand | R-hat | chain means | chain sds | chain separated share |
|---|---|---|---|---|---|
| F | PATE | 1.396 | 0.516970, 0.514195, 0.382510, 0.508324 | 0.050970, 0.057608, 0.062691, 0.053315 | 0.0014, 0.0009, 0.0898, 0.0017 |
| F | PATT | 1.540 | 1.035613, 1.028927, 0.321702, 1.050873 | 0.092031, 0.098518, 0.074832, 0.091945 |  |
| F | PATU | 1.607 | 0.113622, 0.114214, 0.419616, 0.086916 | 0.045193, 0.053061, 0.094517, 0.051270 |  |
| G | PATE | 1.135 | 0.522273, 0.509829, 0.463855, 0.507165 | 0.055609, 0.057657, 0.088498, 0.052700 | 0.0016, 0.0011, 0.0313, 0.0007 |
| G | PATT | 1.137 | 1.042388, 1.020400, 0.797853, 1.038587 | 0.096880, 0.097042, 0.352747, 0.094539 |  |
| G | PATU | 1.140 | 0.117417, 0.112362, 0.200485, 0.094238 | 0.048232, 0.050689, 0.155964, 0.047151 |  |
| G window (sweeps 1501–6000) | PATE | 1.3829 | 0.515555, 0.516756, 0.383277, 0.507089 | 0.051541, 0.058086, 0.064266, 0.053291 | 0.0019, 0.0009, 0.0898, 0.0012 |
| G window (sweeps 1501–6000) | PATT | 1.5377 | 1.034799, 1.030296, 0.320886, 1.049390 | 0.092965, 0.098700, 0.075440, 0.092884 |  |
| G window (sweeps 1501–6000) | PATU | 1.6068 | 0.111993, 0.116956, 0.421535, 0.085652 | 0.045177, 0.053264, 0.097170, 0.051443 |  |

Trapped chains (definition above): F none; G none.

## Outcome

- **The guidance "the hold plus about 2× M": confirmed** (G stuck in 4 of 28; bar ≤ 14).
- G vs L, one-sided McNemar: p = 0.7461.
