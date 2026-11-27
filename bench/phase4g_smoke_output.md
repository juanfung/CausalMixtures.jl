# Phase 4g smoke test: collapsed move off / :outcome / :all

generate_hedonic_data(500, 1234) (sample ATE 5.155), marginal :common defaults, 4 chains x 6000 sweeps, 2000 draws saved per chain (thin 3), first 500 discarded; effects(n_g0 = 5); julia 1.12.0, 1 thread(s).

## Effects: ESS per 1000 draws (bulk) and R-hat

| collapsed_move | PATE mean (sd) | PATE ESS/1000 | PATE R-hat | PATT mean (sd) | PATT ESS/1000 | PATT R-hat | PATU mean (sd) | PATU ESS/1000 | PATU R-hat | k (R-hat) |
|---|---|---|---|---|---|---|---|---|---|---|
| :none | 5.361 (0.247) | 29.5 | 1.016 | 6.568 (0.332) | 27.3 | 1.011 | 4.096 (0.359) | 25.8 | 1.030 | 1.26 (1.003) |
| :outcome | 5.321 (0.248) | 75.8 | 1.014 | 6.537 (0.347) | 55.5 | 1.017 | 4.044 (0.357) | 72.3 | 1.013 | 1.27 (1.006) |
| :all | 5.333 (0.251) | 64.9 | 1.006 | 6.536 (0.349) | 54.8 | 1.010 | 4.073 (0.351) | 53.9 | 1.014 | 1.23 (1.002) |

Sample truth: ATE 5.155, TT 6.671, TUT 3.565.

## The collapsed move's proposal and acceptance, per chain

| collapsed_move | acceptance after adaptation | acceptance during adaptation | frozen lambda | Hessians in C^-1 |
|---|---|---|---|---|
| :outcome | 0.288, 0.260, 0.285, 0.277 | 0.308, 0.311, 0.309, 0.297 | 1.400, 1.358, 1.441, 1.357 | 122, 119, 170, 130 |
| :all | 0.317, 0.273, 0.287, 0.283 | 0.300, 0.312, 0.301, 0.317 | 1.072, 1.189, 1.178, 1.162 | 120, 129, 137, 113 |

## Timing: seconds per 1000 sweeps (median over chains; per chain)

| collapsed_move | s / 1000 sweeps | per chain |
|---|---|---|
| :none | 0.99 | 0.99, 0.98, 0.98, 1.00 |
| :outcome | 1.23 | 1.19, 1.22, 1.24, 1.24 |
| :all | 1.24 | 1.24, 1.25, 1.24, 1.23 |
