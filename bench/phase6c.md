# Phase 6c: why mixture PATT under-covers at n = 500

Recorded 2026-11-27 on an Apple M2, Julia 1.12.0. Brief: `docs/briefs/phase6c_brief.md`.
Run with `bench/phase6c_full.sh`, 8 single-threaded processes, 09:09–10:18 (1 h 9 min). All 304
tasks finished and none failed.

**Design.**
- **Data:** `simulate_selection(n; scenario = :mixture, diagnostic = true, iv = 1)`, r2 ∈ {0.5, 0.95}.
  These are tier 1's under-covering cells.
- **Common random numbers:** for each (r2, rep), every arm is fitted to the same data with the same
  chain seeds. Arm differences are therefore paired.
- **Settings:** the same as tier 1 (4 chains × 6000, 2000 saved draws per chain, the first 25% dropped,
  `n_g0 = 5`), plus 200 saved label/latent draws per chain.
- **Every arm:** `marginal`, `:common`, `sigma_scale = :hier` (the new default).

| Arm | Hierarchical intercepts | Coefficient priors | Reps (r2 0.5 / 0.95) |
|---|---|---|---|
| H (default) | on | C3 | 32 / 32 |
| N | off | C3 | 32 / 32 |
| HW | on | all 2× wider in sd | 32 / 16 |
| NW | off | all 2× wider in sd | 32 / 16 |
| **HD** | on | C3 with only the selection intercept widened, sd 0.5 → 1 | 32 / 32 |

HD was added by the coordinator after the 16-task pilot. A widened prior also widens the
hierarchical hyperprior: V_m and E[τ²] follow the intercept variances, and this was checked at run
time. There is also an n = 2000 check, arms H and HD × 4 reps per r2.

**Files:**
- `bench/phase6c_summary.md`, `bench/phase6c_n2000_summary.md`: all tables;
- `bench/phase6c*.shard*.csv`: one row per task, with the columns documented in `bench/phase6c.jl`;
- `bench/phase6c_pilot*`: the pilot.

## Results (n = 500, population PATT)

| r2 | Arm | Coverage | Bias | Width | RMSE | R-hat > 1.1 | Separated | Posterior mean τ²_d | Paired bias vs H |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | H | 0.75 | −0.224 | 0.83 | 0.311 | 0.03 | 0.018 | 0.48 | — |
| 0.5 | N | 0.59 | −0.282 | 0.70 | 0.324 | 0.00 | 0.004 | — | −0.058 ± 0.016 |
| 0.5 | HW | 0.97 | −0.103 | 0.92 | 0.206 | 0.06 (PATE/PATU 0.28) | 0.049 | 1.30 | +0.120 ± 0.021 |
| 0.5 | NW | 1.00 | −0.074 | 0.74 | 0.198 | 0.00 (PATE/PATU 0.25) | 0.036 | — | +0.149 ± 0.016 |
| 0.5 | **HD** | **0.94** | **−0.117** | 0.77 | 0.218 | 0.00 | 0.039 | 1.09 | **+0.106 ± 0.016** |
| 0.95 | H | 0.94 | −0.127 | 0.89 | 0.249 | 0.25 | 0.034 | 0.83 | — |
| 0.95 | N | 0.84 | −0.195 | 0.68 | 0.241 | 0.06 | 0.003 | — | −0.068 ± 0.021 |
| 0.95 | HW | 0.94 | +0.149 | 2.35 | 0.345 | **0.88** | 0.230 | 4.27 | +0.190 ± 0.092 |
| 0.95 | NW | 1.00 | +0.084 | 0.83 | 0.180 | 0.56 | 0.109 | — | +0.125 ± 0.019 |
| 0.95 | **HD** | **0.97** | **+0.001** | 0.76 | 0.193 | 0.09 | 0.068 | 1.51 | **+0.128 ± 0.016** |

HD reduces the PATT bias relative to H in **31 of 32** paired reps at each r2. This was recomputed
from the raw CSVs. The H arm reproduces tier 1's `:hier` cells within Monte Carlo error: bias
−0.224 against −0.213, and −0.127 against −0.165.

**HD's costs, at r2 = 0.95:**
- PATU mixes worse: R-hat > 1.1 in 0.50 of reps, against 0.31;
- PATE and PATU RMSE are 0.191 and 0.320, against 0.163 and 0.265;
- the separated share is 0.068, against 0.034.

At r2 = 0.5, HD is as good as H or better on all three estimands: RMSE 0.130 / 0.218 / 0.106
against 0.172 / 0.311 / 0.116.

**n = 2000** (4 reps; indicative):
- PATT bias under H is −0.072 at r2 = 0.5 and −0.022 at r2 = 0.95. Under HD it is −0.042 and
  +0.013.
- HD − H, paired: +0.029 ± 0.007 and +0.035 ± 0.005.
- τ²_d under H stays at 0.47 at n = 2000.

## Findings

1. **H1, shrinkage by the hierarchical intercepts, is rejected.** Turning the hierarchy off makes
   PATT *worse* (N − H = −0.06 at both r2). The hierarchy helps: it lets τ²_d rise from its prior
   mean of 0.25 to 0.5–0.8.
2. **H2 is confirmed, and it narrows to one prior.** The cause is the selection-intercept prior. Widening only
   that prior (HD) recovers 0.11–0.13 of bias, almost all of what widening every prior recovers
   (HW, NW: 0.12–0.15). Widening the outcome intercepts as well wrecks mixing at r2 = 0.95, through
   separated clusters (23%) whose missing-arm intercept is then nearly prior-only.
3. **The mechanism.**
   - In this DGP, y1 has the same mean in every type. A treated unit's type is identified only
     through the cluster propensities Φ(a_dj + …), and the true a_d are about 0.7, −0.3 and −1.3
     (variance about 0.6).
   - The C3 prior on a_dj (sd 0.5, with τ²_d ~ IG(3, 0.5), mean 0.25) pulls the cluster
     propensities together. The model then gives too few of the treated to the high-propensity,
     high-gain type, and E[y0 | d = 1] comes out too high.
   - The SATT decomposition shows this. The type-1 treated units' imputed y0 is +0.93 too high, and
     type 1 contributes −0.46 to the −0.21 SATT bias. The other types only partly offset it, so the
     treated composition is shrunk toward the population mix.
   - The effect fades as the likelihood outweighs the prior (n = 2000).
4. **H3, a merged type, is rejected.** The point partition has 3.0–3.5 clusters holding at least 5%
   of units. Controls sit in their own type's cluster 99.5–100% of the time.
5. **H4, as stated, is not a source of bias.** Treated units do co-cluster across types at
   about the same rate as within type: 0.41 against 0.40 under H. Their point-cluster "own type"
   share is 0.45, and it doesn't improve at n = 2000.
   - This is *correct* posterior uncertainty. When y1 carries no type information, a treated unit's
     cluster can only be predicted from π_j Φ_j, and the treated composition (0.50 / 0.39 / 0.11)
     bounds the within-type co-clustering at about 0.41.
   - It widens SATT but doesn't bias it. The bias comes from the composition being shrunk
     (finding 3), not from the individual assignments.
   - The donor-purity metric is size-weighted, so read it relative to its baseline.

## Recommendation (for the user's decision; no default changed)

- **Candidate fix:** a wider selection-intercept prior. Either `sd_intercept_d = 1` (HD), or keep
  m's prior and give τ²_d a weaker hyperprior so the spread of the cluster propensities is learned.
  HD removes most of the n = 500 PATT bias and its under-coverage. Coverage goes 0.75 → 0.94 and
  0.94 → 0.97, with narrower intervals.
- **Before making it a default,** check what it costs where it wasn't tested:
  - the Gaussian tier-1 cells, where C3's 0.5 was calibrated to keep propensities inside
    (0.05, 0.95);
  - realistic mode.
  - The r2 = 0.95 costs above (PATU mixing, separated share) also need a look. Option D (Phase 4g)
    targets exactly that PATU/PATE mixing, so the cleanest order is **4g first, then re-test HD
    together with D** in a tier-1-style run.
- **Not recommended:** widening the outcome-intercept or slope priors (HW, NW). They gain no more
  bias reduction than HD, and HW does not mix at r2 = 0.95.
