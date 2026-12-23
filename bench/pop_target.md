# Population-target intervals: confirming run

Brief: `docs/briefs/population_target_brief.md` (design, rules and summary fixed before the run).
Harness at commit `32036b2`. Run 2026-12-23, 12:43 to 15:43 (3 h, 8 processes). All tables:
`bench/pop_target_summary.md`. Rows: `bench/pop_target.shard*.csv`.

## What ran

`:roy`, `:skewed` and `:gaussian` at r2 = 0.95, n = 2000, iv = 1, 60 replications each on new data
(`seed=20261223`), with the README's fit. Each fit gives both targets. All 180 replications
finished, with no failures, crashes or warnings.

## Result

Coverage of the population PATT by the 95% interval:

| Cell | `:conditional` | `:population` | Median width ratio |
|---|---|---|---|
| `:roy` | 0.867 | 0.917 | 1.29 |
| `:skewed` | 0.883 | 0.950 | 1.26 |
| `:gaussian` | 0.767 | 0.900 | 1.25 |
| pooled | 0.839 (151 of 180) | 0.922 (166 of 180) | 1.26 |

**Primary rule: passed, by one replication.** The threshold was 0.918; 165 of 180 would have been
below it. The simulation uncertainty of the pooled coverage (95% Wilson interval) is 0.87–0.95. The
rule says there is no evidence of under-coverage. That is weak support: a true coverage of 0.92
passes this rule 53% of the time, and 0.90 passes it 19% of the time.

**The option improves on the default, mainly for PATT.** It covered in 15 replications where the
default did not (PATE 5, PATU 1), and the reverse never happened. Its intervals are wider: PATT by
26%, PATE by 8%, PATU by 4% (medians).

**The PATT width ratio is as predicted**, inside 1.15–1.4 in all three cells.

**Per-cell flags** (`*`, below 0.894; no cell reached the conservative flag `c`):

- Under `:population`, one of nine: the `:gaussian` PATE, 0.883. By the rule it is undetermined,
  which includes chance. The bias is small (+0.003 against a half-width of 0.024) and the
  half-width is 1.8 times the sd of the error. If the true coverage were 0.95 everywhere, the chance
  of at least one flag among the nine would be about 21%, allowing for their correlation. All three
  `:gaussian` coverages are low, 0.88–0.92.
- Under `:conditional`, five of nine: PATT in all three cells, and PATE in `:roy` (0.883) and
  `:gaussian` (0.850). So the default can also be too narrow for PATE.

**Mixing.** Ten `:skewed` replications did not converge, two of them stuck. Over the 170 converged
replications the pooled PATT coverage is 0.924.

## Is there a small shortfall left?

Pooled coverage under `:population` was 0.922 for PATE, 0.922 for PATT and 0.911 for PATU. The three
come from the same fits and are not independent evidence. We looked for a cause after the run and
did not find one. We cannot tell a small real shortfall from chance, or say where it would come from.

These data may also be somewhat unlucky. The default intervals covered the sample truth (the mean of
y1 − y0 in the sample) in 0.91 of replications for PATT and PATU, against 0.95–0.98 in the earlier
`:roy`, `:skewed` and `:gaussian` runs at r2 = 0.95 (the `:gaussian` one with M = 6000).

## What this means

- Choose the target by the question. For the population the units were drawn from, use
  `:population`; for the units in the sample, keep the default.
- The option matters when the covariates explain most of the outcome variance and the effect varies
  strongly with them, as in these three cells (the diagnostic mode makes that variation larger than
  in the realistic one). Elsewhere it changes little: the predicted PATT width ratio is 1.002 for
  mixture data at r2 = 0.95 and 1.001 with realistic effects at r2 = 0.7
  (`bench/pop_target_predict.md`).
- The default stays `:conditional`. This run was not designed to change it. Not yet run with
  `:population`: mixture data, n = 500, `slopes = :cluster`, weak instruments and realistic effect
  sizes.
