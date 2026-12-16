# bench/coverage_summary.jl -- summarize a coverage run (bench/coverage.jl output: every CSV whose
# name starts with the base name, i.e. the base CSV and its shards), with the rules of
# docs/briefs/coverage_tiers_brief.md ("Rules, stated before the run"), written before the main run.
#   julia --project=. bench/coverage_summary.jl bench/cov_t2_misspec.csv [tier1=bench/coverage_tier1_n2000]
#
# Columns are read by name. Rows of files without the later columns get move = none, hold = 0
# (as bench/coverage.jl reads them) and M = NA (tier-1-era; the file name may say more), and NA for
# the per-chain statistics. A cell is (scenario, n, r2, iv, prior, diagnostic, move, hold, M), in
# that order, so arms that differ in move, hold or M are never pooled.
#
# Per cell and estimand (S reps, se = sqrt(0.95 * 0.05 / S)):
# - population (pop) and sample-truth coverage, the MC se of the population coverage, mean width,
#   mean bias and RMSE against the population truth, mean interval score (alpha = 0.05, population
#   truth), median R-hat and median bulk ESS;
# - stuck: share of reps with PATE or PATU R-hat > 1.1 (Phases 6d and 7);
# - trapped (primary, Phase 7, bench/phase7_confirm_summary.jl): a chain whose PATE or PATU mean is
#   more than 3 s_other from the median of the rep's other chains (s_other = sqrt of the mean of
#   the other chains' within-chain posterior variances) and whose post-burn-in mean separated share
#   is > 0.10; a rep is trapped if any chain is;
# - trapped 6d (secondary, Phase 6d): max R-hat over PATE and PATU > 1.2 and some chain's separated
#   share > 0.10;
# - converged reps: max R-hat over PATE, PATT and PATU < 1.05; their count and population coverage;
# - flag: `*` when population coverage < 0.95 - 2 se ("*, marginal" when within 1 se of that
#   threshold: with about 30 cell-estimand tests about 0.7 false flags are expected); `c` when
#   coverage >= 0.99 (conservative; read with the width);
# - verdict, for a flagged cell-estimand: with at least 30 converged reps, "mixing problem" when
#   their coverage is >= 0.95 - 2 se at their own count, else "model problem", then "biased" when
#   |mean bias| > half the median interval half-width, else "under-covered" (bias and widths over
#   the converged reps); "undetermined" with fewer than 30 converged reps.
# Tiers are recognised from the cell: tier 3 = diagnostic false (a spot check: only coverage below
# 0.85 is a finding), tier 4 = scenario weak_iv or iv < 1 (also coverage by first-stage F tercile),
# tier 2 = scenario skewed or roy, tier 1b = mixture n 2000 r2 0.95 iv 1 hier diagnostic, from a
# file with the M column (also Wilson intervals for stuck and trapped, and a paired McNemar table
# against tier 1's hier rows of the same cell, read from tier1=; same seeds, so the same data).
# A last table, when the run has both C3 and hier arms, compares them as before (Phase 6b).
using Statistics, Printf

const ARGD = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS[2:end])
const ESTS = ("pate", "patt", "patu")
const Z = 1.959963984540054

function load(prefix; exact::Bool=false)
    base = replace(prefix, r"\.csv$" => "")
    dir, bn = dirname(base), basename(base)
    rows = Dict{String,String}[]
    for f in readdir(isempty(dir) ? "." : dir; join=true)
        ok = exact ? occursin(Regex("^" * bn * raw"(\.shard\d+)?\.csv$"), basename(f)) :
                     startswith(basename(f), bn) && endswith(f, ".csv")
        ok || continue
        ls = readlines(f)
        isempty(ls) && continue
        h = String.(split(ls[1], ","))
        for l in ls[2:end]
            fl = String.(split(l, ","))
            length(fl) == length(h) || continue   # a partly written line
            r = Dict(zip(h, fl))
            get!(r, "move", "none"); get!(r, "hold", "0"); get!(r, "M", "NA"); get!(r, "thin", "NA")
            for c in ("chain_means", "chain_sds", "chain_sep")
                get!(r, c, "NA")
            end
            push!(rows, r)
        end
    end
    return rows
end

rows = load(ARGS[1])
isempty(rows) && error("no rows for $(ARGS[1])")
const CELLCOLS = ("scenario", "n", "r2", "iv", "prior", "diagnostic", "move", "hold", "M")
cellof(r) = Tuple(r[c] for c in CELLCOLS)
num(r, k) = parse(Float64, r[k])
nums(r, k) = parse.(Float64, split(r[k], ";"))

## rep-level data: (cell, rep) => estimand => row
byrep = Dict{Tuple,Dict{String,Dict{String,String}}}()
for r in rows
    d = get!(byrep, (cellof(r), r["rep"]), Dict{String,Dict{String,String}}())
    haskey(d, r["estimand"]) && error("duplicate row: $(cellof(r)) rep $(r["rep"]) $(r["estimand"])")
    d[r["estimand"]] = r
end
incomplete = [k for (k, d) in byrep if length(d) != 3]
repsof(c) = sort([k[2] for k in keys(byrep) if k[1] == c && length(byrep[k]) == 3]; by=x -> parse(Int, x))

tier(c) = c[6] == "false" ? "3" : (c[1] == "weak_iv" || parse(Float64, c[4]) < 1) ? "4" :
          c[1] in ("skewed", "roy") ? "2" :
          (c[1:6] == ("mixture", "2000", "0.95", "1.0", "hier", "true") && c[9] != "NA") ? "1b" : "-"
## cells in tier order (2, 3, 4, 1b, others), then by the cell columns
const TIERORDER = Dict("2" => 1, "3" => 2, "4" => 3, "1b" => 4, "-" => 5)
cells = sort(unique(first.(collect(keys(byrep)))); by=c -> (TIERORDER[tier(c)], c[1:2]..., parse(Float64, c[3]), parse(Float64, c[4]), c[5:end]...))

## mixing per rep
stuck(d) = num(d["pate"], "rhat") > 1.1 || num(d["patu"], "rhat") > 1.1
maxrhat(d) = maximum(num(d[e], "rhat") for e in ESTS)
converged(d) = maxrhat(d) < 1.05
function trapped_chains(means, sds, seps)   # bench/phase7_confirm_summary.jl, verbatim logic
    nc = length(seps)
    tr = falses(nc)
    for ch in 1:nc
        oth = setdiff(1:nc, ch)
        dev = any(("pate", "patu")) do e
            s_other = sqrt(mean(sds[e][oth] .^ 2))
            abs(means[e][ch] - median(means[e][oth])) > 3 * s_other
        end
        tr[ch] = dev && seps[ch] > 0.10
    end
    return tr
end
function trapped(d)   # primary (Phase 7); missing without the per-chain columns
    d["pate"]["chain_means"] == "NA" && return missing
    return any(trapped_chains(Dict(e => nums(d[e], "chain_means") for e in ("pate", "patu")),
                              Dict(e => nums(d[e], "chain_sds") for e in ("pate", "patu")), nums(d["pate"], "chain_sep")))
end
function trapped6d(d)   # secondary (Phase 6d)
    d["pate"]["chain_sep"] == "NA" && return missing
    return max(num(d["pate"], "rhat"), num(d["patu"], "rhat")) > 1.2 && any(>(0.10), nums(d["pate"], "chain_sep"))
end
share(v) = any(ismissing, v) ? NaN : mean(v)
fmtshare(x) = isnan(x) ? "NA" : @sprintf("%.2f", x)

thr(S) = 0.95 - 2 * sqrt(0.95 * 0.05 / S)
cover(r) = num(r, "cover_pop")
function iscore(r)   # interval score, alpha = 0.05, population truth
    lo, hi, x = num(r, "lo"), num(r, "hi"), num(r, "pop_truth")
    return (hi - lo) + (2 / 0.05) * (max(lo - x, 0.0) + max(x - hi, 0.0))
end

## per cell-estimand statistics over a set of reps
function stats(c, est, reps)
    rs = [byrep[(c, rep)][est] for rep in reps]
    S = length(rs)
    cp = mean(cover.(rs))
    return (S=S, cp=cp, cs=mean(num.(rs, "cover_sample")), width=mean(num.(rs, "width")),
            bias=mean(num.(rs, "bias_pop")), rmse=sqrt(mean(num.(rs, "bias_pop") .^ 2)), is=mean(iscore.(rs)),
            rhat=median(num.(rs, "rhat")), ess=median(num.(rs, "ess_bulk")),
            halfw=median(num.(rs, "width")) / 2)
end
function flagof(cp, S)
    t, se = thr(S), sqrt(0.95 * 0.05 / S)
    cp < t && return cp >= t - se ? "*, marginal" : "*"
    cp >= 0.99 && return "c"
    return ""
end
function verdict(c, est, reps, st)
    startswith(flagof(st.cp, st.S), "*") || return ""
    conv = [rep for rep in reps if converged(byrep[(c, rep)])]
    length(conv) < 30 && return "undetermined ($(length(conv)) converged)"
    sc = stats(c, est, conv)
    sc.cp >= thr(sc.S) && return "mixing problem"
    return "model problem, " * (abs(sc.bias) > sc.halfw / 2 ? "biased" : "under-covered") *
           @sprintf(" (converged: bias %+.4f, median half-width %.4f)", sc.bias, sc.halfw)
end

println("# Coverage summary: `$(ARGS[1])`\n")
println("Rules: `docs/briefs/coverage_tiers_brief.md`; definitions in the header of `bench/coverage_summary.jl`. ",
        "Coverage is of the population truth unless marked sample; se = sqrt(0.95 · 0.05 / reps). Flag `*`: below 0.95 − 2 se; ",
        "`c`: at or above 0.99. Stuck, trapped and converged are per rep, repeated on the three estimand rows.\n")
isempty(incomplete) || println("**$(length(incomplete)) (cell, rep) pairs do not have all three estimand rows and are left out.**\n")

println("## Per cell and estimand\n")
println("| tier | scenario | n | r2 | iv | prior | diag | move | hold | M | estimand | reps | cover pop ± se | cover sample | width | bias | RMSE | int. score | med R-hat | med ESS | stuck | trapped | trapped 6d | converged: n, cover | flag | verdict |")
println("|", repeat("---|", 26))
for c in cells
    reps = repsof(c)
    isempty(reps) && continue
    ds = [byrep[(c, rep)] for rep in reps]
    stk, trp, t6 = share(stuck.(ds)), share(trapped.(ds)), share(trapped6d.(ds))
    conv = [rep for rep in reps if converged(byrep[(c, rep)])]
    for est in ESTS
        st = stats(c, est, reps)
        ccv = isempty(conv) ? "0, —" : @sprintf("%d, %.3f", length(conv), mean(cover(byrep[(c, rep)][est]) for rep in conv))
        fl = flagof(st.cp, st.S)
        vd = verdict(c, est, reps, st)
        if tier(c) == "3"
            vd = (st.cp < 0.85 ? "**finding** (tier 3: below 0.85)" : "tier 3: not a finding") * (isempty(vd) ? "" : "; " * vd)
        end
        @printf("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %d | %.3f ± %.3f | %.3f | %.4f | %+.4f | %.4f | %.4f | %.3f | %.0f | %s | %s | %s | %s | %s | %s |\n",
                tier(c), c..., est, st.S, st.cp, sqrt(0.95 * 0.05 / st.S), st.cs, st.width, st.bias, st.rmse, st.is,
                st.rhat, st.ess, fmtshare(stk), fmtshare(trp), fmtshare(t6), ccv, fl, vd)
    end
end

println("\n## Per cell: time and fit\n")
println("Seconds per rep (one process, all chains and effects), separated share, clusters with ≥ 5% of units, ",
        "and the posterior Σ scale r (data value).\n")
println("| tier | scenario | n | r2 | iv | prior | diag | move | hold | M | reps | s/rep mean | s/rep max | sep | k (≥ 5%) | r1, r0 post (data) | median F |")
println("|", repeat("---|", 17))
for c in cells
    reps = repsof(c)
    isempty(reps) && continue
    rs = [byrep[(c, rep)]["pate"] for rep in reps]
    secs = num.(rs, "secs")
    rpo = num.(rs, "r1_post")
    @printf("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %d | %.0f | %.0f | %.3f | %.2f | %s | %.1f |\n",
            tier(c), c..., length(reps), mean(secs), maximum(secs), mean(num.(rs, "sep_share")), mean(num.(rs, "k5_mean")),
            all(isnan, rpo) ? @sprintf("— (%.3f, %.3f)", mean(num.(rs, "r1_data")), mean(num.(rs, "r0_data"))) :
                              @sprintf("%.3f, %.3f (%.3f, %.3f)", mean(rpo), mean(num.(rs, "r0_post")),
                                       mean(num.(rs, "r1_data")), mean(num.(rs, "r0_data"))),
            median(num.(rs, "first_stage_F")))
end

## seconds per rep per tier (for the compute budget: use the max)
tiers = sort(unique(tier.(cells)))
println("\n## Seconds per rep per tier\n")
println("| tier | cells | reps | mean | max |")
println("|---|---|---|---|---|")
for t in tiers
    cs = [c for c in cells if tier(c) == t]
    secs = [num(byrep[(c, rep)]["pate"], "secs") for c in cs for rep in repsof(c)]
    isempty(secs) && continue
    @printf("| %s | %d | %d | %.0f | %.0f |\n", t, length(cs), length(secs), mean(secs), maximum(secs))
end

## tier 4: coverage by first-stage F tercile, per cell and pooled over the tier 4 cells
t4 = [c for c in cells if tier(c) == "4"]
if !isempty(t4)
    println("\n## Tier 4: coverage by first-stage F tercile (descriptive)\n")
    println("Terciles of the reps' first-stage F within each group (cut at its 1/3 and 2/3 quantiles).\n")
    println("| group | tercile | reps | F range | cover PATE | cover PATT | cover PATU | stuck |")
    println("|---|---|---|---|---|---|---|---|")
    groups = [[(c, "$(c[1]) r2=$(c[3]) iv=$(c[4])") for c in t4]; [(nothing, "all tier 4 cells")]]
    for (g, name) in groups
        prs = [(c, rep) for c in (g === nothing ? t4 : [g]) for rep in repsof(c)]
        isempty(prs) && continue
        F = [num(byrep[p]["pate"], "first_stage_F") for p in prs]
        q1, q2 = quantile(F, 1 / 3), quantile(F, 2 / 3)
        tc = [f <= q1 ? 1 : f <= q2 ? 2 : 3 for f in F]
        for k in 1:3
            idx = findall(==(k), tc)
            isempty(idx) && continue
            cv(e) = mean(cover(byrep[prs[i]][e]) for i in idx)
            @printf("| %s | %d | %d | %.1f–%.1f | %.3f | %.3f | %.3f | %.2f |\n", name, k, length(idx),
                    minimum(F[idx]), maximum(F[idx]), cv("pate"), cv("patt"), cv("patu"), mean(stuck(byrep[prs[i]]) for i in idx))
        end
    end
end

## tier 1b: Wilson intervals, and the paired comparison with tier 1's hier rows (same data)
function wilson(k, n)
    n == 0 && return (NaN, NaN)
    p = k / n
    d = 1 + Z^2 / n
    m = (p + Z^2 / (2n)) / d
    h = Z * sqrt(p * (1 - p) / n + Z^2 / (4n^2)) / d
    return (m - h, m + h)
end
binomcdf(k, n) = sum(binomial(big(n), big(i)) for i in 0:k) / big(2)^n
mcnemar_p(b, c) = b + c == 0 ? 1.0 : Float64(min(1, 2 * binomcdf(min(b, c), b + c)))
t1b = [c for c in cells if tier(c) == "1b"]
if !isempty(t1b)
    t1prefix = get(ARGD, "tier1", "bench/coverage_tier1_n2000")
    t1rows = filter(r -> r["scenario"] == "mixture" && r["n"] == "2000" && r["r2"] == "0.95" && r["iv"] == "1.0" &&
                         r["prior"] == "hier" && r["diagnostic"] == "true", load(t1prefix; exact=true))
    t1 = Dict((r["rep"], r["estimand"]) => r for r in t1rows)
    println("\n## Tier 1b: mixture, n = 2000, r2 = 0.95 under the current defaults\n")
    println("Tier 1 rows: `$(t1prefix)*.csv`, prior hier (move none, hold 0, M = 6000). Descriptive only: ",
            "the arms differ in move, hold and M at once.\n")
    for c in t1b
        reps = repsof(c)
        ds = [byrep[(c, rep)] for rep in reps]
        S = length(reps)
        println("Cell: move = $(c[7]), hold = $(c[8]), M = $(c[9]); $S reps.\n")
        println("| measure | this arm | Wilson 95% | tier 1 (paired reps) |")
        println("|---|---|---|---|")
        paired = [rep for rep in reps if all(e -> haskey(t1, (rep, e)), ESTS)]
        t1d = [Dict(e => t1[(rep, e)] for e in ESTS) for rep in paired]
        for (nm, f) in (("stuck", stuck), ("trapped", trapped), ("trapped 6d", trapped6d))
            v = f.(ds)
            if any(ismissing, v)
                println("| $nm | NA | | |")
                continue
            end
            k = count(v)
            lo, hi = wilson(k, S)
            v1 = f.(t1d)
            t1s = isempty(v1) ? "—" : any(ismissing, v1) ? "NA (no per-chain columns)" : @sprintf("%d/%d", count(v1), length(v1))
            @printf("| %s | %d/%d = %.2f | %.2f–%.2f | %s |\n", nm, k, S, k / S, lo, hi, t1s)
        end
        for e in ESTS
            k = count(d -> cover(d[e]) == 1, ds)
            lo, hi = wilson(k, S)
            k1 = count(d -> cover(d[e]) == 1, t1d)
            @printf("| cover %s | %d/%d = %.3f | %.3f–%.3f | %s |\n", e, k, S, k / S, lo, hi,
                    isempty(t1d) ? "—" : @sprintf("%d/%d = %.3f", k1, length(t1d), k1 / length(t1d)))
        end
        ## same data check: the seed and the sample truth must equal tier 1's on every paired rep
        same = all(rep -> all(e -> byrep[(c, rep)][e]["seed"] == t1[(rep, e)]["seed"] &&
                                   byrep[(c, rep)][e]["sample_truth"] == t1[(rep, e)]["sample_truth"], ESTS), paired)
        println("\nPaired with tier 1: $(length(paired)) of $S reps; seeds and sample truths equal tier 1's: ",
                isempty(paired) ? "—" : same ? "yes" : "**NO**", ".\n")
        isempty(paired) && continue
        println("McNemar, population coverage, per estimand (b = tier 1 covers and this arm does not, ",
                "c = the reverse; exact two-sided p):\n")
        println("| estimand | both | tier 1 only (b) | this arm only (c) | neither | p |")
        println("|---|---|---|---|---|---|")
        for e in ESTS
            x = [(cover(t1[(rep, e)]) == 1, cover(byrep[(c, rep)][e]) == 1) for rep in paired]
            a, b, cc, d = count(==((true, true)), x), count(==((true, false)), x), count(==((false, true)), x), count(==((false, false)), x)
            @printf("| %s | %d | %d | %d | %d | %.3f |\n", e, a, b, cc, d, mcnemar_p(b, cc))
        end
        println()
    end
end

## C3 against hier within the same cell, estimand, move, hold and M (Phase 6b)
pairs = [(c, e) for c in cells for e in ESTS if c[5] == "hier" && (c[1:4]..., "C3", c[6:end]...) in cells]
if !isempty(pairs)
    println("\n## C3 against hier\n")
    println("| scenario | n | r2 | iv | diag | move | hold | M | estimand | cover C3 | cover hier | hier − C3 ± se | RMSE hier / C3 | flag |")
    println("|", repeat("---|", 14))
    for (c, e) in pairs
        cC = (c[1:4]..., "C3", c[6:end]...)
        s1, s2 = stats(cC, e, repsof(cC)), stats(c, e, repsof(c))
        sed = sqrt(max(s1.cp * (1 - s1.cp), 0.0225 * 0.975) / s1.S + max(s2.cp * (1 - s2.cp), 0.0225 * 0.975) / s2.S)
        @printf("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %.3f | %.3f | %+.3f ± %.3f | %.2f | %s |\n",
                c[1:4]..., c[6:9]..., e, s1.cp, s2.cp, s2.cp - s1.cp, sed, s2.rmse / s1.rmse, abs(s2.cp - s1.cp) > 2sed ? "**" : "")
    end
end
