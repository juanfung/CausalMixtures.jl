# bench/phase6e_z03_summary.jl -- Phase 6e part A summary (docs/briefs/phase6e_brief.md). Written
# and reviewed BEFORE the run. Reads bench/phase6e_z03.csv and its shards; writes markdown to stdout.
#   julia --project=. bench/phase6e_z03_summary.jl [base]   (default bench/phase6e_z03)
# Per model and estimand, paired over datasets s: the ESS-bulk ratios :all/:none, :outcome/:none and
# :all/:outcome, median with a percentile bootstrap 90% CI (10,000 resamples of datasets,
# Xoshiro(20261203)); ESS per second ratios (descriptive: within-task timings); R-hat > 1.1 counts
# (PATE or PATU), per arm; agreement, the median over s of |mean(arm) - mean(:none)| / sd(:none)
# (descriptive); acceptance and lambda (mean over chains, then median over s).
# Pre-stated reading (marginal only):
#   (1) proceed with the approved :all default if the median :all/:none ESS ratio is >= 1.5 for each
#       of PATE, PATT, PATU;
#   (2) ":outcome clearly better" if, on some estimand, the median :all/:outcome ratio is < 0.8 and
#       the CI's upper bound is < 1: record, add a doc note; the default stays :all;
#   (3) STOP and report, implement nothing, if (1) fails or if :all has >= 3 more R-hat > 1.1
#       datasets than :none.
using Random, Statistics, Printf

base = length(ARGS) > 0 ? ARGS[1] : "bench/phase6e_z03"
rows = Dict{String,String}[]
hdr = String[]
dir, bn = dirname(base), basename(base)
for f in sort(readdir(isempty(dir) ? "." : dir; join=true))
    occursin(Regex("^" * bn * raw"(\.shard\d+)?\.csv$"), basename(f)) || continue
    ls = readlines(f)
    isempty(ls) && continue
    global hdr = String.(split(ls[1], ","))
    for l in ls[2:end]
        fl = split(l, ",")
        length(fl) == length(hdr) || continue
        push!(rows, Dict(hdr[i] => String(fl[i]) for i in eachindex(hdr)))
    end
end
isempty(rows) && error("no rows under $base")
## completeness: every dataset 1-20 in both models, all at M = 6000 and thin = 3, no duplicates
const SEXP = 1:20
incomplete = String[]
for m in ("marginal", "gaussian"), a in ("none", "outcome", "all"), e in ("pate", "patt", "patu")
    got = sort([parse(Int, r["s"]) for r in rows if r["model"] == m && r["arm"] == a && r["estimand"] == e])
    got == collect(SEXP) || push!(incomplete, "$m/$a/$e: datasets $(setdiff(SEXP, got)) missing, $(length(got) - length(unique(got))) duplicated")
end
badM = count(r -> r["M"] != "6000" || r["thin"] != "3", rows)
badM > 0 && push!(incomplete, "$badM rows not at M = 6000, thin = 3")
num(r, k) = parse(Float64, r[k])
get1(m, a, est, s) = only(r for r in rows if r["model"] == m && r["arm"] == a && r["estimand"] == est && parse(Int, r["s"]) == s)

const B = 10_000
function medci(x)
    rng = Xoshiro(20261203)
    bs = [median(x[rand(rng, 1:length(x), length(x))]) for _ in 1:B]
    return median(x), quantile(bs, 0.05), quantile(bs, 0.95)
end
fmt(t) = @sprintf("%.2f (%.2f–%.2f)", t...)

println("# Phase 6e part A: the collapsed move on weak-IV hedonic data (z03), many datasets\n")
println("Brief: `docs/briefs/phase6e_brief.md`. Harness: `bench/phase6e_z03.jl`. This file: `bench/phase6e_z03_summary.jl`.\n")
verdict = Dict{String,Any}()
for model in ("marginal", "gaussian")
    ss = sort(unique(parse(Int, r["s"]) for r in rows if r["model"] == model))
    isempty(ss) && continue
    println("## model = \"$model\" ($(length(ss)) datasets)\n")
    println("ESS-bulk ratio, median over datasets (bootstrap 90% CI):\n")
    println("| Estimand | `:all` / `:none` | `:outcome` / `:none` | `:all` / `:outcome` | ESS/s `:all` / `:none` | ESS/s `:outcome` / `:none` | median ESS `:none` / `:outcome` / `:all` |")
    println("|---|---|---|---|---|---|---|")
    allnone = Dict{String,Float64}(); alloutc = Dict{String,Tuple}()
    for est in ("pate", "patt", "patu")
        ess(a) = [num(get1(model, a, est, s), "ess_bulk") for s in ss]
        eps(a) = [num(get1(model, a, est, s), "ess_bulk") / num(get1(model, a, est, s), "secs") for s in ss]
        en, eo, ea = ess("none"), ess("outcome"), ess("all")
        r1, r2, r3 = medci(ea ./ en), medci(eo ./ en), medci(ea ./ eo)
        allnone[est] = r1[1]; alloutc[est] = r3
        println("| ", uppercase(est), " | ", fmt(r1), " | ", fmt(r2), " | ", fmt(r3), " | ",
                @sprintf("%.2f", median(eps("all") ./ eps("none"))), " | ", @sprintf("%.2f", median(eps("outcome") ./ eps("none"))), " | ",
                @sprintf("%.0f / %.0f / %.0f", median(en), median(eo), median(ea)), " |")
    end
    println()
    nst = Dict(a => count(s -> num(get1(model, a, "pate", s), "rhat") > 1.1 || num(get1(model, a, "patu", s), "rhat") > 1.1, ss)
               for a in ("none", "outcome", "all"))
    println("Datasets with PATE or PATU R-hat > 1.1: `:none` $(nst["none"]), `:outcome` $(nst["outcome"]), `:all` $(nst["all"]).\n")
    println("Agreement with `:none`, median over datasets of |Δ mean| / sd(`:none`) (descriptive):\n")
    println("| Estimand | `:outcome` | `:all` |")
    println("|---|---|---|")
    for est in ("pate", "patt", "patu")
        ag(a) = median([abs(num(get1(model, a, est, s), "mean") - num(get1(model, "none", est, s), "mean")) /
                        num(get1(model, "none", est, s), "sd") for s in ss])
        println("| ", uppercase(est), " | ", @sprintf("%.3f", ag("outcome")), " | ", @sprintf("%.3f", ag("all")), " |")
    end
    println()
    for a in ("outcome", "all")
        acc = [num(get1(model, a, "pate", s), "acc") for s in ss]; lam = [num(get1(model, a, "pate", s), "lambda") for s in ss]
        tr = [num(get1(model, a, "pate", s), "secs") / num(get1(model, "none", "pate", s), "secs") for s in ss]
        println("`:$a`: acceptance (median) $(@sprintf("%.3f", median(acc))), λ $(@sprintf("%.3f", median(lam))), ",
                "time ratio vs `:none` (median) $(@sprintf("%.3f", median(tr))).\n")
    end
    if model == "marginal"
        c1 = all(allnone[e] >= 1.5 for e in ("pate", "patt", "patu"))
        c2 = [e for e in ("pate", "patt", "patu") if alloutc[e][1] < 0.8 && alloutc[e][3] < 1]
        c3 = !c1 || nst["all"] - nst["none"] >= 3
        verdict["marginal"] = (c1, c2, c3)
    end
end
if !isempty(incomplete)
    println("## INCOMPLETE: the pre-stated reading does not apply\n")
    foreach(x -> println("- ", x), incomplete)
    println()
end
if haskey(verdict, "marginal") && isempty(incomplete)
    c1, c2, c3 = verdict["marginal"]
    println("## Pre-stated reading (marginal)\n")
    println("- (1) median `:all`/`:none` ESS ratio ≥ 1.5 on PATE, PATT and PATU: **", c1 ? "yes" : "no", "**")
    println("- (2) `:outcome` clearly better than `:all`: **", isempty(c2) ? "no" : "yes, on " * join(uppercase.(c2), ", "), "**")
    println("- (3) stop and report: **", c3 ? "STOP" : "no", "**")
    println("\n**Outcome:** ", c3 ? "STOP: implement nothing; report to the user." :
            isempty(c2) ? "proceed with the approved `:all` default." :
            "proceed with the approved `:all` default, and add a doc note recommending `:outcome` for weak-instrument data.")
end
