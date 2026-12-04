# bench/phase6f_summary.jl -- Phase 6f summary (docs/briefs/phase6f_brief.md, as revised after the
# plan critique). Written and reviewed BEFORE the run. Gaussian model only. Writes markdown to stdout.
#   julia --project=. bench/phase6f_summary.jl
# Families (20 datasets each): z03 (bench/phase6e_z03*, gaussian rows; reported, not ruled on),
# base, z3, sim500, sim2000 (bench/phase6f_<family>*). Per dataset s:
#   r = [min-estimand ESS(:all) / min-estimand ESS(:none)] / [secs(:all) / secs(:none)],
# min-estimand ESS = min(PATE, PATT, PATU) ESS bulk of that arm; secs = within-task dpm! time (4 chains).
# Median of r per family, percentile bootstrap 90% CI (10,000 resamples of datasets, Xoshiro(20261204)).
# Pre-stated rule over the NEW families (base, z3, sim500, sim2000):
#   every median r >= 1.0                      -> RECOMMEND :all as the gaussian default
#   some median in [0.85, 1.0), none < 0.85    -> REPORT to the user (no automatic decision)
#   some median < 0.85                         -> KEEP :none, report
# Also reported: the same for :outcome (an option to mention, not adopted), per-estimand ESS ratios,
# time ratios, R-hat > 1.1 (PATE or PATU) counts per arm. Completeness: s = 1..20, all three arms, M =
# 6000, thin = 3; an incomplete family voids the rule.
using Random, Statistics, Printf

const FAMS = [("z03", "bench/phase6e_z03", false), ("base", "bench/phase6f_base", true), ("z3", "bench/phase6f_z3", true),
              ("sim500", "bench/phase6f_sim500", true), ("sim2000", "bench/phase6f_sim2000", true)]
const ARMS = ("none", "outcome", "all")
const ESTS = ("pate", "patt", "patu")

function readfam(base)
    rows = Dict{String,String}[]
    dir, bn = dirname(base), basename(base)
    for f in sort(readdir(dir; join=true))
        occursin(Regex("^" * bn * raw"(\.shard\d+)?\.csv$"), basename(f)) || continue
        ls = readlines(f)
        isempty(ls) && continue
        hdr = String.(split(ls[1], ","))
        for l in ls[2:end]
            fl = split(l, ",")
            length(fl) == length(hdr) || continue
            r = Dict(hdr[i] => String(fl[i]) for i in eachindex(hdr))
            r["model"] == "gaussian" && push!(rows, r)
        end
    end
    return rows
end
num(r, k) = parse(Float64, r[k])
function medci(x)
    rng = Xoshiro(20261204)
    bs = [median(x[rand(rng, 1:length(x), length(x))]) for _ in 1:10_000]
    return median(x), quantile(bs, 0.05), quantile(bs, 0.95)
end
fmt(t) = @sprintf("%.2f (%.2f–%.2f)", t...)

println("# Phase 6f: `collapsed_move = :all` for the gaussian model?\n")
println("Brief: `docs/briefs/phase6f_brief.md`. Harness: `bench/phase6e_z03.jl` (6f keys). This file: `bench/phase6f_summary.jl`.\n")
println("r = (min-estimand ESS ratio vs `:none`) ÷ (time ratio vs `:none`), per dataset; median (bootstrap 90% CI) over datasets.\n")
println("| Family | n datasets | r `:all` | r `:outcome` | min-ESS ratio `:all` | time ratio `:all` | ESS ratio `:all` PATE / PATT / PATU | R-hat > 1.1 `:none` / `:outcome` / `:all` | median min-ESS `:none` |")
println("|---|---|---|---|---|---|---|---|---|")
meds = Dict{String,Float64}(); problems = String[]
for (fam, base, ruled) in FAMS
    rows = readfam(base)
    get1(a, e, s) = only(r for r in rows if r["arm"] == a && r["estimand"] == e && parse(Int, r["s"]) == s)
    ss = sort(unique(parse(Int, r["s"]) for r in rows))
    ok = ss == collect(1:20) && all(a -> count(r -> r["arm"] == a, rows) == 60, ARMS) &&
         all(r -> r["M"] == "6000" && r["thin"] == "3", rows)
    ok || push!(problems, "$fam: incomplete (datasets $(setdiff(1:20, ss)) missing, $(length(rows)) rows, or wrong M/thin)")
    isempty(ss) && continue
    mine(a, s) = minimum(num(get1(a, e, s), "ess_bulk") for e in ESTS)
    tr(a, s) = num(get1(a, "pate", s), "secs") / num(get1("none", "pate", s), "secs")
    rall = [mine("all", s) / mine("none", s) / tr("all", s) for s in ss]
    rout = [mine("outcome", s) / mine("none", s) / tr("outcome", s) for s in ss]
    ra = medci(rall)
    ruled && ok && (meds[fam] = ra[1])
    er = join([@sprintf("%.2f", median([num(get1("all", e, s), "ess_bulk") / num(get1("none", e, s), "ess_bulk") for s in ss])) for e in ESTS], " / ")
    nst(a) = count(s -> num(get1(a, "pate", s), "rhat") > 1.1 || num(get1(a, "patu", s), "rhat") > 1.1, ss)
    println("| ", fam, ruled ? "" : " (not ruled on)", " | ", length(ss), " | ", fmt(ra), " | ", fmt(medci(rout)), " | ",
            @sprintf("%.2f", median([mine("all", s) / mine("none", s) for s in ss])), " | ",
            @sprintf("%.2f", median([tr("all", s) for s in ss])), " | ", er, " | ",
            "$(nst("none")) / $(nst("outcome")) / $(nst("all"))", " | ", @sprintf("%.0f", median([mine("none", s) for s in ss])), " |")
end
println()
if !isempty(problems)
    println("## INCOMPLETE: the pre-stated rule does not apply\n")
    foreach(p -> println("- ", p), problems)
else
    m = [meds[f] for (f, _, ruled) in FAMS if ruled]
    out = all(>=(1.0), m) ? "RECOMMEND `:all` as the gaussian default" :
          any(<(0.85), m) ? "KEEP `:none`, and report" : "REPORT to the user: no automatic decision"
    println("## Pre-stated rule\n")
    println("Median r `:all` per ruled family: ", join(["$f $(@sprintf("%.2f", meds[f]))" for (f, _, ruled) in FAMS if ruled], ", "), ".\n")
    println("**Outcome: ", out, ".**")
end
