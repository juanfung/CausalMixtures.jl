# bench/pop_target_summary.jl -- summary of the confirming run of the population target
# (bench/pop_target_run.sh), with the rules of docs/briefs/population_target_brief.md ("Rules, stated
# before the run"). Written before the run and tried on a smoke run.
#   julia --project=. bench/pop_target_summary.jl bench/pop_target.csv [reps=60]
# reps is the planned number of replications per cell. If any cell has another number, the summary
# says so above the primary measure and names the missing replications: they may not be missing at random.
# Reads <base>.csv and <base>.shard<i>.csv, which bench/coverage.jl must have written with
# targets=both. All coverage is of the population truth.
#
# - S is the number of replications, se = sqrt(0.95 * 0.05 / S), threshold 0.95 - 2 se.
# - Flag `*`: coverage below the threshold; `c`: 0.99 or above.
# - Mixing uses the conditional R-hat only. Stuck: PATE or PATU R-hat > 1.1. Converged: the largest
#   of the three R-hats < 1.05.
# - ratio: median interval half-width / sd of the error (posterior mean - truth) over replications.
# - Verdict on a cell flagged `*` under :population: "biased" when |mean error| over all replications
#   exceeds half the median half-width; else "too narrow" when the ratio is below 1.7 both over all
#   and over the converged replications; else "undetermined", which includes chance and fewer than
#   two converged replications.
using Statistics, Printf

const PLANNED = parse(Int, get(Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS[2:end]), "reps", "60"))
const ESTS = ("pate", "patt", "patu")
const TARGETS = ("conditional", "population")
const SETTINGS = ("n", "r2", "iv", "prior", "diagnostic", "move", "hold", "M", "thin", "seed0")

## (scenario, rep) => estimand => row
base = replace(ARGS[1], r"\.csv$" => "")
dir, bn = dirname(base), basename(base)
byrep = Dict{Tuple{String,Int},Dict{String,Dict{String,String}}}()
settings = Set{Vector{String}}()
for f in readdir(isempty(dir) ? "." : dir; join=true)
    occursin(Regex("^\\Q$bn\\E(\\.shard\\d+)?\\.csv\$"), basename(f)) || continue
    ls = readlines(f)
    isempty(ls) && continue
    h = String.(split(ls[1], ","))
    "pop_mean" in h || error("$f has no population columns: it was not written with targets=both")
    for l in ls[2:end]
        fl = String.(split(l, ","))
        length(fl) == length(h) || continue   # a partly written line
        r = Dict(zip(h, fl))
        push!(settings, [r[c] for c in SETTINGS])
        d = get!(byrep, (r["scenario"], parse(Int, r["rep"])), Dict{String,Dict{String,String}}())
        haskey(d, r["estimand"]) && error("duplicate row: $(r["scenario"]) rep $(r["rep"]) $(r["estimand"])")
        d[r["estimand"]] = r
    end
end
isempty(byrep) && error("no rows for $(ARGS[1])")
length(settings) == 1 || error("the files mix settings ($(join(SETTINGS, ", "))): $(collect(settings))")
nincomplete = count(d -> length(d) != 3, values(byrep))
filter!(p -> length(p.second) == 3, byrep)

const CELLORDER = ["roy", "skewed", "gaussian"]
cells = sort(unique(first.(keys(byrep))); by=c -> something(findfirst(==(c), CELLORDER), 9))
repsof(c) = sort([k for k in keys(byrep) if k[1] == c])
allreps = reduce(vcat, repsof.(cells))

num(r, k) = parse(Float64, r[k])
interval(r, target) = target == "conditional" ? (num(r, "lo"), num(r, "hi")) : (num(r, "pop_lo"), num(r, "pop_hi"))
postmean(r, target) = num(r, target == "conditional" ? "mean" : "pop_mean")
function covered(r, target)
    lo, hi = interval(r, target)
    return lo < num(r, "pop_truth") < hi
end
width(r, target) = (iv = interval(r, target); iv[2] - iv[1])
stuck(k) = any(num(byrep[k][e], "rhat") > 1.1 for e in ("pate", "patu"))
converged(k) = maximum(num(byrep[k][e], "rhat") for e in ESTS) < 1.05

se(S) = sqrt(0.95 * 0.05 / S)
thr(S) = 0.95 - 2se(S)
flag(cp, S) = cp < thr(S) ? "*" : cp >= 0.99 ? "c" : ""
coverage(ks, e, t) = isempty(ks) ? NaN : mean(covered(byrep[k][e], t) for k in ks)
function errstats(ks, e, t)   # mean error, median half-width, and their ratio to the sd of the error
    length(ks) < 2 && return (bias=NaN, half=NaN, ratio=NaN)
    err = [postmean(byrep[k][e], t) - num(byrep[k][e], "pop_truth") for k in ks]
    half = median(width(byrep[k][e], t) for k in ks) / 2
    return (bias=mean(err), half=half, ratio=half / std(err))
end
nconv(ks) = count(converged, ks)
fmt(x) = isnan(x) ? "NA" : @sprintf("%.3f", x)

println("# Population target: summary of `$(ARGS[1])`\n")
println("Rules: `docs/briefs/population_target_brief.md`, stated before the run; definitions in the header of ",
        "`bench/pop_target_summary.jl`. Coverage is of the population truth.\n")
println("Settings: ", join(["$c = $v" for (c, v) in zip(SETTINGS, first(settings))], ", "), ".")
println("Replications: ", join(["$(length(repsof(c))) `:$c`" for c in cells], ", "), ".")
nincomplete == 0 || println("\n**$nincomplete replications without all three estimand rows are left out.**")
cells == CELLORDER || println("\n**The run does not have the brief's three cells.**")
gaps = [(c, setdiff(1:PLANNED, last.(repsof(c))), setdiff(last.(repsof(c)), 1:PLANNED)) for c in CELLORDER]
if any(g -> !isempty(g[2]) || !isempty(g[3]), gaps)
    println("\n**Incomplete or not as planned ($PLANNED replications per cell). The results below are provisional.**\n")
    for (c, miss, extra) in gaps
        isempty(miss) || println("- `:$c`: missing replications ", join(miss, ", "), ".")
        isempty(extra) || println("- `:$c`: replications beyond the plan ", join(extra, ", "), ".")
    end
end

println("\n## Primary measure: PATT coverage, pooled over the cells\n")
S = length(allreps)
cp = coverage(allreps, "patt", "population")
conv = filter(converged, allreps)
@printf("Under `:population`: %.3f (%d of %d, se %.3f; threshold %.3f). ", cp, count(k -> covered(byrep[k]["patt"], "population"), allreps), S, se(S), thr(S))
println(cp < thr(S) ? "**The option under-covers.**" : "No evidence of under-coverage. This does not prove 95%.", "\n")
@printf("Over the %d converged replications: %s. Under `:conditional`: %.3f, and %s over the converged ones.\n",
        length(conv), fmt(coverage(conv, "patt", "population")), coverage(allreps, "patt", "conditional"), fmt(coverage(conv, "patt", "conditional")))

println("\n## Coverage per cell and estimand\n")
println("| cell | estimand | target | reps | coverage | threshold | flag | converged: n, coverage | mean error | median half-width | ratio, all | ratio, converged |")
println("|", repeat("---|", 12))
for c in cells, e in ESTS, t in TARGETS
    ks = repsof(c)
    kc = filter(converged, ks)
    a, b = errstats(ks, e, t), errstats(kc, e, t)
    cpc = coverage(ks, e, t)
    @printf("| %s | %s | %s | %d | %.3f | %.3f | %s | %d, %s | %s | %s | %s | %s |\n", c, uppercase(e), t, length(ks), cpc,
            thr(length(ks)), flag(cpc, length(ks)), length(kc), fmt(coverage(kc, e, t)),
            isnan(a.bias) ? "NA" : @sprintf("%+.4f", a.bias), isnan(a.half) ? "NA" : @sprintf("%.4f", a.half), fmt(a.ratio), fmt(b.ratio))
end

println("\n### Cells flagged `*` under `:population`\n")
nflag = 0
for c in cells, e in ESTS
    ks = repsof(c)
    flag(coverage(ks, e, "population"), length(ks)) == "*" || continue
    global nflag += 1
    a, b = errstats(ks, e, "population"), errstats(filter(converged, ks), e, "population")
    v = abs(a.bias) > a.half / 2 ? "biased" : a.ratio < 1.7 && b.ratio < 1.7 ? "too narrow" : "undetermined (chance included)"
    println("- `:$c`, $(uppercase(e)): $v.")
end
nflag == 0 && println("None.")

println("\n### What the per-cell flag can detect\n")
println("Probability that a cell-estimand is not flagged, at each cell's number of replications.\n")
binom_ge(m, n, p) = sum(binomial(big(n), big(i)) * big(p)^i * (1 - big(p))^(n - i) for i in m:n)
passes(n, p) = Float64(binom_ge(ceil(Int, thr(n) * n), n, p))
println("| true coverage | ", join(["`:$c`" for c in cells], " | "), " | all $(length(cells)) cells |")
println("|", repeat("---|", length(cells) + 2))
for p in (0.95, 0.92, 0.90, 0.85)
    q = [passes(length(repsof(c)), p) for c in cells]
    println(@sprintf("| %.2f | ", p), join([@sprintf("%.2f", x) for x in q], " | "), @sprintf(" | %.2f |", prod(q)))
end

println("\n## Paired comparison (descriptive)\n")
println("The same fits under both targets. No test is used.\n")
println("| cell | estimand | both cover | only `:population` | only `:conditional` | neither | median width ratio |")
println("|", repeat("---|", 7))
for (name, ks) in [[(c, repsof(c)) for c in cells]; [("pooled", allreps)]], e in ESTS
    x = [(covered(byrep[k][e], "population"), covered(byrep[k][e], "conditional")) for k in ks]
    ratio = median(width(byrep[k][e], "population") / width(byrep[k][e], "conditional") for k in ks)
    @printf("| %s | %s | %d | %d | %d | %d | %.3f |\n", name, uppercase(e), count(==((true, true)), x),
            count(==((true, false)), x), count(==((false, true)), x), count(==((false, false)), x), ratio)
end

println("\n## Check of the prediction: median PATT width ratio in 1.15-1.4\n")
for c in cells
    ratio = median(width(byrep[k]["patt"], "population") / width(byrep[k]["patt"], "conditional") for k in repsof(c))
    println(@sprintf("- `:%s`: %.3f, ", c, ratio), 1.15 <= ratio <= 1.4 ? "inside." : "**outside: find out why before writing up.**")
end

println("\n## Mixing (conditional R-hat) and time\n")
println("| cell | reps | stuck | converged | median max R-hat | s/rep mean | s/rep max |")
println("|", repeat("---|", 7))
for c in cells
    ks = repsof(c)
    secs = [num(byrep[k]["pate"], "secs") for k in ks]
    @printf("| %s | %d | %d | %d | %.3f | %.0f | %.0f |\n", c, length(ks), count(stuck, ks), nconv(ks),
            median(maximum(num(byrep[k][e], "rhat") for e in ESTS) for k in ks), mean(secs), maximum(secs))
end
