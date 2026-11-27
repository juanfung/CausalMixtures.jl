# bench/phase4g_mixing_summary.jl -- summarize bench/phase4g_mixing.jl output as Markdown: every <base>.csv and <base>.shard<i>.csv of each argument (default
# bench/phase4g_mixing.csv), so runs of different arms on the same data can be combined.
#   julia --project=. bench/phase4g_mixing_summary.jl [out1.csv out2.csv ...]
using Statistics, Printf

outfiles = length(ARGS) > 0 ? ARGS : ["bench/phase4g_mixing.csv"]
hdr, rows = String[], Vector{Vector{String}}()
for outfile in outfiles
    base = replace(outfile, r"\.csv$" => "")
    dir, bn = dirname(base), basename(base)
    for f in readdir(isempty(dir) ? "." : dir; join=true)
        occursin(Regex("^" * bn * raw"(\.shard\d+)?\.csv$"), basename(f)) || continue
        ls = readlines(f)
        isempty(ls) && continue
        global hdr = split(ls[1], ",")
        append!(rows, [String.(split(l, ",")) for l in ls[2:end] if !isempty(l)])
    end
end
col = Dict(h => i for (i, h) in enumerate(hdr))
g(r, k) = r[col[k]]
num(r, k) = parse(Float64, g(r, k))

scs = unique(g.(rows, "scenario"))
arms = unique(g.(rows, "arm"))
ests = ["pate", "patt", "patu"]
r0 = first(rows)
println("# Phase 4g stage 2 (A): collapsed move off vs on, coverage-style\n")
println("n = $(g(r0, "n")), r2 = $(g(r0, "r2")), iv = $(g(r0, "iv")), diagnostic = $(g(r0, "diagnostic")); ",
        "$(length(rows) ÷ 3) tasks; $(Int(num(r0, "ndraws"))) post-burn-in draws per task (4 chains). ",
        "Coverage of the population truth; MC se in parentheses. Trapped: R-hat > 1.2 with separated share > 0.04 ",
        "(a chain stuck in a separated cluster; Phase 4g stage 2).\n")
sel(sc, arm, est) = [r for r in rows if g(r, "scenario") == sc && g(r, "arm") == arm && g(r, "estimand") == est]

println("| Scenario | Estimand | Arm | Reps | Coverage | Bias | Width | RMSE | R-hat > 1.1 | ESS/1000 median (min) | Trapped | Acceptance | λ | s / task |")
println("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for sc in scs, est in ests, arm in arms
    rs = sel(sc, arm, est)
    isempty(rs) && continue
    m = length(rs)
    cov = mean(num.(rs, "cover_pop")); se = sqrt(cov * (1 - cov) / m)
    bias = num.(rs, "bias_pop")
    ess = 1000 .* num.(rs, "ess_bulk") ./ num.(rs, "ndraws")
    acc, lam = num.(rs, "acc"), num.(rs, "lambda")
    trapped = count((num.(rs, "rhat") .> 1.2) .& (num.(rs, "sep_share") .> 0.04))
    @printf("| %s | %s | %s | %d | %.2f (%.2f) | %+.3f | %.3f | %.3f | %.2f | %.1f (%.1f) | %d | %s | %s | %.0f |\n",
            sc, uppercase(est), arm, m, cov, se, mean(bias), mean(num.(rs, "width")), sqrt(mean(bias .^ 2)),
            mean(num.(rs, "rhat") .> 1.1), median(ess), minimum(ess), trapped,
            all(isnan, acc) ? "—" : @sprintf("%.2f", mean(acc)), all(isnan, lam) ? "—" : @sprintf("%.2f", mean(lam)),
            mean(num.(rs, "secs")))
end

if length(arms) >= 2
    a0 = arms[1]
    println("\n## Paired comparisons against arm `$a0` (same data and chain seeds)\n")
    println("| Scenario | Estimand | Arm | Pairs | ESS ratio, median (IQR) | Δ width (se) | Δ |bias| (se) | R-hat > 1.1: both / only $a0 / only arm |")
    println("|---|---|---|---|---|---|---|---|")
    for sc in scs, est in ests, arm in arms[2:end]
        d0 = Dict(g(r, "rep") => r for r in sel(sc, a0, est))
        d1 = Dict(g(r, "rep") => r for r in sel(sc, arm, est))
        ks = sort(collect(intersect(keys(d0), keys(d1))); by=x -> parse(Int, x))
        isempty(ks) && continue
        ratio = [num(d1[k], "ess_bulk") / num(d0[k], "ess_bulk") for k in ks]
        dw = [num(d1[k], "width") - num(d0[k], "width") for k in ks]
        db = [abs(num(d1[k], "bias_pop")) - abs(num(d0[k], "bias_pop")) for k in ks]
        h0 = [num(d0[k], "rhat") > 1.1 for k in ks]; h1 = [num(d1[k], "rhat") > 1.1 for k in ks]
        q = quantile(ratio, [0.25, 0.5, 0.75])
        se(x) = length(x) > 1 ? std(x) / sqrt(length(x)) : NaN
        @printf("| %s | %s | %s | %d | %.2f (%.2f–%.2f) | %+.3f (%.3f) | %+.3f (%.3f) | %d / %d / %d |\n",
                sc, uppercase(est), arm, length(ks), q[2], q[1], q[3], mean(dw), se(dw), mean(db), se(db),
                count(h0 .& h1), count(h0 .& .!h1), count(.!h0 .& h1))
    end
end
