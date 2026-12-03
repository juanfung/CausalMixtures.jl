# bench/phase6d_summary.jl -- Phase 6d: tables and the pre-stated decision rules of
# docs/briefs/phase6d_brief.md, from bench/phase6d.shard*.csv (arms D, H, HD; C for reps > 100) and
# tier 1's :hier rows (arm C, reps 1-100; bench/coverage_tier1_n*.shard*.csv).
#   julia --project=. bench/phase6d_summary.jl > bench/phase6d_summary.md
#
# Interpretations of the brief, fixed here before looking at contrasts:
# - stuck (per rep): PATE or PATU R-hat > 1.1.
# - harm flag (contrast new vs base, per cell x estimand): (a) coverage loss > 0.05 with one-sided
#   exact McNemar p < 0.05 (b = base covers and new does not, c = the reverse; p = P(Bin(b+c, 1/2) >= b));
#   or (b) RMSE ratio new/base > 1.10 with the paired bootstrap one-sided 95% lower bound (5th
#   percentile, 4000 resamples of reps, fixed seed) > 1. At most one flag is tolerated per contrast,
#   and none on its target cells: gaussian cells for the move, mixture n = 500 PATT for sd.
# - stuck non-inferiority: paired differences new - base of the stuck indicator, pooled over all
#   mixture reps; upper one-sided 95% bound mean + 1.645 se < 0.05.
# - ESS: per rep ratio new/base of PATE / PATT / PATU bulk ESS; median per gaussian cell >= 1.5.
# - PATT bias reduction (sd rule): paired one-sided t-test that mean(|err_new| - |err_base|) < 0,
#   err = posterior mean - population truth, per mixture n = 500 cell (p < 0.05 at both r2).
using Statistics, Printf, Random

function load(pred)
    out = Dict{String,String}[]
    for f in readdir("bench"; join=true)
        pred(basename(f)) || continue
        ls = readlines(f)
        isempty(ls) && continue
        h = split(ls[1], ",")
        for l in ls[2:end]
            fl = split(l, ",")
            length(fl) == length(h) || continue
            push!(out, Dict(String(h[i]) => String(fl[i]) for i in eachindex(h)))
        end
    end
    out
end
new = load(f -> occursin(r"^phase6d\.shard\d+\.csv$", f))
t1 = filter(r -> r["prior"] == "hier", load(f -> occursin(r"^coverage_tier1_n\d+\.shard\d+\.csv$", f)))
foreach(r -> r["arm"] = "C", t1)

const CELLS = [("mixture", "500", "0.5"), ("mixture", "500", "0.95"), ("mixture", "2000", "0.95"),
               ("mixture", "2000", "0.5"), ("gaussian", "500", "0.5"), ("gaussian", "500", "0.95")]
const REPS = Dict(("mixture", "500", "0.5") => 100, ("mixture", "500", "0.95") => 150, ("mixture", "2000", "0.95") => 60,
                  ("mixture", "2000", "0.5") => 40, ("gaussian", "500", "0.5") => 100, ("gaussian", "500", "0.95") => 100)
const ARMS = ["C", "D", "H", "HD"]
const ESTS = ["pate", "patt", "patu"]
cname(c) = "$(c[1]) $(c[2]) r2=$(c[3])"
ismix(c) = c[1] == "mixture"

## data[(cell, arm, est)] = Dict(rep => row), reps 1:REPS[cell] only
data = Dict{Tuple{Tuple{String,String,String},String,String},Dict{Int,Dict{String,String}}}()
for r in vcat(new, t1)
    c = (r["scenario"], r["n"], r["r2"])
    haskey(REPS, c) || continue
    rep = parse(Int, r["rep"])
    rep <= REPS[c] || continue
    r["arm"] == "C" && rep <= 100 && !(r in t1) && continue   # C reps 1-100 from tier 1 only
    get!(data, (c, r["arm"], r["estimand"]), Dict{Int,Dict{String,String}}())[rep] = r
end
num(r, k) = parse(Float64, r[k])
reps(c) = 1:REPS[c]
row(c, a, e, rep) = data[(c, a, e)][rep]
function complete(c, a)
    all(e -> haskey(data, (c, a, e)) && all(rep -> haskey(data[(c, a, e)], rep), reps(c)), ESTS)
end
stuck(c, a, rep) = num(row(c, a, "pate", rep), "rhat") > 1.1 || num(row(c, a, "patu", rep), "rhat") > 1.1

println("# Phase 6d: sd_intercept_d × collapsed_move, factorial coverage run\n")
println("Brief: `docs/briefs/phase6d_brief.md`. Arms: C = (0.5, none; reps 1–100 from tier 1), D = (0.5, :all), ",
        "H = (1, none), HD = (1, :all). Population-truth coverage (MC se). Stuck: PATE or PATU R-hat > 1.1.\n")
for c in CELLS, a in ARMS
    complete(c, a) || println("**INCOMPLETE: $(cname(c)) arm $a**\n")
end

## ---------------------------------------------------------------- per-arm table
println("## Per cell, estimand and arm\n")
println("| Cell | Estimand | Arm | Reps | Coverage | Bias | RMSE | Width | Stuck | Sep. median (q90) | ESS/1000 median |")
println("|---|---|---|---|---|---|---|---|---|---|---|")
for c in CELLS, e in ESTS, a in ARMS
    rs = [row(c, a, e, rep) for rep in reps(c)]
    m = length(rs)
    cov = mean(num.(rs, "cover_pop")); se = sqrt(cov * (1 - cov) / m)
    b = num.(rs, "bias_pop")
    sep = num.(rs, "sep_share")
    nd = 4 * 1500   # 4 chains x 1500 post-burn-in draws
    @printf("| %s | %s | %s | %d | %.2f (%.2f) | %+.3f | %.3f | %.3f | %.2f | %.3f (%.3f) | %.1f |\n",
            cname(c), uppercase(e), a, m, cov, se, mean(b), sqrt(mean(b .^ 2)), mean(num.(rs, "width")),
            mean(stuck(c, a, rep) for rep in reps(c)), median(sep), quantile(sep, 0.9),
            median(1000 .* num.(rs, "ess_bulk") ./ nd))
end

## ---------------------------------------------------------------- contrasts
binom_upper(b, n) = n == 0 ? 1.0 : sum(binomial(big(n), k) for k in b:n) / big(2)^n   # P(Bin(n,1/2) >= b)
function harm(c, e, anew, abase; rng=Xoshiro(6))
    rn = [row(c, anew, e, rep) for rep in reps(c)]; rb = [row(c, abase, e, rep) for rep in reps(c)]
    cn, cb = num.(rn, "cover_pop"), num.(rb, "cover_pop")
    b = count((cb .== 1) .& (cn .== 0)); cc = count((cb .== 0) .& (cn .== 1))
    loss = mean(cb) - mean(cn)
    p = Float64(binom_upper(b, b + cc))
    en, eb = num.(rn, "bias_pop"), num.(rb, "bias_pop")
    ratio = sqrt(mean(en .^ 2) / mean(eb .^ 2))
    m = length(en)
    boot = [begin i = rand(rng, 1:m, m); sqrt(mean(en[i] .^ 2) / mean(eb[i] .^ 2)) end for _ in 1:4000]
    lb = quantile(boot, 0.05)
    fa = loss > 0.05 && p < 0.05
    fb = ratio > 1.10 && lb > 1
    return (; loss, p, b, cc, ratio, lb, flag=fa || fb, why=fa && fb ? "cov+rmse" : fa ? "cov" : fb ? "rmse" : "")
end
function stuck_ni(anew, abase)
    d = Float64[]
    for c in CELLS
        ismix(c) || continue
        append!(d, [Float64(stuck(c, anew, rep)) - Float64(stuck(c, abase, rep)) for rep in reps(c)])
    end
    m, se = mean(d), std(d) / sqrt(length(d))
    return (; m, se, ub=m + 1.645se, n=length(d), pworse=0.5 * erfc_(m / se / sqrt(2)), pbetter=0.5 * erfc_(-m / se / sqrt(2)))
end
## complementary error function via Statistics-free series (normal tail): use the Abramowitz-Stegun 7.1.26
function erfc_(x)
    x < 0 && return 2 - erfc_(-x)
    t = 1 / (1 + 0.3275911x)
    return t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * exp(-x^2)
end
function ess_ratio(c, e, anew, abase)
    median([num(row(c, anew, e, rep), "ess_bulk") / num(row(c, abase, e, rep), "ess_bulk") for rep in reps(c)])
end

function harm_table(anew, abase, target)
    println("| Cell | Estimand | Coverage loss | McNemar b / c, p | RMSE ratio (5% lower bound) | Flag |")
    println("|---|---|---|---|---|---|")
    flags = Tuple{Any,String,String}[]
    for c in CELLS, e in ESTS
        h = harm(c, e, anew, abase)
        h.flag && push!(flags, (c, e, h.why))
        @printf("| %s | %s | %+.2f | %d / %d, %.3f | %.3f (%.3f) | %s |\n", cname(c), uppercase(e), h.loss, h.b, h.cc, h.p,
                h.ratio, h.lb, h.flag ? "**" * h.why * "**" : "")
    end
    ontarget = any(f -> target(f[1], f[2]), flags)
    ok = length(flags) <= 1 && !ontarget
    println("\nHarm flags: $(length(flags))", isempty(flags) ? "" : " (" * join(["$(cname(f[1])) $(uppercase(f[2])) $(f[3])" for f in flags], "; ") * ")",
            "; on target cells: $ontarget. **Harm rule: $(ok ? "pass" : "FAIL")**\n")
    return ok
end

## ---- the move, within each sd level
println("## Rule 1: the collapsed move (`:all` vs none), within each sd level\n")
move_pass = Dict{String,Bool}()
for (anew, abase, lvl) in (("D", "C", "0.5"), ("HD", "H", "1"))
    println("### $anew vs $abase (sd_intercept_d = $lvl)\n")
    println("| Gaussian cell | ESS ratio PATE | PATT | PATU |")
    println("|---|---|---|---|")
    essok = true
    for c in CELLS
        ismix(c) && continue
        rs = [ess_ratio(c, e, anew, abase) for e in ESTS]
        essok &= all(>=(1.5), rs)
        @printf("| %s | %.2f | %.2f | %.2f |\n", cname(c), rs...)
    end
    println("\nESS ≥ 1.5 in every gaussian cell × estimand: **$(essok ? "pass" : "FAIL")**\n")
    println("Mixture cells, ESS ratio (for information): ", join([@sprintf("%s %.2f/%.2f/%.2f", cname(c), [ess_ratio(c, e, anew, abase) for e in ESTS]...)
                                                                for c in CELLS if ismix(c)], "; "), "\n")
    s = stuck_ni(anew, abase)
    niok = s.ub < 0.05
    @printf("Stuck rate, mixture cells pooled (%d paired reps): difference %+.3f (se %.3f), upper bound %+.3f; ", s.n, s.m, s.se, s.ub)
    @printf("one-sided p (better) %.3f. Non-inferiority: **%s**%s\n\n", s.pbetter, niok ? "pass" : "FAIL",
            s.pbetter < 0.05 ? "; significant stuck-rate reduction" : "")
    hok = harm_table(anew, abase, (c, e) -> !ismix(c))
    move_pass[lvl] = essok && niok && hok
    println("**Move rule at sd = $lvl: $(move_pass[lvl] ? "PASS" : "FAIL")**\n")
end

## ---- sd, within each move level (the chosen move decides which one applies)
println("## Rule 2: `sd_intercept_d = 1` vs 0.5, within each move level\n")
sd_pass = Dict{String,Bool}()
for (anew, abase, mv) in (("H", "C", "none"), ("HD", "D", ":all"))
    println("### $anew vs $abase (move $mv)\n")
    println("| Mixture n = 500 cell | PATT mean shift | Δ|err| (se), one-sided p | Coverage base → new (paired b / c) |")
    println("|---|---|---|---|")
    biasok, covok = true, true
    for c in CELLS
        (ismix(c) && c[2] == "500") || continue
        rn = [row(c, anew, "patt", rep) for rep in reps(c)]; rb = [row(c, abase, "patt", rep) for rep in reps(c)]
        en, eb = num.(rn, "bias_pop"), num.(rb, "bias_pop")
        d = abs.(en) .- abs.(eb)
        z = mean(d) / (std(d) / sqrt(length(d)))
        p = 0.5 * erfc_(-z / sqrt(2))
        cn, cb = mean(num.(rn, "cover_pop")), mean(num.(rb, "cover_pop"))
        b = count((num.(rb, "cover_pop") .== 1) .& (num.(rn, "cover_pop") .== 0))
        cc = count((num.(rb, "cover_pop") .== 0) .& (num.(rn, "cover_pop") .== 1))
        biasok &= p < 0.05
        covok &= cn >= 0.90 && cn - cb >= 0
        @printf("| %s | %+.3f | %+.3f (%.3f), %.4f | %.2f → %.2f (%d / %d) |\n", cname(c), mean(en .- eb), mean(d),
                std(d) / sqrt(length(d)), p, cb, cn, b, cc)
    end
    println("\nPATT |error| reduced (p < 0.05) at both r2: **$(biasok ? "pass" : "FAIL")**; ",
            "coverage ≥ 0.90 and not lower at both r2: **$(covok ? "pass" : "FAIL")**\n")
    s = stuck_ni(anew, abase)
    niok = s.ub < 0.05
    @printf("Stuck rate, mixture cells pooled (%d paired reps): difference %+.3f (se %.3f), upper bound %+.3f. Non-inferiority: **%s**\n\n",
            s.n, s.m, s.se, s.ub, niok ? "pass" : "FAIL")
    hok = harm_table(anew, abase, (c, e) -> ismix(c) && c[2] == "500" && e == "patt")
    sd_pass[mv] = biasok && covok && niok && hok
    println("**sd rule under move $mv: $(sd_pass[mv] ? "PASS" : "FAIL")**\n")
end

## ---- interaction
println("## Interaction (HD − H − D + C)\n")
println("| Cell | PATT coverage | Stuck rate |")
println("|---|---|---|")
for c in CELLS
    cv(a) = mean(num(row(c, a, "patt", rep), "cover_pop") for rep in reps(c))
    sk(a) = mean(stuck(c, a, rep) for rep in reps(c))
    @printf("| %s | %+.2f | %+.2f |\n", cname(c), cv("HD") - cv("H") - cv("D") + cv("C"), sk("HD") - sk("H") - sk("D") + sk("C"))
end

## ---- outcome
println("\n## Outcome (brief's table)\n")
println("- Move rule: sd 0.5 $(move_pass["0.5"] ? "PASS" : "FAIL"); sd 1 $(move_pass["1"] ? "PASS" : "FAIL").")
println("- sd rule: under no move $(sd_pass["none"] ? "PASS" : "FAIL"); under `:all` $(sd_pass[":all"] ? "PASS" : "FAIL").")
