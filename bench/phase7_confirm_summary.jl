# bench/phase7_confirm_summary.jl -- Phase 7 confirmation run: tables and the pre-stated decision
# rules of docs/briefs/phase7_f6_brief.md ("Plan critique (2026-12-06), as adopted", which supersedes
# the brief's earlier rules). Written before the run.
#
#   julia --project=. bench/phase7_confirm_summary.jl > bench/phase7_confirm_summary.md
#   keys: prefix=bench/phase7_confirm (arms F and L: <prefix>.csv / <prefix>.shard*.csv)
#         dsource=6d (arm D: 6d's arm-D rows, bench/phase6d.shard*.csv) or self (arm D rows from
#         <prefix>, as in phase=smoke)
#         reps=full (the run's reps) or 1 (rep 1 of every cell: the smoke run)
#
# Definitions and rules (fixed before the run; the adopted text in quotes where it is exact):
# - stuck (per rep): PATE or PATU R-hat > 1.1 (6d).
# - trapped chain: "its PATE or PATU mean is more than 3 x s_other from the median of the rep's
#   other three chains, where s_other = sqrt(mean of the other three chains' within-chain posterior
#   variances)", AND "its post-burn-in mean separated share is > 0.10". A rep is trapped if any of
#   its chains is. Chain means, sds and shares come from the rows (chain_means, chain_sds, chain_sep).
# - D's trap statistics on the n = 2000 cells come from arm L's saved draws in sweeps 1501-6000
#   (win_means, win_sds, win_sep; 6d did not save chain sds). Check (pre-stated tolerance, my
#   choice; review fix 2026-12-06): for every n = 2000 rep, chain and estimand, |L-window mean -
#   6d chain mean| <= 0.25 x the L-window chain sd. If it fails, L's window is not D's chain: rule 1
#   and the split-merge rule are void. Rule 1 and the split-merge rule are then computed under BOTH
#   D trap classifications (means from L's window, or 6d's chain means; sds and shares from L's
#   window) and are void only if the two verdicts differ. D's traps are not available on the
#   n = 500 cells (not needed).
# - Rule 1 (primary): over the two mixture n = 2000 cells pooled (100 reps), the number of reps with
#   a trapped chain falls from D to F, one-sided exact McNemar p < 0.05 (b = D trapped and F not,
#   c = the reverse, p = P(Bin(b + c, 1/2) >= b)). Guard: the pooled stuck rate under F is not above
#   D's. The stuck-rate McNemar is reported, not ruled on.
# - Rule 2: 6d's harm rule (bench/phase6d_summary.jl `harm`, copied verbatim below), F against D,
#   over the 6 x 3 cell-estimands, paired by rep over F's reps (gaussian cells: reps 1-50): at most
#   one flag, and none on the n = 2000 cells.
# - Rule 3: dropped.
# - Make burnin_hold = 500 the marginal default (for slopes = :common, hierarchical = true) if rules
#   1 and 2 pass. The user decides after a critique of the write-up.
# - Arm L, split-merge: the set S = the n = 2000 reps (pooled) that are stuck under D (6d's R-hat)
#   and have no trapped chain under D. "Run-longer guidance suffices" if L's stuck rate on S is at
#   most half of D's on S (D's is 1 by definition), i.e. at most |S| / 2 of them are stuck under L.
#   Otherwise a <= 2x ESS move would not suffice either: report, split-merge stays deferred. Trapped
#   reps (D trapped) are reported separately, and so are stage 1's slow and trapped reps
#   (bench/phase7_diag_lib.jl SLOW, TRAPPED).
# - Completeness, per rule (review fix 2026-12-06): rule 1 and the split-merge rule need D, F and L
#   on the n = 2000 cells, rule 2 needs D and F on all cells (D on F's reps); a rule whose rows are
#   missing is VOID. Duplicate rows void every rule.
using Statistics, Printf, Random

const ARGD = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
prefix = get(ARGD, "prefix", "bench/phase7_confirm")
dsource = get(ARGD, "dsource", "6d")
repmode = get(ARGD, "reps", "full")
dsource in ("6d", "self") || error("dsource must be 6d or self")

module Diag   # stage 1's rep classes (TRAPPED, SLOW) without importing its other names
include("phase7_diag_lib.jl")
end

function load(dir, pred)
    out = Dict{String,String}[]
    for f in readdir(dir; join=true)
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
pdir, pbase = dirname(prefix), basename(prefix)
own = load(isempty(pdir) ? "." : pdir, f -> occursin(Regex("^" * pbase * raw"(\.shard\d+)?\.csv$"), f))
drows = dsource == "6d" ? filter(r -> r["arm"] == "D", load("bench", f -> occursin(r"^phase6d\.shard\d+\.csv$", f))) :
                          filter(r -> r["arm"] == "D", own)
frows = filter(r -> r["arm"] in ("F", "L"), own)

const CELLS = [("mixture", "500", "0.5"), ("mixture", "500", "0.95"), ("mixture", "2000", "0.95"),
               ("mixture", "2000", "0.5"), ("gaussian", "500", "0.5"), ("gaussian", "500", "0.95")]
const REPS_F = Dict(("mixture", "500", "0.5") => 100, ("mixture", "500", "0.95") => 150, ("mixture", "2000", "0.95") => 60,
                    ("mixture", "2000", "0.5") => 40, ("gaussian", "500", "0.5") => 50, ("gaussian", "500", "0.95") => 50)
const ESTS = ["pate", "patt", "patu"]
cname(c) = "$(c[1]) $(c[2]) r2=$(c[3])"
big2k(c) = c[1] == "mixture" && c[2] == "2000"
const N2K = [c for c in CELLS if big2k(c)]
reps(c) = repmode == "full" ? (1:REPS_F[c]) : (1:1)
arms(c) = big2k(c) ? ["D", "F", "L"] : ["D", "F"]

## data[(cell, arm, est)] = Dict(rep => row), the run's reps only
data = Dict{Tuple{Tuple{String,String,String},String,String},Dict{Int,Dict{String,String}}}()
dups = 0
for r in vcat(drows, frows)
    c = (r["scenario"], r["n"], r["r2"])
    haskey(REPS_F, c) || continue
    rep = parse(Int, r["rep"])
    rep in reps(c) || continue
    d = get!(data, (c, r["arm"], r["estimand"]), Dict{Int,Dict{String,String}}())
    haskey(d, rep) && (global dups += 1)
    d[rep] = r
end
has(c, a, e, rep) = haskey(data, (c, a, e)) && haskey(data[(c, a, e)], rep)
row(c, a, e, rep) = data[(c, a, e)][rep]
num(r, k) = parse(Float64, r[k])
nums(r, k) = parse.(Float64, split(r[k], ";"))
stuck(c, a, rep) = num(row(c, a, "pate", rep), "rhat") > 1.1 || num(row(c, a, "patu", rep), "rhat") > 1.1


## the burn-in hold of arm F, as recorded in its rows
fholds = sort(unique([r["hold"] for r in frows if r["arm"] == "F"]))
fhold = isempty(fholds) ? "?" : join(fholds, "/")

println("# Phase 7 confirmation run: the burn-in hold (F6) and a 2× M arm\n")
println("Brief: `docs/briefs/phase7_f6_brief.md` (its adopted plan critique supersedes the earlier rules). ",
        "Arms: D = the current default ($(dsource == "6d" ? "6d's arm-D rows" : "this run's D rows")), F = D + `burnin_hold = $fhold`, ",
        "L = D with 2× M and 2× thin (mixture n = 2000 only). Population-truth coverage (MC se). ",
        "Stuck: PATE or PATU R-hat > 1.1. Inputs: `$(prefix)*.csv`$(repmode == "full" ? "" : "; **rep 1 only (smoke)**").\n")

## ---------------------------------------------------------------- completeness (per rule)
avail(c, a) = all(e -> all(rep -> has(c, a, e, rep), reps(c)), ESTS)
println("## Completeness\n")
nmiss = 0
for c in CELLS, a in arms(c)
    k = count(!, [has(c, a, e, rep) for e in ESTS for rep in reps(c)])
    k > 0 && println("- **$(cname(c)) arm $a: $k of $(3 * length(reps(c))) rows missing.**")
    global nmiss += k
end
dups > 0 && println("- **$dups duplicate rows: every rule is VOID.**")
## rule 1 and the split-merge rule need D, F and L on the n = 2000 cells; rule 2 needs D and F everywhere
ok_r1 = dups == 0 && all(c -> all(a -> avail(c, a), ("D", "F", "L")), N2K)
ok_sm = ok_r1
ok_r2 = dups == 0 && all(c -> avail(c, "D") && avail(c, "F"), CELLS)
println(nmiss == 0 && dups == 0 ? "All expected rows are present ($(sum(length(arms(c)) * 3 * length(reps(c)) for c in CELLS)) rows; no duplicates).\n" :
        "\nRows complete for: rule 1 and the split–merge rule $(ok_r1 ? "yes" : "**no (VOID)**"); rule 2 $(ok_r2 ? "yes" : "**no (VOID)**").\n")

## ---------------------------------------------------------------- trap statistics
## trapped chains of one rep: means/sds per estimand (Dict est => 4 values), seps (4 values)
function trapped_chains(means, sds, seps)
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
## per (cell, arm, rep): trapped chain vector, or nothing when not available. For D (n = 2000 only):
## sds and shares from L's window; means from L's window (d6 = false) or 6d's chain_means (d6 = true)
function traps(c, a, rep; d6::Bool=false)
    if a == "D"
        big2k(c) && avail(c, "L") && avail(c, "D") || return nothing
        rl = Dict(e => row(c, "L", e, rep) for e in ESTS)
        means = d6 ? Dict(e => nums(row(c, "D", e, rep), "chain_means") for e in ESTS) :
                     Dict(e => nums(rl[e], "win_means") for e in ESTS)
        return trapped_chains(means, Dict(e => nums(rl[e], "win_sds") for e in ESTS), nums(rl["pate"], "win_sep"))
    end
    rr = Dict(e => row(c, a, e, rep) for e in ESTS)
    return trapped_chains(Dict(e => nums(rr[e], "chain_means") for e in ESTS), Dict(e => nums(rr[e], "chain_sds") for e in ESTS),
                          nums(rr["pate"], "chain_sep"))
end
traprep(c, a, rep; d6::Bool=false) = (t = traps(c, a, rep; d6=d6); t === nothing ? missing : any(t))
const DCLS = ((false, "L-window means"), (true, "6d chain means"))

## ---------------------------------------------------------------- the L-derived D check
println("## Check: L's sweeps 1–6000 are D's chain\n")
function check_section()
    all(c -> avail(c, "D") && avail(c, "L"), N2K) || (println("**Not available (rows missing).**\n"); return false)
    zmax, zs, nbig = 0.0, Float64[], 0
    sepdiff, rhd = 0.0, Float64[]
    disagree = String[]
    for c in N2K, rep in reps(c)
        for e in ESTS
            rd, rl = row(c, "D", e, rep), row(c, "L", e, rep)
            z = abs.(nums(rl, "win_means") .- nums(rd, "chain_means")) ./ nums(rl, "win_sds")
            append!(zs, z); zmax = max(zmax, maximum(z)); nbig += count(>(0.25), z)
            push!(rhd, num(rl, "win_rhat") - num(rd, "rhat"))
        end
        sepdiff = max(sepdiff, maximum(abs.(nums(row(c, "L", "pate", rep), "win_sep") .- nums(row(c, "D", "pate", rep), "chain_sep"))))
        traps(c, "D", rep) == traps(c, "D", rep; d6=true) || push!(disagree, "$(cname(c)) rep $rep")
    end
    ok = nbig == 0
    @printf("- |L-window chain mean − D chain mean| / L-window chain sd over %d chain-estimands: max %.3f, 99th percentile %.3f, %d above 0.25.\n",
            length(zs), zmax, quantile(zs, 0.99), nbig)
    @printf("- Separated share, |L window − D|: max %.4f. R-hat, L window − D: median %+.4f, range %+.3f to %+.3f.\n",
            sepdiff, median(rhd), minimum(rhd), maximum(rhd))
    println("- D's trapped reps with D's own chain means instead of the L-window means (information; the rules below are computed both ways): ",
            isempty(disagree) ? "the same in every rep." : "differ in $(length(disagree)): $(join(disagree, "; ")).")
    println("\n**Check (every chain mean within 0.25 sd): $(ok ? "pass" : "FAIL — L's window is not D's chain; rule 1 and the split–merge rule are VOID")**\n")
    return ok
end
dcheck = check_section()

## ---------------------------------------------------------------- per-arm table
println("## Per cell, estimand and arm\n")
println("Paired reps only (gaussian cells: reps 1–50 of D). D's trapped reps use the L-window means. ESS per 1000 post-burn-in sweeps (4 chains; D and F 4 × 4500 sweeps, L 4 × 9000). ",
        "Time per task is reported but not compared: 6d ran its arms concurrently.\n")
println("| Cell | Estimand | Arm | Reps | Coverage | Bias | RMSE | Width | Stuck | Trapped reps | Sep. median (q90) | ESS/1000 sweeps median | s/task |")
println("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
postsweeps(r) = 4 * 0.75 * (haskey(r, "M_run") ? num(r, "M_run") : 6000.0)
for c in CELLS, e in ESTS, a in arms(c)
    avail(c, a) || continue
    rs = [row(c, a, e, rep) for rep in reps(c)]
    m = length(rs)
    cov = mean(num.(rs, "cover_pop")); se = sqrt(cov * (1 - cov) / m)
    b = num.(rs, "bias_pop")
    sep = num.(rs, "sep_share")
    tr = [traprep(c, a, rep) for rep in reps(c)]
    trs = any(ismissing, tr) ? "n/a" : "$(count(tr))"
    @printf("| %s | %s | %s | %d | %.2f (%.2f) | %+.3f | %.3f | %.3f | %.2f | %s | %.3f (%.3f) | %.1f | %.0f |\n",
            cname(c), uppercase(e), a, m, cov, se, mean(b), sqrt(mean(b .^ 2)), mean(num.(rs, "width")),
            mean(stuck(c, a, rep) for rep in reps(c)), trs, median(sep), quantile(sep, 0.9),
            median(1000 .* num.(rs, "ess_bulk") ./ postsweeps.(rs)), mean(num.(rs, "secs")))
end

## ---------------------------------------------------------------- 6d's harm rule (verbatim)
binom_upper(b, n) = n == 0 ? 1.0 : sum(binomial(big(n), k) for k in b:n) / big(2)^n   # P(Bin(n,1/2) >= b)
## bench/phase6d_summary.jl `harm`, copied verbatim (reps(c) here: F's reps)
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
mcnemar(xbase, xnew) = (b = count(xbase .& .!xnew); cc = count(.!xbase .& xnew); (b=b, c=cc, p=Float64(binom_upper(b, b + cc))))

## a verdict over D's two trap classifications: the common verdict, or "VOID" when they differ
combine(v1, v2) = v1 == v2 ? v1 : "VOID (the two D trap classifications disagree: $v1 vs $v2)"

## ---------------------------------------------------------------- rule 1
println("\n## Rule 1 (primary): reps with a trapped chain, D vs F, mixture n = 2000 pooled\n")
println("Power (brief, adopted): D6 saw 8 → 0 estimate-distorting traps, so rule 1 is well powered. The stuck-rate test had ",
        "power of only 0.4–0.8, so it is reported, not ruled on.\n")
function rule1_eval(d6::Bool, label)
    pr = [(c, rep) for c in N2K for rep in reps(c)]
    tD = Bool[traprep(c, "D", rep; d6=d6) for (c, rep) in pr]
    tF = Bool[traprep(c, "F", rep) for (c, rep) in pr]
    sD = Bool[stuck(c, "D", rep) for (c, rep) in pr]
    sF = Bool[stuck(c, "F", rep) for (c, rep) in pr]
    mt, ms = mcnemar(tD, tF), mcnemar(sD, sF)
    guard = mean(sF) <= mean(sD)
    pass = mt.p < 0.05 && guard
    println("### D's traps from the $label\n")
    println("| Cell | Reps | Trapped D | Trapped F | Stuck D | Stuck F |")
    println("|---|---|---|---|---|---|")
    for c in N2K
        @printf("| %s | %d | %d | %d | %d | %d |\n", cname(c), length(reps(c)), count(rep -> traprep(c, "D", rep; d6=d6), reps(c)),
                count(rep -> traprep(c, "F", rep), reps(c)), count(rep -> stuck(c, "D", rep), reps(c)), count(rep -> stuck(c, "F", rep), reps(c)))
    end
    @printf("\n- Trapped reps: D %d, F %d of %d; McNemar b (D only) = %d, c (F only) = %d, one-sided p = %.4f.\n",
            count(tD), count(tF), length(pr), mt.b, mt.c, mt.p)
    @printf("- Guard, pooled stuck rate: D %.3f, F %.3f: %s.\n", mean(sD), mean(sF), guard ? "pass" : "FAIL")
    @printf("- Stuck rate (reported, not ruled on): McNemar b = %d, c = %d, one-sided p = %.4f.\n", ms.b, ms.c, ms.p)
    println("- With these D traps: $(pass ? "PASS" : "FAIL").\n")
    return pass ? "PASS" : "FAIL"
end
rule1 = if !ok_r1
    "VOID (rows missing)"
elseif !dcheck
    "VOID (the L-derived D check failed)"
else
    combine((rule1_eval(d6, l) for (d6, l) in DCLS)...)
end
println("**Rule 1: $rule1**\n")

## ---------------------------------------------------------------- rule 2
println("## Rule 2: 6d's harm rule, F vs D\n")
rule2 = "VOID (rows missing)"
if ok_r2
    println("| Cell | Estimand | Coverage loss | McNemar b / c, p | RMSE ratio (5% lower bound) | Flag |")
    println("|---|---|---|---|---|---|")
    flags = Tuple{Any,String,String}[]
    for c in CELLS, e in ESTS
        h = harm(c, e, "F", "D")
        h.flag && push!(flags, (c, e, h.why))
        @printf("| %s | %s | %+.2f | %d / %d, %.3f | %.3f (%.3f) | %s |\n", cname(c), uppercase(e), h.loss, h.b, h.cc, h.p,
                h.ratio, h.lb, h.flag ? "**" * h.why * "**" : "")
    end
    on2k = any(f -> big2k(f[1]), flags)
    global rule2 = length(flags) <= 1 && !on2k ? "PASS" : "FAIL"
    println("\nHarm flags: $(length(flags))", isempty(flags) ? "" : " (" * join(["$(cname(f[1])) $(uppercase(f[2])) $(f[3])" for f in flags], "; ") * ")",
            "; on the n = 2000 cells: $on2k.\n")
end
println("**Rule 2: $rule2**\n")

## ---------------------------------------------------------------- arm L
println("## Arm L (2× M): the split–merge rule\n")
function lrule_eval(d6::Bool, label)
    pr = [(c, rep) for c in N2K for rep in reps(c)]
    S = [(c, rep) for (c, rep) in pr if stuck(c, "D", rep) && !traprep(c, "D", rep; d6=d6)]
    T = [(c, rep) for (c, rep) in pr if traprep(c, "D", rep; d6=d6)]
    nLS = count(((c, rep),) -> stuck(c, "L", rep), S)
    println("### D's traps from the $label\n")
    @printf("- D's stuck reps without a trapped chain (S): %d. Stuck under L: %d (%.2f; the bar is ≤ 0.50).\n",
            length(S), nLS, isempty(S) ? NaN : nLS / length(S))
    @printf("- D's trapped reps: %d. Stuck under L: %d; trapped under L: %d. (L cannot clear persistent traps by design.)\n\n",
            length(T), count(((c, rep),) -> stuck(c, "L", rep), T), count(((c, rep),) -> traprep(c, "L", rep), T))
    return isempty(S) ? "VOID (S is empty)" : nLS <= length(S) / 2 ? "halves" : "does not halve"
end
lrule = if !ok_sm
    "VOID (rows missing)"
elseif !dcheck
    "VOID (the L-derived D check failed)"
else
    combine((lrule_eval(d6, l) for (d6, l) in DCLS)...)
end
if ok_sm
    pr = [(c, rep) for c in N2K for rep in reps(c)]
    @printf("All n = 2000 reps: stuck D %.3f, L %.3f, F %.3f.\n", mean(stuck(c, "D", rep) for (c, rep) in pr),
            mean(stuck(c, "L", rep) for (c, rep) in pr), mean(stuck(c, "F", rep) for (c, rep) in pr))
    maxrh(c, a, rep) = max(num(row(c, a, "pate", rep), "rhat"), num(row(c, a, "patu", rep), "rhat"))
    println("\nStage 1's classes (`bench/phase7_diag_lib.jl`, from 6d's arm D):\n")
    println("| Class | Reps | Stuck D | Stuck L | Stuck F | median max R-hat D | L | F |")
    println("|---|---|---|---|---|---|---|---|")
    for (cls, lists) in (("slow", Diag.SLOW), ("trapped", Dict(k => [p.first for p in v] for (k, v) in Diag.TRAPPED)))
        rr = [(c, rep) for c in N2K for rep in get(lists, parse(Float64, c[3]), Int[]) if rep in reps(c)]
        isempty(rr) && continue
        @printf("| %s | %d | %d | %d | %d | %.3f | %.3f | %.3f |\n", cls, length(rr), count(x -> stuck(x[1], "D", x[2]), rr),
                count(x -> stuck(x[1], "L", x[2]), rr), count(x -> stuck(x[1], "F", x[2]), rr),
                median(maxrh(c, "D", rep) for (c, rep) in rr), median(maxrh(c, "L", rep) for (c, rep) in rr),
                median(maxrh(c, "F", rep) for (c, rep) in rr))
    end
end
lmsg = lrule == "halves" ? "run-longer guidance suffices (L halves the stuck rate on S); do not spec split–merge now" :
       lrule == "does not halve" ? "L cuts the stuck rate on S by less than half: a ≤ 2× ESS move would not suffice either; split–merge stays deferred, list other options" :
       lrule
println("\n**Split–merge rule: $lmsg**\n")

## ---------------------------------------------------------------- trap counts, all cells
println("## Trapped reps per cell (secondary; D from the L-window means)\n")
println("| Cell | Reps | D | F | L |")
println("|---|---|---|---|---|")
for c in CELLS
    cnt(a) = a in arms(c) && avail(c, a) && (a != "D" || (big2k(c) && avail(c, "L"))) ? string(count(rep -> traprep(c, a, rep), reps(c))) : "n/a"
    println("| $(cname(c)) | $(length(reps(c))) | $(cnt("D")) | $(cnt("F")) | $(cnt("L")) |")
end

## ---------------------------------------------------------------- outcome
println("\n## Outcome\n")
println("- Rule 1 (trapped reps fall, D → F; guard on the stuck rate): $rule1.")
println("- Rule 2 (harm, F vs D): $rule2.")
adopt = rule1 == "PASS" && rule2 == "PASS" ? "yes" : startswith(rule1, "VOID") || startswith(rule2, "VOID") ? "VOID (a rule is void)" : "no"
println("- **Make `burnin_hold = $fhold` the marginal default (slopes = :common, hierarchical = true): $adopt** (the user decides after a critique of the write-up).")
println("- Split–merge (arm L): $(lrule == "halves" ? "run-longer guidance suffices" : lrule == "does not halve" ? "L does not halve the stuck rate on S" : lrule).")
