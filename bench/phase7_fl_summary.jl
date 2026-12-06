# bench/phase7_fl_summary.jl -- Phase 7 stage 6, check B2 (docs/briefs/phase7_flip_brief.md, part B2 and
# its "Plan critique (fresh context), as adopted" section, which supersedes): arm G (burnin_hold =
# 500, 2x M, 2x thin) on the n = 2000 reps that arm F of the confirmation run leaves stuck. Written
# before the run.
#
#   julia --project=. bench/phase7_fl_summary.jl > bench/phase7_fl_summary.md
#   keys: prefix=bench/phase7_fl (arm G: <prefix>.csv / <prefix>.shard*.csv)
#         fprefix=bench/phase7_confirm (arms F and L: the confirmation run's rows)
#         reps=bench/phase7_fl_reps.csv (the rep list, bench/phase7_fl_reps.jl)
#
# Definitions and rules (fixed before the run):
# - stuck (per rep and arm): the `rhat` column (rank-normalised split R-hat, max of bulk and folded,
#   over 4 chains x the saved draws after the first 25%) of PATE or of PATU strictly above 1.1.
# - Completeness: G's rows for every listed rep x 3 estimands, and F's and L's for the same reps. If
#   any is missing: "incomplete, no rule applied". Duplicate rows: VOID.
# - Consistency: G's rows must be F's settings with 2x M (hold equal, M_run 2x F's); else VOID.
# - Window check: for each rep, chain and estimand, |G-window chain mean - F chain mean| / F's chain sd
#   (win_means of G; chain_means and chain_sds of F) <= 0.25. Any failure: B2 is VOID.
# - Rule: G stuck in at most 14 of the 28 reps -> the guidance "the hold plus about 2x M" is
#   confirmed; otherwise not confirmed (and the guidance is restated). (A rep list of another length,
#   a smoke run, is ruled at floor(N / 2) and marked as such.)
# - Pre-stated comparison with L (L left 5 of these 28 stuck): a paired G vs L table and an exact
#   one-sided McNemar test, alternative "G is stuck more often than L": b = G stuck and L not, c = L
#   stuck and G not, p = P(Bin(b + c, 1/2) >= b). If p < 0.05: "the hold may cost long-run mixing, or
#   the selection overlap drives it"; the user hears about it before the flip lands, and the
#   unselected run (all 100 n = 2000 reps under G) is recommended.
# - Also reported: G's trapped reps under the confirmation run's definition (bench/
#   phase7_confirm_summary.jl `trapped_chains`, copied verbatim) on G's own chains; the median max
#   R-hat (max of PATE and PATU) of F, G and L on the listed reps; rep 52 of mixture n = 2000
#   r2 = 0.95 (the confirmation run's near-miss) under F and G.
using Statistics, Printf

const ARGD = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
prefix = get(ARGD, "prefix", "bench/phase7_fl")
fprefix = get(ARGD, "fprefix", "bench/phase7_confirm")
repsfile = get(ARGD, "reps", "bench/phase7_fl_reps.csv")

## bench/phase7_confirm.jl's CELLS indices of the two mixture n = 2000 cells
const CELLOF = Dict(5 => ("mixture", "2000", "0.95"), 6 => ("mixture", "2000", "0.5"))
const ESTS = ["pate", "patt", "patu"]
cname(c) = "$(c[1]) $(c[2]) r2=$(c[3])"

## the rep list
ls = readlines(repsfile)
strip(ls[1]) == "cell,rep" || error("$repsfile: header must be cell,rep")
RL = Tuple{Tuple{String,String,String},Int}[]
for l in ls[2:end]
    isempty(strip(l)) && continue
    ci, rep = parse.(Int, split(l, ","))
    push!(RL, (CELLOF[ci], rep))
end
NR = length(RL)
THR = NR == 28 ? 14 : NR ÷ 2

function load(prefix, arms)
    dir, base = dirname(prefix), basename(prefix)
    out = Dict{String,String}[]
    for f in readdir(isempty(dir) ? "." : dir; join=true)
        occursin(Regex("^" * base * raw"(\.shard\d+)?\.csv$"), basename(f)) || continue
        ls = readlines(f)
        isempty(ls) && continue
        h = split(ls[1], ",")
        for l in ls[2:end]
            fl = split(l, ",")
            length(fl) == length(h) || continue
            r = Dict(String(h[i]) => String(fl[i]) for i in eachindex(h))
            r["arm"] in arms && push!(out, r)
        end
    end
    out
end
inlist = Set(RL)
data = Dict{Tuple{Tuple{String,String,String},Int,String,String},Dict{String,String}}()   # (cell, rep, arm, est)
dups = 0
for r in vcat(load(prefix, ("G",)), load(fprefix, ("F", "L")))
    c, rep = (r["scenario"], r["n"], r["r2"]), parse(Int, r["rep"])
    (c, rep) in inlist || continue
    k = (c, rep, r["arm"], r["estimand"])
    haskey(data, k) && (global dups += 1)
    data[k] = r
end
has(c, rep, a, e) = haskey(data, (c, rep, a, e))
row(c, rep, a, e) = data[(c, rep, a, e)]
num(r, k) = parse(Float64, r[k])
nums(r, k) = parse.(Float64, split(r[k], ";"))
## R-hat of a row; NaN or unparseable never counts as "not stuck": the completeness section flags it (the
## result is then incomplete and no rule is applied), and these functions refuse it
rhat_of(r) = (x = tryparse(Float64, r["rhat"]); x === nothing ? NaN : x)
function rh(c, rep, a, e)
    x = rhat_of(row(c, rep, a, e))
    isfinite(x) || error("non-finite R-hat: $(cname(c)) rep $rep arm $a $e")
    return x
end
stuck(c, rep, a) = rh(c, rep, a, "pate") > 1.1 || rh(c, rep, a, "patu") > 1.1
maxrh(c, rep, a) = max(rh(c, rep, a, "pate"), rh(c, rep, a, "patu"))

println("# Phase 7 stage 6, check B2: the hold plus 2× M on the reps F leaves stuck\n")
println("Brief: `docs/briefs/phase7_flip_brief.md`, part B2 (its adopted plan critique supersedes). Arms: F = D with the burn-in hold ",
        "(the confirmation run), L = D with 2× M (the confirmation run), G = F with 2× M and 2× thin (this run; its sweeps 1–6000 are F's chain). ",
        "Reps: `$repsfile` ($NR; the mixture n = 2000 reps where F is stuck). Inputs: G `$(prefix)*.csv`, F and L `$(fprefix)*.csv`. ",
        "Stuck: PATE or PATU R-hat > 1.1 (strict).$(NR == 28 ? "" : " **Not the pre-stated 28 reps (smoke): the rule is applied at ≤ $THR of $NR, for exercising only.**")\n")
println("**Caveats stated before the run.** The reps were selected on F's R-hat, so some of G's fall is regression to the mean; the ",
        "confirmation run bounds this (F's fresh streams left 17 of 23 of D's slow reps stuck). G's post-burn-in sweeps (3001–12000) ",
        "overlap F's selection window (1501–6000), which biases G toward staying stuck; L was not selected on its own path.\n")

## ---------------------------------------------------------------- completeness
println("## Completeness\n")
miss = Dict(a => [(c, rep, e) for (c, rep) in RL for e in ESTS if !has(c, rep, a, e)] for a in ("G", "F", "L"))
for a in ("G", "F", "L")
    isempty(miss[a]) || println("- **Arm $a: $(length(miss[a])) of $(3NR) rows missing** (",
                                join(unique(["$(cname(c)) rep $rep" for (c, rep, _) in miss[a]]), "; "), ").")
end
dups > 0 && println("- **$dups duplicate rows.**")
## a NaN (or unparseable) R-hat in any present row of G, F or L on the listed reps: counted, listed, and incomplete
nanrh = [(c, rep, a, e) for a in ("G", "F", "L") for (c, rep) in RL for e in ESTS if has(c, rep, a, e) && !isfinite(rhat_of(row(c, rep, a, e)))]
isempty(nanrh) || println("- **$(length(nanrh)) rows with a NaN or unparseable R-hat** (",
                          join(["$(cname(c)) rep $rep arm $a $(uppercase(e))" for (c, rep, a, e) in nanrh], "; "), ").")
complete = all(isempty, values(miss)) && isempty(nanrh)
complete && dups == 0 && println("All $(3NR) rows of each of G, F and L are present, every R-hat finite; no duplicates.\n")
status = !complete ? "incomplete, no rule applied" : dups > 0 ? "VOID (duplicate rows)" : ""

## ---------------------------------------------------------------- consistency of G with F
if isempty(status)
    badc = [(c, rep) for (c, rep) in RL if !(row(c, rep, "G", "pate")["hold"] == row(c, rep, "F", "pate")["hold"] != "0" &&
                                            num(row(c, rep, "G", "pate"), "M_run") == 2num(row(c, rep, "F", "pate"), "M_run") &&
                                            num(row(c, rep, "G", "pate"), "thin_run") == 2num(row(c, rep, "F", "pate"), "thin_run") &&
                                            row(c, rep, "G", "pate")["seed"] == row(c, rep, "F", "pate")["seed"])]
    if !isempty(badc)
        println("\n**G's settings are not F's with 2× M in $(length(badc)) reps** ($(join(["$(cname(c)) rep $rep" for (c, rep) in badc], "; "))).\n")
        status = "VOID (G is not F with 2× M)"
    else
        r1 = row(RL[1]..., "G", "pate"); f1 = row(RL[1]..., "F", "pate")
        println("Settings: F hold $(f1["hold"]), M $(f1["M_run"]), thin $(f1["thin_run"]); G hold $(r1["hold"]), M $(r1["M_run"]), thin $(r1["thin_run"]); same seeds.\n")
    end
end

## ---------------------------------------------------------------- window check
println("## Window check: G's sweeps 1–6000 are F's chain\n")
## prints the check; returns true when every chain mean is within 0.25 sd
function window_check()
    zs, nbig, worst = Float64[], 0, ("", 0.0)
    sepd, rhd = 0.0, Float64[]
    for (c, rep) in RL, e in ESTS
        g, f = row(c, rep, "G", e), row(c, rep, "F", e)
        z = abs.(nums(g, "win_means") .- nums(f, "chain_means")) ./ nums(f, "chain_sds")
        append!(zs, z); nbig += count(x -> !(x <= 0.25), z)   # a NaN z fails too
        maximum(z) >= worst[2] && (worst = ("$(cname(c)) rep $rep $(uppercase(e))", maximum(z)))
        push!(rhd, num(g, "win_rhat") - num(f, "rhat"))
        e == "pate" && (sepd = max(sepd, maximum(abs.(nums(g, "win_sep") .- nums(f, "chain_sep")))))
    end
    @printf("- |G-window chain mean − F chain mean| / F chain sd over %d (rep, chain, estimand): max %.3f (%s), 99th percentile %.3f, %d above 0.25 or not finite.\n",
            length(zs), maximum(zs), worst[1], quantile(zs, 0.99), nbig)
    @printf("- Separated share, |G window − F|: max %.4f. R-hat, G window − F: median %+.4f, range %+.3f to %+.3f (information).\n",
            sepd, median(rhd), minimum(rhd), maximum(rhd))
    println("- (The G window uses every other saved draw of F's window, thin 6 against 3, and its own effects RNG, so the means agree closely but not exactly.)")
    println("\n**Window check (every chain mean within 0.25 sd): $(nbig == 0 ? "pass" : "FAIL — B2 is VOID")**\n")
    return nbig == 0
end
if isempty(status)
    window_check() || (status = "VOID (the window check failed)")
else
    println("Not computed: $status.\n")
end

## ---------------------------------------------------------------- trap statistics (copied verbatim)
## bench/phase7_confirm_summary.jl `trapped_chains`, copied verbatim:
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
## an arm's own chains (chain_means, chain_sds, chain_sep), as bench/phase7_confirm_summary.jl `traps`
function traps(c, rep, a)
    rr = Dict(e => row(c, rep, a, e) for e in ESTS)
    return trapped_chains(Dict(e => nums(rr[e], "chain_means") for e in ESTS), Dict(e => nums(rr[e], "chain_sds") for e in ESTS),
                          nums(rr["pate"], "chain_sep"))
end

binom_upper(b, n) = n == 0 ? 1.0 : Float64(sum(binomial(big(n), k) for k in b:n) / big(2)^n)   # P(Bin(n,1/2) >= b)

## the tables need the rows and G = F with 2x M; a failed window check still shows them (marked VOID below)
const WVOID = "VOID (the window check failed)"
if isempty(status) || status == WVOID
    ## with a failed window check every ruling line below is marked VOID, not printed as a ruling
    vp = status == WVOID ? "VOID (window check failed; not a ruling): " : ""
    ## ------------------------------------------------------------ per-rep table
    println("## Per rep\n")
    println("| Cell | Rep | max R-hat F | G | L | Stuck F | G | L | Trapped chains G | max window z |")
    println("|---|---|---|---|---|---|---|---|---|---|")
    for (c, rep) in RL
        z = maximum(maximum(abs.(nums(row(c, rep, "G", e), "win_means") .- nums(row(c, rep, "F", e), "chain_means")) ./
                            nums(row(c, rep, "F", e), "chain_sds")) for e in ESTS)
        tg = findall(traps(c, rep, "G"))
        @printf("| %s | %d | %.3f | %.3f | %.3f | %s | %s | %s | %s | %.3f |\n", cname(c), rep, maxrh(c, rep, "F"), maxrh(c, rep, "G"),
                maxrh(c, rep, "L"), stuck(c, rep, "F") ? "yes" : "no", stuck(c, rep, "G") ? "**yes**" : "no", stuck(c, rep, "L") ? "yes" : "no",
                isempty(tg) ? "" : join(tg, ", "), z)
    end

    ## ------------------------------------------------------------ the rule
    sG = [stuck(c, rep, "G") for (c, rep) in RL]
    sL = [stuck(c, rep, "L") for (c, rep) in RL]
    sF = [stuck(c, rep, "F") for (c, rep) in RL]
    println("\n## $(vp)Rule (pre-stated): G stuck in at most $THR of $NR\n")
    println("| Cell | Reps | Stuck F | Stuck G | Stuck L | median max R-hat F | G | L |")
    println("|---|---|---|---|---|---|---|---|")
    for c in unique(first.(RL))
        rr = [(cc, rep) for (cc, rep) in RL if cc == c]
        @printf("| %s | %d | %d | %d | %d | %.3f | %.3f | %.3f |\n", cname(c), length(rr), count(x -> stuck(x..., "F"), rr),
                count(x -> stuck(x..., "G"), rr), count(x -> stuck(x..., "L"), rr), median(maxrh(x..., "F") for x in rr),
                median(maxrh(x..., "G") for x in rr), median(maxrh(x..., "L") for x in rr))
    end
    @printf("| **all** | %d | %d | %d | %d | %.3f | %.3f | %.3f |\n", NR, count(sF), count(sG), count(sL),
            median(maxrh(x..., "F") for x in RL), median(maxrh(x..., "G") for x in RL), median(maxrh(x..., "L") for x in RL))
    println("\n(Max R-hat: the larger of PATE's and PATU's. F is stuck in every listed rep by construction; ",
            "the brief expects L stuck in 5 of the 28: $(count(sL)) here.)\n")
    rule = count(sG) <= THR ? "confirmed" : "not confirmed"
    println("- $(vp)G stuck in $(count(sG)) of $NR (bar: ≤ $THR).")

    ## ------------------------------------------------------------ G vs L
    b = count(sG .& .!sL); cc = count(.!sG .& sL)
    p = binom_upper(b, b + cc)
    println("\n## $(vp)Paired G vs L (pre-stated comparison)\n")
    println("| | L stuck | L not stuck |")
    println("|---|---|---|")
    println("| **G stuck** | $(count(sG .& sL)) | $b |")
    println("| **G not stuck** | $cc | $(count(.!sG .& .!sL)) |")
    @printf("\n%sExact one-sided McNemar (alternative: G stuck more often than L): b = %d, c = %d, p = %.4f.\n", vp, b, cc, p)
    mcread = p < 0.05 ? "p < 0.05: **the hold may cost long-run mixing, or the selection overlap drives it.** The user hears about it before the flip lands, and the unselected run (all 100 n = 2000 reps under G, about 2.2 h) is recommended." :
                        "p ≥ 0.05: no evidence that G is stuck more often than L on these reps."
    println("\n- $(vp)$mcread")

    ## ------------------------------------------------------------ traps
    println("\n## Trapped reps (the confirmation run's definition, each arm's own chains)\n")
    for a in ("F", "G", "L")
        tr = [(c, rep) for (c, rep) in RL if any(traps(c, rep, a))]
        println("- $a: $(length(tr)) of $NR", isempty(tr) ? "." : " (" * join(["$(cname(c)) rep $rep chain $(join(findall(traps(c, rep, a)), ", "))" for (c, rep) in tr], "; ") * ").")
    end

    ## ------------------------------------------------------------ rep 52
    c52 = ("mixture", "2000", "0.95")
    println("\n## Rep 52 of mixture n = 2000 r2 = 0.95 (the confirmation run's near-miss: F chain 3, PATT 6.1 sd off, separated share 0.090)\n")
    if (c52, 52) in inlist
        println("| Arm | Estimand | R-hat | chain means | chain sds | chain separated share |")
        println("|---|---|---|---|---|---|")
        for a in ("F", "G"), e in ESTS
            r = row(c52, 52, a, e)
            @printf("| %s | %s | %.3f | %s | %s | %s |\n", a, uppercase(e), num(r, "rhat"), replace(r["chain_means"], ";" => ", "),
                    replace(r["chain_sds"], ";" => ", "), e == "pate" ? replace(r["chain_sep"], ";" => ", ") : "")
        end
        for e in ESTS
            r = row(c52, 52, "G", e)
            println("| G window (sweeps 1501–6000) | $(uppercase(e)) | $(r["win_rhat"]) | $(replace(r["win_means"], ";" => ", ")) | ",
                    "$(replace(r["win_sds"], ";" => ", ")) | $(e == "pate" ? replace(r["win_sep"], ";" => ", ") : "") |")
        end
        tl(a) = (t = findall(traps(c52, 52, a)); isempty(t) ? "none" : "chain " * join(t, ", "))
        println("\nTrapped chains (definition above): F $(tl("F")); G $(tl("G")).")
    else
        println("Not in the rep list.")
    end

    isempty(status) && (status = rule)
end

## ---------------------------------------------------------------- outcome
println("\n## Outcome\n")
if status in ("confirmed", "not confirmed")
    println("- **The guidance \"the hold plus about 2× M\": $status** (G stuck in $(count(sG)) of $NR; bar ≤ $THR).",
            status == "confirmed" ? "" : " The guidance is restated.")
    println("- G vs L, one-sided McNemar: p = $(@sprintf("%.4f", p))$(p < 0.05 ? " — **report to the user before the flip lands; recommend the unselected run**" : "").")
else
    println("- **B2: $status.**")
end
