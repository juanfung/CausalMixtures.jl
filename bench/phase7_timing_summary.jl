# bench/phase7_timing_summary.jl -- Phase 7 stage 6, check B1 (docs/briefs/phase7_flip_brief.md, part
# B1 and its adopted plan critique): the summary of bench/phase7_timing.jl. Written before the run.
#
#   julia --project=. bench/phase7_timing_summary.jl [in=bench/phase7_timing.csv] > bench/phase7_timing_summary.md
#
# Per cell and arm (medians over the runs: 3 reps x 2 runs per arm): the per-sweep time of sweeps
# 1..M1 (arm F: the fit taken out, using the separately timed copy) and of sweeps M1+1..M; the fit's
# time in seconds and as a share of a whole M-sweep chain under D; the mean number of occupied
# clusters J over each call's saved draws (arms D and F differ in J by design, which drives part of
# the per-sweep difference).
# Ratios F/D, per rep (each arm's two runs averaged: the ABBA order cancels a linear drift), then the
# median over the reps: the whole chain (fit + sweeps 1..M1 + sweeps M1+1..M, as the critique
# defines it; dpm_init is the same in both arms and is left out, which can only raise the ratio; a
# ratio with dpm_init is shown too), sweeps 1..M1 per sweep (the hold's cost while active) and sweeps
# M1+1..M per sweep (the change after the hold).
# Pre-stated reading (the brief): the whole-chain median ratio above 1.10 in either cell -> the README
# states the cost; a cell median ratio or any per-rep whole-chain ratio above 1.5 -> report to the user
# before the flip lands. Nothing else follows from it.
using Statistics, Printf

const ARGD = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
infile = get(ARGD, "in", "bench/phase7_timing.csv")
ls = readlines(infile)
h = split(ls[1], ",")
rows = [Dict(String(h[i]) => String(fl[i]) for i in eachindex(h)) for fl in (split(l, ",") for l in ls[2:end]) if length(fl) == length(h)]
num(r, k) = parse(Float64, r[k])
cells = unique([(r["cell"], r["scenario"], r["n"], r["r2"]) for r in rows])
Ms = unique(r["M"] for r in rows); M1s = unique(r["M1"] for r in rows)
length(Ms) == 1 && length(M1s) == 1 || error("mixed M or M1 in $infile")
Mt, M1 = parse(Int, Ms[1]), parse(Int, M1s[1])
holds = unique(r["hold"] for r in rows if r["arm"] == "F")

println("# Phase 7 stage 6, check B1: the time cost of the burn-in hold\n")
println("Brief: `docs/briefs/phase7_flip_brief.md`, part B1 (its adopted plan critique supersedes). Input: `$infile` ",
        "($(length(rows)) runs). Arms: D = `burnin_hold = 0`, F = `burnin_hold = $(join(holds, "/"))`; chain 1 of each rep, ",
        "M = $Mt sweeps (dpm! calls of $M1 and $(Mt - M1) sweeps on one RNG stream), thin $(join(unique(r["thin"] for r in rows), "/")), ",
        "6d's settings; one process, one thread; ABBA order (D, F, F, D) per rep. The two runs per arm and rep measure only ",
        "machine noise, so the effective sample is the reps per cell.\n")

ratios_whole = Dict{Any,Vector{Float64}}()
verdict_110, verdict_150 = String[], String[]
for c in cells
    cr = filter(r -> (r["cell"], r["scenario"], r["n"], r["r2"]) == c, rows)
    reps = sort(unique(parse.(Int, [r["rep"] for r in cr])))
    cname = "$(c[2]) n = $(c[3]) r2 = $(c[4])"
    println("## $cname (cell $(c[1]); reps $(join(reps, ", ")))\n")
    arm(a) = filter(r -> r["arm"] == a, cr)
    dchain = median(num.(arm("D"), "chain"))
    println("| Arm | Runs | ms/sweep, sweeps 1–$M1 | ms/sweep, sweeps $(M1 + 1)–$Mt | Fit (s) | Fit / D chain | Chain (s) | dpm_init (s) | mean J, 1–$M1 | mean J, $(M1 + 1)–$Mt |")
    println("|---|---|---|---|---|---|---|---|---|---|")
    for a in ("D", "F")
        ar = arm(a)
        isempty(ar) && continue
        fit = median(num.(ar, "t_fit"))
        @printf("| %s | %d | %.3f | %.3f | %.2f | %.2f%% | %.1f | %.3f | %.2f | %.2f |\n", a, length(ar),
                1000median(num.(ar, "sweep_a")), 1000median(num.(ar, "sweep_b")), fit, 100fit / dchain,
                median(num.(ar, "chain")), median(num.(ar, "t_init")), mean(num.(ar, "J_a")), mean(num.(ar, "J_b")))
    end
    println("\nMedians over runs. Arm F's sweeps 1–$M1 exclude the fit (its in-situ time minus the separately timed copy). ",
            "The fit is timed in every run (it does not depend on the arm); its share is of the median whole $Mt-sweep chain under D ",
            "($(@sprintf("%.1f", dchain)) s). Chain = the two dpm! calls (under F, the fit included once).\n")
    println("| Rep | D chain (s) | F chain (s) | F/D whole chain | F/D with dpm_init | F/D per sweep, 1–$M1 | F/D per sweep, $(M1 + 1)–$Mt |")
    println("|---|---|---|---|---|---|---|")
    rw, ri, ra, rb = Float64[], Float64[], Float64[], Float64[]
    for rep in reps
        d = filter(r -> parse(Int, r["rep"]) == rep && r["arm"] == "D", cr)
        f = filter(r -> parse(Int, r["rep"]) == rep && r["arm"] == "F", cr)
        (isempty(d) || isempty(f)) && continue
        mn(v, k) = mean(num.(v, k))
        w = mn(f, "chain") / mn(d, "chain")
        wi = (mn(f, "chain") + mn(f, "t_init")) / (mn(d, "chain") + mn(d, "t_init"))
        a_ = mn(f, "sweep_a") / mn(d, "sweep_a")
        b_ = mn(f, "sweep_b") / mn(d, "sweep_b")
        push!(rw, w); push!(ri, wi); push!(ra, a_); push!(rb, b_)
        w > 1.5 && push!(verdict_150, "rep ratio: $cname rep $rep ($(@sprintf("%.3f", w)))")
        @printf("| %d | %.1f | %.1f | %.3f | %.3f | %.3f | %.3f |\n", rep, mn(d, "chain"), mn(f, "chain"), w, wi, a_, b_)
    end
    isempty(rw) && (println("\nNo rep has both arms.\n"); continue)
    @printf("| **median** | | | **%.3f** | %.3f | %.3f | %.3f |\n\n", median(rw), median(ri), median(ra), median(rb))
    ratios_whole[c] = rw
    median(rw) > 1.10 && push!(verdict_110, "$cname ($(@sprintf("%.3f", median(rw))))")
    median(rw) > 1.5 && push!(verdict_150, "cell median: $cname ($(@sprintf("%.3f", median(rw))))")
end

println("## Reading (pre-stated)\n")
println("- Whole-chain F/D median ratio above 1.10 in either cell (the README then states the cost): ",
        isempty(verdict_110) ? "**no**." : "**yes**: $(join(verdict_110, "; ")).")
println("- A cell median ratio, or any per-rep whole-chain ratio, above 1.5 (report to the user before the flip lands): ",
        isempty(verdict_150) ? "**no**." : "**yes**: $(join(verdict_150, "; ")).")
println("- Nothing else follows from B1.")
