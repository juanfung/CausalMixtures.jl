# bench/phase7_fl_reps.jl -- Phase 7 stage 6, check B2 (docs/briefs/phase7_flip_brief.md, part B2 and
# its adopted plan critique): the rep list for arm G. Every (cell, rep) on the two mixture n = 2000
# cells where arm F of the confirmation run (bench/phase7_confirm.shard*.csv) is stuck: PATE or PATU
# R-hat (the `rhat` column) strictly above 1.1. Written before the run.
#
#   julia --project=. bench/phase7_fl_reps.jl [out=bench/phase7_fl_reps.csv] [prefix=bench/phase7_confirm]
# Output: header `cell,rep`; cell is the index into bench/phase7_confirm.jl's CELLS (5 = mixture
# n = 2000 r2 = 0.95, 6 = mixture n = 2000 r2 = 0.5); sorted by cell, then rep. Prints the counts.
# Exits 1 on a duplicate F row, or when an F rep on these cells lacks its PATE or PATU row.
const ARGD = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
outfile = get(ARGD, "out", "bench/phase7_fl_reps.csv")
prefix = get(ARGD, "prefix", "bench/phase7_confirm")

## bench/phase7_confirm.jl's CELLS indices of the two mixture n = 2000 cells, and F's reps there
const CELLIDX = Dict(("mixture", "2000", "0.95") => 5, ("mixture", "2000", "0.5") => 6)
const NREPS = Dict(5 => 60, 6 => 40)

pdir, pbase = dirname(prefix), basename(prefix)
rh = Dict{Tuple{Int,Int,String},Float64}()   # (cell, rep, estimand) => F's R-hat
for f in readdir(isempty(pdir) ? "." : pdir; join=true)
    occursin(Regex("^" * pbase * raw"(\.shard\d+)?\.csv$"), basename(f)) || continue
    ls = readlines(f)
    isempty(ls) && continue
    h = split(ls[1], ",")
    for l in ls[2:end]
        fl = split(l, ",")
        length(fl) == length(h) || continue
        r = Dict(String(h[i]) => String(fl[i]) for i in eachindex(h))
        r["arm"] == "F" || continue
        c = (r["scenario"], r["n"], r["r2"])
        haskey(CELLIDX, c) || continue
        k = (CELLIDX[c], parse(Int, r["rep"]), r["estimand"])
        haskey(rh, k) && (println("duplicate F row $k in $(basename(f))"); exit(1))
        rh[k] = parse(Float64, r["rhat"])
    end
end
stuck = Tuple{Int,Int}[]
for ci in (5, 6), rep in 1:NREPS[ci]
    ks = [(ci, rep, e) for e in ("pate", "patu")]
    all(k -> haskey(rh, k), ks) || (println("missing F row for cell $ci rep $rep"); exit(1))
    any(k -> rh[k] > 1.1, ks) && push!(stuck, (ci, rep))
end
open(outfile, "w") do io
    println(io, "cell,rep")
    for (ci, rep) in stuck
        println(io, "$ci,$rep")
    end
end
for ci in (5, 6)
    println("cell $ci: $(count(x -> x[1] == ci, stuck)) of $(NREPS[ci]) reps stuck under F")
end
println("$(length(stuck)) reps written to $outfile")
