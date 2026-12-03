# bench/phase6d_check.jl -- Phase 6d: do arm C's check rows (bench/phase6d_check*.csv) reproduce
# tier 1's :hier rows (bench/coverage_tier1_n*.csv and shards) bit for bit? Compares the printed
# mean, lo, hi, width, rhat, ess_bulk and sep_share per (cell, rep, estimand). Exits 1 on any
# mismatch, a row missing from tier 1, or fewer than 54 check rows.
#   julia --project=. bench/phase6d_check.jl [bench/phase6d_check.csv]
checkfile = length(ARGS) > 0 ? ARGS[1] : "bench/phase6d_check.csv"
function readrows(pred)
    rows = Dict{String,Vector{SubString{String}}}()
    hdr = String[]
    for f in readdir("bench"; join=true)
        pred(basename(f)) || continue
        ls = readlines(f)
        isempty(ls) && continue
        hdr = String.(split(ls[1], ","))
        for l in ls[2:end]
            fl = split(l, ",")
            length(fl) < 21 && continue
            rows[join(fl[[1:7; 9]], "|")] = fl
        end
    end
    return hdr, rows
end
cb = replace(basename(checkfile), r"\.csv$" => "")
hc, check = readrows(f -> occursin(Regex("^" * cb * raw"(\.shard\d+)?\.csv$"), f))
ht, tier1 = readrows(f -> occursin(r"^coverage_tier1_n\d+(\.shard\d+)?\.csv$", f))
cols = ["mean", "lo", "hi", "width", "rhat", "ess_bulk", "sep_share"]
ic = Dict(h => i for (i, h) in enumerate(hc)); it = Dict(h => i for (i, h) in enumerate(ht))
bad = 0
for k in sort(collect(keys(check)))
    r = check[k]
    r[ic["arm"]] == "C" || continue
    if !haskey(tier1, k)
        println("MISSING in tier 1: $k"); global bad += 1; continue
    end
    t = tier1[k]
    diffs = [c for c in cols if r[ic[c]] != t[it[c]]]
    if isempty(diffs)
        println("ok        $k")
    else
        println("MISMATCH  $k: ", join(["$c $(r[ic[c]]) vs $(t[it[c]])" for c in diffs], "; "))
        global bad += 1
    end
end
n = count(k -> check[k][ic["arm"]] == "C", keys(check))
println("$n check rows, $bad mismatches")
## every check task must be there: 6 cells x 3 reps x 3 estimands
n == 54 || (println("expected 54 check rows, found $n"); global bad += 1)
exit(bad == 0 ? 0 : 1)
