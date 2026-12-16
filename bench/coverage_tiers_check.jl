# bench/coverage_tiers_check.jl -- the identity checks of the coverage tiers harness
# (docs/briefs/coverage_tiers_brief.md, "Harness changes"). Compares the rows of two bench/coverage.jl
# file sets by column name: for every (cell, rep, estimand) of set A, the row of set B with the same
# key must exist and agree, as text, in every column the two sets share except secs. Columns only one
# set has are listed (the tier 1 files lack move and the later columns). Exit status 1 on any
# difference or missing row.
#   julia --project=. bench/coverage_tiers_check.jl <prefix A> <prefix B>
# A prefix is a base name as bench/coverage.jl's out= (the base file and its shards are read).
# Use the rerun as A to compare only its rows with the recorded ones.
using Printf

function load(prefix)
    base = replace(prefix, r"\.csv$" => "")
    dir, bn = dirname(base), basename(base)
    rows = Dict{Tuple{String,String,String},Dict{String,String}}()
    cols = String[]
    files = String[]
    for f in readdir(isempty(dir) ? "." : dir; join=true)
        occursin(Regex("^" * bn * raw"(\.shard\d+)?\.csv$"), basename(f)) || continue
        ls = readlines(f)
        isempty(ls) && continue
        h = String.(split(ls[1], ","))
        isempty(cols) ? (cols = h) : (h == cols || error("$f: header differs from the other files of $prefix"))
        push!(files, f)
        for l in ls[2:end]
            fl = String.(split(l, ","))
            length(fl) == length(h) || continue
            r = Dict(zip(h, fl))
            k = (join([r[c] for c in ("scenario", "n", "r2", "iv", "prior", "diagnostic")], "|"), r["rep"], r["estimand"])
            haskey(rows, k) && error("$prefix: duplicate row $k")
            rows[k] = r
        end
    end
    isempty(files) && error("no files for $prefix")
    return rows, cols, files
end

A, ca, fa = load(ARGS[1])
B, cb, fb = load(ARGS[2])
common = [c for c in ca if c in cb && c != "secs"]
println("A = ", join(fa, ", "))
println("B = ", join(fb, ", "))
println("compared columns ($(length(common))): ", join(common, ","))
println("only in A: ", isempty(setdiff(ca, cb)) ? "none" : join(setdiff(ca, cb), ","))
println("only in B: ", isempty(setdiff(cb, ca)) ? "none" : join(setdiff(cb, ca), ","))
ndiff, nmiss = 0, 0
for k in sort(collect(keys(A)))
    if !haskey(B, k)
        println("MISSING in B: ", k)
        global nmiss += 1
        continue
    end
    d = [c for c in common if A[k][c] != B[k][c]]
    if isempty(d)
        @printf("match  %s rep %s %s (secs A %s, B %s)\n", k..., A[k]["secs"], B[k]["secs"])
    else
        global ndiff += 1
        println("DIFFER ", k, ": ", join(["$c A=$(A[k][c]) B=$(B[k][c])" for c in d], "; "))
    end
end
println(ndiff == 0 && nmiss == 0 ? "PASS: $(length(A)) rows identical in all compared columns" :
        "FAIL: $ndiff rows differ, $nmiss missing")
exit(ndiff == 0 && nmiss == 0 ? 0 : 1)
