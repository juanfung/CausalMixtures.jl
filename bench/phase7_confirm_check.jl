# bench/phase7_confirm_check.jl -- Phase 7 confirmation run, the check phase: do the arm-D rows run
# through the F harness with burnin_hold = 0 (bench/phase7_confirm_check*.csv; reps 1-3 of every
# cell) reproduce 6d's arm-D rows (bench/phase6d.shard*.csv) bit for bit? Compares every column of
# 6d's header except `secs` (the wall time) per (cell, rep, estimand). Exits 1 on any mismatch, a
# row missing from 6d, or fewer than the expected 54 check rows (6 cells x 3 reps x 3 estimands).
#   julia --project=. bench/phase7_confirm_check.jl [bench/phase7_confirm_check.csv] [expected rows]
checkfile = length(ARGS) > 0 ? ARGS[1] : "bench/phase7_confirm_check.csv"
expected = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 54
function readrows(pred, armcol_value)
    rows = Dict{String,Dict{String,String}}()
    for f in readdir("bench"; join=true)
        pred(basename(f)) || continue
        ls = readlines(f)
        isempty(ls) && continue
        hdr = String.(split(ls[1], ","))
        for l in ls[2:end]
            fl = split(l, ",")
            length(fl) == length(hdr) || continue
            r = Dict(hdr[i] => String(fl[i]) for i in eachindex(hdr))
            r["arm"] == armcol_value || continue
            k = join(fl[[1:7; 9]], "|")
            haskey(rows, k) && error("duplicate row $k in $(basename(f))")
            rows[k] = r
        end
    end
    return rows
end
cb = replace(basename(checkfile), r"\.csv$" => "")
check = readrows(f -> occursin(Regex("^" * cb * raw"(\.shard\d+)?\.csv$"), f), "D")
d6 = readrows(f -> occursin(r"^phase6d\.shard\d+\.csv$", f), "D")
## 6d's header, minus the wall time
cols = split("scenario,n,r2,iv,prior,diagnostic,rep,seed,estimand,mean,lo,hi,width,pop_truth,sample_truth," *
             "cover_pop,cover_sample,bias_pop,bias_sample,rhat,ess_bulk,sep_share,k_mean,r1,r0,first_stage_F," *
             "k5_mean,r1_post,r0_post,r1_data,r0_data,arm,sdd,move,chain_means,chain_sep,acc,lambda", ",")
bad = 0
for k in sort(collect(keys(check)))
    r = check[k]
    if !haskey(d6, k)
        println("MISSING in 6d: $k"); global bad += 1; continue
    end
    t = d6[k]
    r["hold"] == "0" || (println("NOT burnin_hold = 0: $k"); global bad += 1)
    diffs = [c for c in cols if r[c] != t[c]]
    if isempty(diffs)
        println("ok        $k")
    else
        println("MISMATCH  $k: ", join(["$c $(r[c]) vs $(t[c])" for c in diffs], "; "))
        global bad += 1
    end
end
n = length(check)
println("$n check rows, $bad mismatches")
n == expected || (println("expected $expected check rows, found $n"); global bad += 1)
exit(bad == 0 ? 0 : 1)
