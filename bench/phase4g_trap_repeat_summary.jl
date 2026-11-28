# bench/phase4g_trap_repeat_summary.jl -- summarize bench/phase4g_trap_repeat.shard*.csv.
#   escape: per arm, how many of the continuations from the trapped state reach separated share < 0.05
#           within 6000 sweeps, the first such sweep, and the mean share over sweeps 3001-6000.
#   entry:  per arm, how many continuations from the pre-trap state (sweep 25) ever exceed 0.10,
#           and how many have mean share > 0.10 over sweeps 1001-2000.
using Statistics, Printf
rows = [split(l, ",") for f in filter(f -> occursin(r"^phase4g_trap_repeat\.shard\d+\.csv$", f), readdir("bench"))
        for l in Iterators.drop(eachline(joinpath("bench", f)), 1)]
arms = ["none", "outcome", "all"]
ks = sort(unique(parse.(Int, getindex.(rows, 3))))
tr(test, arm, k) = sort([(parse(Int, r[4]), parse(Float64, r[5])) for r in rows if r[1] == test && r[2] == arm && parse(Int, r[3]) == k])
println("## Escape: from the trapped state (sweep 300, separated share 0.26), $(length(ks)) continuations per arm\n")
println("| Arm | Escaped by 6000 | First sweep with share < 0.05 (per continuation) | Mean share, sweeps 3001–6000 (median) |")
println("|---|---|---|---|")
for arm in arms
    fs = [something(findfirst(x -> x[2] < 0.05, tr("escape", arm, k)), 0) for k in ks]
    sw = [f == 0 ? "—" : string(100f) for f in fs]
    late = [mean(x[2] for x in tr("escape", arm, k) if x[1] > 3000) for k in ks]
    @printf("| %s | %d / %d | %s | %.2f |\n", arm, count(>(0), fs), length(ks), join(sw, ", "), median(late))
end
println("\n## Entry: from the pre-trap state (sweep 25, share 0.003), $(length(ks)) continuations per arm\n")
println("| Arm | Ever share > 0.10 | Mean share > 0.10 over sweeps 1001–2000 | Mean share at sweeps 1001–2000 (per continuation) |")
println("|---|---|---|---|")
for arm in arms
    ever = [any(x -> x[2] > 0.10, tr("entry", arm, k)) for k in ks]
    late = [mean(x[2] for x in tr("entry", arm, k) if x[1] > 1000) for k in ks]
    @printf("| %s | %d / %d | %d / %d | %s |\n", arm, count(ever), length(ks), count(>(0.10), late), length(ks),
            join([@sprintf("%.2f", v) for v in late], ", "))
end
