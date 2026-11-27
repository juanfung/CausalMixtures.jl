# bench/phase6c_summary.jl -- summarize a Phase 6c run (bench/phase6c.jl output: <out>.csv and
# <out>.shard<i>.csv). Markdown tables per (r2, arm):
#   1. PATE / PATT / PATU: reps, coverage of the population truth with its binomial MC se, coverage of
#      the sample truth, mean width, bias and RMSE (population truth), median R-hat, share R-hat > 1.1;
#   2. SATT / SATU against the sample truth: coverage, width, bias, RMSE, share R-hat > 1.1;
#   3. posterior and partition: k, k (>= 5%), separated share, alpha, r, m and tau2 (hierarchical arms;
#      standardized scale), ARI of the point partition vs the true types, its clusters with >= 5% of
#      units, the share of treated / controls whose point cluster's majority type is their own, s / task;
#   4. co-clustering by true type: mean PSM within vs across true types, for treated-treated,
#      control-control and treated-control pairs;
#   5. counterfactual-donor purity by true type (treated units with control donors, controls with
#      treated donors), against the type's share among the donors (the purity of random donors);
#   6. SATT bias decomposition by true type (share of treated, mean imputed - true y0, contribution
#      -share x that; the contributions add up to the SATT bias) and the same for SATU (imputed y1);
#   7. paired comparisons on the common data, arm - H per (r2, rep): PATT bias, PATT coverage, PATT
#      width and SATT bias, mean difference with its paired se.
#   julia --project=. bench/phase6c_summary.jl bench/phase6c.csv
using Statistics, Printf

base = replace(ARGS[1], r"\.csv$" => "")
dir, bn = dirname(base), basename(base)
fre = Regex("^" * replace(bn, "." => "\\.") * raw"(\.shard\d+)?\.csv$")
rows = Dict{String,String}[]
for f in readdir(isempty(dir) ? "." : dir; join=true)
    occursin(fre, basename(f)) || continue
    lines = readlines(f)
    h = String.(split(lines[1], ","))
    for l in lines[2:end]
        isempty(l) && continue
        v = String.(split(l, ","))
        length(v) == length(h) && push!(rows, Dict(zip(h, v)))
    end
end
isempty(rows) && error("no rows for $base")
const ARMORDER = ["H", "N", "HW", "NW", "HD"]
r2s = sort(unique(r["r2"] for r in rows))
arms = [a for a in ARMORDER if any(r -> r["arm"] == a, rows)]
sub(r2, arm) = [r for r in rows if r["r2"] == r2 && r["arm"] == arm]
num(r, k) = parse(Float64, r[k])
vals(rs, k) = [num(r, k) for r in rs]
nm(x) = (y = filter(!isnan, x); isempty(y) ? NaN : mean(y))
fmt(x, d=3) = isnan(x) ? "—" : string(round(x; digits=d))
pm(x) = isnan(x) ? "—" : @sprintf("%+.3f", x)

println("# Phase 6c summary: $(bn)\n")
println("Mixture, diagnostic, n = $(rows[1]["n"]), iv = 1. Arms: H = hierarchical (C3, tier 1's :hier), N = non-hierarchical, ",
        "HW / NW = the same with coefficient priors 2x wider in sd; HD = H with only the selection-intercept prior widened (sd 0.5 -> 1). Common data and chain seeds across arms. ",
        "$(length(rows)) tasks.\n")

println("## 1. Population estimands\n")
println("| r2 | arm | estimand | reps | cover pop | cover sample | width | bias (pop) | RMSE | med R-hat | R-hat > 1.1 |")
println("|---|---|---|---|---|---|---|---|---|---|---|")
for r2 in r2s, arm in arms, est in ("pate", "patt", "patu")
    rs = sub(r2, arm); isempty(rs) && continue
    R = length(rs)
    cp = mean(vals(rs, "$(est)_cover_pop"))
    se = sqrt(max(cp * (1 - cp), 0.0225 * 0.975) / R)
    rh = vals(rs, "$(est)_rhat")
    b = vals(rs, "$(est)_bias_pop")
    @printf("| %s | %s | %s | %d | %.3f ± %.3f | %.3f | %.3f | %+.3f | %.3f | %.3f | %.2f |\n", r2, arm, uppercase(est), R,
            cp, se, mean(vals(rs, "$(est)_cover_sample")), mean(vals(rs, "$(est)_width")), mean(b), sqrt(mean(b .^ 2)),
            median(rh), mean(rh .> 1.1))
end

println("\n## 2. Sample estimands (against the sample truth)\n")
println("| r2 | arm | estimand | cover | width | bias | RMSE | R-hat > 1.1 |")
println("|---|---|---|---|---|---|---|---|")
for r2 in r2s, arm in arms, est in ("satt", "satu")
    rs = sub(r2, arm); isempty(rs) && continue
    b = vals(rs, "$(est)_bias_sample")
    @printf("| %s | %s | %s | %.3f | %.3f | %+.3f | %.3f | %.2f |\n", r2, arm, uppercase(est),
            mean(vals(rs, "$(est)_cover_sample")), mean(vals(rs, "$(est)_width")), mean(b), sqrt(mean(b .^ 2)),
            mean(vals(rs, "$(est)_rhat") .> 1.1))
end

println("\n## 3. Posterior and partition recovery\n")
println("V_m (hyperprior variance of m; tau2_l ~ IG(3, 2 V_m,l)) as read from DesignA, per arm: ",
        join(["$a = (" * join([fmt(mean(vals(rs, k)), 2) for k in ("Vm_d", "Vm_1", "Vm_0")], ", ") * ")"
              for a in arms for rs in [[r for r in rows if r["arm"] == a]]], "; "), ".\n")
println("| r2 | arm | k | k (≥5%) | sep | alpha | r1, r0 | m (d, 1, 0) | tau2 (d, 1, 0) | ARI | point k (≥5%) | own-type cluster: treated | controls | s / task |")
println("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r2 in r2s, arm in arms
    rs = sub(r2, arm); isempty(rs) && continue
    m3 = join([fmt(nm(vals(rs, k)), 2) for k in ("m_d", "m_1", "m_0")], ", ")
    t3 = join([fmt(nm(vals(rs, k)), 2) for k in ("tau2_d", "tau2_1", "tau2_0")], ", ")
    @printf("| %s | %s | %.2f | %.2f | %.3f | %.2f | %.3f, %.3f | %s | %s | %.3f | %.2f | %.3f | %.3f | %.0f |\n", r2, arm,
            mean(vals(rs, "k_mean")), mean(vals(rs, "k5_mean")), mean(vals(rs, "sep_share")), mean(vals(rs, "alpha_mean")),
            mean(vals(rs, "r1_post")), mean(vals(rs, "r0_post")), startswith(m3, "—") ? "—" : m3,
            startswith(t3, "—") ? "—" : t3, mean(vals(rs, "ari")), mean(vals(rs, "point_k5")),
            mean(vals(rs, "ptmatch_tr")), mean(vals(rs, "ptmatch_co")), mean(vals(rs, "secs")))
end

println("\n## 4. Co-clustering by true type (mean PSM over pairs)\n")
println("| r2 | arm | T–T same | T–T across | C–C same | C–C across | T–C same | T–C across |")
println("|---|---|---|---|---|---|---|---|")
for r2 in r2s, arm in arms
    rs = sub(r2, arm); isempty(rs) && continue
    @printf("| %s | %s | %s |\n", r2, arm, join([@sprintf("%.3f", mean(vals(rs, k))) for k in
            ("psm_same_tt", "psm_diff_tt", "psm_same_cc", "psm_diff_cc", "psm_same_tc", "psm_diff_tc")], " | "))
end

println("\n## 5. Counterfactual-donor purity by true type (H4)\n")
println("Treated unit i of type t: share of its PSM mass over controls that falls on type-t controls; controls likewise ",
        "over treated donors. In brackets: type t's share among the donors (random donors' purity).\n")
println("| r2 | arm | treated t1 | treated t2 | treated t3 | controls t1 | controls t2 | controls t3 |")
println("|---|---|---|---|---|---|---|---|")
for r2 in r2s, arm in arms
    rs = sub(r2, arm); isempty(rs) && continue
    c1 = [@sprintf("%.3f (%.2f)", nm(vals(rs, "pur_tr_t$t")), mean(vals(rs, "shco_t$t"))) for t in 1:3]
    c2 = [@sprintf("%.3f (%.2f)", nm(vals(rs, "pur_co_t$t")), mean(vals(rs, "shtr_t$t"))) for t in 1:3]
    @printf("| %s | %s | %s |\n", r2, arm, join(vcat(c1, c2), " | "))
end

println("\n## 6. SATT and SATU bias by true type\n")
println("SATT: share of the treated, mean (posterior mean imputed y0 − true y0) over the treated of type t, and ",
        "the contribution −share × that; the contributions add up to the SATT bias (max |identity error| shown).\n")
println("| r2 | arm | share t1, t2, t3 | imputed − true y0: t1 | t2 | t3 | contribution t1 | t2 | t3 | SATT bias | max abs err |")
println("|---|---|---|---|---|---|---|---|---|---|---|")
for r2 in r2s, arm in arms
    rs = sub(r2, arm); isempty(rs) && continue
    @printf("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %+.3f | %.0e |\n", r2, arm,
            join([@sprintf("%.2f", mean(vals(rs, "shtr_t$t"))) for t in 1:3], ", "),
            [pm(nm(vals(rs, "dy0_tr_t$t"))) for t in 1:3]..., [pm(mean(vals(rs, "contr_satt_t$t"))) for t in 1:3]...,
            mean(vals(rs, "satt_bias_sample")), maximum(abs.(vals(rs, "satt_ident"))))
end
println("\nSATU: share of the controls, mean (imputed − true y1) over the controls of type t, contribution +share × that.\n")
println("| r2 | arm | share t1, t2, t3 | imputed − true y1: t1 | t2 | t3 | contribution t1 | t2 | t3 | SATU bias | max abs err |")
println("|---|---|---|---|---|---|---|---|---|---|---|")
for r2 in r2s, arm in arms
    rs = sub(r2, arm); isempty(rs) && continue
    @printf("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %+.3f | %.0e |\n", r2, arm,
            join([@sprintf("%.2f", mean(vals(rs, "shco_t$t"))) for t in 1:3], ", "),
            [pm(nm(vals(rs, "dy1_co_t$t"))) for t in 1:3]..., [pm(mean(vals(rs, "contr_satu_t$t"))) for t in 1:3]...,
            mean(vals(rs, "satu_bias_sample")), maximum(abs.(vals(rs, "satu_ident"))))
end

println("\n## 7. Paired comparisons with H (same data and chain seeds)\n")
println("Mean of (arm − H) over the (r2, rep) pairs present in both, ± its paired se (sd of the differences / √pairs).\n")
println("| r2 | arm − H | pairs | PATT bias | PATT coverage | PATT width | SATT bias |")
println("|---|---|---|---|---|---|---|")
for r2 in r2s, arm in arms
    arm == "H" && continue
    h = Dict(r["rep"] => r for r in sub(r2, "H"))
    a = Dict(r["rep"] => r for r in sub(r2, arm))
    reps_ = sort([k for k in keys(a) if haskey(h, k)]; by=x -> parse(Int, x))
    isempty(reps_) && continue
    P = length(reps_)
    cell(k) = (dd = [num(a[q], k) - num(h[q], k) for q in reps_];
               P > 1 ? @sprintf("%+.3f ± %.3f", mean(dd), std(dd) / sqrt(P)) : @sprintf("%+.3f", mean(dd)))
    @printf("| %s | %s − H | %d | %s | %s | %s | %s |\n", r2, arm, P, cell("patt_bias_pop"), cell("patt_cover_pop"),
            cell("patt_width"), cell("satt_bias_sample"))
end
