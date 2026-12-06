# bench/phase6c.jl -- Phase 6c: why does the mixture PATT under-cover at n = 500? (docs/briefs/phase6c_brief.md)
#
# Common random numbers: per (r2, rep) the data are simulated ONCE, from a seed that depends on
# (scenario, n, r2, diagnostic, rep, seed0) but not on the arm, and every arm is fitted to the same
# data with the same chain seeds (seed + 1000 ch, as bench/coverage.jl). One task = (r2, rep, arm).
# Cell: simulate_selection(500; scenario = :mixture, diagnostic = true, iv = 1), r2 in {0.5, 0.95}.
# Arms (all model = "marginal", slopes = :common, sigma_scale = :hier, set explicitly):
#   H  = hierarchical = true, C3 priors (setup_default_priors(raw)): tier 1's :hier cell;
#   N  = hierarchical = false, C3 priors;
#   HW = hierarchical = true, coefficient priors 2x wider in sd:
#        setup_default_priors(raw; sd_intercept = 2, sd_intercept_d = 1, sd_probit = 1, sd_outcome = 2);
#   NW = hierarchical = false, the same widened priors;
#   HD = hierarchical = true, only the selection-intercept prior widened (sd_intercept_d = 1; the
#        outcome intercepts and all slopes keep C3): isolates the cluster propensities (coordinator, after
#        the pilot: HW helped at r2 = 0.5 but made r2 = 0.95 unmixable).
# Run settings as tier 1: 4 chains x M = 6000, thin = M / draws (2000 saved draws per chain), first 25%
# of each chain discarded, effects(...; n_g0 = 5); plus latent_thin = M / ldraws (200 saved latent
# data / label draws per chain; the same 25% discarded).
#
# Output: ONE wide CSV row per task (written in one println, so a stopped run never leaves half a
# task). Resumable: tasks already in <out>.csv or <out>.shard<i>.csv (exactly those names, so a
# pilot file such as bench/phase6c_pilot*.csv never counts as done for bench/phase6c.csv) are skipped.
# Columns (y-scale quantities on the original log-price scale; m, tau2 on the sampler's standardized scale):
#   id:          scenario,n,r2,iv,arm,diagnostic,rep,seed,secs, hierarchical,widened, Vm_d,Vm_1,Vm_0 (the
#                hyperprior variance V_m of m, read from DesignA; tau2_l ~ IG(3, 2 V_m,l)), first_stage_F,
#                n_tr,n_co
#   pate_*, patt_*, patu_*: mean,lo,hi,width,pop,sample,cover_pop,cover_sample,bias_pop,bias_sample,rhat,ess
#   satt_*, satu_*: mean,lo,hi,width,sample,cover_sample,bias_sample,rhat,ess (against the sample truth)
#   k_mean,k5_mean,sep_share,alpha_mean, r1_post,r0_post, m_d,m_1,m_0,tau2_d,tau2_1,tau2_0 (NaN when not
#                hierarchical): posterior means over the 4 chains after burn-in
#   partition (labels POOLED over the 4 chains after burn-in, 4 x 150 draws; PSM = share of pooled draws
#   with c_i = c_j, equal to the average of the per-chain partition_summary PSMs, which is asserted; point
#   partition = the pooled draw minimizing the Binder loss against the pooled PSM, as partition_summary):
#                ari (adjusted Rand index of the point partition vs the true types), point_k, point_k5
#                (clusters with >= 5% of units), binder, ptmatch_tr, ptmatch_co (share of treated /
#                control units whose point cluster's majority true type, over all its units, is their
#                own type), ctab_tr, ctab_co (the point partition's contingency table vs true type,
#                clusters in decreasing size, "n_t1/n_t2/n_t3" per cluster separated by ";", treated and
#                controls separately, same cluster order)
#   co-clustering by true type (mean PSM over pairs i < j): psm_same_tt,psm_diff_tt,psm_same_cc,
#                psm_diff_cc,psm_same_tc,psm_diff_tc (tt = both treated, cc = both controls, tc = mixed)
#   donor purity (H4): pur_tr_t{1,2,3} = mean over treated units i of true type t of
#                sum_{j control, type t} PSM_ij / sum_{j control} PSM_ij; pur_co_t{1,2,3} the same for
#                controls with treated donors; shco_t{1,2,3}, shtr_t{1,2,3}: the type shares among
#                controls / treated (the purity of randomly drawn donors)
#   SATT decomposition: dy0_tr_t{1,2,3} = mean over treated units of type t of (posterior mean imputed y0
#                - true y0), contr_satt_t{t} = -share_t * dy0_tr_t (they add up to satt_mean - sample ATT;
#                satt_ident = the difference, asserted < 1e-6); and for SATU dy1_co_t{t} (imputed y1 - true
#                y1 over controls of type t), contr_satu_t{t} = +share_t * dy1_co_t, satu_ident
#
#   julia --project=. -t 1 bench/phase6c.jl key=value ...
# keys: r2=0.5,0.95  arms=H,N,HW,NW  reps=50  n=500  chains=4  M=6000  draws=2000  ldraws=200  n_g0=5
#       out=bench/phase6c.csv  seed=20261127  shard=1/1
using CausalMixtures, Random, Statistics, Printf, LinearAlgebra
const CM = CausalMixtures

const ARGD = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
lst(k, d) = split(get(ARGD, k, d), ",")
const R2S = parse.(Float64, lst("r2", "0.5,0.95"))
const ARMS = String.(lst("arms", "H,N,HW,NW"))
const REPS = parse(Int, get(ARGD, "reps", "50"))
const N = parse(Int, get(ARGD, "n", "500"))
const CHAINS = parse(Int, get(ARGD, "chains", "4"))
const M = parse(Int, get(ARGD, "M", "6000"))
const NDRAWS = parse(Int, get(ARGD, "draws", "2000"))
const LDRAWS = parse(Int, get(ARGD, "ldraws", "200"))
const N_G0 = parse(Int, get(ARGD, "n_g0", "5"))
const SEED0 = parse(Int, get(ARGD, "seed", "20261127"))
const SC, IV, DIAG = :mixture, 1.0, true
shard, nshard = parse.(Int, split(get(ARGD, "shard", "1/1"), "/"))
outfile = get(ARGD, "out", "bench/phase6c.csv")
const BASE = replace(outfile, r"\.csv$" => "")
nshard > 1 && (outfile = "$(BASE).shard$(shard).csv")
all(a -> a in ("H", "N", "HW", "NW", "HD"), ARMS) || error("arms must be among H, N, HW, NW, HD")

const ESTP = ("pate", "patt", "patu")
const ESTS = ("satt", "satu")
const T3 = 1:3
const HEADER = join(vcat(
    ["scenario", "n", "r2", "iv", "arm", "diagnostic", "rep", "seed", "secs", "hierarchical", "widened",
     "Vm_d", "Vm_1", "Vm_0", "first_stage_F", "n_tr", "n_co"],
    ["$(e)_$(f)" for e in ESTP for f in ("mean", "lo", "hi", "width", "pop", "sample", "cover_pop", "cover_sample",
                                         "bias_pop", "bias_sample", "rhat", "ess")],
    ["$(e)_$(f)" for e in ESTS for f in ("mean", "lo", "hi", "width", "sample", "cover_sample", "bias_sample", "rhat", "ess")],
    ["k_mean", "k5_mean", "sep_share", "alpha_mean", "r1_post", "r0_post", "m_d", "m_1", "m_0", "tau2_d", "tau2_1", "tau2_0"],
    ["ari", "point_k", "point_k5", "binder", "ptmatch_tr", "ptmatch_co", "ctab_tr", "ctab_co"],
    ["psm_same_tt", "psm_diff_tt", "psm_same_cc", "psm_diff_cc", "psm_same_tc", "psm_diff_tc"],
    ["pur_tr_t$t" for t in T3], ["pur_co_t$t" for t in T3], ["shtr_t$t" for t in T3], ["shco_t$t" for t in T3],
    ["dy0_tr_t$t" for t in T3], ["contr_satt_t$t" for t in T3], ["satt_ident"],
    ["dy1_co_t$t" for t in T3], ["contr_satu_t$t" for t in T3], ["satu_ident"]), ",")

## the data seed: (scenario, n, r2, diagnostic, rep, seed0), NOT the arm (string key: hashes are stable)
dataseed(r2, rep) = Int(hash(("$SC|$N|$r2|$DIAG", rep, SEED0)) % typemax(Int32))
taskkey(r2, rep, arm) = "$r2|$rep|$arm"

## finished tasks: <base>.csv and <base>.shard<i>.csv only
done = Set{String}()
dir, bn = dirname(BASE), basename(BASE)
fre = Regex("^" * replace(bn, "." => "\\.") * raw"(\.shard\d+)?\.csv$")
for f in readdir(isempty(dir) ? "." : dir; join=true)
    occursin(fre, basename(f)) || continue
    for line in Iterators.drop(eachline(f), 1)
        fl = split(line, ",")
        length(fl) < 8 && continue
        push!(done, taskkey(parse(Float64, fl[3]), parse(Int, fl[7]), fl[5]))
    end
end
isfile(outfile) || open(io -> println(io, HEADER), outfile, "w")
alltasks = [(r2, rep, arm) for r2 in R2S for rep in 1:REPS for arm in ARMS]
tasks = [t for (k, t) in enumerate(alltasks) if (k - 1) % nshard == shard - 1 && !(taskkey(t...) in done)]
println("phase6c: $(length(alltasks)) tasks, $(length(tasks)) to run in shard $shard/$nshard -> $outfile (seed0 = $SEED0)")
flush(stdout)

## adjusted Rand index
function ari(a::AbstractVector{<:Integer}, b::AbstractVector{<:Integer})
    n = length(a)
    tab = Dict{Tuple{Int,Int},Int}()
    for i in 1:n
        tab[(a[i], b[i])] = get(tab, (a[i], b[i]), 0) + 1
    end
    c2(x) = x * (x - 1) / 2
    sij = sum(c2, values(tab))
    sa = sum(c2(count(==(u), a)) for u in unique(a))
    sb = sum(c2(count(==(u), b)) for u in unique(b))
    ex = sa * sb / c2(n)
    mx = (sa + sb) / 2
    return mx == ex ? NaN : (sij - ex) / (mx - ex)
end

## pooled PSM and Binder point partition (as partition_summary, over the pooled label draws)
function pooled_partition(labs::Vector{Vector{Int}}; max_candidates::Integer=500)
    n = length(labs[1])
    psm = zeros(n, n)
    for c in labs
        @inbounds for j in 1:n, i in 1:j
            psm[i, j] += c[i] == c[j]
        end
    end
    psm ./= length(labs)
    @inbounds for j in 1:n, i in (j + 1):n
        psm[i, j] = psm[j, i]
    end
    cand = unique(round.(Int, range(1, length(labs), length=min(max_candidates, length(labs)))))
    best, bestloss = 0, Inf
    for s in cand
        c = labs[s]
        loss = 0.0
        @inbounds for j in 2:n, i in 1:(j - 1)
            loss += abs((c[i] == c[j]) - psm[i, j])
        end
        loss < bestloss && ((best, bestloss) = (s, loss))
    end
    map_ = Dict{Int,Int}()
    point = [get!(map_, l, length(map_) + 1) for l in labs[best]]
    return psm, point, bestloss
end

f6(x) = @sprintf("%.6f", x)
f4(x) = @sprintf("%.4f", x)
nanmean(x) = (y = filter(!isnan, collect(x)); isempty(y) ? NaN : mean(y))

function run_task(r2, rep, arm)
    seed = dataseed(r2, rep)
    hier = arm in ("H", "HW", "HD")
    wide = arm in ("HW", "NW")
    local s, e, cols, csatt, satt_ident
    t = @elapsed begin
        s = simulate_selection(N; scenario=SC, r2=r2, iv=IV, diagnostic=DIAG, rng=Xoshiro(seed))
        raw = CM.RawData(s.formulas.formula_y, s.formulas.formula_d, s.df)
        pri = wide ? setup_default_priors(raw; sd_intercept=2.0, sd_intercept_d=1.0, sd_probit=1.0, sd_outcome=2.0) :
              arm == "HD" ? setup_default_priors(raw; sd_intercept_d=1.0) : setup_default_priors(raw)
        p = CM.InputParams(M=M, thin=max(1, M ÷ NDRAWS), latent_thin=max(1, M ÷ LDRAWS), scale_data=(true, true),
                           verbose=false, model="marginal", slopes=:common, hierarchical=hier, sigma_scale=:hier,
                           collapsed_move=:none, burnin_hold=0)   # pinned: the recorded runs predate the Phase 6e default :all and the stage-6 hold
        d = s.df.D_obs
        tr, co = findall(==(1), d), findall(==(0), d)
        types = s.types
        effs = CM.Effects[]
        ks, k5s, seps, alphas = Float64[], Float64[], Float64[], Float64[]
        rpost, hpost = Vector{Float64}[], Vector{Float64}[]
        labs = Vector{Int}[]
        y0sum, y1sum, nlat = zeros(N), zeros(N), 0
        psm_chain = zeros(N, N)
        my = sy = NaN
        Vm = fill(NaN, 3)
        for ch in 1:CHAINS
            crng = Xoshiro(seed + 1000ch)
            _, input, out = CM.dpm!(CM.dpm_init(raw, pri, p; rng=crng)...; rng=crng)
            ch == 1 && (Vm = copy(CM.DesignA(input).Vm))
            my, sy = input.data.y.m[1], input.data.y.s[1]
            b = length(out.out_dp) ÷ 4
            push!(effs, CM.effects(out, input; rng=crng, burn=b, n_g0=N_G0))
            post = (b + 1):length(out.out_dp)
            append!(ks, [count(>(0), out.out_dp[i].njs) for i in post])
            append!(k5s, [count(>=(0.05N), out.out_dp[i].njs) for i in post])
            append!(seps, out.out_sep[post])
            append!(alphas, [out.out_dp[i].alpha for i in post])
            append!(rpost, out.out_r[post])
            hier && append!(hpost, out.out_hyper[post])
            lb = b * out.thin ÷ out.latent_thin                      # the same share as effects()
            for i in (lb + 1):length(out.out_data)
                z = out.out_data[i]
                y0sum .+= z.y0
                y1sum .+= z.y1
                nlat += 1
                push!(labs, copy(out.out_labels[i]))
            end
            psm_chain .+= CM.partition_summary(out; burn=lb).psm
        end
        e = CM.effects_summary(effs)
        psm, point, binder = pooled_partition(labs)
        ## pooled PSM = mean of the per-chain PSMs (equal draws per chain)
        maximum(abs, psm .- psm_chain ./ CHAINS) < 1e-10 || error("pooled PSM differs from the per-chain average")

        ## partition recovery
        K = maximum(point)
        sizes = [count(==(c), point) for c in 1:K]
        ord = sortperm(sizes; rev=true)
        tabtr = [count(i -> point[i] == c && types[i] == ty, tr) for c in 1:K, ty in T3]
        tabco = [count(i -> point[i] == c && types[i] == ty, co) for c in 1:K, ty in T3]
        maj = [argmax(tabtr[c, :] .+ tabco[c, :]) for c in 1:K]
        ctab(tab) = join([join(tab[c, :], "/") for c in ord], ";")

        ## co-clustering by true type
        acc = zeros(6); cnt = zeros(Int, 6)               # (same, diff) x (tt, cc, tc)
        @inbounds for j in 2:N, i in 1:(j - 1)
            kind = d[i] == 1 && d[j] == 1 ? 0 : (d[i] == 0 && d[j] == 0 ? 2 : 4)
            slot = kind + (types[i] == types[j] ? 1 : 2)
            acc[slot] += psm[i, j]; cnt[slot] += 1
        end
        coc = acc ./ cnt

        ## donor purity
        function purity(units, donors)
            out_ = fill(NaN, 3)
            for ty in T3
                v = Float64[]
                for i in units
                    types[i] == ty || continue
                    den = sum(psm[i, j] for j in donors)
                    den > 0 && push!(v, sum(psm[i, j] for j in donors if types[j] == ty) / den)
                end
                out_[ty] = isempty(v) ? NaN : mean(v)
            end
            return out_
        end
        pur_tr, pur_co = purity(tr, co), purity(co, tr)
        shtr = [count(i -> types[i] == ty, tr) / length(tr) for ty in T3]
        shco = [count(i -> types[i] == ty, co) / length(co) for ty in T3]

        ## SATT / SATU decomposition by true type, on the original y scale (y = my + sy * z)
        y0imp = my .+ sy .* (y0sum ./ nlat)
        y1imp = my .+ sy .* (y1sum ./ nlat)
        dy0 = y0imp .- s.potential.y0
        dy1 = y1imp .- s.potential.y1
        dy0t = [nanmean(dy0[i] for i in tr if types[i] == ty) for ty in T3]
        dy1t = [nanmean(dy1[i] for i in co if types[i] == ty) for ty in T3]
        csatt = [shtr[ty] == 0 ? 0.0 : -shtr[ty] * dy0t[ty] for ty in T3]
        csatu = [shco[ty] == 0 ? 0.0 : shco[ty] * dy1t[ty] for ty in T3]
        satt_ident = (e.satt.mean - s.truth.sample.att) - sum(csatt)
        satu_ident = (e.satu.mean - s.truth.sample.atu) - sum(csatu)
        (abs(satt_ident) < 1e-6 && abs(satu_ident) < 1e-6) ||
            error("SATT/SATU decomposition does not add up: $satt_ident, $satu_ident")

        cols = Any[string(SC), N, r2, IV, arm, DIAG, rep, seed, NaN, hier, wide, f4.(Vm)...,
                   @sprintf("%.1f", s.info.first_stage_F), length(tr), length(co)]
        for (est, ptruth, struth) in (("pate", s.truth.population.pate, s.truth.sample.ate),
                                      ("patt", s.truth.population.patt, s.truth.sample.att),
                                      ("patu", s.truth.population.patu, s.truth.sample.atu))
            v = getfield(e, Symbol(est))
            lo, hi = v.q[1], v.q[3]
            append!(cols, [f6(v.mean), f6(lo), f6(hi), f6(hi - lo), f6(ptruth), f6(struth), Int(lo < ptruth < hi),
                           Int(lo < struth < hi), f6(v.mean - ptruth), f6(v.mean - struth), f4(v.rhat),
                           @sprintf("%.1f", v.ess_bulk)])
        end
        for (est, struth) in (("satt", s.truth.sample.att), ("satu", s.truth.sample.atu))
            v = getfield(e, Symbol(est))
            lo, hi = v.q[1], v.q[3]
            append!(cols, [f6(v.mean), f6(lo), f6(hi), f6(hi - lo), f6(struth), Int(lo < struth < hi),
                           f6(v.mean - struth), f4(v.rhat), @sprintf("%.1f", v.ess_bulk)])
        end
        hm = hier ? mean(hpost) : fill(NaN, 6)
        append!(cols, [@sprintf("%.3f", mean(ks)), @sprintf("%.3f", mean(k5s)), f4(mean(seps)), f4(mean(alphas)),
                       f4(mean(x[1] for x in rpost)), f4(mean(x[2] for x in rpost)), f4.(hm)...])
        append!(cols, [f4(ari(point, types)), K, count(>=(0.05N), sizes), @sprintf("%.1f", binder),
                       f4(mean(maj[point[i]] == types[i] for i in tr)), f4(mean(maj[point[i]] == types[i] for i in co)),
                       ctab(tabtr), ctab(tabco)])
        append!(cols, f4.(coc))
        append!(cols, vcat(f4.(pur_tr), f4.(pur_co), f4.(shtr), f4.(shco)))
        append!(cols, vcat(f6.(dy0t), f6.(csatt), @sprintf("%.2e", satt_ident)))
        append!(cols, vcat(f6.(dy1t), f6.(csatu), @sprintf("%.2e", satu_ident)))
    end
    cols[9] = @sprintf("%.1f", t)
    length(cols) == length(split(HEADER, ",")) || error("row has $(length(cols)) fields, header $(length(split(HEADER, ",")))")
    open(outfile, "a") do io
        println(io, join(string.(cols), ","))
    end
    @printf("done r2 = %s rep %d arm %s (%.0f s): PATT %.3f (pop %.3f), SATT bias %+.4f = %s (by type), ident %.1e\n",
            r2, rep, arm, t, e.patt.mean, s.truth.population.patt, e.satt.mean - s.truth.sample.att,
            join([@sprintf("%+.4f", x) for x in csatt], " + "), satt_ident)
    flush(stdout)
end

for (r2, rep, arm) in tasks
    try
        run_task(r2, rep, arm)
    catch err
        println("FAILED r2 = $r2 rep $rep arm $arm: ", sprint(showerror, err))
        flush(stdout)
    end
end
println("phase6c: finished")
