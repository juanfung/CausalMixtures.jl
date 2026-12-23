# bench/coverage.jl -- Phase 6 coverage harness. Per replication: simulate_selection -> fit
# marginal :common (C3 or r = :auto priors) -> effects() -> record, for PATE, PATT and PATU, the
# 95% interval's coverage of the population and the sample truth, its width, the bias, R-hat,
# bulk ESS, the separated-units share, mean k and the runtime. Results are appended to a CSV as
# each replication finishes, so a run can be stopped and resumed (finished (cell, rep) pairs are
# skipped). Replications run in parallel over Julia threads, or (better: the samplers allocate
# heavily and threads contend for the garbage collector) over K single-threaded processes with
# shard=i/K, each taking every K-th task and writing <out>.shard<i>.csv; every shard skips the
# pairs already in any file that starts with <out>'s base name.
#
#   julia --project=. -t 8 bench/coverage.jl key=value ...
# keys (comma-separated lists make a grid of cells):
#   scenario=gaussian,mixture  n=1000  r2=0.5,0.95  iv=0.3,1  prior=C3,auto,hier  diagnostic=false
#   (prior: C3 = fixed C3 Sigma scale; auto = setup_default_priors(raw; r = :auto); hier = C3 with
#   the Sigma scale learned, sigma_scale = :hier, Phase 6a')
#   reps=10  chains=4  M=3000  out=bench/coverage.csv  seed=20261126  shard=1/1
#   n_g0=20 (G0 draws per saved draw in effects(); 5 cuts the effects time about 3x)
#   draws=2000 (saved draws per chain: thin = max(1, M / draws))
#   move=none (collapsed_move: none, outcome or all; pinned to none by default, so the recorded
#   tiers reproduce after the Phase 6e marginal default :all. With a move, the burn-in is raised to
#   at least cld(collapsed_adapt, thin) saved draws, collapsed_adapt = 1000, the adaptive sweeps.
#   One file set holds one move, and files without the column are move none: a run with another
#   move stops with an error.)
#   hold=0 (burnin_hold: 0 or auto; pinned to 0 by default, so the recorded tiers reproduce after
#   the Phase 7 stage 6 default :auto. Like move: one file set holds one hold, files without the
#   column are hold 0, a mismatch stops with an error. The burn-in rule is unchanged; it is asserted
#   to cover the hold's sweeps, hold_sweeps(p) = 500 under auto.)
#   defaults=false (true: the fit a user gets from the README, InputParams(M = M, thin = thin,
#   verbose = false) in keyword form, everything else default; needs prior=hier move=all hold=auto
#   on the command line, else an error, so the CSV columns describe what ran)
#   targets=conditional (both: also the population target of effects(), from the same fits and the
#   same pass over the draws. Each row then gets the columns seed0,pop_mean,pop_lo,pop_hi,pop_rhat,
#   pop_ess at the end; the other columns stay as they are. One file set holds one targets value and,
#   under both, one seed0: a run with another value stops with an error.)
#   offset=0 (shift of the shard round robin: task k goes to shard ((k - 1 + offset) mod K) + 1.
#   A run script that calls this harness several times on the same K processes passes the number
#   of tasks of the earlier calls, so the tasks of all calls are dealt out as one list. It does not
#   change seeds or results.)
# Cells are keyed by cellkey (scenario|n|r2|iv|prior|diagnostic) and the seed formula
# below; neither depends on move, hold, M, thin, defaults, targets or offset (tier 1b reuses tier 1's seeds).
# Each replication's data and chains are seeded from hash((cell, rep, seed)), so results do not
# depend on the thread schedule.
# Columns after r0_data (Phase 6e on): move, hold, M, thin, then per chain (";"-joined, chain 1
# first): chain_means and chain_sds (that row's estimand's posterior mean and sd in each chain) and
# chain_sep (each chain's post-burn-in mean separated share). An existing out file must have this
# exact header (older files are never appended to: write to a new out=); files of the set without
# the M and thin columns are not checked for them.
using CausalMixtures, Random, Statistics, Printf
const CM = CausalMixtures

const ARGD = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
lst(k, d) = split(get(ARGD, k, d), ",")
scenarios = Symbol.(lst("scenario", "gaussian,mixture"))
ns = parse.(Int, lst("n", "1000"))
r2s = parse.(Float64, lst("r2", "0.5,0.95"))
ivs = parse.(Float64, lst("iv", "0.3,1"))
priors = String.(lst("prior", "C3,auto"))
diagnostic = parse(Bool, get(ARGD, "diagnostic", "false"))
reps = parse(Int, get(ARGD, "reps", "10"))
chains = parse(Int, get(ARGD, "chains", "4"))
M = parse(Int, get(ARGD, "M", "3000"))
outfile = get(ARGD, "out", "bench/coverage.csv")
seed0 = parse(Int, get(ARGD, "seed", "20261126"))
shard, nshard = parse.(Int, split(get(ARGD, "shard", "1/1"), "/"))
offset = parse(Int, get(ARGD, "offset", "0"))
n_g0 = parse(Int, get(ARGD, "n_g0", "20"))
ndraws = parse(Int, get(ARGD, "draws", "2000"))
thin = max(1, M ÷ ndraws)
move = Symbol(get(ARGD, "move", "none"))
move in (:none, :outcome, :all) || error("move must be none, outcome or all, got $move")
hold = get(ARGD, "hold", "0")
hold in ("0", "auto") || error("hold must be 0 or auto, got $hold")
defaults = parse(Bool, get(ARGD, "defaults", "false"))
defaults && !(priors == ["hier"] && move == :all && hold == "auto") &&
    error("defaults=true needs prior=hier move=all hold=auto on the command line (got prior=$(join(priors, ",")) move=$move hold=$hold)")
targets = get(ARGD, "targets", "conditional")
targets in ("conditional", "both") || error("targets must be conditional or both, got $targets")
const CADAPT = 1000   # collapsed_adapt (the InputParams default)

## the run's InputParams for prior pr. defaults=true: the README's call, checked against the
## command line (so the prior, move and hold columns describe the fit)
function mkparams(pr)
    if defaults
        p = CM.InputParams(M=M, thin=thin, verbose=false)
        (p.model == "marginal" && p.scale_data == (true, true) && p.sigma_scale == :hier && p.collapsed_move == :all &&
         p.collapsed_adapt == CADAPT && p.burnin_hold === :auto) ||
            error("defaults=true: InputParams defaults are not prior=hier move=all hold=auto collapsed_adapt=$CADAPT: $p")
        return p
    end
    return CM.InputParams(M=M, thin=thin, scale_data=(true, true), verbose=false, model="marginal",
                          sigma_scale = pr == "hier" ? :hier : :fixed,
                          collapsed_move=move, collapsed_adapt=CADAPT, burnin_hold = hold == "auto" ? :auto : 0)
end
## the burn-in in saved draws (unchanged rule): 25% of the saved draws, raised with a move to cover
## its adaptive sweeps; it must also cover the hold's sweeps (first kept draw after sweep H)
burnin(nsaved, t) = move == :none ? nsaved ÷ 4 : max(nsaved ÷ 4, cld(CADAPT, t))
let p = mkparams(priors[1]), nsaved = M ÷ thin, b = burnin(nsaved, thin)
    b < nsaved || error("M = $M leaves no saved draws after a burn-in of $b saved draws")
    b * thin >= CM.hold_sweeps(p) ||
        error("the burn-in, $b saved draws x thin $thin, does not cover the hold's $(CM.hold_sweeps(p)) sweeps")
end
base = replace(outfile, r"\.csv$" => "")
nshard > 1 && (outfile = "$(base).shard$(shard).csv")

const BASE_HEADER = "scenario,n,r2,iv,prior,diagnostic,rep,seed,estimand,mean,lo,hi,width,pop_truth,sample_truth," *
               "cover_pop,cover_sample,bias_pop,bias_sample,rhat,ess_bulk,sep_share,k_mean,r1,r0,first_stage_F,secs," *
               "k5_mean,r1_post,r0_post,r1_data,r0_data,move,hold,M,thin,chain_means,chain_sds,chain_sep"
const HEADER = BASE_HEADER * (targets == "both" ? ",seed0,pop_mean,pop_lo,pop_hi,pop_rhat,pop_ess" : "")

cells = [(sc, n, r2, iv, pr) for sc in scenarios for n in ns for r2 in r2s for iv in ivs for pr in priors]
cellkey(c) = join(string.(c), "|") * "|$diagnostic"

## repair this process's own out file after a hard kill (it is the only writer of it: one shard, one
## file): a last line without "\n" is partial and is dropped, and so are lines whose field count is not
## the header's and the lines of any (cell, rep) left without all three estimand rows (rerun below).
## A header cut short (killed while writing it) is rewritten; the complete header of a
## targets=conditional file is not taken for a cut-short one under targets=both.
pairkey(fl) = (join(fl[1:6], "|"), fl[7])
if isfile(outfile) && filesize(outfile) > 0
    ls = readlines(outfile)
    partial = open(io -> (seekend(io); skip(io, -1); read(io, UInt8)), outfile) != UInt8('\n')
    if ls[1] != HEADER && startswith(HEADER, ls[1]) && length(ls) == 1 && (partial || ls[1] != BASE_HEADER)
        open(io -> println(io, HEADER), outfile, "w")
        println("repaired $outfile: header written in full")
    elseif ls[1] == HEADER
        body = partial ? ls[2:(end - 1)] : ls[2:end]
        nh = length(split(HEADER, ","))
        keep = [l for l in body if length(split(l, ",")) == nh]
        cnt = Dict{Tuple{String,String},Int}()
        foreach(l -> (k = pairkey(split(l, ",")); cnt[k] = get(cnt, k, 0) + 1), keep)
        keep = [l for l in keep if cnt[pairkey(split(l, ","))] == 3]
        if length(keep) < length(ls) - 1
            open(io -> foreach(l -> println(io, l), [HEADER; keep]), outfile, "w")
            println("repaired $outfile: dropped $(length(ls) - 1 - length(keep)) partial or incomplete lines",
                    partial ? " (the last line had no newline)" : "")
        end
    end   # another header: the check below stops with an error
end

## finished (cell, rep) pairs from every file of this run (the base file and its shards): pairs with
## all three estimand rows. A file set holds one move, one hold, one M and one thin: rows of a file
## whose header has no `move` column (before Phase 6e) are move none, rows without `hold` are hold 0,
## files without `M` and `thin` (tier-1 era) are not checked for them. It also holds one targets value
## (both when the header has `pop_mean`) and, where the `seed0` column exists, one seed0. A run with
## another value is an error, and so is an append to an out file with another header. Lines whose field count is not their
## file header's (partial lines) are skipped.
done = Set{Tuple{String,Int}}()
nrows = Dict{Tuple{String,Int},Int}()
dir, bn = dirname(base), basename(base)
for f in readdir(isempty(dir) ? "." : dir; join=true)
    (startswith(basename(f), bn) && endswith(f, ".csv")) || continue
    ls = readlines(f)
    isempty(ls) && continue
    h = split(ls[1], ",")
    f == outfile && ls[1] != HEADER &&
        error("$f has another header (written by an older bench/coverage.jl or with another targets=): write this run to a new out=")
    mi, hi, Mi, ti, si = (findfirst(==(nm), h) for nm in ("move", "hold", "M", "thin", "seed0"))
    tg = "pop_mean" in h ? "both" : "conditional"
    for line in ls[2:end]
        fl = split(line, ",")
        length(fl) == length(h) || continue
        mv = mi === nothing ? "none" : fl[mi]
        mv == string(move) || error("$f holds move=$mv rows, this run is move=$move: use another out=")
        hd = hi === nothing ? "0" : fl[hi]
        hd == hold || error("$f holds hold=$hd rows, this run is hold=$hold: use another out=")
        Mi === nothing || fl[Mi] == string(M) || error("$f holds M=$(fl[Mi]) rows, this run is M=$M: use another out=")
        ti === nothing || fl[ti] == string(thin) || error("$f holds thin=$(fl[ti]) rows, this run is thin=$thin: use another out=")
        tg == targets || error("$f holds targets=$tg rows, this run is targets=$targets: use another out=")
        si === nothing || fl[si] == string(seed0) || error("$f holds seed0=$(fl[si]) rows, this run is seed=$seed0: use another out=")
        k = (join(fl[1:6], "|"), parse(Int, fl[7]))
        nrows[k] = get(nrows, k, 0) + 1
        nrows[k] >= 3 && push!(done, k)
    end
end
isfile(outfile) || open(io -> println(io, HEADER), outfile, "w")
alltasks = [(c, r) for c in cells for r in 1:reps]
tasks = [t for (k, t) in enumerate(alltasks) if (k - 1 + offset) % nshard == shard - 1 && !((cellkey(t[1]), t[2]) in done)]
println("coverage: $(length(cells)) cells x $reps reps; $(length(tasks)) to run on $(Threads.nthreads()) threads -> $outfile ",
        "(M = $M, thin = $thin, move = $move, hold = $hold, defaults = $defaults, targets = $targets)")
flush(stdout)

## fill the simulator's caches (population truth per DGP) before threading
for (sc, n, r2, iv, pr) in cells
    simulate_selection(10 * 7 * 20; scenario=sc, r2=r2, iv=iv, diagnostic=diagnostic, rng=Xoshiro(1))
end

f6(x) = @sprintf("%.6f", x)
f4(x) = @sprintf("%.4f", x)
jn(v, f) = join([f(x) for x in v], ";")

const LOCK = ReentrantLock()
function run_rep(c, rep)
    sc, n, r2, iv, pr = c
    seed = Int(hash((cellkey(c), rep, seed0)) % typemax(Int32))
    t = @elapsed begin
        rng = Xoshiro(seed)
        s = simulate_selection(n; scenario=sc, r2=r2, iv=iv, diagnostic=diagnostic, rng=rng)
        raw = CM.RawData(s.formulas.formula_y, s.formulas.formula_d, s.df)
        priors_ = pr == "auto" ? setup_default_priors(raw; r=:auto) : setup_default_priors(raw)
        R = priors_.prior_theta.prior_Sigma.R
        peffs = CM.Effects[]   # targets=both: the population target
        effs, seps, ks, k5s, rp = CM.Effects[], Float64[], Float64[], Float64[], Vector{Float64}[]
        chsep = Float64[]
        rdata = auto_sigma_scale(raw).r
        for ch in 1:chains
            p = mkparams(pr)
            crng = Xoshiro(seed + 1000ch)
            _, input, out = CM.dpm!(CM.dpm_init(raw, priors_, p; rng=crng)...; rng=crng)
            b = burnin(length(out.out_dp), out.thin)   # drops the adaptive sweeps with a move
            b * out.thin >= CM.hold_sweeps(p) || error("burn-in $b x thin $(out.thin) < hold $(CM.hold_sweeps(p))")
            if targets == "both"
                eb = CM.effects_targets(out, input; rng=crng, burn=b, n_g0=n_g0)
                push!(effs, eb.conditional); push!(peffs, eb.population)
            else
                push!(effs, CM.effects(out, input; rng=crng, burn=b, n_g0=n_g0))
            end
            sp = out.out_sep[(b + 1):end]
            append!(seps, sp); push!(chsep, mean(sp))
            append!(ks, [count(>(0), dp.njs) for dp in out.out_dp[(b + 1):end]])
            append!(k5s, [count(>=(0.05n), dp.njs) for dp in out.out_dp[(b + 1):end]])
            pr == "hier" && append!(rp, out.out_r[(b + 1):end])
        end
        e = CM.effects_summary(effs)
        pe = targets == "both" ? CM.effects_summary(peffs) : nothing
    end
    rows = String[]
    for (est, ptruth, struth) in ((:pate, s.truth.population.pate, s.truth.sample.ate),
                                  (:patt, s.truth.population.patt, s.truth.sample.att),
                                  (:patu, s.truth.population.patu, s.truth.sample.atu))
        v = getfield(e, est)
        lo, hi = v.q[1], v.q[3]
        pv = pe === nothing ? nothing : getfield(pe, est)
        popcols = pv === nothing ? Any[] : Any[seed0, f6(pv.mean), f6(pv.q[1]), f6(pv.q[3]), f4(pv.rhat), @sprintf("%.1f", pv.ess_bulk)]
        push!(rows, join(Any[sc, n, r2, iv, pr, diagnostic, rep, seed, est,
                             f6(v.mean), f6(lo), f6(hi), f6(hi - lo),
                             f6(ptruth), f6(struth), Int(lo < ptruth < hi), Int(lo < struth < hi),
                             f6(v.mean - ptruth), f6(v.mean - struth),
                             f4(v.rhat), @sprintf("%.1f", v.ess_bulk), f4(mean(seps)),
                             @sprintf("%.3f", mean(ks)), f4(R[2, 2]), f4(R[3, 3]),
                             @sprintf("%.1f", s.info.first_stage_F), @sprintf("%.1f", t),
                             @sprintf("%.3f", mean(k5s)),
                             isempty(rp) ? "NaN" : f4(mean(x[1] for x in rp)),
                             isempty(rp) ? "NaN" : f4(mean(x[2] for x in rp)),
                             f4(rdata[1]), f4(rdata[2]), move, hold, M, thin,
                             jn([mean(getfield(x, est)) for x in effs], f6), jn([std(getfield(x, est)) for x in effs], f6),
                             jn(chsep, f4), popcols...], ","))
    end
    lock(LOCK) do
        open(outfile, "a") do io
            foreach(r -> println(io, r), rows)
        end
        @printf("done %s rep %d (%.0f s)\n", cellkey(c), rep, t)
        flush(stdout)
    end
end

Threads.@threads :dynamic for (c, rep) in tasks
    try
        run_rep(c, rep)
    catch err
        lock(LOCK) do
            println("FAILED $(cellkey(c)) rep $rep: ", sprint(showerror, err))
            flush(stdout)
        end
    end
end
println("coverage: finished")
