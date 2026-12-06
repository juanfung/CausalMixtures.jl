# bench/phase7_diag.jl -- Phase 7 stage 1, the diagnosis runs D1, D2, D3, D5, D6
# (docs/briefs/phase7_brief.md section 2). Shared code: bench/phase7_diag_lib.jl. Decision rules:
# bench/phase7_diag_summary.jl. Launcher: bench/phase7_diag_run.sh.
#
# Every chain reproduces the 6d arm D settings (bench/phase6d.jl): mixture n = 2000, diagnostic,
# iv = 1, sd_intercept_d = 0.5, model "marginal", :common, hierarchical, sigma_scale = :hier,
# collapsed_move = :all, collapsed_steps = 1, collapsed_adapt = 1000, thin 3, M = 6000; data from
# Xoshiro(seed), seed = Int(hash((cellkey, rep, 20261126)) % typemax(Int32)). The chain loop is
# dpm!'s (prepare_out!, marginal_sweep! with the chain's sweep number, update_out!, update_sampler!)
# written out, so that the trace can be recorded after every sweep; the recording draws no random
# numbers. Seeds (one Xoshiro per chain, used for dpm_init, the sweeps and then effects, in order):
#   D1  seed + 1000ch          (the 6d chain; effects(burn = 500 saved draws, n_g0 = 5) as 6d;
#                               the extra effects call on the burn-in draws on seed + 1000ch + 99)
#   D2  seed + 1000 + 200      (both arms, from D1's end state of chain 1)
#   D3  seed + 1000ch + 300    (from D1's end state)
#   D5  seed + 1000ch + 500    (the joint reset run, from D1's end state)
#   D6  seed + 1000ch + 777    (every arm; arm 2's one-cluster fit on seed + 777)
#
# Experiments (exp=...):
#   D1   188 chains: the 14 trapped, 23 slow and 10 OK reps of brief section 1.1 / 2, 4 chains each,
#        6000 sweeps. Bit-for-bit gate: the chain means of PATE, PATT and PATU (%.6f) must equal
#        6d's chain_means; on a mismatch the task prints BITFAIL, writes its row (match = 0),
#        creates <tracedir>/STOP (every worker stops before its next task) and exits with code 2.
#        Saves the trace, the labels every 15 sweeps, the end state (D2, D3, D5) and, for the 15
#        trapped chains, 20 snapshots at sweeps 1725:225:6000 (D5).
#   D2   the 23 slow and 10 OK reps: from D1's end state of chain 1, 6000 more sweeps, arm "full"
#        (marginal_sweep!) and arm "frozen" (the sweep without step (i)), same seed.
#   D5   the 15 trapped chains: the scale path (pure and with every a_d refitted) at the 20 snapshots;
#        then the joint reset from D1's end state: gamma and (m, tau2) set to the posterior means
#        (sweeps > 1500) of the rep's reference chain (its non-trapped chain with the lowest mean
#        separated share after sweep 1500), each a_d refitted, every unit's L redrawn, 200 sweeps
#        holding (gamma, m, tau2), then 2800 free sweeps.
#   D6   the 14 trapped reps x 4 chains x arms 0 (default), 1 (hold (m, tau2) at the hyperprior
#        means for sweeps 1-500), 2 (hold b and (m, tau2) at a one-cluster fit for sweeps 1-500;
#        the fit: 300 sweeps of the frozen-label sweep from a J = 1 start, means over sweeps 101-300
#        (review fix 2026-12-04; was 1-300)). If arm 2 passes R6, F6 must hold the same set: all of b
#        (selection and outcome slopes) and (m, tau2).
#   D3   (conditional) every chain of the reps in <tracedir>/D3_reps.txt (written by the summary
#        when its trigger fires): 12,000 more sweeps from D1's end state.
#   stage2  D2, D5 and D6 in one task list (one sharded pass).
#   gate     exit 1 unless every D1 task has a row with match = 1 (exit 0 also prints the table).
#   selftest the checks behind the replay (see selftest() below); exit 1 on any failure.
#
#   OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase7_diag.jl exp=D1 shard=i/K
#   keys: exp  shard=1/1  M=6000 (all run lengths scale with M/6000; the bit check needs 6000)
#         prefix=bench/phase7_diag (rows: <prefix>_<EXP>.shard<i>.csv)
#         tracedir=bench/logs/phase7_diag (traces, labels, states; not committed)
#         only=r2:rep:ch,... (restrict to these chains; for smoke tests)
#
# Output per task: one row in <prefix>_<EXP>.shard<i>.csv (one write per task, after its files):
#   exp,r2,rep,ch,arm,seed,M,secs,s_per_sweep,pate,patt,patu,sep_mean,T_frac_post,escape,
#   n_entries,ess_pate,ess_patu,acc,lambda,extra   (extra: k=v pairs joined by ";")
# and a serialized trace <tracedir>/<EXP>/<r2>_<rep>_<ch>[_<arm>].jls (bench/phase7_diag_lib.jl:
# trace_arrays, plus the per-draw effects and the run's metadata). Resumable: tasks with a row are
# skipped. A failing task prints a FAILED line with its context and the worker continues
# (InterruptException is rethrown).
#
# Review fixes (2026-12-04):
#   - selftest (h): the gamma-held draw of the outcome slopes (D5 hold) has the conditional mean and
#     precision of the joint full conditional of b; hysteresis_only on a toy path.
#   - D5: the R5 refitted barrier uses the (p + 3) eps Jacobian (a_d re-optimized, not scaled), from the
#     path's own value at eps = 0; barrier_rule = min of it and its Laplace version.
#   - D6: the one-cluster fit averages sweeps 101-300 (not 1-300); arm 2 holds all of b, so a passing
#     arm 2 means F6 must hold all of b and (m, tau2).
include(joinpath(@__DIR__, "phase7_diag_lib.jl"))
using Logging

const ARGD = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
const EXP = get(ARGD, "exp", "D1")
const SHARD, NSHARD = parse.(Int, split(get(ARGD, "shard", "1/1"), "/"))
const M = parse(Int, get(ARGD, "M", "6000"))
const PREFIX = get(ARGD, "prefix", "bench/phase7_diag")
const TRACEDIR = get(ARGD, "tracedir", "bench/logs/phase7_diag")
const ONLY = haskey(ARGD, "only") ? Set(Tuple(parse.(Float64, split(x, ":"))) for x in split(ARGD["only"], ",")) : nothing
M % THIN == 0 || error("M must be a multiple of $THIN")

## run lengths (brief section 2), scaled by M / 6000 for smoke tests
const SC = M / 6000
sc(x) = SC == 1 ? x : max(THIN, THIN * round(Int, x * SC / THIN))   # exact at full length
const M_D2, M_D3 = M, sc(12_000)
const HOLD_D5, REL_D5 = sc(200), sc(2800)
const HOLD_D6, FIT_D6, FITBURN_D6 = sc(500), sc(300), sc(100)   # review fix: fit means over sweeps 101-300
const SNAPS = Set(sc(s) for s in 1725:225:6000)
const BURN_DRAWS = (M ÷ THIN) ÷ 4                 # 6d: the first 25% of the saved draws
const BURN_SWEEPS = BURN_DRAWS * THIN
const ENTRY_AFTER = sc(1000)
const N_G0 = 5
const EPS_GRID = collect(-3.0:0.05:1.0)

const HEADER = "exp,r2,rep,ch,arm,seed,M,secs,s_per_sweep,pate,patt,patu,sep_mean,T_frac_post,escape,n_entries,ess_pate,ess_patu,acc,lambda,extra"

## --------------------------------------------------------------------------- #
## tasks: (exp, r2, rep, ch, arm)

const DTask = Tuple{String,Float64,Int,Int,String}
keep(r2, rep, ch) = ONLY === nothing || (r2, Float64(rep), Float64(ch)) in ONLY

function tasks_of(exp::AbstractString)
    t = DTask[]
    if exp == "D1"
        for r2 in R2S, rep in sort(vcat(trapped_reps(r2), SLOW[r2], OKREPS[r2])), ch in 1:4
            push!(t, ("D1", r2, rep, ch, ""))
        end
    elseif exp == "D2"
        for r2 in R2S, rep in sort(vcat(SLOW[r2], OKREPS[r2])), arm in ("full", "frozen")
            push!(t, ("D2", r2, rep, 1, arm))
        end
    elseif exp == "D5"
        for r2 in R2S, (rep, chs) in TRAPPED[r2], ch in chs
            push!(t, ("D5", r2, rep, ch, ""))
        end
    elseif exp == "D6"
        for r2 in R2S, rep in trapped_reps(r2), ch in 1:4, arm in ("0", "1", "2")
            push!(t, ("D6", r2, rep, ch, arm))
        end
    elseif exp == "D3"
        f = joinpath(TRACEDIR, "D3_reps.txt")
        isfile(f) || error("D3 needs $f (written by bench/phase7_diag_summary.jl when its trigger fires)")
        for line in eachline(f)
            isempty(strip(line)) && continue
            r2s, reps = split(strip(line))
            for ch in 1:4
                push!(t, ("D3", parse(Float64, r2s), parse(Int, reps), ch, ""))
            end
        end
    elseif exp == "stage2"
        ## the longest tasks first: D6 and D2 (6000 sweeps), then D5 (3000 sweeps + profiles)
        t = vcat(tasks_of("D6"), tasks_of("D2"), tasks_of("D5"))
    else
        error("unknown exp $exp")
    end
    return [x for x in t if keep(x[2], x[3], x[4])]
end

taskkey(t) = join(string.(t), "|")
rowfile(exp) = NSHARD > 1 ? "$(PREFIX)_$(exp).shard$(SHARD).csv" : "$(PREFIX)_$(exp).csv"
tracefile(exp, r2, rep, ch, arm="") = joinpath(TRACEDIR, exp, "$(r2)_$(rep)_$(ch)$(isempty(arm) ? "" : "_" * arm).jls")
statefile(r2, rep, ch) = joinpath(TRACEDIR, "states", "D1_$(r2)_$(rep)_$(ch).jls")
snapfile(r2, rep, ch) = joinpath(TRACEDIR, "states", "D1snap_$(r2)_$(rep)_$(ch).jls")
labelfile(exp, r2, rep, ch) = joinpath(TRACEDIR, exp, "labels_$(r2)_$(rep)_$(ch).jls")

## rows already written (any shard)
function done_rows(exp)
    rows = Dict{String,Vector{SubString{String}}}()
    dir, bn = dirname(PREFIX), basename(PREFIX)
    isdir(isempty(dir) ? "." : dir) || return rows
    for f in readdir(isempty(dir) ? "." : dir; join=true)
        occursin(Regex("^" * bn * "_" * exp * raw"(\.shard\d+)?\.csv$"), basename(f)) || continue
        for line in Iterators.drop(eachline(f), 1)
            fl = split(line, ",")
            length(fl) >= 21 || continue
            rows[join(fl[1:5], "|")] = fl
        end
    end
    return rows
end

f6(x) = @sprintf("%.6f", x)
function write_row(exp, t, seed, secs, nsw; e=nothing, tr=nothing, Tinfo=nothing, acc=NaN, lam=NaN, extra="")
    pm(f) = e === nothing ? "NaN" : f6(mean(getfield(e, f)))
    sepm = tr === nothing || isempty(tr.sep_sweep) ? NaN : mean(tr.sep_sweep)
    row = join(Any[t[1], t[2], t[3], t[4], t[5], seed, nsw, @sprintf("%.1f", secs), @sprintf("%.5f", secs / max(nsw, 1)),
                   pm(:pate), pm(:patt), pm(:patu), @sprintf("%.4f", sepm),
                   Tinfo === nothing ? "NaN" : @sprintf("%.4f", Tinfo.frac_post),
                   Tinfo === nothing || Tinfo.escape === nothing ? "NA" : Tinfo.escape,
                   Tinfo === nothing ? "NA" : Tinfo.n_entries,
                   e === nothing ? "NaN" : @sprintf("%.1f", ess1(e.pate)), e === nothing ? "NaN" : @sprintf("%.1f", ess1(e.patu)),
                   @sprintf("%.4f", acc), @sprintf("%.4f", lam), extra], ",")
    f = rowfile(exp)
    isfile(f) || open(io -> println(io, HEADER), f, "w")
    open(io -> println(io, row), f, "a")      # one write per task
end

## T_t summaries of a run that starts at chain sweep off + 1
function tsummary(sep; T0=true, hi0=0, lo0=0, off=0, burn=BURN_SWEEPS)
    ti = trap_indicator(sep; T0=T0, hi0=hi0, lo0=lo0)
    post = (burn - off + 1):length(sep)
    frac = isempty(post) || first(post) > length(sep) ? NaN : mean(ti.T[max(1, first(post)):end])
    sp = entry_spells(ti.events, length(sep); off=off)
    ent = count(s -> s.entry > ENTRY_AFTER, sp)
    ex = first_exit(ti.events)
    return (ti=ti, frac_post=frac, escape=ex === nothing ? nothing : off + ex, n_entries=ent, spells=sp)
end

## --------------------------------------------------------------------------- #
## the chain loop: dpm!'s loop written out, recording after every sweep. sweepf(m, sw) runs one sweep.

function run_loop!(st, input, out, D, nsweeps, sweepf; label_every=0, snap_at=())
    tr = Trace()
    b0 = st.state_sampler.batch_m
    trec = 0.0
    for m in 1:nsweeps
        sw = b0 + m
        sweepf(m, sw)
        out === nothing || CM.update_out!(st, out, m, input)
        trec += @elapsed record!(tr, st, input, D, m, sw; label_every=label_every, snap_at=snap_at)
    end
    CM.update_sampler!(st, nsweeps)
    return tr, trec
end

## an output for a continued chain (D2, D3, D5)
function cont_out(st, nsweeps)
    out = CM.GibbsOut(nsweeps; thin=THIN, latent_thin=0)
    out.sweep0 = st.state_sampler.batch_m
    return out
end

effects_arrays(e) = (pate=e.pate, patt=e.patt, patu=e.patu)

## --------------------------------------------------------------------------- #
## D1

const CM6D = Ref{Any}(nothing)
function chain_means_6d(r2, rep)
    CM6D[] === nothing && (CM6D[] = load_6d_chain_means())
    return CM6D[][(r2, rep)]
end

function run_D1(t)
    _, r2, rep, ch, _ = t
    R = setup_rep(r2, rep)
    p = diag_params(M)
    crng = Xoshiro(R.seed + 1000ch)
    istr = ch in trapped_chains(r2, rep)
    local st, input, out, D, tr, trec, e, epre
    secs = @elapsed begin
        st, input, out = CM.dpm_init(R.raw, R.priors, p; rng=crng)
        CM.prepare_out!(out, input.params)                 # dpm! on a new chain
        out.sweep0 = st.state_sampler.batch_m
        D = DesignA(input)
        tr, trec = run_loop!(st, input, out, D, M, (m, sw) -> CM.marginal_sweep!(crng, st, input, D; sweep=sw);
                             label_every=15, snap_at=istr ? SNAPS : ())
    end
    te = @elapsed e = CM.effects(out, input; rng=crng, burn=BURN_DRAWS, n_g0=N_G0)      # as 6d
    ## the extra effects call (burn-in draws), on its own RNG
    b = BURN_DRAWS
    outpre = CM.GibbsOut(CM.StateData[], out.out_dp[1:b], out.out_theta[1:b], Vector{Int64}[], out.out_hyper[1:b],
                         out.out_sep[1:b], out.out_r[1:b], out.thin, 0, out.sweep0)
    epre = with_logger(NullLogger()) do
        CM.effects(outpre, input; rng=Xoshiro(R.seed + 1000ch + 99), burn=0, n_g0=N_G0)
    end
    ## the bit-for-bit gate
    mine = [f6(mean(getfield(e, f))) for f in (:pate, :patt, :patu)]
    if M == 6000
        ref = chain_means_6d(r2, rep)
        theirs = [ref[f][ch] for f in ("pate", "patt", "patu")]
        match = mine == theirs
    else
        theirs, match = ["NA", "NA", "NA"], missing
    end
    a = collapsed_acceptance(st)
    ts = tsummary(tr.sep_sweep)
    arr = trace_arrays(tr, input, D)
    save_atomic(tracefile("D1", r2, rep, ch), merge(arr, (effects=effects_arrays(e), effects_pre=effects_arrays(epre),
        meta=(exp="D1", r2=r2, rep=rep, ch=ch, seed=R.seed, M=M, burn_draws=BURN_DRAWS, class=repclass(r2, rep),
              trapped6d=istr, secs=secs, trec=trec, teff=te, chain_means=mine, chain_means_6d=theirs, match=match))))
    save_atomic(labelfile("D1", r2, rep, ch), (sweeps=tr.lab_sweeps, labels=tr.labels))
    save_atomic(statefile(r2, rep, ch), (state=st, input=input))
    istr && save_atomic(snapfile(r2, rep, ch), tr.snaps)
    extra = "class=$(repclass(r2, rep));trapped6d=$(Int(istr));match=$(match === missing ? "NA" : Int(match));" *
            "mine=$(join(mine, "/"));6d=$(join(theirs, "/"));trec=$(@sprintf("%.1f", trec));teff=$(@sprintf("%.1f", te))"
    write_row("D1", t, R.seed, secs, M; e=e, tr=tr, Tinfo=ts, acc=a.rate, lam=a.lambda, extra=extra)
    @printf("done D1 %s rep %d ch %d (%.0f s, %.2f ms/sweep incl. %.0f s recording; effects %.0f s): PATE %s (6d %s)%s\n",
            r2, rep, ch, secs, 1000secs / M, trec, te, mine[1], theirs[1],
            match === missing ? " [bit check skipped: M != 6000]" : match ? " MATCH" : " MISMATCH")
    if match === false
        println("BITFAIL D1 r2 $r2 rep $rep ch $ch: replay $(join(mine, "/")) vs 6d $(join(theirs, "/")); stopping")
        flush(stdout)
        touch(joinpath(TRACEDIR, "STOP"))
        exit(2)
    end
end

## --------------------------------------------------------------------------- #
## D2: frozen partition

function load_state(r2, rep, ch)
    f = statefile(r2, rep, ch)
    isfile(f) || error("missing D1 end state $f")
    s = deserialize(f)
    return s.state, s.input
end

function run_D2(t)
    _, r2, rep, ch, arm = t
    seed = repseed(r2, rep)
    st, input = load_state(r2, rep, 1)
    rng = Xoshiro(seed + 1000 * 1 + 200)
    D = DesignA(input)
    out = cont_out(st, M_D2)
    frozen = arm == "frozen"
    local tr, trec
    secs = @elapsed tr, trec = run_loop!(st, input, out, D, M_D2, (m, sw) -> frozen ?
        diag_sweep!(rng, st, input, D; sweep=sw, labels=false) : CM.marginal_sweep!(rng, st, input, D; sweep=sw))
    e = CM.effects(out, input; rng=rng, burn=0, n_g0=N_G0)
    a = collapsed_acceptance(st)
    ts = tsummary(tr.sep_sweep; T0=false, off=M, burn=M)
    save_atomic(tracefile("D2", r2, rep, ch, arm), merge(trace_arrays(tr, input, D), (effects=effects_arrays(e),
        meta=(exp="D2", r2=r2, rep=rep, ch=ch, arm=arm, seed=seed, M=M_D2, class=repclass(r2, rep), secs=secs, trec=trec))))
    write_row("D2", t, seed, secs, M_D2; e=e, tr=tr, Tinfo=ts, acc=a.rate, lam=a.lambda,
              extra="class=$(repclass(r2, rep));iat_pate=$(@sprintf("%.1f", iat_sweeps(e.pate)));iat_patu=$(@sprintf("%.1f", iat_sweeps(e.patu)))")
    @printf("done D2 %s rep %d %s (%.0f s): ESS PATE %.0f PATU %.0f\n", r2, rep, arm, secs, ess1(e.pate), ess1(e.patu))
end

## --------------------------------------------------------------------------- #
## D3: continuation of D1's end state

function run_D3(t)
    _, r2, rep, ch, _ = t
    seed = repseed(r2, rep)
    st, input = load_state(r2, rep, ch)
    rng = Xoshiro(seed + 1000ch + 300)
    D = DesignA(input)
    out = cont_out(st, M_D3)
    local tr, trec
    secs = @elapsed tr, trec = run_loop!(st, input, out, D, M_D3, (m, sw) -> CM.marginal_sweep!(rng, st, input, D; sweep=sw);
                                         label_every=15)
    e = CM.effects(out, input; rng=rng, burn=0, n_g0=N_G0)
    a = collapsed_acceptance(st)
    ## T continues D1's indicator
    d1 = deserialize(tracefile("D1", r2, rep, ch))
    t1 = trap_indicator(d1.sep_sweep)
    ts = tsummary(tr.sep_sweep; T0=t1.T[end], hi0=t1.hi, lo0=t1.lo, off=length(d1.sep_sweep), burn=0)
    save_atomic(tracefile("D3", r2, rep, ch), merge(trace_arrays(tr, input, D), (effects=effects_arrays(e),
        meta=(exp="D3", r2=r2, rep=rep, ch=ch, seed=seed, M=M_D3, class=repclass(r2, rep), secs=secs, trec=trec))))
    save_atomic(labelfile("D3", r2, rep, ch), (sweeps=tr.lab_sweeps, labels=tr.labels))
    write_row("D3", t, seed, secs, M_D3; e=e, tr=tr, Tinfo=ts, acc=a.rate, lam=a.lambda,
              extra="T_start=$(Int(t1.T[end]));T_end=$(Int(ts.ti.T[end]))")
    @printf("done D3 %s rep %d ch %d (%.0f s): %d entries, T at end %d\n", r2, rep, ch, secs, ts.n_entries, ts.ti.T[end])
end

## --------------------------------------------------------------------------- #
## D5: scale path and joint reset

## the reference (untrapped) chain of a rep from D1: the non-trapped chain with the lowest mean
## separated share after the burn-in; its posterior means of gamma, m and tau2 after the burn-in
function reference_chain(r2, rep)
    best = nothing
    for ch in setdiff(1:4, trapped_chains(r2, rep))
        f = tracefile("D1", r2, rep, ch)
        isfile(f) || error("D5 needs D1's trace $f")
        d = deserialize(f)
        post = findall(>(BURN_SWEEPS), d.sweeps)
        s = mean(d.S[post, 1])
        (best === nothing || s < best[2]) && (best = (ch, s, d, post))
    end
    ch, s, d, post = best
    c(nm) = findfirst(==(nm), d.scols)
    gcols = [k for (k, nm) in enumerate(d.scols) if startswith(nm, "gamma")]
    return (ch=ch, sep=s, gamma=vec(mean(Float64.(d.S[post, gcols]), dims=1)),
            m=[mean(Float64.(d.S[post, c(x)])) for x in ("m_d", "m_1", "m_0")],
            tau2=[mean(Float64.(d.S[post, c(x)])) for x in ("t2_d", "t2_1", "t2_0")],
            gnorm_mean=mean(Float64.(d.S[post, c("gnorm")])))
end

## the barrier along a path v(eps) (eps grid `grid`, extra point (es, ves)) from eps = 0 to es,
## relative to the value v0 at the state: v0 - min over [min(0, es), max(0, es)], and the endpoint drop
function path_barrier(grid, v, es, ves, v0)
    lo, hi = min(0.0, es), max(0.0, es)
    vals = vcat([v[k] for k in eachindex(grid) if lo - 1e-12 <= grid[k] <= hi + 1e-12], ves)
    return (barrier=max(0.0, v0 - minimum(vals)), endpoint=v0 - ves)
end

function run_D5(t)
    _, r2, rep, ch, _ = t
    seed = repseed(r2, rep)
    ref = reference_chain(r2, rep)
    d1 = deserialize(tracefile("D1", r2, rep, ch))
    T1 = trap_indicator(d1.sep_sweep).T
    sf = snapfile(r2, rep, ch)
    isfile(sf) || error("missing D1 snapshots $sf")
    snaps = deserialize(sf)
    _, input = load_state(r2, rep, ch)
    D = DesignA(input)
    gp = gamma_pos(input, D)
    prof = []
    tprof = @elapsed for (sw, s) in snaps
        lj0 = logjoint(s, input, D).logpi
        g = s.state_theta[findfirst(>(0), s.state_dp.njs)].beta[gp]
        es = log(norm(ref.gamma) / norm(g))
        vp, _, K, p = scale_path(s, input, D, EPS_GRID)
        vr, lap, _, _ = scale_path(s, input, D, EPS_GRID; refit=true)
        vps, _, _, _ = scale_path(s, input, D, [es])
        vrs, laps, _, _ = scale_path(s, input, D, [es]; refit=true)
        bp = path_barrier(EPS_GRID, vp, es, vps[1], lj0)
        br = path_barrier(EPS_GRID, vr, es, vrs[1], lj0)
        ## review fix (2026-12-04): the refitted path for the rule uses the (p + 3) eps Jacobian (the
        ## a_d are re-optimized, not scaled) and is measured from its own value at eps = 0; the rule
        ## needs both this and its Laplace version (plus sum_j (1/2) log(2 pi / h_j)) > 20 nats.
        ## br (the (K + p + 3) eps path, from the state's log pi) is reported descriptively.
        vr2 = vr .- K .* EPS_GRID; vrs2 = vrs[1] - K * es
        vl = vr2 .+ lap; vls = vrs2 + laps[1]
        k0 = findfirst(x -> abs(x) < 1e-12, EPS_GRID)
        br2 = path_barrier(EPS_GRID, vr2, es, vrs2, vr2[k0])
        bl = path_barrier(EPS_GRID, vl, es, vls, vl[k0])
        push!(prof, (sweep=sw, inT=T1[sw], K=K, p=p, gnorm=norm(g), tau2_d=s.state_hyper.tau2[1], sep=CM.separated_share(s.state_dp, input.data.d),
                     logpi=lj0, eps_star=es, pure=vp, refit=vr, laplace=lap, pure_star=vps[1], refit_star=vrs[1],
                     barrier_pure=bp.barrier, barrier_refit=br.barrier, endpoint_pure=bp.endpoint, endpoint_refit=br.endpoint,
                     barrier_refit_p3=br2.barrier, barrier_laplace=bl.barrier,
                     barrier_rule=min(br2.barrier, bl.barrier)))
    end
    ## the joint reset from D1's end state
    st, input = load_state(r2, rep, ch)
    D = DesignA(input)
    rng = Xoshiro(seed + 1000ch + 500)
    lj_orig = logjoint(st, input, D).logpi            # the trapped end state
    p = length(gp)
    b = st.state_theta[1].beta[D.gidx]
    set_slopes!(st, D, vcat(ref.gamma, b[(p + 1):end]))
    st.state_hyper.m .= ref.m
    st.state_hyper.tau2 .= ref.tau2
    CM.sync_hyper!(st, D)
    zpos = D.cidx[D.icidx[1]]
    occ = [j for j in eachindex(st.state_dp.njs) if st.state_dp.njs[j] > 0]
    sep0 = CM.separated_share(st.state_dp, input.data.d)
    lj_set = logjoint(st, input, D).logpi             # gamma, m, tau2 set; a_d not yet refitted
    for j in occ
        th = st.state_theta[j]
        a, _ = refit_ad(th.beta, th.Sigma, st.state_dp.members[j], input, zpos, st.state_hyper.m[1], st.state_hyper.tau2[1])
        bb = copy(th.beta); bb[zpos] = a
        st.state_theta[j] = Theta(beta=bb, Sigma=th.Sigma)
    end
    lj_reset = logjoint(st, input, D).logpi
    for j in occ
        CM.collapsed_redraw!(rng, st, input, j, st.state_dp.members[j])
    end
    nres = HOLD_D5 + REL_D5
    out = cont_out(st, nres)
    g = ref.gamma
    local tr, trec
    secs = @elapsed tr, trec = run_loop!(st, input, out, D, nres, (m, sw) -> m <= HOLD_D5 ?
        diag_sweep!(rng, st, input, D; sweep=sw, hold_gamma=g, hold_hyper=true) : CM.marginal_sweep!(rng, st, input, D; sweep=sw))
    e = CM.effects(out, input; rng=rng, burn=0, n_g0=N_G0)
    ## stays out of T (T0 = 1 at the reset): exits, never re-enters, out at the end
    ts = tsummary(tr.sep_sweep; T0=true, off=0, burn=HOLD_D5)
    ex = first_exit(ts.ti.events)
    reent = ex !== nothing && any(ev -> ev[2] == :enter && ev[1] > ex, ts.ti.events)
    stays_out = ex !== nothing && !reent && !ts.ti.T[end]
    save_atomic(tracefile("D5", r2, rep, ch), merge(trace_arrays(tr, input, D), (effects=effects_arrays(e), profiles=prof,
        eps_grid=EPS_GRID, ref=ref, reset=(sep0=sep0, logpi_orig=lj_orig, logpi_set=lj_set, logpi_reset=lj_reset, exit=ex, reentered=reent,
        stays_out=stays_out, T_end=ts.ti.T[end]),
        meta=(exp="D5", r2=r2, rep=rep, ch=ch, seed=seed, hold=HOLD_D5, release=REL_D5, secs=secs, tprof=tprof))))
    inT = [x for x in prof if x.inT]
    extra = "ref_ch=$(ref.ch);n_states=$(length(prof));n_inT=$(length(inT));" *
            "n_barrier_rule_gt20=$(count(x -> x.barrier_rule > 20, prof));n_barrier_rule_gt20_inT=$(count(x -> x.barrier_rule > 20, inT));" *
            "med_barrier_pure=$(isempty(prof) ? "NA" : @sprintf("%.1f", median([x.barrier_pure for x in prof])));" *
            "med_barrier_refit=$(isempty(prof) ? "NA" : @sprintf("%.1f", median([x.barrier_refit for x in prof])));" *
            "reset_exit=$(ex === nothing ? "NA" : ex);reset_reentered=$(Int(reent));stays_out=$(Int(stays_out));tprof=$(@sprintf("%.1f", tprof))"
    write_row("D5", t, seed, secs + tprof, nres; e=e, tr=tr, Tinfo=ts, extra=extra)
    @printf("done D5 %s rep %d ch %d (profiles %.0f s, reset %.0f s): %d/%d states with refit barrier > 20 ((p+3) eps and Laplace); reset stays out %s\n",
            r2, rep, ch, tprof, secs, count(x -> x.barrier_rule > 20, prof), length(prof), stays_out)
end

## --------------------------------------------------------------------------- #
## D6: burn-in holds

## the one-cluster fit: 300 frozen-label sweeps from a J = 1 start; means of b, m, tau2 over all sweeps
function d6_fit(R, p)
    prJ1 = setup_default_priors(R.raw; sd_intercept_d=0.5, J=1)
    frng = Xoshiro(R.seed + 777)
    st, input, _ = CM.dpm_init(R.raw, prJ1, p; rng=frng)
    st.state_dp.J == 1 || error("the J = 1 start has $(st.state_dp.J) clusters")
    D = DesignA(input)
    bs, ms, ts = zeros(length(D.gidx)), zeros(3), zeros(3)
    for m in 1:FIT_D6
        diag_sweep!(frng, st, input, D; sweep=m, labels=false)
        m > FITBURN_D6 || continue
        bs .+= st.state_theta[1].beta[D.gidx]; ms .+= st.state_hyper.m; ts .+= st.state_hyper.tau2
    end
    nf = FIT_D6 - FITBURN_D6
    return (b=bs ./ nf, m=ms ./ nf, tau2=ts ./ nf)
end

function run_D6(t)
    _, r2, rep, ch, arm = t
    R = setup_rep(r2, rep)
    p = diag_params(M)
    tfit = @elapsed fit = arm == "2" ? d6_fit(R, p) : nothing
    crng = Xoshiro(R.seed + 1000ch + 777)
    local st, input, out, D, tr, trec, e
    secs = @elapsed begin
        st, input, out = CM.dpm_init(R.raw, R.priors, p; rng=crng)
        CM.prepare_out!(out, input.params)
        out.sweep0 = st.state_sampler.batch_m
        D = DesignA(input)
        if arm == "2"
            set_slopes!(st, D, fit.b)
            st.state_hyper.m .= fit.m
            st.state_hyper.tau2 .= fit.tau2
        end
        ## arm 1 holds (m, tau2) at the state's start value, the hyperprior means (dpm_init)
        sweepf = (m, sw) -> (arm != "0" && m <= HOLD_D6) ?
            diag_sweep!(crng, st, input, D; sweep=sw, hold_b=arm == "2", hold_hyper=true) :
            CM.marginal_sweep!(crng, st, input, D; sweep=sw)
        tr, trec = run_loop!(st, input, out, D, M, sweepf)
    end
    e = CM.effects(out, input; rng=crng, burn=BURN_DRAWS, n_g0=N_G0)
    a = collapsed_acceptance(st)
    ts = tsummary(tr.sep_sweep)
    inT_after = any(ts.ti.T[(BURN_SWEEPS + 1):end])
    save_atomic(tracefile("D6", r2, rep, ch, arm), merge(trace_arrays(tr, input, D), (effects=effects_arrays(e), fit=fit,
        meta=(exp="D6", r2=r2, rep=rep, ch=ch, arm=arm, seed=R.seed, M=M, hold=HOLD_D6, secs=secs, tfit=tfit, trec=trec))))
    write_row("D6", t, R.seed, secs + tfit, M; e=e, tr=tr, Tinfo=ts, acc=a.rate, lam=a.lambda,
              extra="inT_after_burn=$(Int(inT_after));T_at_burn=$(Int(ts.ti.T[BURN_SWEEPS]));tfit=$(@sprintf("%.1f", tfit))")
    @printf("done D6 %s rep %d ch %d arm %s (%.0f s + fit %.0f s): in T after sweep %d: %s, escape %s\n", r2, rep, ch, arm,
            secs, tfit, BURN_SWEEPS, inT_after, ts.escape === nothing ? "none" : ts.escape)
end

## --------------------------------------------------------------------------- #
## compile run: every code path once on small data, own RNGs, nothing written

function compile_run()
    R = setup_rep(0.95, 1; n=300)
    p = diag_params(12)
    rng = Xoshiro(1)
    st, input, out = CM.dpm_init(R.raw, R.priors, p; rng=rng)
    CM.prepare_out!(out, input.params)
    D = DesignA(input)
    tr, _ = run_loop!(st, input, out, D, 12, (m, sw) -> CM.marginal_sweep!(rng, st, input, D; sweep=sw); label_every=3, snap_at=Set(6))
    with_logger(NullLogger()) do
        CM.effects(out, input; rng=rng, burn=1, n_g0=N_G0)
    end
    trace_arrays(tr, input, D)
    gp = gamma_pos(input, D)
    for kw in ((labels=false,), (hold_b=true, hold_hyper=true), (hold_gamma=st.state_theta[1].beta[D.gidx][1:length(gp)], hold_hyper=true))
        diag_sweep!(rng, st, input, D; sweep=13, kw...)
    end
    scale_path(st, input, D, [-0.5, 0.0]; refit=true)
    CM.collapsed_redraw!(rng, st, input, 1, st.state_dp.members[1])
    io = IOBuffer(); serialize(io, (state=st, input=input)); seekstart(io); deserialize(io)
    return nothing
end

## --------------------------------------------------------------------------- #
## selftest

function states_equal(a::GibbsState, b::GibbsState)
    ok = a.state_dp.labels == b.state_dp.labels && a.state_dp.njs == b.state_dp.njs && a.state_dp.alpha == b.state_dp.alpha &&
         a.state_dp.eta == b.state_dp.eta && a.state_dp.J == b.state_dp.J
    ok &= all(a.state_theta[j].beta == b.state_theta[j].beta && a.state_theta[j].Sigma == b.state_theta[j].Sigma
              for j in eachindex(a.state_theta)) && length(a.state_theta) == length(b.state_theta)
    ok &= a.state_data.dstar == b.state_data.dstar && a.state_data.y1 == b.state_data.y1 && a.state_data.y0 == b.state_data.y0
    ok &= a.state_hyper.m == b.state_hyper.m && a.state_hyper.tau2 == b.state_hyper.tau2 && a.state_hyper.r == b.state_hyper.r
    ca, cb = a.state_sampler.collapsed, b.state_sampler.collapsed
    ok &= ca.Cinv == cb.Cinv && ca.lambda == cb.lambda && ca.acc == cb.acc && ca.prop == cb.prop && ca.nhess == cb.nhess
    return ok
end

function selftest()
    fails = String[]
    chk(c, msg) = (println(c ? "PASS " : "FAIL ", msg); c || push!(fails, msg))
    ## (a) the brief's rep lists against bench/phase6d.shard*.csv
    ref = load_6d_chain_means()
    for r2 in R2S
        tr, sl, ok = Pair{Int,Vector{Int}}[], Int[], Int[]
        for rep in sort([k[2] for k in keys(ref) if k[1] == r2])
            d = ref[(r2, rep)]
            mx = max(parse(Float64, d["rhat_pate"][1]), parse(Float64, d["rhat_patu"][1]))
            chs = findall(x -> parse(Float64, x) > 0.10, d["sep"])
            if !isempty(chs) && mx > 1.2
                push!(tr, rep => chs)
            elseif mx > 1.1
                push!(sl, rep)
            else
                push!(ok, rep)
            end
        end
        chk(tr == TRAPPED[r2], "r2 $r2: trapped reps and chains as brief section 1.1")
        chk(sl == SLOW[r2], "r2 $r2: slow reps as brief section 1.1")
        chk(issubset(OKREPS[r2], ok), "r2 $r2: the OK reps of brief section 2 are OK in 6d")
    end
    R = setup_rep(0.95, 3)
    ## (b) diag_sweep! with its defaults is marginal_sweep! (25 sweeps from the start: adaptation
    ## and two Hessian refreshes included; then 10 sweeps after sweep 1000)
    for start in (0, 1000)
        p = diag_params(60)
        st, input, _ = CM.dpm_init(R.raw, R.priors, p; rng=Xoshiro(5))
        st.state_sampler.batch_m = start
        s1, s2 = deepcopy(st), deepcopy(st)
        D1_, D2_ = DesignA(input), DesignA(input)
        r1, r2_ = Xoshiro(7), Xoshiro(7)
        for m in 1:(start == 0 ? 25 : 10)
            CM.marginal_sweep!(r1, s1, input, D1_; sweep=start + m)
            diag_sweep!(r2_, s2, input, D2_; sweep=start + m)
        end
        chk(states_equal(s1, s2) && rand(r1) == rand(r2_), "diag_sweep! defaults == marginal_sweep! (from sweep $start)")
    end
    ## (c) the written-out loop == dpm!, and (d) latent_thin does not change the stream
    Mt = 60
    function viadpm(lt)
        p = CM.InputParams(M=Mt, thin=THIN, latent_thin=lt, scale_data=(true, true), verbose=false, model="marginal",
                           slopes=:common, hierarchical=true, sigma_scale=:hier, collapsed_move=:all, collapsed_steps=1,
                           collapsed_adapt=1000, burnin_hold=0)   # pinned: arm D (stage 6 :auto)
        rng = Xoshiro(R.seed + 1000)
        st, input, out = with_logger(NullLogger()) do
            CM.dpm!(CM.dpm_init(R.raw, R.priors, p; rng=rng)...; rng=rng)
        end
        e = with_logger(NullLogger()) do
            CM.effects(out, input; rng=rng, burn=(Mt ÷ THIN) ÷ 4, n_g0=N_G0)
        end
        return st, out, e
    end
    sA, oA, eA = viadpm(0)
    sB, oB, eB = viadpm(15)
    chk(states_equal(sA, sB) && eA.pate == eB.pate && eA.patt == eB.patt && eA.patu == eB.patu,
        "latent_thin = 15 gives the same chain and effects as latent_thin = 0")
    rng = Xoshiro(R.seed + 1000)
    st, input, out = CM.dpm_init(R.raw, R.priors, diag_params(Mt); rng=rng)
    CM.prepare_out!(out, input.params); out.sweep0 = 0
    D = DesignA(input)
    tr, _ = run_loop!(st, input, out, D, Mt, (m, sw) -> CM.marginal_sweep!(rng, st, input, D; sweep=sw); label_every=15)
    eC = with_logger(NullLogger()) do
        CM.effects(out, input; rng=rng, burn=(Mt ÷ THIN) ÷ 4, n_g0=N_G0)
    end
    chk(states_equal(sA, st) && eA.pate == eC.pate && eA.patu == eC.patu && oA.out_sep == out.out_sep,
        "the written-out chain loop (with recording) == dpm! + effects")
    chk(tr.labels[end] == UInt8.(st.state_dp.labels) && length(tr.sep_sweep) == Mt && tr.S[end][1] == Float32(out.out_sep[end]),
        "trace bookkeeping (labels, per-sweep share, saved share)")
    ## (e) the log joint: its change under a move of cluster j's (a, delta) equals the change of the
    ## collapsed move's log target (Omega fixed), and its Sigma part agrees with obsdata_logpost
    CM.sync_hyper!(st, D)
    ps = input.priors.prior_theta.prior_Sigma
    rp = CM.RidgePrior(CM.PriorSigma(ps.rho, CM.sigma_R(st, input)))
    j = argmax(st.state_dp.njs)
    blk = CM.collapsed_block(st, input, j, D, rp)
    t0 = CM.collapsed_theta(blk)
    t1 = t0 .+ [0.05, -0.03, 0.04, 0.02, -0.01]
    l0 = logjoint(st, input, D).logpi
    st2 = deepcopy(st)
    st2.state_theta[j] = Theta(beta=CM.collapsed_beta(blk, t1), Sigma=CM.collapsed_sigma(blk, t1))
    l1 = logjoint(st2, input, D).logpi
    dt = CM.collapsed_logtarget(blk, t1, input) - CM.collapsed_logtarget(blk, t0, input)
    chk(abs((l1 - l0) - dt) < 1e-8, @sprintf("log joint change %.10f == collapsed log target change %.10f", l1 - l0, dt))
    th = st.state_theta[j]
    pbz = CM.PriorBeta(zeros(length(th.beta)), Matrix(1.0I, length(th.beta), length(th.beta)), false)
    lo = CM.obsdata_logpost(CM.obsdata_pack(th.beta, th.Sigma), input.data.X, input.data.W, input.data.y.a, input.data.d,
                            pbz, rp; idx=st.state_dp.members[j]) - logpdf(MvNormal(zeros(length(th.beta)), 1.0I), th.beta)
    ## my per-cluster f (Sigma part) + likelihood
    stj = deepcopy(st)
    keepj = [k == j ? stj.state_dp.njs[k] : 0 for k in eachindex(stj.state_dp.njs)]
    sone = GibbsState(stj.state_data, CM.StateDP(stj.state_dp.J, stj.state_dp.labels, keepj, stj.state_dp.ws, stj.state_dp.alpha,
                      stj.state_dp.eta, stj.state_dp.members), stj.state_theta, stj.state_sampler, stj.state_hyper)
    lj = logjoint(sone, input, D)
    pos = D.cidx[D.icidx]
    la = sum(logpdf(Normal(st.state_hyper.m[l], sqrt(st.state_hyper.tau2[l])), th.beta[pos[l]]) for l in 1:3)
    chk(abs((lj.f - la + lj.lik) - lo) < 1e-8, @sprintf("Sigma prior (delta, eta) + likelihood %.8f == obsdata_logpost %.8f", lj.f - la + lj.lik, lo))
    ## (f) the scale path at eps = 0 is the log joint; the holds hold
    v, _, _, _ = scale_path(st, input, D, [0.0])
    chk(abs(v[1] - l0) < 1e-9, "scale path at eps = 0 == log joint")
    gp = gamma_pos(input, D)
    g = st.state_theta[1].beta[D.gidx][1:length(gp)] .+ 0.1
    hm = copy(st.state_hyper.m)
    diag_sweep!(Xoshiro(3), st, input, D; sweep=Mt + 1, hold_gamma=g, hold_hyper=true)
    chk(st.state_theta[1].beta[gp] == g && st.state_hyper.m == hm &&
        all(st.state_theta[k].beta[D.gidx] == st.state_theta[1].beta[D.gidx] for k in 1:st.state_dp.J),
        "hold_gamma / hold_hyper keep gamma and m; b shared across clusters")
    lab = copy(st.state_dp.labels)
    diag_sweep!(Xoshiro(4), st, input, D; sweep=Mt + 2, labels=false)
    chk(st.state_dp.labels == lab, "labels = false keeps the partition")
    ## (h) review fix (2026-12-04): the gamma-held draw of the outcome slopes. (P, s) reproduce
    ## update_global_slopes!'s draw; the conditional moments of slopes_given_gamma_moments equal the
    ## covariance form of the joint full conditional N(P^-1 s, P^-1) given b[1:p] = g; and
    ## update_slopes_given_gamma! draws mean + C.U \ z with those moments
    sb = deepcopy(st)
    CM.sync_hyper!(sb, D)
    P, s = slopes_precision(sb, D)
    Cj = cholesky(Symmetric(P))
    s3 = deepcopy(sb)
    CM.update_global_slopes!(Xoshiro(11), s3, D)
    bref = Cj \ s + Cj.U \ randn(Xoshiro(11), length(s))
    rel(a, b) = maximum(abs, a - b) / maximum(abs, b)
    chk(rel(s3.state_theta[1].beta[D.gidx], bref) < 1e-10, "slopes_precision (P, s) reproduces update_global_slopes!")
    pg = length(gp)
    mu = Cj \ s
    Sg = Matrix(inv(Symmetric(P)))
    o = (pg + 1):length(s)
    g2 = mu[1:pg] .+ 0.2
    mc = mu[o] + Sg[o, 1:pg] * (Sg[1:pg, 1:pg] \ (g2 - mu[1:pg]))
    Vc = Sg[o, o] - Sg[o, 1:pg] * (Sg[1:pg, 1:pg] \ Sg[1:pg, o])
    mo, Co = slopes_given_gamma_moments(P, s, g2)
    chk(rel(mo, mc) < 1e-8 && rel(Matrix(inv(Co)), Vc) < 1e-8,
        @sprintf("gamma-held conditional mean and covariance == joint full conditional's (rel. err. %.1e, %.1e)", rel(mo, mc), rel(Matrix(inv(Co)), Vc)))
    s4 = deepcopy(sb)
    update_slopes_given_gamma!(Xoshiro(12), s4, D, g2)
    chk(rel(s4.state_theta[1].beta[D.gidx], vcat(g2, mo + Co.U \ randn(Xoshiro(12), length(o)))) < 1e-10,
        "update_slopes_given_gamma! draws from those moments")
    ## (g) T_t on a toy path
    sep = vcat(fill(0.5, 150), fill(0.01, 150), fill(0.2, 99), [0.05], fill(0.2, 120), fill(0.0, 10))
    ti = trap_indicator(sep)
    chk(ti.events == [(250, :exit), (500, :enter)], "trap indicator events $(ti.events)")
    sh = vcat(fill(0.2, 50), fill(0.05, 300))      # never below 0.03: stays "in T" by hysteresis only
    th_ = trap_indicator(sh)
    chk(hysteresis_only(sh, th_.T; after=100) && !hysteresis_only(sep, ti.T; after=100), "hysteresis_only flags a start-in-T artefact")
    println(isempty(fails) ? "selftest: all passed" : "selftest: $(length(fails)) FAILED")
    return isempty(fails)
end

## --------------------------------------------------------------------------- #
## gate

function gate()
    tasks = tasks_of("D1")
    rows = done_rows("D1")
    bad = 0
    for t in tasks
        k = taskkey(t)
        r = get(rows, k, nothing)
        if r === nothing
            println("MISSING D1 ", k); bad += 1
        else
            ex = Dict(String(a[1]) => String(a[2]) for a in (split(x, "=") for x in split(r[21], ";") if occursin("=", x)))
            m = get(ex, "match", "NA")
            m == "1" || (println("NOMATCH D1 ", k, " match=", m, " mine=", get(ex, "mine", ""), " 6d=", get(ex, "6d", "")); bad += 1)
        end
    end
    println(bad == 0 ? "gate: all $(length(tasks)) D1 chains reproduce 6d bit for bit" : "gate: FAILED ($bad of $(length(tasks)))")
    return bad == 0
end

## --------------------------------------------------------------------------- #
## main

if EXP == "selftest"
    fill_caches()
    exit(selftest() ? 0 : 1)
elseif EXP == "gate"
    exit(gate() ? 0 : 1)
end

const RUNNERS = Dict("D1" => run_D1, "D2" => run_D2, "D3" => run_D3, "D5" => run_D5, "D6" => run_D6)
mkpath(TRACEDIR)
alltasks = tasks_of(EXP)
done = Set{String}()
for ex in unique(t[1] for t in alltasks)
    union!(done, keys(done_rows(ex)))
end
mytasks = [t for (k, t) in enumerate(alltasks) if (k - 1) % NSHARD == SHARD - 1 && !(taskkey(t) in done)]
println("phase7_diag $EXP (M = $M): $(length(alltasks)) tasks, $(length(mytasks)) to run in shard $SHARD/$NSHARD")
flush(stdout)
fill_caches()
tc = @elapsed compile_run()
@printf("compile run %.0f s\n", tc); flush(stdout)

for t in mytasks
    if isfile(joinpath(TRACEDIR, "STOP"))
        println("STOP file found in $TRACEDIR: stopping before ", taskkey(t)); flush(stdout)
        break
    end
    try
        RUNNERS[t[1]](t)
    catch err
        err isa InterruptException && rethrow()
        println("FAILED ", taskkey(t), ": ", sprint(showerror, err, catch_backtrace())[1:min(end, 3000)])
    end
    flush(stdout)
end
println("phase7_diag $EXP shard $SHARD/$NSHARD: finished")
