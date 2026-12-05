# bench/phase7_diag_summary.jl -- Phase 7 stage 1: the pre-stated decision rules R1, R2, R3 (with
# the D3 trigger), R5, R6 of docs/briefs/phase7_brief.md section 2, applied to the traces of
# bench/phase7_diag.jl. Written before the run. Reads <tracedir>/{D1,D2,D3,D5,D6}/*.jls (whatever
# exists); writes the report to `out` and, when the D3 trigger fires and D3 has not run yet,
# <tracedir>/D3_reps.txt (removed when the trigger does not fire).
#
#   julia --project=. bench/phase7_diag_summary.jl [tracedir=bench/logs/phase7_diag] [out=bench/phase7_diag_summary.md]
#
# Definitions (brief section 2, pre-stated):
#   T_t      enter when the separated share is > 0.10 for 100 consecutive sweeps, exit when it is
#            < 0.03 for 100 consecutive sweeps; every chain starts in T (T_0 = 1). Event times are
#            the sweeps completing the 100-sweep runs.
#   S_t      the secondary order parameters: tau2_d > 4 or ||gamma|| > 1.3 (saved draws).
#   burn-in  the first 25% of the run (sweeps 1-1500), as 6d; "post-burn-in" = sweeps 1501-6000.
#   R1       stuck rep: PATE or PATU R-hat > 1.1 (the D1 replay, = 6d). Trapped: some chain in T for
#            more than 20% of its post-burn-in sweeps; else slow. Slow >= 40% of stuck: (i) is a
#            co-primary target.
#   R2 (D2)  rho = ESS_frozen / ESS_full per rep; median over the slow reps: >= 3 partition,
#            <= 1.5 within the partition, else both.
#   R3       G detected if D1 has >= 3 entries into T after sweep 1000, each lasting >= 500 sweeps.
#            Then D3 runs, and k_TU, k_UT and pi_T ~ k_UT / (k_UT + k_TU) [VERIFY: two-state
#            approximation] are reported. Escape-time log-survival from D1 is always reported.
#   R5 (D5)  barrier > 20 nats along the refitted scale path in >= 2/3 of states: the partition and
#            the scale lock each other; the joint reset staying out of T in >= 2/3 of chains supports F1-s.
#   R6 (D6)  valid only if arm 0 has >= 6 chains in T (of 56); an arm with <= 1/3 of arm 0's count is
#            a cheap burn-in remedy (F6).
#   T vs S   if T_t and S_t disagree on more than 10% of chain-time, R1 and R3 use the union T or S.
#
# Operational choices that are MY INTERPRETATION of the brief (flagged in the report too):
#   (a) the T-vs-S agreement is measured at the saved draws of D1 after sweep 1000 (the window in
#       which R1 and R3 use T); the union is taken per saved draw, without hysteresis.
#   (b) R3 counts entries (completion sweep > 1000) over all D1 chains; a spell censored at the end
#       of the chain qualifies when its observed length is >= 500. The D3 reps are those with any
#       entry after sweep 1000 (any length), at most 14, ordered by qualifying entries, then entries.
#   (c) R2 uses rho = min(ESS PATE, ESS PATU) frozen / min(...) full, the bulk ESS of the single
#       chain; per-estimand ratios are reported too. IATs (sweeps) = 3 x draws / ESS of the raw trace.
#   (d) R5: the barrier of a state = log pi(state) - min of the path over eps between 0 and eps*,
#       eps* = log(||gamma_ref|| / ||gamma||) (gamma_ref the reference chain's posterior mean, the
#       target of the joint reset). Review fix (2026-12-04): the refitted path (a_d re-optimized, not
#       scaled) uses the (p + 3) eps Jacobian and is measured from its own value at eps = 0; the rule
#       needs BOTH it and its Laplace version over the a_d's to exceed 20 nats. The (K + p + 3) eps
#       refitted path from the state's log pi is reported descriptively. The rule is applied to the
#       states in T at their sweep (all states if none).
#       "Stays out of T": with T_0 = 1 at the reset, the chain exits, never re-enters, and is out at
#       the end of the 3000 sweeps.
#   (e) R6: "in T after sweep 1500" = T_t = 1 at some sweep in 1501-6000. Also reported: T at sweep
#       1500, and T for more than 20% of sweeps 1501-6000.
#   (f) "D1: b or tau2 alone, not the partition, holds chains in T" (section 3 stop row).
#       Review fix (2026-12-04), replacing the threshold-based version:
#       - only escapes (first exits from T) after the burn-in, i.e. chains held in T > 1500 sweeps;
#       - threshold-free crossing times: for the separated share, log tau2_d and log ||gamma|| (saved
#         draws, ~100-sweep moving average), the last passage through the halfway level between the
#         in-T median (first half of sweeps 100 to ex-200) and the post-escape median (ex+200 to ex+1500);
#       - lead = crossing(share) - crossing(scale), scale = the earlier of the two scale series;
#         classes "scale first, partition follows" (100 <= lead <= 500), "together" (|lead| < 100),
#         "partition first" (lead <= -100), "partition persists" (lead > 500);
#       - FIRES (stop and re-plan) only if (D1) >= 5 classifiable late escapes with >= 2/3 "scale
#         first, partition follows" AND (D5) the pure-path barrier is < 20 nats in >= 2/3 of the
#         in-T states (the scale can move with the partition fixed). The D5 joint reset outcome is
#         reported here too (an escaping reset is evidence for "the scale alone").
#       Also reported: each scale series separately, all escapes (descriptive), and the chain-time
#       shares of S without T and T without S.
#   Review fixes (2026-12-04) also: R1 printed under T alone when the union is used; chains in T
#   after sweep 1000 only by the start-in-T hysteresis (share never > 0.10 after sweep 1000) are
#   flagged "h" in R1 (with R1 also given counting them as not in T) and counted separately in R6;
#   R5 uses the (p + 3) eps refitted path and its Laplace version (see (d)).
include(joinpath(@__DIR__, "phase7_diag_lib.jl"))

const ARGD = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
const TRACEDIR = get(ARGD, "tracedir", "bench/logs/phase7_diag")
const OUT = get(ARGD, "out", "bench/phase7_diag_summary.md")

io = IOBuffer()
pr(args...) = (print(io, args...); print(args...))
prln(args...) = (println(io, args...); println(args...))
medf(v) = isempty(v) ? NaN : median(v)
fmt(x; d=2) = x === nothing || (x isa Real && !isfinite(x)) ? "NA" : x isa Integer ? string(x) : @sprintf("%.*f", d, x)

function load_dir(exp)
    dir = joinpath(TRACEDIR, exp)
    res = Dict{Tuple,Any}()
    isdir(dir) || return res
    for f in readdir(dir; join=true)
        (endswith(f, ".jls") && !startswith(basename(f), "labels_")) || continue
        d = deserialize(f)
        m = d.meta
        res[haskey(m, :arm) ? (m.r2, m.rep, m.ch, m.arm) : (m.r2, m.rep, m.ch)] = d
    end
    return res
end

col(d, nm) = Float64.(d.S[:, findfirst(==(nm), d.scols)])
gcols(d) = [k for (k, nm) in enumerate(d.scols) if startswith(nm, "gamma")]

prln("# Phase 7 stage 1: diagnosis summary\n")
prln("Generated by `bench/phase7_diag_summary.jl` from `$TRACEDIR`. Rules as pre-stated in ",
     "`docs/briefs/phase7_brief.md` section 2; operational choices (a)-(f) in the script header are ",
     "the implementer's interpretation.\n")

D1 = load_dir("D1")
if isempty(D1)
    prln("No D1 traces: nothing to summarize.")
    write(OUT, take!(io)); exit(0)
end
M1 = first(values(D1)).meta.M
const SC = M1 / 6000
sc(x) = SC == 1 ? x : max(THIN, THIN * round(Int, x * SC / THIN))   # exact at full length
BURN = (M1 ÷ THIN ÷ 4) * THIN
AFTER = sc(1000)
SPELL = sc(500)
LEAD = sc(100)
SC != 1 && prln("**Smoke-test scale: M = $M1; thresholds scaled by $(SC) (burn-in $BURN, entries after $AFTER, spells >= $SPELL, lead >= $LEAD).**\n")

nexp1 = sum(length(vcat(trapped_reps(r2), SLOW[r2], OKREPS[r2])) * 4 for r2 in R2S)
prln("D1 chains: $(length(D1)) of $nexp1; bit-for-bit with 6d: ",
     count(d -> d.meta.match === true, values(D1)), " match, ", count(d -> d.meta.match === false, values(D1)), " differ, ",
     count(d -> d.meta.match === missing, values(D1)), " not checked (M != 6000).\n")

## --------------------------------------------------------------------------- #
## per-chain T, S

chains = sort(collect(keys(D1)))
TI = Dict(k => trap_indicator(D1[k].sep_sweep) for k in chains)
Sd(d) = (col(d, "t2_d") .> 4) .| (col(d, "gnorm") .> 1.3)

## (a) agreement at the saved draws after sweep AFTER
nd = ndis = 0
conf = zeros(Int, 2, 2)
for k in chains
    d = D1[k]
    w = findall(>(AFTER), d.sweeps)
    Tt = TI[k].T[d.sweeps[w]]
    St = Sd(d)[w]
    for (a, b) in zip(Tt, St)
        conf[a + 1, b + 1] += 1
    end
end
nd = sum(conf); ndis = conf[1, 2] + conf[2, 1]
dis = ndis / nd
USE_UNION = dis > 0.10
prln("## T_t against S_t = (tau2_d > 4 or ||gamma|| > 1.3)\n")
prln("Saved draws after sweep $AFTER, all D1 chains (rows T, columns S):\n")
prln("| | S = 0 | S = 1 |\n|---|---|---|\n| T = 0 | $(conf[1,1]) | $(conf[1,2]) |\n| T = 1 | $(conf[2,1]) | $(conf[2,2]) |\n")
prln("Disagreement: ", fmt(100dis; d=1), "% of chain-time. ",
     USE_UNION ? "**More than 10%: R1 and R3 use the union T or S (per saved draw).**" : "At most 10%: R1 and R3 use T_t.", "\n")

## the indicator used by R1 / R3, at sweep resolution (T) or saved-draw resolution (union)
function rule_indicator(k, union::Bool=USE_UNION)
    d = D1[k]
    if union
        return (t=Int.(d.sweeps), x=TI[k].T[d.sweeps] .| Sd(d))
    else
        return (t=collect(1:length(TI[k].T)), x=TI[k].T)
    end
end
## spells of a 0/1 series that start with a 0 -> 1 transition after `after` (T: use the events instead)
function series_spells(t, x, after)
    sp = NamedTuple{(:entry, :dur, :censored),Tuple{Int,Int,Bool}}[]
    for i in 2:length(x)
        (x[i] && !x[i - 1] && t[i] > after) || continue
        j = findnext(!, x, i)
        push!(sp, j === nothing ? (entry=t[i], dur=t[end] - t[i], censored=true) : (entry=t[i], dur=t[j] - t[i], censored=false))
    end
    return sp
end
rule_spells(k) = USE_UNION ? (ri = rule_indicator(k); series_spells(ri.t, ri.x, AFTER)) :
                             [s for s in entry_spells(TI[k].events, length(TI[k].T)) if s.entry > AFTER]
function rule_frac_post(k, union::Bool=USE_UNION)
    ri = rule_indicator(k, union)
    w = findall(>(BURN), ri.t)
    return mean(ri.x[w])
end

## review fix (2026-12-04): chains "in T" after sweep AFTER only through the start-in-T hysteresis
## (the share never exceeds 0.10 after sweep AFTER); flagged "h" in R1 and reported separately
HYST = Set(k for k in chains if hysteresis_only(D1[k].sep_sweep, TI[k].T; after=AFTER))

## --------------------------------------------------------------------------- #
## R1. Review fixes (2026-12-04): when the union is used, R1 is also printed under T alone; chains
## in T by hysteresis only are flagged "h", and R1 is also given with their T share set to 0.

function r1_table(union::Bool)
    prln("### R1 under ", union ? "the union T or S" : "T alone", "\n")
    prln("| r2 | rep | 6d class | R-hat PATE | R-hat PATU | stuck | chain T share (post-burn-in; h: hysteresis only) | R1 class | R1 class, h chains as not in T |\n|---|---|---|---|---|---|---|---|---|")
    nstuck = ntr = nsl = nsl_h = 0
    for (r2, rep) in sort(unique((k[1], k[2]) for k in chains))
        ks = [(r2, rep, ch) for ch in 1:4 if haskey(D1, (r2, rep, ch))]
        length(ks) == 4 || (prln("| $r2 | $rep | $(repclass(r2, rep)) | | | | only $(length(ks)) chains | | |"); continue)
        rp = rhat([D1[k].effects.pate for k in ks]); ru = rhat([D1[k].effects.patu for k in ks])
        stuck = max(rp, ru) > 1.1
        fr = [rule_frac_post(k, union) for k in ks]
        frh = [k in HYST ? 0.0 : f for (k, f) in zip(ks, fr)]
        cls = !stuck ? "not stuck" : any(>(0.20), fr) ? "trapped" : "slow"
        clsh = !stuck ? "not stuck" : any(>(0.20), frh) ? "trapped" : "slow"
        nstuck += stuck; ntr += cls == "trapped"; nsl += cls == "slow"; nsl_h += clsh == "slow"
        prln("| $r2 | $rep | $(repclass(r2, rep)) | $(fmt(rp; d=3)) | $(fmt(ru; d=3)) | $(Int(stuck)) | ",
             join([fmt(f) * (k in HYST ? "h" : "") for (k, f) in zip(ks, fr)], " "), " | $cls | $clsh |")
    end
    prln()
    r1 = nstuck == 0 ? NaN : nsl / nstuck
    prln("Stuck reps: $nstuck (trapped $ntr, slow $nsl). Slow share ", fmt(100r1; d=1), "% (with h chains as not in T: ",
         fmt(nstuck == 0 ? NaN : 100nsl_h / nstuck; d=1), "%). ",
         "**R1", union ? " (union)" : "", ": ", isnan(r1) ? "no stuck reps" : r1 >= 0.4 ? "slow >= 40% of stuck: (i) is a co-primary target." :
         "slow < 40% of stuck: (ii) is the primary target.", "**\n")
end

prln("## R1: trapped vs slow among the stuck reps (D1)\n")
prln("Chains in T after sweep $AFTER by hysteresis only (share never > 0.10 after sweep $AFTER): ",
     isempty(HYST) ? "none" : join(["$(k[1]):$(k[2]):$(k[3])" for k in sort(collect(HYST))], " "), ".\n")
r1_table(USE_UNION)
USE_UNION && r1_table(false)

## --------------------------------------------------------------------------- #
## escape times

prln("## Escape from the initial phase (D1; T_0 = 1)\n")
esc = [(first_exit(TI[k].events), k) for k in chains]
times = [e[1] === nothing ? M1 + 1 : e[1] for e in esc]
evt = [e[1] !== nothing for e in esc]
prln("Escaped: $(count(evt)) of $(length(evt)); never escaped: ", join(["$(k[1]):$(k[2]):$(k[3])" for (e, k) in esc if e === nothing], " "), "\n")
## Kaplan-Meier (censoring only at the end of the chain: S(t) = share not escaped by t)
grid = [sc(x) for x in (100, 250, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000, 6000)]
prln("| sweep | S(t) | log S(t) | hazard per 1000 sweeps since the previous row |\n|---|---|---|---|")
prev = 0
for g in grid
    s = count(>(g), times) / length(times)
    atrisk = count(>(prev), times)
    ev = count(t -> prev < t <= g, times)
    expo = sum(clamp(t, prev, g) - prev for t in times if t > prev; init=0)
    prln("| $g | $(fmt(s; d=3)) | $(s > 0 ? fmt(log(s); d=2) : "-Inf") | $(expo > 0 ? fmt(1000ev / expo; d=3) : "NA") (", ev, " of ", atrisk, ") |")
    global prev = g
end
prln()
for cls in ("trapped", "slow", "ok")
    ts = [times[i] for (i, k) in enumerate(chains) if repclass(k[1], k[2]) == cls]
    isempty(ts) && continue
    prln("- $cls reps: escape-time quartiles ", join(fmt.(quantile(Float64.(ts), [0.25, 0.5, 0.75]); d=0), ", "),
         " (", count(>(M1), ts), " of ", length(ts), " censored at $M1)")
end
prln("\nA falling hazard across rows (a fast majority plus a slow tail) means heterogeneous escape rates (brief R3): then no single k_TU is representative.\n")

## --------------------------------------------------------------------------- #
## R3 and the D3 trigger

prln("## R3: entries into T after sweep $AFTER (D1)\n")
allsp = [(k, s) for k in chains for s in rule_spells(k)]
qual = [(k, s) for (k, s) in allsp if s.dur >= SPELL]
indet = [(k, s) for (k, s) in allsp if s.dur < SPELL && s.censored]
if isempty(allsp)
    prln("No entries.\n")
else
    prln("| r2 | rep | ch | entry sweep | duration | censored | >= $SPELL |\n|---|---|---|---|---|---|---|")
    for (k, s) in allsp
        prln("| $(k[1]) | $(k[2]) | $(k[3]) | $(s.entry) | $(s.dur) | $(Int(s.censored)) | $(Int(s.dur >= SPELL)) |")
    end
    prln()
end
postsw = sum(max(0, length(TI[k].T) - AFTER) for k in chains)
G = length(qual) >= 3
prln("Entries: $(length(allsp)); lasting >= $SPELL sweeps: $(length(qual)); censored shorter (indeterminate): $(length(indet)); ",
     "over $postsw chain-sweeps after sweep $AFTER. **R3 / D3 trigger: ", G ? "FIRES (>= 3 qualifying entries): G is detected at the D1 level; run D3." :
     "does not fire (< 3 qualifying entries): 'artifact' and 'unresolved' lead to the same action; no mass bound is claimed.", "**\n")
d3file = joinpath(TRACEDIR, "D3_reps.txt")
D3 = load_dir("D3")
if G
    byrep = Dict{Tuple{Float64,Int},Tuple{Int,Int}}()
    for (k, s) in allsp
        q, a = get(byrep, (k[1], k[2]), (0, 0))
        byrep[(k[1], k[2])] = (q + (s.dur >= SPELL), a + 1)
    end
    sel = sort(collect(keys(byrep)); by=r -> (-byrep[r][1], -byrep[r][2], r[1], r[2]))
    sel = sel[1:min(14, length(sel))]
    if isempty(D3)
        open(d3file, "w") do f
            for (r2, rep) in sel
                println(f, r2, " ", rep)
            end
        end
        prln("D3 reps written to `$d3file`: ", join(["$(r[1]):$(r[2])" for r in sel], " "), "\n")
    end
else
    isfile(d3file) && isempty(D3) && rm(d3file)
end
if !isempty(D3)
    prln("### D3: 12,000 more sweeps from D1's end state\n")
    ## primary: D3 alone (every chain past its D1 run); secondary: D1 after sweep AFTER plus D3
    ## (which also counts late escapes from the initial phase as T -> U transitions)
    cnt = Dict(:d3 => zeros(Int, 4), :pooled => zeros(Int, 4))   # sweeps in T, sweeps out, exits, entries
    prln("| r2 | rep | ch | T at D1 end | entries | exits | sweeps in T | T at end |\n|---|---|---|---|---|---|---|---|")
    for k in sort(collect(keys(D3)))
        haskey(TI, k) || continue
        t1 = TI[k]
        ti = trap_indicator(D3[k].sep_sweep; T0=t1.T[end], hi0=t1.hi, lo0=t1.lo)
        for (nm, x, prevx) in ((:d3, ti.T, t1.T[end]), (:pooled, vcat(t1.T[(AFTER + 1):end], ti.T), t1.T[AFTER]))
            en = ex = 0
            for v in x
                en += v && !prevx; ex += !v && prevx; prevx = v
            end
            cnt[nm] .+= [count(x), count(!, x), ex, en]
        end
        prln("| $(k[1]) | $(k[2]) | $(k[3]) | $(Int(t1.T[end])) | $(count(e -> e[2] == :enter, ti.events)) | ",
             "$(count(e -> e[2] == :exit, ti.events)) | $(count(ti.T)) | $(Int(ti.T[end])) |")
    end
    prln()
    for (nm, lab) in ((:d3, "D3 alone (primary)"), (:pooled, "D1 after sweep $AFTER plus D3"))
        nT, nU, kTU, kUT = cnt[nm]
        rTU = nT > 0 ? kTU / nT : NaN; rUT = nU > 0 ? kUT / nU : NaN
        prln("- $lab: $kTU exits in $nT sweeps in T, k_TU = $(fmt(rTU; d=6)) per sweep; $kUT entries in $nU sweeps out of T, ",
             "k_UT = $(fmt(rUT; d=6)) per sweep; pi_T ~ k_UT / (k_UT + k_TU) = ", fmt(rUT / (rUT + rTU); d=4),
             " **[VERIFY: the two-state approximation needs fast mixing within each state]**.")
    end
    prln()
end

## --------------------------------------------------------------------------- #
## IATs

prln("## Integrated autocorrelation times (D1, post-burn-in, in sweeps)\n")
traces(d) = (post = findall(>(BURN), d.sweeps);
    (PATE=d.effects.pate, PATU=d.effects.patu, k5=col(d, "k5")[post], logtau2d=log.(col(d, "t2_d")[post]),
     gnorm=col(d, "gnorm")[post], alpha=col(d, "alpha")[post], logpi=d.LP[post, 1]))
nms = (:PATE, :PATU, :k5, :logtau2d, :gnorm, :alpha, :logpi)
prln("| group | chains | ", join(string.(nms), " | "), " |\n|---|---|", repeat("---|", length(nms)))
groups = [("trapped chains (6d)", k -> D1[k].meta.trapped6d), ("other chains of trapped reps", k -> repclass(k[1], k[2]) == "trapped" && !D1[k].meta.trapped6d),
          ("slow reps", k -> repclass(k[1], k[2]) == "slow"), ("OK reps", k -> repclass(k[1], k[2]) == "ok")]
IAT = Dict(k => (tr = traces(D1[k]); Dict(nm => iat_sweeps(getfield(tr, nm)) for nm in nms)) for k in chains)
for (g, f) in groups
    ks = filter(f, chains)
    isempty(ks) && continue
    prln("| $g | $(length(ks)) | ", join([fmt(medf(filter(isfinite, [IAT[k][nm] for k in ks])); d=0) for nm in nms], " | "), " |")
end
prln("\nMedians over chains; IAT = 3 x draws / ESS (raw trace, `ess_mean`).\n")

## --------------------------------------------------------------------------- #
## (f) b or tau2 alone. Review fix (2026-12-04): only escapes after the burn-in (chains held in T for
## more than 1500 sweeps); threshold-free crossing times; the stop also needs D5.

prln("## Does b or tau2 alone, not the partition, hold chains in T? (D1 + D5; interpretation (f))\n")
SMW = max(3, round(Int, 33 * SC))          # moving-average window, saved draws (~100 sweeps)
WIN = sc(1500)                             # post-escape median window [ex + GAP, ex + WIN]
T0W = sc(100)                              # the in-T window starts at sweep T0W
GAP = sc(200)
LMAX = sc(500)
movavg(x, w) = (h = w ÷ 2; [mean(x[max(1, i - h):min(end, i + h)]) for i in eachindex(x)])
## crossing time of a smoothed series around the exit ex (the first exit, so the chain is in T on
## [1, ex]): the sweep after the last saved draw in [T0W, ex + GAP] on the in-T side of the halfway
## level between the in-T median (the first half of the draws in [T0W, ex - GAP], surely trapped)
## and the post-escape median ([ex + GAP, ex + WIN]); nothing when either has < 10 draws or the
## medians are equal
function crossing(sw, x, ex)
    xs = movavg(x, SMW)
    iT0 = findall(s -> T0W <= s <= ex - GAP, sw)
    iT = iT0[1:(length(iT0) ÷ 2)]
    iU = findall(s -> ex + GAP <= s <= ex + WIN, sw)
    (length(iT) >= 10 && length(iU) >= 10) || return nothing
    mT, mU = median(xs[iT]), median(xs[iU])
    mT == mU && return nothing
    h = (mT + mU) / 2
    inT(v) = mT > mU ? v > h : v < h
    iw = findall(s -> T0W <= s <= ex + GAP, sw)
    last_ = findlast(i -> inT(xs[i]), iw)
    return last_ === nothing ? Float64(sw[iw[1]]) : (last_ == length(iw) ? Float64(sw[iw[end]]) : Float64(sw[iw[last_ + 1]]))
end
fclass(l) = l >= LEAD && l <= LMAX ? 1 : abs(l) < LEAD ? 2 : l <= -LEAD ? 3 : 4
fres = []
for k in chains
    ex = first_exit(TI[k].events)
    ex === nothing && continue
    d = D1[k]
    sw = Int.(d.sweeps)
    cs = crossing(sw, col(d, "sep"), ex)
    ct = crossing(sw, log.(col(d, "t2_d")), ex)
    cg = crossing(sw, log.(col(d, "gnorm")), ex)
    push!(fres, (k=k, ex=ex, c_sep=cs, c_tau=ct, c_gam=cg))
end
lead_of(r, f) = (r.c_sep === nothing || f(r) === nothing) ? nothing : r.c_sep - f(r)
scalelead(r) = (lt = lead_of(r, x -> x.c_tau); lg = lead_of(r, x -> x.c_gam);
                lt === nothing && lg === nothing ? nothing : max(something(lt, -Inf), something(lg, -Inf)))
prln("Escapes after sweep $BURN (chains held in T > $BURN sweeps). Crossing time: the last passage of the smoothed ",
     "series ($SMW-draw moving average) through the halfway level between its in-T median (the first half of sweeps $T0W to ex - $GAP) ",
     "and its post-escape median (ex + $GAP to ex + $WIN). Lead = crossing(separated share) - crossing(scale): ",
     "positive means the scale crossed first. Scale = the earlier of log tau2_d and log ||gamma||.\n")
prln("| scale series | escapes after $BURN | classifiable | scale first, partition follows ($LEAD <= lead <= $LMAX) | together (abs(lead) < $LEAD) | partition first (lead <= -$LEAD) | partition persists (lead > $LMAX) | median lead |\n|---|---|---|---|---|---|---|---|")
late = [r for r in fres if r.ex > BURN]
cls_scale = Int[]
for (nm, f) in (("scale (earlier of the two)", scalelead), ("log tau2_d", r -> lead_of(r, x -> x.c_tau)), ("log ||gamma||", r -> lead_of(r, x -> x.c_gam)))
    l = Float64[x for x in (f(r) for r in late) if x !== nothing]
    cl = fclass.(l)
    nm == "scale (earlier of the two)" && append!(cls_scale, cl)
    prln("| $nm | $(length(late)) | $(length(l)) | $(count(==(1), cl)) | $(count(==(2), cl)) | $(count(==(3), cl)) | $(count(==(4), cl)) | $(fmt(medf(l); d=0)) |")
end
lall = Float64[x for x in (scalelead(r) for r in fres) if x !== nothing]
prln("\nAll escapes (descriptive): $(length(fres)), classifiable $(length(lall)), scale first $(count(==(1), fclass.(lall))), ",
     "together $(count(==(2), fclass.(lall))), partition first $(count(==(3), fclass.(lall))), persists $(count(==(4), fclass.(lall))).\n")
sT = sS = nall = 0
for k in chains
    d = D1[k]
    w = findall(>(AFTER), d.sweeps)
    Tt = TI[k].T[d.sweeps[w]]; St = Sd(d)[w]
    global sT += count(Tt .& .!St); global sS += count(St .& .!Tt); global nall += length(w)
end
prln("After sweep $AFTER: S without T on ", fmt(100sS / max(nall, 1); d=1), "% and T without S on ", fmt(100sT / max(nall, 1); d=1),
     "% of chain-time.\n")
D1_F = length(cls_scale) >= 5 && count(==(1), cls_scale) >= 2 / 3 * length(cls_scale)
## the D5 condition: the scale can move with the partition fixed (pure-path barrier < 20 nats in
## >= 2/3 of in-T states); and the D5 reset, an escape being evidence for "the scale alone"
D5f = load_dir("D5")
if isempty(D5f)
    D5_F = false
    prln("D5: no traces yet: the stop cannot fire before D5 has run.\n")
else
    st5 = [x for d in values(D5f) for x in d.profiles if x.inT]
    sh5 = count(x -> x.barrier_pure < 20, st5) / max(length(st5), 1)
    D5_F = !isempty(st5) && sh5 >= 2 / 3
    nres = length(D5f); nout5 = count(d -> d.reset.stays_out, values(D5f)); nex5 = count(d -> d.reset.exit !== nothing, values(D5f))
    prln("D5: pure-path barrier < 20 nats in ", count(x -> x.barrier_pure < 20, st5), " of ", length(st5), " in-T states (",
         fmt(100sh5; d=0), "%). Joint reset (the scale moved with the partition fixed): ", nex5, " of ", nres, " chains exit T, ",
         nout5, " stay out (an escaping reset is evidence for 'the scale alone').\n")
end
FIRE_F = D1_F && D5_F
prln("**Check (f): D1 part ", D1_F ? "met" : "not met", " (>= 5 classifiable escapes after sweep $BURN, >= 2/3 'scale first, partition follows'); ",
     "D5 part ", isempty(D5f) ? "pending" : D5_F ? "met" : "not met", " (pure-path barrier < 20 nats in >= 2/3 of in-T states). ",
     FIRE_F ? "FIRES: b or tau2 alone holds chains in T. STOP AND RE-PLAN (brief section 7)." : "Does not fire.", "**\n")

## --------------------------------------------------------------------------- #
## R2 (D2)

D2 = load_dir("D2")
prln("## R2: frozen partition (D2)\n")
if isempty(D2)
    prln("No D2 traces.\n")
else
    prln("| r2 | rep | class | ESS/1000 PATE full | frozen | ESS/1000 PATU full | frozen | IAT PATE full | frozen | rho PATE | rho PATU | rho (min) |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    rho = Dict{String,Vector{Float64}}("slow" => Float64[], "ok" => Float64[])
    for (r2, rep) in sort(unique((k[1], k[2]) for k in keys(D2)))
        (haskey(D2, (r2, rep, 1, "full")) && haskey(D2, (r2, rep, 1, "frozen"))) || continue
        fu, fr = D2[(r2, rep, 1, "full")], D2[(r2, rep, 1, "frozen")]
        L = fu.meta.M / 1000
        ep, eu = ess1(fu.effects.pate), ess1(fu.effects.patu)
        fp, fuu = ess1(fr.effects.pate), ess1(fr.effects.patu)
        rmin = min(fp, fuu) / min(ep, eu)
        cls = repclass(r2, rep)
        haskey(rho, cls) && push!(rho[cls], rmin)
        prln("| $r2 | $rep | $cls | $(fmt(ep / L; d=1)) | $(fmt(fp / L; d=1)) | $(fmt(eu / L; d=1)) | $(fmt(fuu / L; d=1)) | ",
             "$(fmt(iat_sweeps(fu.effects.pate); d=0)) | $(fmt(iat_sweeps(fr.effects.pate); d=0)) | $(fmt(fp / ep)) | $(fmt(fuu / eu)) | $(fmt(rmin)) |")
    end
    ms = isempty(rho["slow"]) ? NaN : median(rho["slow"])
    prln("\nMedian rho: slow reps ", fmt(ms), " (", length(rho["slow"]), "), OK reps ", fmt(isempty(rho["ok"]) ? NaN : median(rho["ok"])),
         " (", length(rho["ok"]), "). **R2: ", isnan(ms) ? "no slow reps" : ms >= 3 ? "median rho >= 3: the partition is the bottleneck of (i)." :
         ms <= 1.5 ? "median rho <= 1.5: the bottleneck of (i) is inside the partition (F2, then option C)." : "1.5 < median rho < 3: both.", "**\n")
end

## --------------------------------------------------------------------------- #
## R5 (D5). Review fix (2026-12-04): the rule uses barrier_rule = min of the refitted path with the
## (p + 3) eps Jacobian (from its own value at eps = 0) and its Laplace version: both must exceed
## 20 nats. The (K + p + 3) eps refitted path (from the state's log pi) is descriptive only.

D5 = load_dir("D5")
prln("## R5: scale path and joint reset (D5)\n")
if isempty(D5)
    prln("No D5 traces.\n")
else
    prln("| r2 | rep | ch | ref ch | states (in T) | median barrier: pure | refit (K+p+3) eps, descriptive | refit (p+3) eps | Laplace | both > 20 (in T) | reset: log pi change | reset exit | re-entered | stays out |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    allst, inT = [], []
    nout = 0
    for k in sort(collect(keys(D5)))
        d = D5[k]
        P = d.profiles
        append!(allst, P); append!(inT, [x for x in P if x.inT])
        rs = d.reset
        global nout += rs.stays_out
        med(f) = isempty(P) ? NaN : median([getfield(x, f) for x in P])
        prln("| $(k[1]) | $(k[2]) | $(k[3]) | $(d.ref.ch) | $(length(P)) ($(count(x -> x.inT, P))) | $(fmt(med(:barrier_pure); d=0)) | ",
             "$(fmt(med(:barrier_refit); d=0)) | $(fmt(med(:barrier_refit_p3); d=0)) | $(fmt(med(:barrier_laplace); d=0)) | ",
             "$(count(x -> x.barrier_rule > 20, P)) ($(count(x -> x.inT && x.barrier_rule > 20, P))) | ",
             "$(fmt(rs.logpi_reset - rs.logpi_orig; d=0)) | $(rs.exit === nothing ? "none" : rs.exit) | $(Int(rs.reentered)) | $(Int(rs.stays_out)) |")
    end
    base = isempty(inT) ? allst : inT
    sh = count(x -> x.barrier_rule > 20, base) / max(length(base), 1)
    prln("\nRefitted barrier > 20 nats under both the (p + 3) eps and the Laplace version in ", count(x -> x.barrier_rule > 20, base), " of ", length(base),
         isempty(inT) ? " states (no state in T: all states used)" : " states in T", " (", fmt(100sh; d=0), "%); all states: ",
         count(x -> x.barrier_rule > 20, allst), " of ", length(allst), ". Descriptive, (K + p + 3) eps refitted path > 20: ",
         count(x -> x.barrier_refit > 20, base), " of ", length(base), ".")
    prln("**R5 (barrier): ", sh >= 2 / 3 ? "> 20 nats in >= 2/3 of states: the partition and the scale lock each other; a move must change both (F1-s, or F5)." :
         "> 20 nats in < 2/3 of states: no lock along the refitted scale path.", "**")
    shr = nout / length(D5)
    prln("**R5 (reset): ", nout, " of ", length(D5), " reset chains stay out of T: ", shr >= 2 / 3 ?
         ">= 2/3: escape is reachable once the scale moves with the partition; supports F1-s." : "< 2/3: does not support F1-s.", "**\n")
end

## --------------------------------------------------------------------------- #
## R6 (D6)

D6 = load_dir("D6")
prln("## R6: burn-in holds (D6)\n")
if isempty(D6)
    prln("No D6 traces.\n")
else
    prln("| arm | chains | in T after sweep $BURN (primary) | T at sweep $BURN | T > 20% of sweeps after $BURN | union T or S after $BURN | h: in T by hysteresis only after $AFTER | primary, h chains excluded | escape median |\n|---|---|---|---|---|---|---|---|---|")
    cnt = Dict{String,Int}(); cnth = Dict{String,Int}()
    for arm in ("0", "1", "2")
        ks = [k for k in keys(D6) if k[4] == arm]
        isempty(ks) && continue
        a = b = c = u = nh = ah = 0
        es = Float64[]
        for k in ks
            d = D6[k]
            ti = trap_indicator(d.sep_sweep)
            a += any(ti.T[(BURN + 1):end]); b += ti.T[BURN]; c += mean(ti.T[(BURN + 1):end]) > 0.20
            w = findall(>(BURN), d.sweeps)
            u += any(ti.T[d.sweeps[w]] .| Sd(d)[w])
            ex = first_exit(ti.events); push!(es, ex === nothing ? Inf : ex)
            h = hysteresis_only(d.sep_sweep, ti.T; after=AFTER)     # review fix (2026-12-04)
            nh += h; ah += any(ti.T[(BURN + 1):end]) && !h
        end
        cnt[arm] = a; cnth[arm] = ah
        prln("| $arm | $(length(ks)) | $a | $b | $c | $u | $nh | $ah | $(fmt(median(es); d=0)) |")
    end
    c0 = get(cnt, "0", 0)
    valid = c0 >= 6
    prln("\n**R6: ", !valid ? "arm 0 has $c0 < 6 chains in T: inconclusive." :
         join(["arm $a: $(get(cnt, a, 0)) $(get(cnt, a, 0) <= c0 / 3 ? "<=" : ">") 1/3 of $c0$(get(cnt, a, 0) <= c0 / 3 ? ": a cheap burn-in remedy (F6)" : "")"
               for a in ("1", "2") if haskey(cnt, a)], "; "), "**\n")
    ch0 = get(cnth, "0", 0)
    prln("R6 with the hysteresis-only chains excluded (reported, no rule): ", ch0 < 6 ? "arm 0 has $ch0 < 6: inconclusive." :
         join(["arm $a: $(get(cnth, a, 0)) $(get(cnth, a, 0) <= ch0 / 3 ? "<=" : ">") 1/3 of $ch0" for a in ("1", "2") if haskey(cnth, a)], "; "), "\n")
end

prln("## Flags\n")
prln("- Interpretations (a)-(f) of the script header apply.")
USE_UNION && prln("- The union T or S was used for R1 and R3 (T and S disagree on more than 10% of chain-time).")
FIRE_F && prln("- **Check (f) fired: stop and re-plan.**")
G && prln("- **R3: G detected at the D1 level (>= 3 qualifying entries): stop and report before implementing (brief section 3).**")
any(d -> d.meta.match === false, values(D1)) && prln("- **Some D1 chains are not bit for bit with 6d: stop (brief section 7).**")

write(OUT, take!(io))
println("\nwritten to $OUT")
