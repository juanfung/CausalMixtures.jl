# bench/phase7_fl_check.jl -- Phase 7 stage 6, check B2 (docs/briefs/phase7_flip_brief.md, the adopted
# plan critique's "exact smoke check before launch"): arm G's sweeps 1..Mbase are arm F's chain, bit
# for bit. Runs F and G in one process through bench/phase7_confirm.jl's own run_chain (included as a
# library, so arm_params, the seeds and the dpm_init / dpm! calls are the harness's), at a small Mbase,
# and asserts for every k with 2k <= F's draw count that G's saved draw k equals F's saved draw 2k in
# every saved per-draw field: out_theta, out_dp, out_hyper, out_sep, out_r (G's thin is twice F's, so
# both are sweep k * thin_G). Also asserts:
#   - the hold was active in F: the saved (m, tau2) draws inside the hold are all the same, and they
#     move after it (so the compared range covers both the held and the free kernel);
#   - the comparison can fail: F's first draw differs from arm D's (burnin_hold = 0) on the same seed;
#   - G's window statistics (window_effects over sweeps Mbase/4 + 1 .. Mbase, the task's window RNG)
#     equal those of F's draws at the same sweeps.
# Default Mbase = 1200 > collapsed_adapt = 1000, so the move's adaptation ends inside the compared
# range; draws = 400 gives F thin 3 and G thin 6, as in the run (6000 / 2000, 12000 / 2000).
#
#   OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase7_fl_check.jl
#   keys: Mbase=1200 ndraws=400 n=2000 pairs=5:52,6:2 (cell:rep; cells index bench/phase7_confirm.jl's
#         CELLS) chain=1 hold=500 (read by bench/phase7_confirm.jl)
# Exits 1 on any failure.
const PHASE7_CONFIRM_LIB = true
include("phase7_confirm.jl")   # run_chain, arm_params, window_effects, head_out, CELLS, ARMS, ...

const MB = parse(Int, get(ARGD, "Mbase", "1200"))
const ND = parse(Int, get(ARGD, "ndraws", "400"))
const NN = parse(Int, get(ARGD, "n", "2000"))
const CH = parse(Int, get(ARGD, "chain", "1"))
pairs = [Tuple(parse.(Int, split(x, ":"))) for x in split(get(ARGD, "pairs", "5:52,6:2"), ",")]

## bit-for-bit equality of two values (Float64 by ===, so -0.0 and NaN payloads count)
bitsame(a::Number, b::Number) = typeof(a) == typeof(b) && a === b
bitsame(a::AbstractArray, b::AbstractArray) = typeof(a) == typeof(b) && size(a) == size(b) && all(i -> bitsame(a[i], b[i]), eachindex(a, b))
function bitsame(a, b)
    typeof(a) == typeof(b) || return false
    fn = fieldnames(typeof(a))
    isempty(fn) && return a === b
    for f in fn
        isdefined(a, f) == isdefined(b, f) || return false
        isdefined(a, f) || continue
        bitsame(getfield(a, f), getfield(b, f)) || return false
    end
    return true
end
const FIELDS = (:out_theta, :out_dp, :out_hyper, :out_sep, :out_r)

## the output of F's draws idx, with thin t (for the window statistics at G's draws)
sub_out(out, idx, t) = CM.GibbsOut(out.out_data[1:0], out.out_dp[idx], out.out_theta[idx], out.out_labels[1:0],
                                   out.out_hyper[idx], out.out_sep[idx], out.out_r[idx], t, out.latent_thin, out.sweep0)

println("phase7_fl_check: Mbase = $MB, ndraws = $ND, n = $NN, chain $CH, hold = $HOLD, (cell, rep) = $pairs")
flush(stdout)
nfail = 0
fail(msg) = (println("FAIL: ", msg); global nfail += 1)
for (ci, rep) in pairs
    isL(ci) || error("cell $ci is not a mixture n = 2000 cell")
    t0 = time()
    sc, _, r2, _ = CELLS[ci]
    seed = repseed(cellkey(sc, CELLS[ci][2], r2), rep)
    s = simulate_selection(NN; scenario=sc, r2=r2, iv=IV, diagnostic=DIAGNOSTIC, rng=Xoshiro(seed))
    raw = CM.RawData(s.formulas.formula_y, s.formulas.formula_d, s.df)
    pr = setup_default_priors(raw; sd_intercept_d=SDD)
    local fo, finp, fp, go, ginp, gp, dout
    with_logger(NullLogger()) do
        _, finp, fo, _, fp = run_chain(raw, pr, "F", MB, ND, seed, CH)
        _, ginp, go, _, gp = run_chain(raw, pr, "G", MB, ND, seed, CH)
        _, _, dout, _, _ = run_chain(raw, pr, "D", 30, 10, seed, CH)
    end
    tag = "cell $ci rep $rep (seed $seed)"
    println("$tag: F M = $(fp.M) thin $(fp.thin) hold $(fp.burnin_hold), $(length(fo.out_dp)) draws; ",
            "G M = $(gp.M) thin $(gp.thin) hold $(gp.burnin_hold), $(length(go.out_dp)) draws")
    (gp.thin == 2fp.thin && gp.M == 2fp.M && gp.burnin_hold == fp.burnin_hold > 0) || fail("$tag: G's params are not F's with 2x M and 2x thin")
    K = length(fo.out_dp) ÷ 2
    K >= 1 || fail("$tag: no draws to compare")
    ## G's draw k against F's draw 2k, every saved field
    for f in FIELDS
        a, b = getfield(go, f), getfield(fo, f)
        bad = [k for k in 1:K if !bitsame(a[k], b[2k])]
        isempty(bad) ? println("  $f: G[k] == F[2k] bit for bit, k = 1..$K") :
                       fail("$tag: $f differs at $(length(bad)) of $K draws, first k = $(bad[1])")
    end
    ## the hold was active in F's compared range: (m, tau2) held, then free
    nh = HOLD ÷ fp.thin
    held = all(k -> bitsame(fo.out_hyper[k], fo.out_hyper[1]), 1:min(nh, length(fo.out_hyper)))
    moved = nh < 2K && !bitsame(fo.out_hyper[2K], fo.out_hyper[1])
    held && moved ? println("  hold active: (m, tau2) the same over F's draws 1..$nh (sweeps <= $HOLD), different at draw $(2K)") :
                    fail("$tag: hold not seen as active (held $held, moved after $moved)")
    ## the comparison can fail: F against D, first draw
    bitsame(fo.out_theta[1], dout.out_theta[1]) && fail("$tag: F's first draw equals D's; the comparison does not discriminate")
    bitsame(fo.out_theta[1], dout.out_theta[1]) || println("  negative control: F's first out_theta differs from D's (burnin_hold = 0)")
    ## G's window statistics equal those of F's draws at the same sweeps (the task's window RNG)
    with_logger(NullLogger()) do
        wg, sg = window_effects(go, ginp, MB, Xoshiro(seed + 1000CH + 500))
        fsub = sub_out(fo, 2:2:(2K), gp.thin)
        wf, sf = window_effects(fsub, finp, MB, Xoshiro(seed + 1000CH + 500))
        ok = bitsame(sg, sf) && all(e -> bitsame(getfield(wg, e), getfield(wf, e)), (:pate, :patt, :patu))
        ok ? println(@sprintf("  window statistics: G's equal F's at the same sweeps (PATE mean %.6f, sep %.4f)", mean(wg.pate), sg)) :
             fail("$tag: G's window statistics differ from F's at the same sweeps")
    end
    @printf("  (%.0f s)\n", time() - t0)
    flush(stdout)
end
println(nfail == 0 ? "phase7_fl_check: PASS" : "phase7_fl_check: FAIL ($nfail failures)")
exit(nfail == 0 ? 0 : 1)
