# test/GewekeHarness.jl -- Geweke (2004) "getting it right" test for the samplers.
#
# Marginal-conditional simulator: independent forward draws of (alpha, c, theta, z) from the prior
# with prior_draw (src/prior_predictive.jl), which never calls the samplers' own prior draws.
# Successive-conditional simulator: alternate
#     (1) simulate the data (d, y) and the latent z from the likelihood given the current (c, theta);
#     (2) one full sampler sweep given (d, y),
# starting from a forward draw. If the sweep leaves the posterior invariant, both simulators draw
# the same joint distribution, so every statistic g(theta) has the same mean. We compare the means
# of label-invariant statistics and their squares with z = (mean_mc - mean_sc) / se, where the
# successive-conditional MC error uses its effective sample size (ess_mean).
module GewekeHarness

using CausalMixtures, Random, Statistics, LinearAlgebra, Distributions
const CM = CausalMixtures

export geweke_run, geweke_table, HIER, R3, RIDGE, HIERR, COLLAPSED, LATENT, ROTATION, CSTEPS

## hierarchical intercepts in the marginal sampler (Phase 4d default); set HIER[] = false for
## the fixed-prior sampler
const HIER = Ref(true)
## R3 (sigma23_step) and the ridge block in the marginal and gaussian samplers
const R3 = Ref(false)
const RIDGE = Ref(false)
## the learned Sigma scale (sigma_scale = :hier) in the marginal and gaussian samplers (Phase 6a')
const HIERR = Ref(false)
hierr(model) = HIERR[] && model in ("marginal", "gaussian")
## the collapsed move (Phase 4g) in the marginal and gaussian samplers: :none, :outcome or :all,
## with a fixed proposal (collapsed_adapt = 0: C^-1 = I, lambda = 1). With the move on, the
## statistics add the products a_1 s12, a_0 s13, a_d s12 of unit 1's cluster and the latent-data
## statistics below; LATENT[] = true adds the latter without the move.
const COLLAPSED = Ref(:none)
const LATENT = Ref(false)
const CSTEPS = Ref(1)   # collapsed_steps (MH steps per cluster per sweep)
collapsed(model) = COLLAPSED[] != :none && model in ("marginal", "gaussian")
latent_stats(model) = LATENT[] || collapsed(model)
## the sweep's rotation in the marginal and gaussian samplers: :latent_first (the default, below)
## or :move_first, which starts at the collapsed move, so that its latent output feeds the rest of
## the sweep (the latent refresh, then the labels and the parameter steps) before the statistics
const ROTATION = Ref(:latent_first)

## the model's prior as a PriorSpec (C3; shared outcome slopes N(0, 1) under :common)
function harness_spec(model::String, slopes::Symbol)
    if model == "gaussian"
        return PriorSpec(slopes=:cluster, sd_intercept=1, sd_intercept_d=0.5, sd_probit=0.5, sd_outcome=0.5,
                         rho=10, r=0.153, alpha=1e-12, alpha_shape=0.0,
                         r_shape = hierr(model) ? 2.0 : 0.0, r_rate = hierr(model) ? 2 / 0.153 : 0.0)
    end
    return PriorSpec(slopes=slopes, sd_intercept=1, sd_intercept_d=0.5, sd_probit=0.5,
                     sd_outcome = slopes == :common ? 1.0 : 0.5, rho=10, r=0.153,
                     alpha_shape=2.0, alpha_rate=2.0, hierarchical = model == "marginal" && HIER[],
                     r_shape = hierr(model) ? 2.0 : 0.0, r_rate = hierr(model) ? 2 / 0.153 : 0.0)
end

## sampler input for n units with the standardized covariates of generate_hedonic_data(n, seed)
function harness_input(model::String, slopes::Symbol; n::Int=20, seed::Int=1, J::Int=10)
    data = generate_hedonic_data(n, seed)
    raw = CM.RawData(data.formulas.formula_y, data.formulas.formula_d, data.df)
    params = CM.InputParams(M=1, scale_data=(true, true), verbose=false, model=model, slopes=slopes,
                            hierarchical = model == "marginal" && HIER[], sigma23_step=R3[], ridge_block=RIDGE[],
                            sigma_scale = hierr(model) ? :hier : :fixed,
                            collapsed_move = collapsed(model) ? COLLAPSED[] : :none, collapsed_adapt=0,
                            collapsed_steps=CSTEPS[])
    pr = setup_default_priors(2, 3; J = model == "gaussian" ? 1 : J,
                              slopes = model == "marginal" ? slopes : :cluster)
    state, input, _ = CM.dpm_init(raw, pr, params; rng=Xoshiro(seed))
    return state, input
end

## positions of the intercepts in beta = (gamma, beta1, beta0) (intercepts in column 1)
intercepts(input) = (1, input.dims.kz + 1, input.dims.kz + input.dims.kx + 1)
slope_idx(input) = setdiff(1:(input.dims.kz + 2input.dims.kx), collect(intercepts(input)))

const SIGMA_NAMES = ("s12", "s13", "s22", "s23", "s33")
sigma_entries(S) = (S[1, 2], S[1, 3], S[2, 2], S[2, 3], S[3, 3])

## label-invariant statistics: alpha, k, unit 1's intercepts and Sigma, the shared slopes,
## mean_i (a_1 - a_0)_{c_i}, and the share of units in unit 1's cluster. With the collapsed move:
## the products of unit 1's intercepts and sigma_1k. Latent-data statistics (Phase 4g): with
## e_i = z_i - H_i beta_{c_i} the latent residuals at the end of the sweep, unit 1's e and the
## means over units of e_d e_1, e_d e_0, e_1 e_0. (theta, z) after a valid sweep is a joint
## posterior draw, so these test the last step that wrote the latent data; in the rotated sweep
## below that is the collapsed move's redraw when the move is on.
function stat_names(model, slopes, input)
    nm = String[]
    model == "gaussian" || append!(nm, ["alpha", "k"])
    append!(nm, ["a_d", "a_1", "a_0"])
    append!(nm, collect(SIGMA_NAMES))
    if slopes == :common && model == "marginal"
        append!(nm, ["b$(j)" for j in eachindex(slope_idx(input))])
    else
        append!(nm, ["slope$(j)" for j in eachindex(slope_idx(input))])   # unit 1's cluster
    end
    if model == "marginal" && HIER[]
        append!(nm, ["m_d", "m_1", "m_0", "log tau2_d", "log tau2_1", "log tau2_0"])
    end
    hierr(model) && append!(nm, ["log r1", "log r0"])
    push!(nm, "mean(a1 - a0)")
    model == "gaussian" || push!(nm, "share(c_1)")
    collapsed(model) && append!(nm, ["a_1 s12", "a_0 s13", "a_d s12"])
    latent_stats(model) && append!(nm, ["e_d(1)", "e_1(1)", "e_0(1)", "mean e_d e_1", "mean e_d e_0", "mean e_1 e_0"])
    return nm
end

function stats_from(model, slopes, input, alpha, labels, njs, betas, Sigmas, hyper=Float64[], r=Float64[]; zf=nothing)
    n = length(labels)
    i_d, i_1, i_0 = intercepts(input)
    c1 = labels[1]
    v = Float64[]
    model == "gaussian" || append!(v, [alpha, count(>(0), njs)])
    append!(v, [betas[c1][i_d], betas[c1][i_1], betas[c1][i_0]])
    append!(v, collect(sigma_entries(Sigmas[c1])))
    append!(v, betas[c1][slope_idx(input)])   # shared b (:common marginal) or unit 1's cluster slopes
    if model == "marginal" && HIER[]
        append!(v, hyper[1:3], log.(hyper[4:6]))
    end
    hierr(model) && append!(v, log.(r))
    push!(v, mean(betas[labels[i]][i_1] - betas[labels[i]][i_0] for i in 1:n))
    model == "gaussian" || push!(v, njs[c1] / n)
    if collapsed(model)
        S1 = Sigmas[c1]
        push!(v, betas[c1][i_1] * S1[1, 2], betas[c1][i_0] * S1[1, 3], betas[c1][i_d] * S1[1, 2])
    end
    if latent_stats(model)
        X, W = input.data.X, input.data.W
        E = map(1:n) do i
            z, m = zf(i), CM.unit_mean(X, W, betas[labels[i]], i)
            (z[1] - m[1], z[2] - m[2], z[3] - m[3])
        end
        append!(v, collect(E[1]))
        push!(v, mean(e[1] * e[2] for e in E), mean(e[1] * e[3] for e in E), mean(e[2] * e[3] for e in E))
    end
    return v
end

## statistics of one forward draw
function forward_stats(rng, model, slopes, input, spec, J)
    X, W = input.data.X, input.data.W
    r = prior_draw(spec, X, W; rng=rng, partition = model == "blocked" ? :stick : :crp, J=J)
    betas = [vcat(r.gam[j], r.b1[j], r.b0[j]) for j in eachindex(r.counts)]
    return stats_from(model, slopes, input, r.alpha, r.labels, r.counts, betas, r.Sigma, vcat(r.m, r.tau2), r.r;
                      zf = i -> (r.z[i, 1], r.z[i, 2], r.z[i, 3])), r
end

## put a forward draw into the sampler state and the data into the input
function load_draw!(rng, state, input, r, model)
    K = length(r.counts)
    dp = state.state_dp
    dp.labels = copy(r.labels)
    dp.njs = copy(r.counts)
    dp.alpha = r.alpha
    state.state_theta = [CM.Theta(beta=vcat(r.gam[j], r.b1[j], r.b0[j]), Sigma=copy(r.Sigma[j])) for j in 1:K]
    if model == "blocked"
        dp.ws = fill(CM.BlockedWeights(), K)
        CM.compute_weights!(rng, dp)          # v | c, alpha: completes a joint draw
        CM.update_J!(dp)
    else
        dp.J = K
    end
    CM.rebuild_members!(dp)
    state.state_hyper = CM.StateHyper(m=copy(r.m), tau2=copy(r.tau2), r=copy(r.r))
    set_data!(input, state, r.z)
    return state
end

## data (d, y) and latent z into the input and the state
function set_data!(input, state, z::AbstractMatrix)
    d = Int.(z[:, 1] .> 0)
    input.data.d .= d
    input.data.y.a .= ifelse.(d .== 1, z[:, 2], z[:, 3])
    input.data.lower .= ifelse.(d .== 1, 0.0, -Inf)
    input.data.upper .= ifelse.(d .== 1, Inf, 0.0)
    state.state_data.dstar .= z[:, 1]
    state.state_data.y1 .= z[:, 2]
    state.state_data.y0 .= z[:, 3]
    return input
end

## simulate z_i ~ N3(H_i beta_{c_i}, Sigma_{c_i}) for every unit, given the state
function simulate_z(rng, state, input)
    n = input.dims.n
    z = Matrix{Float64}(undef, n, 3)
    for i in 1:n
        th = state.state_theta[state.state_dp.labels[i]]
        md, m1, m0 = CM.unit_mean(input.data.X, input.data.W, th.beta, i)
        e = cholesky(Symmetric(th.Sigma)).L * randn(rng, 3)
        z[i, :] = [md, m1, m0] .+ e
    end
    return z
end

## One sweep, rotated so that the latent steps (R3 when on, then the latent refresh) run FIRST,
## right after the latent data are simulated: the rest of the sweep conditions on their output,
## so the statistics see them. (Run last, as in the samplers, their output would be overwritten
## by the next simulate_z and never tested.) A rotation of a valid sweep is a valid sweep.
function sweep!(rng, state, input, model, D)
    if ROTATION[] == :move_first && model in ("marginal", "gaussian")
        return sweep_move_first!(rng, state, input, model, D)
    end
    if model == "marginal"
        CM.marginal_sweep!(rng, state, input, D; latent_first=true)
    elseif model == "gaussian"
        CM.update_gaussian_params!(rng, state, input; latent_first=true)
    elseif model == "blocked"
        dp = state.state_dp
        for j in eachindex(dp.njs)
            dp.njs[j] > 0 && CM.update_latent!(rng, state, input, j, dp.members[j])
        end
        CM.update_blocked_labels!(rng, state, input)
        CM.update_blocked_params!(rng, state, input; latent=false)
        CM.update_blocked_alpha!(rng, state, input)
    else
        error("no Geweke sweep for $model")
    end
    return state
end

## The rotation of the samplers' own order that starts at the collapsed move: marginal (iv''),
## (iv')-(v), (vi)-(viii), (i)-(iv); gaussian: move, (R3), latent refresh, r, theta.
function sweep_move_first!(rng, state, input, model, D)
    p = input.params
    if model == "marginal"
        p.collapsed_move != :none && CM.collapsed_move!(rng, state, input, D)
        CM.marginal_latent!(rng, state, input)
        input.priors.prior_dp.alpha_shape != 0.0 && CM.update_alpha!(rng, state, input)
        D.hier && CM.update_hyper!(rng, state, D)
        p.sigma_scale == :hier && CM.update_sigma_scale!(rng, state, input)
        CM.sync_hyper!(state, D)
        CM.update_marginal_labels!(rng, state, input, D; r2 = p.label_step == :r2)
        CM.update_marginal_coefs!(rng, state, D)
        CM.update_global_slopes!(rng, state, D)
        p.ridge_block ? CM.update_marginal_ridge!(rng, state, input, D) : CM.update_marginal_sigmas!(rng, state, input)
    else
        idx = 1:input.dims.n
        p.collapsed_move != :none && CM.collapsed_move!(rng, state, input, nothing)
        p.sigma23_step && CM.update_sigma23!(rng, state, input, 1, idx)
        CM.update_latent!(rng, state, input, 1, idx)
        p.sigma_scale == :hier && CM.update_sigma_scale!(rng, state, input)
        if p.ridge_block
            CM.update_theta!(rng, state, input, 1, idx; sigma=false)
            CM.update_gaussian_ridge!(rng, state, input)
        else
            CM.update_theta!(rng, state, input, 1, idx)
        end
    end
    return state
end

"""
    geweke_run(model, slopes; M_sc, M_mc, n=20, J=10, seed=1, rng) -> NamedTuple

Run both simulators and return the z-scores for every statistic (and its square with the
default `powers = (1, 2)`) and the summaries (means, the successive-conditional ESS).
"""
function geweke_run(model::String, slopes::Symbol=:cluster; M_sc::Int=100_000, M_mc::Int=100_000,
                    n::Int=20, J::Int=10, seed::Int=1, rng::AbstractRNG=Xoshiro(seed), powers=(1, 2))
    state, input = harness_input(model, slopes; n=n, seed=seed, J=J)
    spec = harness_spec(model, slopes)
    names = stat_names(model, slopes, input)
    ## marginal-conditional
    G_mc = Matrix{Float64}(undef, M_mc, length(names))
    for m in 1:M_mc
        G_mc[m, :] = forward_stats(rng, model, slopes, input, spec, J)[1]
    end
    ## successive-conditional, started at a forward draw
    _, r = forward_stats(rng, model, slopes, input, spec, J)
    load_draw!(rng, state, input, r, model)
    D = model == "marginal" ? DesignA(input) : nothing
    G_sc = Matrix{Float64}(undef, M_sc, length(names))
    t = @elapsed for m in 1:M_sc
        set_data!(input, state, simulate_z(rng, state, input))
        sweep!(rng, state, input, model, D)
        dp = state.state_dp
        G_sc[m, :] = stats_from(model, slopes, input, dp.alpha, dp.labels, dp.njs,
                                [t.beta for t in state.state_theta], [t.Sigma for t in state.state_theta],
                                vcat(state.state_hyper.m, state.state_hyper.tau2), state.state_hyper.r;
                                zf = i -> CM.unit_z(state.state_data, i))
    end
    ## z-scores for g and g^2 (k and share: their own squares are informative too)
    rows = NamedTuple[]
    for (s, nm) in enumerate(names), pw in powers
        a, b = G_mc[:, s] .^ pw, G_sc[:, s] .^ pw
        ess = ess_mean(b)
        se = sqrt(var(a) / length(a) + var(b) / ess)
        push!(rows, (stat = pw == 1 ? nm : "$(nm)^2", mean_mc=mean(a), mean_sc=mean(b),
                     ess=ess, z=(mean(a) - mean(b)) / se))
    end
    return (model=model, slopes=slopes, rows=rows, maxz=maximum(abs(r.z) for r in rows), secs=t, M_sc=M_sc, M_mc=M_mc)
end

## markdown table of one run
function geweke_table(io::IO, res)
    println(io, "| Statistic | forward mean | sampler mean | sampler ESS | z |")
    println(io, "|---|---|---|---|---|")
    for r in res.rows
        println(io, "| ", r.stat, " | ", round(r.mean_mc, sigdigits=4), " | ", round(r.mean_sc, sigdigits=4),
                " | ", round(Int, r.ess), " | ", round(r.z, digits=2), " |")
    end
end

end # module
