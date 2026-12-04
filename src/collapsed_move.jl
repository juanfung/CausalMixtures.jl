## --------------------------------------------------------------------------- #
## Phase 4g, option D: the collapsed observed-data move (InputParams(collapsed_move = :outcome
## or :all); the default is :all for model = "marginal" since Phase 6e and "gaussian" since 6f). The
## proposal adapts during sweeps 1..collapsed_adapt of the chain (counted over dpm! calls): every
## 10th adaptive sweep updates Cinv from the Hessian at the current state before proposing (and
## lambda adapts every step), so those sweeps are not pi-invariant and must be discarded as burn-in
## (dpm! and effects warn otherwise); from sweep collapsed_adapt + 1 the kernel is fixed.
## Phase 4f found that the slow coupling is theta <-> (d*, y_miss): given the latent data the
## outcome intercepts and sigma_1k are nearly uncorrelated, but in the observed-data posterior they
## lie on a ridge. This move updates them with the latent data
## integrated out, then redraws the latent data.
##
## Per occupied cluster j, with sigma11 = 1 and Sigma = [1 delta'; delta Omega + delta delta']
## (src/ridge_block.jl; Jacobian 1, |Sigma| = |Omega|):
##   block    theta_j = (a_1, a_0, delta) (:outcome) or (a_d, a_1, a_0, delta) (:all), the a's the
##            intercept entries of the full beta; held fixed: Omega_j, every slope (b under
##            :common), a_d when not in the block, the labels, alpha, (m, tau2), r, other clusters.
##   target   log pi(theta_j) = log p_int(block intercepts | cluster j's other beta^c entries)
##                            + log N(delta | c, Omega_j / Psi11)
##                            + sum_{i in S_j} obs_loglik_i(beta_j(theta_j), Sigma_j(delta, Omega_j)),
##            p_int the Gaussian conditional of the current beta^c prior N(mu_c, V_c) (Design A,
##            after sync_hyper!; the full prior_beta for gaussian), delta | Omega the factor of
##            NobileWishart(rho, rho R) with the current R (sigma_R), obs_loglik the Heckman
##            likelihood of (d_i, y_i) with d* and y_miss integrated out (src/observed_data.jl), on
##            the full beta, so the selection index includes the global slopes under :common. With
##            Omega held fixed, (a, delta) are moved in their own coordinates: no Jacobian, and the
##            IW_2 factor of Omega is a constant.
##   proposal theta' = theta + N(0, S_j), S_j = lambda^2 (n_j Cinv + P_prior,j)^-1, P_prior,j =
##            blockdiag(conditional intercept precision, Psi11 Omega_j^-1). S_j depends only on
##            what the move holds fixed and on (Cinv, lambda), which are frozen after the first
##            collapsed_adapt sweeps: a symmetric proposal, so the MH ratio is pi(theta')/pi(theta).
##   redraw   after the last MH step, accepted or not, every member's (d*_i, y_miss,i) is drawn
##            JOINTLY from p(d*, y_miss | y_obs, d, theta_j, Sigma_j): d* | y_obs (y_miss
##            integrated out) truncated to the side of 0 given by d, then y_miss | d*, y_obs
##            (r2_draw with the unit's full mean and gd = 0).
## Validity: write L_j for the members' latent data and pi(theta, L) = pi(theta) p(L | theta) for
## the conditional of (theta_j, L_j) given everything else (pi(theta) above is its theta-marginal:
## the units are conditionally independent and the latent data enter only their own unit's
## likelihood). As an MH step on (theta, L) with proposal q(theta' | theta) p(L' | theta'), the
## ratio is pi(theta') p(L' | theta') q(theta | theta') p(L | theta) /
## [pi(theta) p(L | theta) q(theta' | theta) p(L' | theta')] = pi(theta') q(theta | theta') /
## [pi(theta) q(theta' | theta)], which does not involve L. On rejection the redraw L ~ p(L | theta)
## is an extra exact Gibbs step. Equivalently: the steps on theta are an MH kernel invariant for
## pi(theta), and the exact redraw L ~ p(L | theta) then restores pi(theta, L) whatever L was. So
## several MH steps followed by one redraw are valid too (what is implemented), and nothing after
## the move may condition on the old L_j (the redraw overwrites all of it).

export collapsed_acceptance

## block size and the intercepts (a_d, a_1, a_0) in the block
collapsed_k(p::InputParams) = p.collapsed_move == :all ? 5 : 4
collapsed_sel(p::InputParams) = p.collapsed_move == :all ? (1:3) : (2:3)

## positions of the intercepts (a_d, a_1, a_0) in the full beta = (gamma, beta1, beta0)
function collapsed_intercepts(input::GibbsInput)
    kz, kx = input.dims.kz, input.dims.kx
    xi = findfirst(==("(Intercept)"), input.data.xnames)
    zi = findfirst(==("(Intercept)"), input.data.znames)
    (xi === nothing || zi === nothing) &&
        throw(ArgumentError("collapsed_move needs an intercept column in both formulas"))
    return [zi, kz + xi, kz + kx + xi]
end

## the conditional N(m, V) of the entries I of x ~ N(mu, V0) given its other entries
function cond_gauss(mu::AbstractVector{Float64}, V0::AbstractMatrix{Float64}, x::AbstractVector{Float64},
                    I::AbstractVector{<:Integer})
    O = setdiff(eachindex(mu), I)
    VII = Matrix(V0[I, I])
    (isempty(O) || maximum(abs, V0[I, O]) == 0) && return mu[I], VII
    K = V0[I, O] / Symmetric(Matrix(V0[O, O]))
    return mu[I] + K * (x[O] - mu[O]), Matrix(Symmetric(VII - K * V0[O, I]))
end

## the pieces of one cluster's target, all fixed during the move
struct CollapsedBlock
    j::Int
    idx::Vector{Int}          # the cluster's members
    pos::Vector{Int}          # full-beta positions of the block's intercepts
    beta::Vector{Float64}     # the cluster's full beta at the start of the move
    Sigma::Matrix{Float64}    # and its Sigma
    O::Matrix{Float64}        # Omega_j = Var(y1, y0 | d*), held fixed
    Oinv::Matrix{Float64}
    mI::Vector{Float64}       # the conditional prior of the block's intercepts: mean
    PI::Matrix{Float64}       # and precision
    c::Vector{Float64}        # delta | Omega ~ N(c, Omega / Psi11)
    Psi11::Float64
end

function CollapsedBlock(state::GibbsState, j::Integer, idx::AbstractVector{<:Integer}, pos::AbstractVector{<:Integer},
                        mI::AbstractVector{Float64}, VI::AbstractMatrix{Float64}, rp::RidgePrior)
    th = state.state_theta[j]
    _, O = sigma_delta_omega(th.Sigma)
    return CollapsedBlock(j, collect(idx), collect(pos), copy(th.beta), copy(th.Sigma), O, Matrix(inv(Symmetric(O))),
                          collect(mI), Matrix(inv(Symmetric(Matrix(VI)))), copy(rp.c), rp.Psi11)
end

## the block of cluster j: Design A (the beta^c prior of D) or gaussian (D = nothing: prior_beta)
function collapsed_block(state::GibbsState, input::GibbsInput, j::Integer, D::DesignA, rp::RidgePrior)
    length(D.icidx) == 3 || throw(ArgumentError("collapsed_move needs an intercept column in both formulas"))
    th = state.state_theta[j]
    I = D.icidx[collapsed_sel(input.params)]
    mI, VI = cond_gauss(D.mu_c, D.Vc, th.beta[D.cidx], I)
    return CollapsedBlock(state, j, state.state_dp.members[j], D.cidx[I], mI, VI, rp)
end

function collapsed_block(state::GibbsState, input::GibbsInput, j::Integer, ::Nothing, rp::RidgePrior)
    pb = input.priors.prior_theta.prior_beta
    I = collapsed_intercepts(input)[collapsed_sel(input.params)]
    mI, VI = cond_gauss(pb.mu, pb.Vcov, state.state_theta[j].beta, I)
    return CollapsedBlock(state, j, 1:input.dims.n, I, mI, VI, rp)
end

## theta of the block, and the cluster's beta, delta and Sigma at a theta
collapsed_theta(b::CollapsedBlock) = vcat(b.beta[b.pos], sigma_delta_omega(b.Sigma)[1])
function collapsed_beta(b::CollapsedBlock, t::AbstractVector{Float64})
    beta = copy(b.beta)
    for (a, p) in enumerate(b.pos)
        beta[p] = t[a]
    end
    return beta
end
collapsed_delta(b::CollapsedBlock, t::AbstractVector{Float64}) = [t[end-1], t[end]]
collapsed_sigma(b::CollapsedBlock, t::AbstractVector{Float64}) = sigma_from_delta_omega(collapsed_delta(b, t), b.O)

## log p_int + log N(delta | c, Omega / Psi11), up to a constant
function collapsed_logprior(b::CollapsedBlock, t::AbstractVector{Float64})
    a = t[1:length(b.pos)] .- b.mI
    dl = collapsed_delta(b, t) .- b.c
    return -0.5 * dot(a, b.PI * a) - 0.5 * b.Psi11 * dot(dl, b.Oinv * dl)
end

## the members' observed-data log-likelihood
collapsed_loglik(b::CollapsedBlock, t::AbstractVector{Float64}, input::GibbsInput) =
    obs_loglik(collapsed_beta(b, t), collapsed_sigma(b, t), input.data.X, input.data.W, input.data.y.a,
               input.data.d, b.idx)

function collapsed_logtarget(b::CollapsedBlock, t::AbstractVector{Float64}, input::GibbsInput)
    lp = collapsed_logprior(b, t)
    isfinite(lp) || return -Inf
    return lp + collapsed_loglik(b, t, input)
end

## the block's prior precision, blockdiag(P_int, Psi11 Omega^-1), for the proposal
function collapsed_prior_precision(b::CollapsedBlock)
    ni = length(b.pos)
    P = zeros(ni + 2, ni + 2)
    P[1:ni, 1:ni] .= b.PI
    P[ni+1:end, ni+1:end] .= b.Psi11 .* b.Oinv
    return P
end

## Hessian of f at t by central differences
function num_hessian(f, t::AbstractVector{Float64}; h::Real=1e-3)
    k = length(t)
    H = zeros(k, k)
    fc = f(t)
    for a in 1:k
        ea = zeros(k); ea[a] = h
        H[a, a] = (f(t + ea) - 2 * fc + f(t - ea)) / h^2
        for c in 1:(a - 1)
            ec = zeros(k); ec[c] = h
            H[a, c] = H[c, a] = (f(t + ea + ec) - f(t + ea - ec) - f(t - ea + ec) + f(t - ea - ec)) / (4h^2)
        end
    end
    return H
end

## the move's joint latent redraw for the members idx of cluster j: (d*, y_miss) | y_obs, d, theta_j
function collapsed_redraw!(rng::AbstractRNG, state::GibbsState, input::GibbsInput, j::Integer,
                           idx::AbstractVector{<:Integer})
    th = state.state_theta[j]
    X, W = input.data.X, input.data.W
    y, d = input.data.y.a, input.data.d
    sd = state.state_data
    @inbounds for i in idx
        z = r2_draw(rng, unit_mean(X, W, th.beta, i), th.Sigma, y[i], d[i], 0.0)
        sd.dstar[i], sd.y1[i], sd.y0[i] = z[1], z[2], z[3]
    end
    return state
end

## the proposal state, created on first use if the state was not built for the move
function collapsed_state!(state::GibbsState, input::GibbsInput)
    k = collapsed_k(input.params)
    ca = state.state_sampler.collapsed
    if size(ca.Cinv, 1) == 0
        ca = state.state_sampler.collapsed = CollapsedAdapt(k)
    end
    size(ca.Cinv, 1) == k ||
        throw(ArgumentError("the state's collapsed-move proposal is $(size(ca.Cinv, 1)) x $(size(ca.Cinv, 1)), but collapsed_move = :$(input.params.collapsed_move) needs $k x $k"))
    return ca
end

## collapsed_steps MH steps on theta_j, then the joint latent redraw. adapt: Robbins-Monro on
## log lambda toward acceptance 0.30; hess: average -H/n_j of the likelihood part into Cinv
function collapsed_cluster!(rng::AbstractRNG, state::GibbsState, input::GibbsInput, b::CollapsedBlock,
                            ca::CollapsedAdapt, adapt::Bool, hess::Bool)
    t = collapsed_theta(b)
    k = length(t)
    nj = length(b.idx)
    if hess && nj >= 10
        Hn = -num_hessian(s -> collapsed_loglik(b, s, input), t) ./ nj
        Hn = Matrix(Symmetric(Hn))
        if all(isfinite, Hn) && isposdef(Hn)
            ca.nhess += 1
            ca.Cinv .= ca.nhess == 1 ? Hn : ca.Cinv .+ (Hn .- ca.Cinv) ./ ca.nhess
        end
    end
    ## draws lambda U^-1 e, e ~ N(0, I), have covariance lambda^2 (U'U)^-1 = S_j
    U = cholesky(Symmetric(nj .* ca.Cinv .+ collapsed_prior_precision(b))).U
    lp = collapsed_logtarget(b, t, input)
    moved = false
    for _ in 1:input.params.collapsed_steps
        tp = t .+ ca.lambda .* (U \ randn(rng, k))
        lq = collapsed_logtarget(b, tp, input)
        la = lq - lp
        acc = log(rand(rng)) < la      # false for NaN
        if acc
            t, lp, moved = tp, lq, true
        end
        if adapt
            ca.prop_adapt += 1; ca.acc_adapt += acc
            ca.nrm += 1
            ca.lambda *= exp(ca.nrm^(-0.6) * ((isnan(la) ? 0.0 : min(1.0, exp(la))) - 0.30))
        else
            ca.prop += 1; ca.acc += acc
        end
    end
    moved && (state.state_theta[b.j] = Theta(beta=collapsed_beta(b, t), Sigma=collapsed_sigma(b, t)))
    return collapsed_redraw!(rng, state, input, b.j, b.idx)
end

"""
    collapsed_move!(rng, state, input, D; sweep = 0)

The collapsed move (Phase 4g) on every occupied cluster: Design A when `D` is its `DesignA`, the
single gaussian component when `D === nothing`. `sweep` is the chain's sweep number (counted over
`dpm!` calls); the proposal adapts while 1 <= sweep <= collapsed_adapt, so the default 0 never
adapts.
"""
function collapsed_move!(rng::AbstractRNG, state::GibbsState, input::GibbsInput, D::Union{DesignA,Nothing};
                         sweep::Integer=0)
    D === nothing || sync_hyper!(state, D)
    ca = collapsed_state!(state, input)
    adapt = 1 <= sweep <= input.params.collapsed_adapt
    hess = adapt && sweep % 10 == 0
    rp = RidgePrior(PriorSigma(input.priors.prior_theta.prior_Sigma.rho, sigma_R(state, input)))
    for j in (D === nothing ? (1:1) : (1:state.state_dp.J))
        D !== nothing && isempty(state.state_dp.members[j]) && continue
        collapsed_cluster!(rng, state, input, collapsed_block(state, input, j, D, rp), ca, adapt, hess)
    end
    return state
end

"""
    collapsed_acceptance(state) -> NamedTuple

The collapsed move's acceptance rate after adaptation (`rate`; NaN before any post-adaptation
step) and during it (`rate_adapt`), with the frozen proposal: `lambda`, `Cinv` and the number of
Hessians averaged into it, `nhess`.
"""
function collapsed_acceptance(state::GibbsState)
    ca = state.state_sampler.collapsed
    return (rate = ca.prop > 0 ? ca.acc / ca.prop : NaN, prop = ca.prop,
            rate_adapt = ca.prop_adapt > 0 ? ca.acc_adapt / ca.prop_adapt : NaN,
            lambda = ca.lambda, Cinv = copy(ca.Cinv), nhess = ca.nhess)
end
