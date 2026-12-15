## --------------------------------------------------------------------------- #
## Data

## raw data input
struct RawData{FY<:FormulaTerm,FD<:FormulaTerm}
    y_form::FY
    d_form::FD
    df::DataFrame
end

## standardized data: a = (A .- m') ./ s' (a vector for y, a matrix for X and W)
struct ScaleData{A<:Array{Float64}}
    a::A
    m::Vector{Float64}
    s::Vector{Float64}
end

ScaleData(; a=[0.0], m=[0.0], s=[1.0]) = ScaleData(Array{Float64}(a), Vector{Float64}(m), Vector{Float64}(s))

## dimensions
struct InputDims
    n::Int64
    kx::Int64
    kz::Int64
    ktot::Int64
end

InputDims(; n=1, kx=1, kz=1, ktot=1) = InputDims(n, kx, kz, ktot)

## transformed data for sampler
struct InputData
    y::ScaleData{Vector{Float64}} # outcome (y.a), and its centering and scale
    d::Vector{Int64}
    lower::Vector{Float64}
    upper::Vector{Float64}
    Hmat::SparseMatrixCSC{Float64,Int64}
    X::Matrix{Float64} # n x kx outcome-equation design (dense; the samplers use X and W, not Hmat)
    W::Matrix{Float64} # n x kz selection-equation design
    xnames::Vector{String} # outcome-equation columns of Hmat, in order
    znames::Vector{String} # selection-equation columns of Hmat, in order
end

InputData(; y=ScaleData(a=[0.0]), d=[0], lower=[0.0], upper=[0.0], Hmat=sparse([0.0]), X=zeros(0, 0), W=zeros(0, 0),
          xnames=String[], znames=String[]) =
    InputData(y, d, lower, upper, Hmat, X, W, xnames, znames)
## TODO: define InputData with/without {xmat,zmat}

## --------------------------------------------------------------------------- #
## Parameters

## The keyword constructor's defaults are model = "marginal" and scale_data = (true, true), the
## scale the default priors (setup_default_priors) are built for. Before 2026-12 they were "dpm"
## and (false, false); the 3-argument positional form InputParams(M, scale_data, verbose) still
## gives model = "dpm".
## M iterations; save the component parameters every `thin`-th iteration and the latent data
## and labels every `latent_thin`-th iteration (0 = never). `slopes` is the slope mode of the
## Design A sampler (model = "marginal"): :common (shared covariate slopes, the DPM over the
## intercepts and Sigma) or :cluster (the full beta per cluster); other models ignore it.
## `label_step` is Design A's label step: :r2 (the joint label-and-latent step, Phase 4b) or
## :augmented (scored on the current latent data, Phase 4a). `sigma23_step` turns on R3, the
## collapsed sigma23 step (Phase 4c), in the marginal and gaussian samplers (off by default: it
## did not improve mixing). `hierarchical` makes Design A's cluster intercepts hierarchical,
## a_j ~ N(m, diag(tau2)) with m and tau2 drawn every sweep (Phase 4d). `ridge_block` replaces the
## Sigma update of the marginal and gaussian samplers with the joint (outcome coefficients,
## sigma12, sigma13) draw and Omega = Var(y1, y0 | d*) (Phase 4f; off by default: valid, but no
## mixing gain). `sigma_scale` (Phase 6a'): `:hier` learns r = (r1, r0) of R = diag(1/rho, r1, r0)
## with r_k ~ Gamma(`r_shape`, rate `r_rate`) (default mean 0.153, C3's value, shape 2), starting
## from the priors' R; `:fixed` uses the priors' Sigma scale R as given (C3, or
## setup_default_priors(raw; r = :auto)). The default is `:hier` for the marginal and gaussian
## samplers (Phase 6b tier 1) and `:fixed` for the others, which do not implement `:hier`.
## `collapsed_move` (Phase 4g, option D; marginal and gaussian only): per occupied cluster, a
## random-walk Metropolis move of the outcome intercepts and delta = (sigma12, sigma13)
## (`:outcome`), or of those and the selection intercept (`:all`), on the observed-data posterior
## with d* and y_miss integrated out and Omega = Var(y1, y0 | d*) held fixed, followed by an exact
## joint redraw of the members' (d*, y_miss) (src/collapsed_move.jl); `:none` turns it off. The
## default is `:all` for the marginal (Phase 6e) and gaussian (Phase 6f) samplers and `:none` for the
## others, which do not implement it. The move needs an intercept in both formulas: without one,
## pass `collapsed_move = :none`. `collapsed_steps` MH steps per cluster per sweep; the proposal is
## adapted during the first `collapsed_adapt` sweeps of the chain (counted over dpm! calls; 0 =
## never) and frozen afterwards. The adaptive sweeps are NOT pi-invariant (every 10th one updates
## the proposal's Cinv from the Hessian at the current state before proposing): discard them as
## burn-in: run more than collapsed_adapt sweeps and drop at least the first collapsed_adapt of them,
## e.g. effects(...; burn) with burn * thin >= collapsed_adapt for a chain saved from sweep 1 (dpm!
## and effects warn otherwise). Like `sigma_scale`, the model-dependent default is set by the keyword
## constructor: setting p.model after construction does not recompute it. For example,
## p = InputParams(); p.model = "dpm" keeps sigma_scale = :hier, and dpm_init throws: pass the
## model to the constructor.
## `burnin_hold` (Phase 7, F6): during the chain's first H sweeps (counted over dpm! calls) the
## marginal sampler holds the shared slopes b and the hierarchical intercept hyperparameters (m,
## tau2) at a one-cluster fit computed before sweep 1 (src/dpm_marginal.jl, "the burn-in hold").
## The value is an integer H >= 0 (0 = off) or `:auto`, the keyword constructor's default since
## Phase 7 stage 6; the positional constructors give 0, the old behaviour (as for collapsed_move).
## `hold_sweeps(p)` resolves it and is the only reader of its value (`hold_label` only prints it): an integer is H itself; `:auto` is
## AUTO_HOLD = 500 for model = "marginal" with slopes = :common and hierarchical = true, and 0
## otherwise. It is resolved whenever it is read (dpm_init, every dpm! call, effects and the
## warnings), so, unlike sigma_scale and collapsed_move, `:auto` follows a later change of
## p.model, p.slopes or p.hierarchical (e.g. InputParams(model = "dpm") then p.model = "marginal"
## gets the hold but not the collapsed move), and such a change never makes `:auto` throw. An
## explicit H > 0 is only for model = "marginal" with slopes = :common and hierarchical = true
## (dpm_init and dpm! throw an ArgumentError otherwise). The held sweeps are burn-in only, not
## draws from the posterior: discard them (dpm! and effects warn, as for the collapsed move's
## adaptive sweeps). After them the sampler is the standard kernel. dpm!(...; test = true) runs
## without the hold.
## The fit is computed only before the chain's first sweep (batch_m == 0, on a call with M > 0 and
## test = false). If burnin_hold is set after the chain has started, or the chain's first call was
## dpm!(...; test = true), no fit is computed: the sweeps numbered <= H that remain hold b and
## (m, tau2) at their current values instead. (Still burn-in only; still valid after the hold.)
## Saved inputs from before Phase 7 lack this field and do not load (README, upgrade note); those
## saved by Phase 7 before stage 6 (an Int64 field) load with their integer value.
mutable struct InputParams
    M::Int64
    scale_data::Tuple{Bool,Bool}
    verbose::Bool
    model::String
    thin::Int64
    latent_thin::Int64
    slopes::Symbol
    label_step::Symbol
    sigma23_step::Bool
    hierarchical::Bool
    ridge_block::Bool
    sigma_scale::Symbol
    r_shape::Float64
    r_rate::Float64
    collapsed_move::Symbol
    collapsed_steps::Int64
    collapsed_adapt::Int64
    burnin_hold::Union{Int64,Symbol}
    function InputParams(M, scale_data, verbose, model, thin, latent_thin, slopes, label_step, sigma23_step, hierarchical, ridge_block,
                         sigma_scale, r_shape, r_rate, collapsed_move, collapsed_steps, collapsed_adapt, burnin_hold)
        thin >= 1 || throw(ArgumentError("thin must be >= 1, got $thin"))
        latent_thin >= 0 || throw(ArgumentError("latent_thin must be >= 0, got $latent_thin"))
        slopes in (:common, :cluster) || throw(ArgumentError("slopes must be :common or :cluster, got $slopes"))
        label_step in (:r2, :augmented) || throw(ArgumentError("label_step must be :r2 or :augmented, got $label_step"))
        sigma_scale in (:fixed, :hier) || throw(ArgumentError("sigma_scale must be :fixed or :hier, got $sigma_scale"))
        r_shape > 0 && r_rate > 0 || throw(ArgumentError("r_shape and r_rate must be positive"))
        collapsed_move in (:none, :outcome, :all) ||
            throw(ArgumentError("collapsed_move must be :none, :outcome or :all, got $collapsed_move"))
        collapsed_steps >= 1 || throw(ArgumentError("collapsed_steps must be >= 1, got $collapsed_steps"))
        collapsed_adapt >= 0 || throw(ArgumentError("collapsed_adapt must be >= 0, got $collapsed_adapt"))
        return new(M, scale_data, verbose, model, thin, latent_thin, slopes, label_step, sigma23_step, hierarchical, ridge_block,
                   sigma_scale, r_shape, r_rate, collapsed_move, collapsed_steps, collapsed_adapt, burnin_hold_value(burnin_hold))
    end
end

## the constructor's check of burnin_hold: :auto, or an integer >= 0 (stored as Int64)
function burnin_hold_value(h)
    h === :auto && return :auto
    (h isa Integer && !(h isa Bool)) ||
        throw(ArgumentError("burnin_hold must be an integer >= 0 or :auto, got $(repr(h))"))
    h >= 0 || throw(ArgumentError("burnin_hold must be >= 0 or :auto, got $h"))
    return Int64(h)
end

## Phase 7 stage 6: the number of held sweeps that burnin_hold = :auto gives in scope
const AUTO_HOLD = 500

## the scope of the burn-in hold: model = "marginal", slopes = :common, hierarchical = true
hold_scope(p::InputParams) = p.model == "marginal" && p.slopes == :common && p.hierarchical

"""
    hold_sweeps(p::InputParams) -> Int

The burn-in hold's length H resolved from `p.burnin_hold`; the only reader of its value: an
integer is returned as it is (`hold_label` also reads the field, for display only); `:auto` gives `AUTO_HOLD` (500) for `model = "marginal"` with
`slopes = :common` and `hierarchical = true`, and 0 otherwise. It is evaluated on every read, so a
later change of `p.model`, `p.slopes` or `p.hierarchical` is followed. Throws an `ArgumentError`
on any other Symbol or a negative integer (a value set after construction).
"""
function hold_sweeps(p::InputParams)::Int
    h = p.burnin_hold
    if h isa Symbol
        h === :auto || throw(ArgumentError("burnin_hold must be an integer >= 0 or :auto, got :$h"))
        return hold_scope(p) ? AUTO_HOLD : 0
    end
    h >= 0 || throw(ArgumentError("burnin_hold must be >= 0 or :auto, got $h"))
    return h
end

## the hold as the messages print it: "burnin_hold = 10", or "burnin_hold = :auto (500)"
hold_label(p::InputParams) = p.burnin_hold === :auto ? "burnin_hold = :auto ($(hold_sweeps(p)))" : "burnin_hold = $(hold_sweeps(p))"

## p.burnin_hold = h with any integer type stores it as Int64, as the Int64 field did before stage
## 6 (the Union field would not convert it). The value is validated where it is read (hold_sweeps).
function Base.setproperty!(p::InputParams, f::Symbol, v)
    f === :burnin_hold && v isa Integer && !(v isa Bool) && (v = Int64(v))
    return setfield!(p, f, convert(fieldtype(InputParams, f), v))
end

## the positional form of Phases 4g-6f (before Phase 7): no burn-in hold
InputParams(M, scale_data, verbose, model, thin, latent_thin, slopes, label_step, sigma23_step, hierarchical, ridge_block,
            sigma_scale, r_shape, r_rate, collapsed_move, collapsed_steps, collapsed_adapt) =
    InputParams(M, scale_data, verbose, model, thin, latent_thin, slopes, label_step, sigma23_step, hierarchical, ridge_block,
                sigma_scale, r_shape, r_rate, collapsed_move, collapsed_steps, collapsed_adapt, 0)

## the positional form before Phase 4g: the collapsed move off for every model (the old behaviour;
## the keyword constructor's default is :all for marginal since Phase 6e and gaussian since 6f)
InputParams(M, scale_data, verbose, model, thin, latent_thin, slopes, label_step, sigma23_step, hierarchical, ridge_block,
            sigma_scale, r_shape, r_rate) =
    InputParams(M, scale_data, verbose, model, thin, latent_thin, slopes, label_step, sigma23_step, hierarchical, ridge_block,
                sigma_scale, r_shape, r_rate, :none, 1, 1000, 0)

InputParams(; M=100, scale_data=(true,true), verbose=true, model="marginal", thin=1, latent_thin=0, slopes=:common,
            label_step=:r2, sigma23_step=false, hierarchical=true, ridge_block=false,
            sigma_scale=(model in ("marginal", "gaussian") ? :hier : :fixed), r_shape=2.0, r_rate=2 / 0.153,
            collapsed_move=(model in ("marginal", "gaussian") ? :all : :none), collapsed_steps=1, collapsed_adapt=1000,
            burnin_hold=:auto) =
    InputParams(M, scale_data, verbose, model, thin, latent_thin, slopes, label_step, sigma23_step, hierarchical, ridge_block,
                sigma_scale, Float64(r_shape), Float64(r_rate), collapsed_move, collapsed_steps, collapsed_adapt, burnin_hold)
## the 3-argument positional form: model = "dpm" (the keyword default before 2026-12) and no
## burn-in hold, as for the other positional forms
InputParams(m, s, v) = InputParams(M=m, scale_data=s, verbose=v, model="dpm", burnin_hold=0)

## --------------------------------------------------------------------------- #
## Priors

struct PriorDP
    J::Int64
    alpha::Float64
    alpha_shape::Float64
    alpha_rate::Float64
end

PriorDP(; J=2, alpha=1.0, alpha_shape=0.0, alpha_rate=0.0 ) = PriorDP(J, alpha, alpha_shape, alpha_rate)

struct PriorBeta
    mu::Vector{Float64} # prior mean
    V::Matrix{Float64} # prior precision (after dpm_init); as given by the user before
    Vinv::Bool # if true, V is a precision; else, a covariance
    Vcov::Matrix{Float64} # prior covariance V0 (always a covariance)
    Lcov::LowerTriangular{Float64,Matrix{Float64}} # lower Cholesky factor of V0, for prior draws
end

## covariance and its Cholesky factor from V, which is a precision if Vinv is true
function PriorBeta(mu::AbstractVector, V::AbstractMatrix, Vinv::Bool)
    Vcov = Vinv ? Matrix(Symmetric(inv(Symmetric(Matrix{Float64}(V))))) : Matrix{Float64}(V)
    return PriorBeta(mu, V, Vinv, Vcov, cholesky(Symmetric(Vcov)).L)
end

PriorBeta(; mu=ones(2), V=Matrix(1.0I, 2, 2), Vinv=true) = PriorBeta(mu, V, Vinv)

struct PriorSigma
    rho::Int64
    R::Matrix{Float64}
end

PriorSigma(; rho=1, R=Matrix(1.0I, 3, 3) ) = PriorSigma(rho, R)

struct PriorTheta
    prior_beta::PriorBeta
    prior_Sigma::PriorSigma
end

PriorTheta(; prior_beta=PriorBeta(), prior_Sigma=PriorSigma()) = PriorTheta(prior_beta, prior_Sigma)

## collect priors. `slopes` records the slope mode the prior was built for by
## setup_default_priors (:cluster, :common), or :unspecified.
struct InputPriors
    prior_dp::PriorDP
    prior_theta::PriorTheta
    slopes::Symbol
end

InputPriors(prior_dp::PriorDP, prior_theta::PriorTheta) = InputPriors(prior_dp, prior_theta, :unspecified)
InputPriors(; prior_dp = PriorDP(), prior_theta=PriorTheta(), slopes=:unspecified) = InputPriors(prior_dp, prior_theta, slopes)

## --------------------------------------------------------------------------- #
## collect all inputs

struct GibbsInput
    data::InputData # transformed data
    dims::InputDims # data dimensions
    params::InputParams # sampler parameters
    priors::InputPriors # priors
end

GibbsInput(; data=InputData(), dims=InputDims(), params=InputParams(), priors=InputPriors()) =
    GibbsInput(data, dims, params, priors)

## --------------------------------------------------------------------------- #
export RawData, ScaleData, InputData, InputPriors, InputParams, InputDims
export PriorDP, PriorBeta, PriorSigma, PriorTheta
export GibbsInput
