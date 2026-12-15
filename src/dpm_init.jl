export dpm_init, dpm_chain!, dpm_dump!, dpm!, dpm_save, dpm_load, dpm_load_state, dpm_combine_outputs

## initialize, chain, dump, etc.

## function to select sampler
function set_sampler(model::String)

    if model == "dpm"
        f = dpm_gibbs!
    elseif model == "blocked"
        f = dpm_blocked!
    elseif model == "fmn"
        f = dpm_fmn!
    elseif model == "gaussian"
        f = dpm_gaussian!
    elseif model == "marginal"
        f = dpm_marginal!
    else
        throw(DomainError(model, "chosen model does not match known models"))
    end

    return f

end

## initialize sampler
function dpm_init(data::RawData, priors::InputPriors, params::InputParams; xmats_out=false,
                  rng::AbstractRNG=Random.default_rng())
    
    ## Inputs:
    ## data (data type object): DataFrame and Formula objects
    ## prior (prior type object): prior hyperparameters
    ## param (param type object): sampler parameters
    ## rng: random number generator for the initial state (pass the same one to dpm!)
    
    ## Output:
    ## GibbsState : initial sampler state
    ## GibbsInput : fixed objects (data, params, priors)
    ## GibbsOut : pre-allocated storage
    
    ## fail fast on an unknown model (throws DomainError)
    set_sampler(params.model)
    
    M = params.M
    scale_data = params.scale_data
    verbose = params.verbose
    
    if verbose  println("M = $(M)\nscale data = $(scale_data)\nverbose = $(verbose)") end
    
    ## 1. transform raw data -> model matrix
    ##    * Optional: scale data    
    y = Vector{Float64}(data.df[!, data.y_form.lhs.sym])
    d = Vector{Int64}(data.df[!, data.d_form.lhs.sym])
    
    xframe = ModelFrame(data.y_form, data.df)
    xmat = ModelMatrix(xframe).m
    if verbose println("Xmat dim:\nN = ", size(xmat, 1), ", K = ", size(xmat, 2)) end
    
    zframe = ModelFrame(data.d_form, data.df)
    zmat = ModelMatrix(zframe).m
    if verbose println("Zmat dim:\nN = ", size(zmat, 1), ", K = ", size(zmat, 2)) end
    
    ## get dimensions
    n = size(y, 1)
    kx = size(xmat, 2)
    kz = size(zmat, 2)
    ktot = 2*kx + kz
    
    dims = InputDims(n=n, kx=kx, kz=kz, ktot=ktot)
    
    ## scale response?
    if scale_data[1]
        if verbose println("Scaling response...") end
        ys = standardize(y)
    else
        ys = ScaleData(a=y)
    end
    ## scale inputs?
    if scale_data[2]
        if verbose println("Scaling inputs...") end
        xmats = standardize(xmat)
        zmats = standardize(zmat)
    else
        xmats = ScaleData(a=xmat, m=zeros(kx), s=ones(kx))
        zmats = ScaleData(a=zmat, m=zeros(kz), s=ones(kz))
    end
    
    ## construct block-diag H
    Hmat = blockdiag(sparse(zmats.a), sparse(xmats.a), sparse(xmats.a))
    if verbose println("Hmat dim:\nN = ", size(Hmat, 1), ", K = ", ktot) end
    
    ## truncated normal support for latent data
    lower = [ di == 1 ?  0 : -Inf for di in d ]
    upper = [ di == 1 ? Inf : 0 for di in d ]
    
    ## collect data objects
    input_data = InputData(y=ys, d=d, lower=lower, upper=upper, Hmat=Hmat,
                           X=Matrix{Float64}(xmats.a), W=Matrix{Float64}(zmats.a),
                           xnames=string.(coefnames(xframe)), znames=string.(coefnames(zframe)))

    model = params.model
    ## marginal without an intercept in both formulas: name every setting that needs one at once
    ## (DesignA and the collapsed-move check below each name only some of them)
    if model == "marginal" && !("(Intercept)" in input_data.xnames && "(Intercept)" in input_data.znames)
        now = String[]
        params.collapsed_move != :none &&
            push!(now, "collapsed_move = :$(params.collapsed_move)" *
                       (params.collapsed_move == :all ? " (the default for model = \"marginal\" since Phase 6e)" : ""))
        params.slopes == :common && push!(now, "slopes = :common")
        params.hierarchical && push!(now, "hierarchical = true")
        isempty(now) || throw(ArgumentError("Without an intercept in both formulas, model = \"marginal\" needs " *
                                            "collapsed_move = :none, slopes = :cluster and hierarchical = false " *
                                            "(now: $(join(now, ", ")))."))
    end
    if model == "marginal" && priors.slopes != :unspecified && priors.slopes != params.slopes
        @warn "the priors were built for slopes = :$(priors.slopes) but the sampler runs slopes = " *
              ":$(params.slopes); use setup_default_priors(...; slopes = :$(params.slopes))"
    end
    
    ## collect all inputs
    ## prior_beta.V is the precision from here on; prior_beta.Vcov and .Lcov hold the covariance V0
    if !priors.prior_theta.prior_beta.Vinv
        ## keep the given covariance and its factor, convert V to precision
        pb = priors.prior_theta.prior_beta
        priors = InputPriors(priors.prior_dp,
                             PriorTheta(PriorBeta(pb.mu, inv(pb.Vcov), true, pb.Vcov, pb.Lcov),
                                        priors.prior_theta.prior_Sigma), priors.slopes)
    end

    # ADDED: Auto-fix J=1 for gaussian sampler
    if model == "gaussian" && priors.prior_dp.J != 1
        @warn "Gaussian sampler requires J=1 (single component). Automatically setting J=1."
        # Create new priors with J=1
        new_prior_dp = PriorDP(alpha=priors.prior_dp.alpha, J=1, 
                               alpha_shape=priors.prior_dp.alpha_shape, 
                               alpha_rate=priors.prior_dp.alpha_rate)
        priors = InputPriors(prior_dp=new_prior_dp, prior_theta=priors.prior_theta, slopes=priors.slopes)
    end
    ## the fmn sampler has no alpha update (its conditional is not the Escobar-West one)
    if model == "fmn" && priors.prior_dp.alpha_shape != 0
        @warn "model = \"fmn\" holds alpha fixed at prior_dp.alpha = $(priors.prior_dp.alpha); the Gamma(alpha_shape, alpha_rate) prior on alpha is not used. Pass alpha_shape = 0 to the priors to silence this."
    end

    input = GibbsInput(data=input_data, dims=dims, params=params, priors=priors)
    
    ## 2. initialize sampler state
    if verbose println("Initializing state...") end  
    
    ## 2a. initialize latent data:
    ## sample selection outcome
    dstar = zeros(n)
    @inbounds for i in 1:n
        dstar[i] = rand(rng, truncated(Normal(0, 1), lower[i], upper[i]) )
    end
    ## initialize potential outcomes using observed data
    state_data = StateData(dstar=dstar, y1=copy(ys.a), y0=copy(ys.a))
    
    ## 2b. initialize DP:
    ## assign component membership uniformly
    J = priors.prior_dp.J
    labels = J != 1 ? [rand(rng, 1:J) for i in 1:n] : ones(Int64, n)
    if model in ("dpm", "marginal")
        ## the Polya-urn and Design A samplers keep only occupied components (J = number of clusters),
        ## so relabel the occupied ones as 1:k
        occupied = sort(unique(labels))
        relabel = zeros(Int64, J)
        relabel[occupied] = 1:length(occupied)
        labels = relabel[labels]
        J = length(occupied)
    end
    ## count component memberships, with a (possibly zero) count for every component 1:J
    njs = zeros(Int64, J)
    for l in labels
        njs[l] += 1
    end
    ## collect DP hyperparameters
    ## initialize alpha to prior alpha, eta = 0
    state_dp = StateDP(J=J, labels=labels, njs=njs, ws=BlockedWeights[], alpha=priors.prior_dp.alpha, eta=0.0)
    rebuild_members!(state_dp)
    if input.params.model == "blocked"
        ## initialize weights
        state_dp.ws = fill(BlockedWeights(), J)
        state_dp = compute_weights!(rng, state_dp)
    elseif input.params.model == "fmn"
        state_dp.alpha = state_dp.alpha / float(state_dp.J)
    end
        
    ## 2c. initialize theta:
    ## sample theta from prior
    state_theta = StateTheta()
    for j in 1:state_dp.J
        ##beta_j = priors.prior_theta.prior_beta.mu + chol(priors.prior_theta.prior_beta.V)'*randn(ktot)
        ##Sigma_j = NobileWishart(priors.prior_theta.prior_Sigma.rho,
        ##                        priors.prior_theta.prior_Sigma.rho * priors.prior_theta.prior_Sigma.R )
        ##state_theta[j] = Theta(beta=beta_j, Sigma=Sigma_j)
        sample_prior_theta!(rng, state_theta, priors.prior_theta, j)
    end
    if model == "marginal"
        ## Design A: one shared b (the slopes of component 1's prior draw) under :common
        D = DesignA(input)
        b = state_theta[1].beta[D.gidx]
        for j in 1:state_dp.J
            state_theta[j] = Theta(beta=full_beta(D, state_theta[j].beta[D.cidx], b), Sigma=state_theta[j].Sigma)
        end
        state_hyper = D.hier ? StateHyper(m=copy(D.mu_m), tau2=D.tau_scale ./ (D.tau_shape - 1)) : StateHyper()
    else
        state_hyper = StateHyper()
    end
    ## the learned Sigma scale starts at the priors' r (Phase 6a')
    if params.sigma_scale == :hier
        model in ("marginal", "gaussian") || throw(ArgumentError("sigma_scale = :hier is implemented for the marginal and gaussian samplers"))
        Rp = priors.prior_theta.prior_Sigma.R
        maximum(abs, Rp - Diagonal(diag(Rp))) == 0 || throw(ArgumentError("sigma_scale = :hier (the default for marginal and gaussian) needs a diagonal R; use InputParams(sigma_scale = :fixed) for a general R"))
        state_hyper.r = [Rp[2, 2], Rp[3, 3]]
    end
    
    ## 2d. collect sampler state parameters
    ## pre-compute constant factors for sampler
    Vmu = *(priors.prior_theta.prior_beta.V, priors.prior_theta.prior_beta.mu)
    zdenom = priors.prior_dp.alpha + n - 1
    ## set the initial sampler state
    ##state_sampler = StateSampler(); state_sampler.Vmu=Vmu; state_sampler.zdenom=zdenom
    state_sampler = StateSampler(chain=false, batch_n=1, batch_m=0, batch_1=1, Vmu=Vmu, zdenom=zdenom)
    ## the collapsed move (Phase 4g): marginal and gaussian only, needs both intercepts
    if params.collapsed_move != :none
        model in ("marginal", "gaussian") ||
            throw(ArgumentError("collapsed_move = :$(params.collapsed_move) is implemented for the marginal and gaussian samplers only"))
        ("(Intercept)" in input.data.xnames && "(Intercept)" in input.data.znames) ||
            throw(ArgumentError("collapsed_move = :$(params.collapsed_move)" *
                                (params.collapsed_move == :all ? " (the default for model = \"$model\" since Phase $(model == "marginal" ? "6e" : "6f"))" : "") *
                                " needs an intercept column in both formulas; pass InputParams(collapsed_move = :none) to run without the move"))
        collapsed_intercepts(input)
        state_sampler.collapsed = CollapsedAdapt(collapsed_k(params))
    end
    ## the burn-in hold (Phase 7, F6): an explicit H > 0 only for marginal with slopes = :common and
    ## hierarchical = true; :auto (the default) resolves to 500 there and 0 elsewhere (hold_sweeps)
    check_burnin_hold(params)
    warn_hold_adapt(params)
    
    ## 2e. collect all state variables
    state = GibbsState(state_data=state_data, state_dp=state_dp,
                       state_theta=state_theta, state_sampler=state_sampler, state_hyper=state_hyper)
    
    ## 3. pre-allocate output
    out = GibbsOut(params)
    
    if verbose println("Ready!") end
    
    if xmats_out
        return (state, input, out, xmats, zmats)
    else
        return (state, input, out)
    end
    
end

## append new output to old
function dpm_chain!(state::GibbsState, input::GibbsInput, out::GibbsOut; test=false,
                    rng::AbstractRNG=Random.default_rng())
    ## 1. pre-allocate output
    ##out = GibbsOut( [out, Array(StateTheta, input.params.M) ] )    
    dpm_sampler = set_sampler(input.params.model)
    ## pre-allocate storage for new chain
    out_new = GibbsOut(input.params)
    ## 2. run sampler
    if input.params.verbose println("Continuing from last state...") end
    state, input, out_new = dpm_sampler( state, input, out_new, test=test, rng=rng )
    ## append new output to old output
    ##out.out_M += out_new.out_M
    append!(out.out_data, out_new.out_data)
    append!(out.out_dp, out_new.out_dp)
    append!(out.out_theta, out_new.out_theta)
    append!(out.out_labels, out_new.out_labels)
    append!(out.out_hyper, out_new.out_hyper)
    append!(out.out_sep, out_new.out_sep)
    append!(out.out_r, out_new.out_r)
    return (state, input, out)
end

## wrapper to call sampler
## rng: the random number generator for every draw (default: the global RNG)
function dpm!(state::GibbsState, input::GibbsInput, out::GibbsOut=GibbsOut(0); test=false,
              rng::AbstractRNG=Random.default_rng())
    check_burnin_hold(input.params)   # also when the params were changed after dpm_init
    if ( state.state_sampler.chain && length(out.out_dp) > 0 )
        ## append output
        out_tup = dpm_chain!(state, input, out, test = test, rng = rng)
    else
        ## new chain: (re)size the output for M iterations
        prepare_out!(out, input.params)
        out.sweep0 = state.state_sampler.batch_m   # the sweeps run before this output's first
        ## run new chain
        dpm_sampler = set_sampler(input.params.model)
        out_tup = dpm_sampler(state, input, out, test=test, rng=rng)
    end
    input.params.model == "marginal" && warn_separated(out_tup[3])
    warn_adapting(state, input.params; test=test)
    return out_tup
end

## Phase 6e: warn when the collapsed move is on and the chain has not yet run past its adaptive
## sweeps 1..collapsed_adapt, which are not pi-invariant: no draw so far may be used. Not in test
## mode (test = true keeps the latent data fixed and skips the move)
## Phase 7: the same for the burn-in hold's sweeps 1..H (H = hold_sweeps(p), 500 under the default
## :auto in scope). The threshold is the larger of collapsed_adapt (move on) and H (hold on); the
## message names the one(s) that apply.
function warn_adapting(state::GibbsState, p::InputParams; test::Bool=false)
    test && return nothing
    m = state.state_sampler.batch_m
    H = hold_sweeps(p)
    mv = p.collapsed_move != :none && m <= p.collapsed_adapt
    hd = H > 0 && m <= H
    if hd
        thr = max(p.collapsed_move != :none ? p.collapsed_adapt : 0, H)
        @warn "$(hold_label(p)): the chain has run $m sweeps, all within its first $H (burnin_hold) held sweeps, in which the shared slopes and (m, tau2) are held at a one-cluster fit$(mv ? ", and within the collapsed move's first $(p.collapsed_adapt) (collapsed_adapt) adaptive sweeps" : ""); these are not draws from the posterior. Continue the chain past sweep $thr (call dpm! again) and discard its first $thr sweeps as burn-in (effects(...; burn)); or pass InputParams(burnin_hold = 0)."
    elseif mv
        @warn "collapsed_move = :$(p.collapsed_move): the chain has run $m sweeps, all within the move's first $(p.collapsed_adapt) (collapsed_adapt) adaptive sweeps, which are not draws from the posterior. Continue the chain past sweep $(p.collapsed_adapt) (call dpm! again) and discard the adaptive sweeps as burn-in (effects(...; burn)); or pass InputParams(collapsed_move = :none)."
    end
    return nothing
end

## Phase 7: H = hold_sweeps(p) >= collapsed_adapt with the move on puts all of the move's
## adaptation inside the hold, so the frozen proposal is tuned to the held state rather than to the
## free chain. The chain stays valid (both are burn-in only), so this warns rather than rejects.
## collapsed_adapt = 0 (no adaptation) does not warn.
function warn_hold_adapt(p::InputParams)
    H = hold_sweeps(p)
    (H > 0 && p.collapsed_move != :none && p.collapsed_adapt > 0 && H >= p.collapsed_adapt) || return nothing
    @warn "$(hold_label(p)) >= collapsed_adapt = $(p.collapsed_adapt): all of the collapsed move's proposal adaptation happens while the shared slopes and (m, tau2) are held, so its frozen proposal is tuned to the held state. Valid, but pass collapsed_adapt > burnin_hold to let the move adapt after the hold."
    return nothing
end

## warn when the posterior mean of the separated-units share (units in clusters under 5% or
## over 95% treated) exceeds `level`
function warn_separated(out::GibbsOut; level::Real=0.05)
    sep = filter(isfinite, out.out_sep)
    isempty(sep) && return nothing
    s = mean(sep)
    s > level && @warn @sprintf("%.1f%% of units sit, on average, in clusters that are under 5%% or over 95%% treated: their treated or control outcome is identified from little data (separated-units diagnostic, out.out_sep)", 100s)
    return nothing
end

## calls:
## 1a. collect raw data, priors, params, setting prior_beta.V = inv(V)
## 1b. open connection for saving? o = open(...)
## 2. call init:
##    state, input, out = dpm_init(raw_data, priors, params)
## 3. save {state, input}?
## 
## 4. call sampler:
##    state, input, out = dpm((state, input, out)...)
##    out_tup = dpm_gibbs(dpm_init(raw_data, priors, params)...)
## 5. save {out}?
##
## 6. write to disk and dump?
##

## --------------------------------------------------------------------------- #
## saving and loading (JLD2)
##
## A file holds "state" and "input" (the latest saved) and one entry per output batch, keyed
## "out-<a>:<b>": the batch holds sweeps a..b of the chain (a = out.sweep0 + 1, b = the chain's
## sweep count when it was saved).

save_path(fname::AbstractString, dir::AbstractString) = joinpath(dir, fname * ".jld2")

"""
    dpm_save(state, input, out; fname = "out", dir = "./") -> path

Save `out` to the JLD2 file `joinpath(dir, fname * ".jld2")` under the key `"out-<a>:<b>"`, where
`a = out.sweep0 + 1` and `b` is the number of sweeps the chain has run, together with `state`
and `input`. If the file exists, the batch is added to it and `"state"` and `"input"` are
replaced by the ones passed. Runs no sweeps. Throws an `ArgumentError` if `out` holds no sweeps
(for example straight after `dpm_init`). Read the file back with `dpm_load` and join its batches
with `dpm_combine_outputs`. An output that `dpm!` has appended to since its last save repeats the
saved sweeps: save it to a new file, or run the chain in batches with `dpm_dump!`.
"""
function dpm_save(state::GibbsState, input::GibbsInput, out::GibbsOut; fname::String="out", dir::String="./")
    out_m = state.state_sampler.batch_m
    out_m > out.sweep0 ||
        throw(ArgumentError("dpm_save: out holds no sweeps (the chain has run $out_m sweeps and out starts after sweep $(out.sweep0)); run dpm! first"))
    batch_key = "out-$(out.sweep0 + 1):$(out_m)"
    filename = save_path(fname, dir)
    if isfile(filename)
        if input.params.verbose println("Updating existing file $filename...") end
        existing_data = load(filename)
        existing_data["state"] = state
        existing_data["input"] = input
        existing_data[batch_key] = out
        save(filename, existing_data)
    else
        if input.params.verbose println("Creating new file $filename...") end
        save(filename, Dict("state" => state, "input" => input, batch_key => out))
    end
    return filename
end

"""
    dpm_dump!(state, input, out; fname = "out", dir = "./", rng) -> (state, input, out_new)

Save `out` with `dpm_save`, then run `input.params.M` more sweeps into a new output and return
it. Use it to run a long chain in batches without keeping every draw in memory. To save without
sampling, call `dpm_save`.
"""
function dpm_dump!(state::GibbsState, input::GibbsInput, out::GibbsOut;
                   fname::String="out", dir::String="./", rng::AbstractRNG=Random.default_rng())
    dpm_save(state, input, out; fname=fname, dir=dir)
    ## run the sampler into a new output
    out = GibbsOut(input.params)
    out.sweep0 = state.state_sampler.batch_m
    GC.gc()
    state.state_sampler.batch_n += 1
    state.state_sampler.batch_1 += state.state_sampler.batch_m # increment starting point
    check_burnin_hold(input.params)
    dpm_sampler = set_sampler(input.params.model)
    if input.params.verbose println("Continuing from last state...") end
    state, input, out = dpm_sampler( state, input, out, rng=rng)
    input.params.model == "marginal" && warn_separated(out)
    warn_adapting(state, input.params)
    return (state, input, out)
end

"""
    dpm_load(fname = "out", dir = "./") -> (state, input, out)

Load a file written by `dpm_save` or `dpm_dump!`. With one saved batch, `out` is that batch;
with several, it is a `Dict` from batch key to batch, which `dpm_combine_outputs` joins.
"""
function dpm_load(fname::String="out", dir::String="./")
    filename = save_path(fname, dir)

    if !isfile(filename)
        error("File $filename does not exist!")
    end

    data = load(filename)

    # Extract core objects
    state = data["state"]
    input = data["input"]

    # Find all output batches
    output_keys = filter(k -> startswith(string(k), "out-"), keys(data))

    if length(output_keys) == 1
        # Single batch
        out = data[first(output_keys)]
        return (state, input, out)
    else
        # Multiple batches - return as dictionary
        outputs = Dict()
        for key in output_keys
            outputs[string(key)] = data[key]
        end
        return (state, input, outputs)
    end
end

"""
    dpm_load_state(fname = "out", dir = "./") -> state

The last saved state in a file written by `dpm_save` or `dpm_dump!`.
"""
function dpm_load_state(fname::String="out", dir::String="./")
    filename = save_path(fname, dir)

    if !isfile(filename)
        error("File $filename does not exist!")
    end

    return load(filename, "state")
end

## the sweep range a:b of a batch key "out-<a>:<b>"
function batch_range(key)
    m = match(r"^out-(\d+):(\d+)$", string(key))
    m === nothing && throw(ArgumentError("dpm_combine_outputs: batch key $(repr(key)) is not of the form \"out-<a>:<b>\""))
    a, b = parse(Int, m[1]), parse(Int, m[2])
    1 <= a <= b || throw(ArgumentError("dpm_combine_outputs: batch key $(repr(key)) has an empty sweep range"))
    return a, b
end

"""
    dpm_combine_outputs(outputs::Dict) -> GibbsOut

Join the output batches that `dpm_load` returns (keys `"out-<a>:<b>"`) into one `GibbsOut`, in
sweep order. The result is new: no batch is changed. The draw objects themselves are shared
with the batches, not copied. Its `sweep0` is the first batch's `a - 1`,
so dropping the first batches (for example the burn-in) is allowed.

Throws an `ArgumentError` when a key does not parse, when a batch disagrees with its key
(`out.sweep0 != a - 1`, or `length(out.out_dp) * thin != b - a + 1`), when `thin` or
`latent_thin` differ between batches, or when the batches overlap or leave a gap.
"""
function dpm_combine_outputs(outputs::Dict)
    isempty(outputs) && throw(ArgumentError("dpm_combine_outputs: no batches"))
    batches = sort([(batch_range(k)..., string(k), v) for (k, v) in outputs], by=first)
    thin, latent_thin = batches[1][4].thin, batches[1][4].latent_thin
    prev_b = 0
    for (i, (a, b, key, out)) in enumerate(batches)
        (out.thin == thin && out.latent_thin == latent_thin) ||
            throw(ArgumentError("dpm_combine_outputs: batch $key has thin = $(out.thin), latent_thin = $(out.latent_thin); batch $(batches[1][3]) has thin = $thin, latent_thin = $latent_thin"))
        out.sweep0 == a - 1 ||
            throw(ArgumentError("dpm_combine_outputs: batch $key starts after sweep $(out.sweep0) (out.sweep0), not $(a - 1) as its key says"))
        length(out.out_dp) * thin == b - a + 1 ||
            throw(ArgumentError("dpm_combine_outputs: batch $key holds $(length(out.out_dp)) draws at thin = $thin, which is $(length(out.out_dp) * thin) sweeps, not the $(b - a + 1) its key says (the keys assume M is a multiple of thin)"))
        if i > 1
            a <= prev_b &&
                throw(ArgumentError("dpm_combine_outputs: batches $(batches[i-1][3]) and $key overlap (a batch saved from an output that dpm! appended to repeats earlier sweeps; keep only the longer one)"))
            a == prev_b + 1 ||
                throw(ArgumentError("dpm_combine_outputs: sweeps $(prev_b + 1):$(a - 1) are missing between batches $(batches[i-1][3]) and $key"))
        end
        prev_b = b
    end
    outs = [x[4] for x in batches]
    ## new vectors (the draws themselves are shared, not copied)
    joined(f) = foldl((r, o) -> append!(r, getfield(o, f)), outs[2:end]; init=copy(getfield(outs[1], f)))
    return GibbsOut(joined(:out_data), joined(:out_dp), joined(:out_theta), joined(:out_labels),
                    joined(:out_hyper), joined(:out_sep), joined(:out_r), thin, latent_thin, batches[1][1] - 1)
end

    
## pre-define functions in sampler?
##update_labels!(state::GibbsState) = update_labels!(state::GibbsState, input)
##update_params!(state::GibbsState) = update_params!(state::GibbsState, input)
##if input.priors.prior_dp.alpha_shape != 0.0 update_alpha!(state::GibbsState) = update_alpha!(state::GibbsState, input) end
