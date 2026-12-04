## ---------------------------------------------------------------------------#
## Output
##
## Saved draws, thinned. Every `thin`-th iteration stores the component parameters and the DP
## state needed downstream: out_theta[s] (the Theta of every component; Theta is immutable and
## the samplers replace it, so the saved vector shares it without copying) and out_dp[s] (J, the
## counts n_j, the stick-breaking weights and alpha). The latent data and labels (n values each)
## are stored only every `latent_thin`-th iteration, and not at all when latent_thin = 0.

## one saved iteration of the DP state (the labels are saved separately, with the latent data)
struct DrawDP
    J::Int64
    njs::Vector{Int64}
    ws::Vector{BlockedWeights}
    alpha::Float64
    eta::Float64
end

DrawDP(s::StateDP) = DrawDP(s.J, copy(s.njs), copy(s.ws), s.alpha, s.eta)

## Every thin-th iteration also stores out_hyper[s] = vcat(m, tau2) of the hierarchical
## intercepts (empty when not in use) and out_sep[s], the separated-units share: the share of
## units in clusters with under 5% or over 95% of their members treated. out_r[s] is the
## learned Sigma scale (r1, r0) (sigma_scale = :hier; empty otherwise). sweep0 is the number of
## sweeps the chain had run before this output's first iteration (set by dpm! when it starts a
## fresh output; 0 otherwise), so saved draw s is sweep sweep0 + s * thin of the chain; effects uses
## it to check that its burn-in covers the collapsed move's adaptive sweeps (Phase 6e). The mapping
## assumes M % thin == 0 in every batch appended to the output and one thin throughout. With
## M % thin != 0 the unsaved tail iterations put later draws at later sweeps than it says, so it
## can only give false warnings, never miss one; it is not valid if thin changed between appended
## batches (out.thin is the first batch's). Outputs saved before Phase 6e (dpm_dump!, JLD2) have no
## sweep0 field.
mutable struct GibbsOut
    out_data::Vector{StateData}
    out_dp::Vector{DrawDP}
    out_theta::Vector{StateTheta}
    out_labels::Vector{Vector{Int64}}
    out_hyper::Vector{Vector{Float64}}
    out_sep::Vector{Float64}
    out_r::Vector{Vector{Float64}}
    thin::Int64
    latent_thin::Int64
    sweep0::Int64
end

## the field list before Phase 6e (sweep0 = 0)
GibbsOut(out_data, out_dp, out_theta, out_labels, out_hyper, out_sep, out_r, thin, latent_thin) =
    GibbsOut(out_data, out_dp, out_theta, out_labels, out_hyper, out_sep, out_r, thin, latent_thin, 0)

## storage for M iterations
function GibbsOut(M::Integer; thin::Integer=1, latent_thin::Integer=0)
    thin >= 1 || throw(ArgumentError("thin must be >= 1, got $thin"))
    latent_thin >= 0 || throw(ArgumentError("latent_thin must be >= 0, got $latent_thin"))
    nl = latent_thin == 0 ? 0 : M ÷ latent_thin
    return GibbsOut(Vector{StateData}(undef, nl), Vector{DrawDP}(undef, M ÷ thin),
                    Vector{StateTheta}(undef, M ÷ thin), Vector{Vector{Int64}}(undef, nl),
                    Vector{Vector{Float64}}(undef, M ÷ thin), Vector{Float64}(undef, M ÷ thin),
                    Vector{Vector{Float64}}(undef, M ÷ thin), thin, latent_thin)
end

## storage for a run with the thinning in params
GibbsOut(params::InputParams) = GibbsOut(params.M; thin=params.thin, latent_thin=params.latent_thin)

## default constructor with no arguments
GibbsOut() = GibbsOut(0)

## --------------------------------------------------------------------------- #
export GibbsOut, DrawDP
