# test/test_new_beta_draw.jl -- the new-cluster beta draw used by the dpm sampler
# (new_beta_cov followed by sample_new_beta).
#
# Given one unit (Hi, yi) and its Sigma, the draw should come from the conjugate
# posterior of beta:
#     precision P = Hi' S^-1 Hi + V0^-1
#     mean        P \ (Hi' S^-1 yi + V0^-1 mu)
#     covariance  P^-1
using Test, CausalMixtures, LinearAlgebra, SparseArrays, Random, Statistics
isdefined(Main, :TestHelpers) || include("TestHelpers.jl")
using .TestHelpers

@testset "new-cluster beta draw" begin
    Hd = [1.0 0.5 0.0  0.0;
          0.0 0.0 1.0 -0.3;
          0.0 0.0 1.0  0.8]
    Hi = sparse(Hd)
    S = [ 1.0 0.3 -0.2;
          0.3 1.5  0.4;
         -0.2 0.4  2.0]
    Vprec = Matrix(Diagonal([0.5, 2.0, 1.0, 0.25]))    # prior precision V0^-1
    mu = [0.2, -0.1, 0.3, 0.0]
    yi = [0.7, -1.2, 0.4]
    p = CausalMixtures.PriorTheta(CausalMixtures.PriorBeta(mu, Vprec, true),
                                  CausalMixtures.PriorSigma())
    Vmu = Vprec * mu

    P = Hd' * (S \ Hd) + Vprec
    target_mean = P \ (Hd' * (S \ yi) + Vmu)
    target_cov = inv(P)

    seed_global!()
    N = 100_000
    draws = Matrix{Float64}(undef, N, length(mu))
    for n in 1:N
        draws[n, :] = CausalMixtures.sample_new_beta(CausalMixtures.new_beta_cov(p, Hi, yi, S)..., Vmu, yi)
    end

    # Broken since 9cfd7c0. Two lines need fixing in src/sampler_functions.jl:
    #   new_beta_cov:    Hi' / L_S.U gives Hi' U^-1, not Hi' S^-1 (S = U'U).
    #   sample_new_beta: L_prec.U' \ z draws with the wrong covariance; L_prec.U \ z is right.
    # Once they are fixed, change @test_broken to @test.
    @test_broken means_match(draws, target_mean)
    @test_broken covs_match(draws, target_cov; mean=target_mean)
end
