# bench/phase4g_redraw_check.jl -- Phase 4g planted bugs B2/B3 checked directly on one unit:
#   julia --project=. bench/phase4g_redraw_check.jl   (table in bench/geweke_4g_long.md)
# One treated unit, L_old ~ p(L | theta_old) exactly, then theta'. Compare the latent law after B2
# (keep L_old), B3 (update_latent! scan under theta') and the
# correct joint redraw (r2_draw under theta') with the exact p(L | theta') (another r2_draw).
using CausalMixtures, Random, Statistics, Distributions
const CM = CausalMixtures
rng = Xoshiro(1)
d, y = 1, 0.4
S_old = CM.sigma_from_delta_omega([0.2, -0.3], [0.3 0.05; 0.05 0.3])
S_new = CM.sigma_from_delta_omega([0.5, -0.1], [0.3 0.05; 0.05 0.3])   # same Omega, new delta
mu_old = (0.1, 0.0, 0.0); mu_new = (0.1, 0.3, -0.2)                   # new outcome intercepts
N = 1_000_000
stat(z) = (z[1], z[3], z[1] * z[3])       # d*, y0 (missing), d* y0
function b3(rng, zold)
    lm = CM.LatentMoments(S_new)
    md, m1, m0 = mu_new
    y1, y0 = CM.draw_ymiss(rng, lm, md, m1, m0, zold[1], y, d)
    mu_d = md + (y1 - m1) * lm.sd1 + (y0 - m0) * lm.sd0
    ds = rand(rng, truncated(Normal(mu_d, sqrt(lm.omega_d)), 0.0, Inf))
    return (ds, y1, y0)
end
res = Dict{String,Matrix{Float64}}()
for (nm, f) in (("exact", () -> CM.r2_draw(rng, mu_new, S_new, y, d, 0.0)),
                ("correct (joint redraw)", () -> (CM.r2_draw(rng, mu_old, S_old, y, d, 0.0); CM.r2_draw(rng, mu_new, S_new, y, d, 0.0))),
                ("B2 (keep L_old)", () -> CM.r2_draw(rng, mu_old, S_old, y, d, 0.0)),
                ("B3 (update_latent!)", () -> b3(rng, CM.r2_draw(rng, mu_old, S_old, y, d, 0.0))))
    res[nm] = reduce(hcat, [collect(stat(f())) for _ in 1:N])'
end
E = res["exact"]
println("| kernel | E d* | E y0 | E d* y0 | max |z| vs exact |")
println("|---|---|---|---|---|")
for nm in ("exact", "correct (joint redraw)", "B2 (keep L_old)", "B3 (update_latent!)")
    A = res[nm]
    m = vec(mean(A, dims=1))
    z = (m .- vec(mean(E, dims=1))) ./ sqrt.(vec(var(A, dims=1)) ./ N .+ vec(var(E, dims=1)) ./ N)
    println("| $nm | ", join([round(x, digits=4) for x in m], " | "), " | ", nm == "exact" ? "-" : round(maximum(abs, z), digits=1), " |")
end
