# runtests.jl
using Test
include("TestHelpers.jl")
using .TestHelpers

println("Running CausalMixtures.jl Tests...")
println("="^50)

result = @testset "CausalMixtures.jl Tests" begin
    # test constructors
    include("testgibbsinput.jl")
    include("testgibbsstate.jl")
    include("testgibbsout.jl")
    include("testCausalMixtures.jl")
    include("testdpm_init.jl")

    # statistical test helpers
    include("test_helpers.jl")

    # test functionality
    include("testgibbsppd.jl")
    include("test_priors.jl")
    include("test_samplers.jl")
    include("test_simulation_utils.jl")

    # Phase 1 correctness fixes
    include("test_phase1_fixes.jl")
    include("test_phase1_followups.jl")
    include("test_new_beta_draw.jl")

    # ... include other test files as needed
    
    # Integration tests
    include("integration/test_hedonic_model.jl")
end

# Print summary display. A failing outer @testset throws before this point, so
# reaching it means every test passed (or is marked broken). Julia 1.13 changed
# the type of the internal `anynonpass` field, so it is no longer read here.
println("\n🎯 TEST RESULTS")
println("="^50)
println("🎉 ALL TESTS PASSED!")
println("📊 Test object: $result")
println("="^50)
