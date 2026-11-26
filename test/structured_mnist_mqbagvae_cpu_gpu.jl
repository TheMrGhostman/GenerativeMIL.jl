# Run: julia --project test/structured_mnist_mqbagvae_cpu_gpu.jl  (needs the c2102 mnist_clock checkpoint for the first testset)
# Check of the HSTree registry entries structured_mnist_bagvae and MQ-BagVAE (structured_mnist_mq{bagvae,bagae}):
# old checkpoint loads into the default model; MQ VAE/AE (query_prior "cmog") build, forward, backward; query_prior guard.
using Test, Random, Flux, CUDA, Zygote, Optimisers, MLUtils, JLD2, JSON3, YAML
using GenerativeMIL
const G = GenerativeMIL
include("/home/zorekmat/MIL/GenerativeMIL/experiments/HSTreesGeneration/model_registry.jl")

Random.seed!(1)
nonzero(x) = x !== nothing && any(!iszero, Array(x))
leaf_nonzero(g::AbstractArray{<:Number}) = nonzero(g)
leaf_nonzero(g::AbstractArray) = any(leaf_nonzero, g)   # e.g. Vector of per-layer gradients
leaf_nonzero(g::Union{NamedTuple,Tuple}) = any(leaf_nonzero, values(g))
leaf_nonzero(::Any) = false
pvec(m) = vcat([vec(Array(p)) for p in Flux.trainables(m)]...)

cfgfile = "/home/zorekmat/MIL/GenerativeMIL/experiments/HSTreesGeneration/configs/mnist_clock_configs/mcd_smbagvae_c2202.yml"
mcfg = Dict{Symbol,Any}(Symbol(k) => v for (k, v) in YAML.load_file(cfgfile)["model"])
delete!(mcfg, :model_type)

@testset "old checkpoint loads into structured_mnist_bagvae" begin
    run = "/home/zorekmat/MIL/GenerativeMIL/data/HSTreeGenExperiments/mnist_clock/structured_mnist_bagvae/seed=1/mcd_smbagvae_c2102_ID-619544"
    c = JSON3.read(read(joinpath(run, "config.json"), String))
    oc = Dict{Symbol,Any}(Symbol(k) => v for (k, v) in c[:model_cfg])
    st = JLD2.load(joinpath(run, "model_state", "model_state_final.jld2"), "model_state")
    idim = size(st.encoder.prepool.layers[1].weight, 2)
    m = build_model(oc[:model_type], oc; idim=idim)
    @test m.disc_bagvae.query_prior === MLUtils.randn_like
    Flux.loadmodel!(m, st)
    @test true
    @info "old checkpoint loaded, idim = $idim"
end

@testset "query_prior guard" begin
    @test_throws ArgumentError build_model("structured_mnist_bagvae", merge(mcfg, Dict(:query_prior => "cmog")); idim=2)
    @test_throws ArgumentError build_model("structured_mnist_mqbagvae", merge(mcfg, Dict(:query_prior => "gaussian")); idim=2)
    # explicit, agreeing query_prior is allowed
    @test build_model("structured_mnist_mqbagvae", merge(mcfg, Dict(:query_prior => "cmog", :n_codes => 16)); idim=2) isa StructuredMnistBagVAE
end

function check(device, devname)
    idim, npts, L, bs = 2, 32, 6, 3
    for (mt, extra) in [("structured_mnist_bagvae", Dict()), ("structured_mnist_mqbagvae", Dict(:n_codes => 16)),
                        ("structured_mnist_mqbagae", Dict(:n_codes => 16))]
        @testset "$devname | $mt" begin
            m = build_model(mt, merge(mcfg, extra); idim=idim) |> device
            iscmog = m.disc_bagvae.query_prior isa ConditionalMixtureOfGaussians
            @test iscmog == (mt != "structured_mnist_bagvae")
            devname == "GPU" && @test m.output[1].weight isa CuArray
            x = randn(Float32, idim, npts, L, bs)
            mask = falses(1, npts, L, bs)
            for b in 1:bs, l in 1:rand(2:L); mask[1, 1:rand(8:npts), l, b] .= true; end
            x = x .* mask
            x, mask = device(x), device(mask)
            lossf = G._loss_fn(m)
            kw = G.is_variational(m) ? (; β=1f-3) : (; γ=0f0)
            ℒ, (∇,) = Zygote.withgradient(mm -> lossf(mm, x, mask, chamfer_pairwise_distance; α₁=1f0, α₂=0f0, τ=1f0, σ_min=0.05f0, kw...)[1], m)
            @test isfinite(ℒ)
            @test leaf_nonzero(∇.encoder) && leaf_nonzero(∇.decoder)
            if iscmog
                g = ∇.disc_bagvae.query_prior
                @test nonzero(g.μ) && nonzero(g.Σ) && leaf_nonzero(g.α_net)
            end
            # generation path: predicted digit count
            out = m(x, mask; gt_card=false, τ=1f0, σ_min=0.05f0)
            @test size(out[1]) == (idim, npts, L, bs)
            # one optimiser step through the model's optim_step (loss_kwargs as the trainer passes them)
            opt = Optimisers.setup(Optimisers.Adam(1f-3), m)
            p0 = pvec(m)
            m2, _, logs = G.optim_step(m, (cpu(x), cpu(mask)), opt, chamfer_pairwise_distance, device; α₁=1f0, α₂=0f0, τ=1f0, σ_min=0.05f0, kw...)
            @test pvec(m2) != p0
        end
    end
end

check(cpu, "CPU")
CUDA.functional() ? check(cu, "GPU") : @info "no GPU"
