"""
Smoke tests for DiscreteBagVAE query priors (CPU, and GPU when CUDA is functional):

1. Backward compatibility: default (query_prior = :gaussian) models load the final
   `model_state` of old trained runs (Flux.loadmodel!), and the loaded parameters match.
2. Construction of :gaussian and :cmog (ConditionalMixtureOfGaussians) for m_z = 1 and m_z > 1.
3. Forward pass: shapes of x̂ and n̂, training path (gt_card=true) and generation path (gt_card=false).
4. Backward pass: elbo / loss gradients are finite, reach the cmog parameters (α_net, μ, Σ),
   and one optim_step (with τ, σ_min forwarded as kwargs) changes the parameters.

Run: julia --project test/discretebagvae_query_prior_cpu_gpu.jl
"""

using Test
using Random
using Flux
using CUDA
using Zygote
using Optimisers
using MLUtils
using JLD2, JSON3
using GenerativeMIL

const M = GenerativeMIL   # models are included directly into the main module

Random.seed!(123)

all_finite(x::Number) = isfinite(x)
all_finite(x) = all(isfinite, Array(x))
nonzero(x) = x !== nothing && any(!iszero, Array(x))
# true if any array leaf of a (nested NamedTuple/Tuple) gradient is non-zero
any_nonzero_leaf(g::AbstractArray) = nonzero(g)
any_nonzero_leaf(g::Union{NamedTuple, Tuple}) = any(any_nonzero_leaf, values(g))
any_nonzero_leaf(::Any) = false
params_vec(model) = vcat([vec(Array(p)) for p in Flux.trainables(model)]...)

# one-hot bags like bag_digits / topic_bags: x (n_classes, n_max, bs), x_mask (1, n_max, bs), first c[b] slots present
function make_batch(; n_classes::Int=10, n_max::Int=8, bs::Int=5)
    x = zeros(Float32, n_classes, n_max, bs)
    x_mask = falses(1, n_max, bs)
    for b in 1:bs
        c = rand(1:n_max)
        x_mask[1, 1:c, b] .= true
        for i in 1:c
            x[rand(1:n_classes), i, b] = 1f0
        end
    end
    return x, x_mask
end

# small model through the config constructor (the path the train script uses)
make_model(; query_prior="gaussian", m_z=1, gaussian_mlp=true, kwargs...) =
    M.discretebagvae_constructor_from_named_tuple(; idim=10, hdim=16, heads=2, zdim=8, m_z=m_z, n_layers=2,
        att_layers=1, cp_layers=2, gaussian_mlp=gaussian_mlp, query_prior=query_prior, kwargs...)

const logpdf = pairwise_logitcrossentropy

# ----------------------------------------------------------------------------------------------
@testset "backward compatibility: old checkpoints load into the default model" begin
    dd = joinpath(@__DIR__, "..", "data", "GenExperiments")
    runs = [
        joinpath(dd, "topic_bags", "discretebagvae", "seed=1", "discretebagvae_c010_ID-386213"),   # m_z = 4, VAE
        joinpath(dd, "bag_digits", "discretebagae", "seed=1", "discretebagae_c001_ID-362101"),     # m_z = 1, AE
    ]
    for run in runs
        if !isfile(joinpath(run, "model_state", "model_state_final.jld2"))
            @info "skipping (run not found): $run"
            continue
        end
        cfg = JSON3.read(read(joinpath(run, "config.json"), String))
        model_cfg = Dict{Symbol, Any}(Symbol(k) => v for (k, v) in cfg[:model_cfg])
        idim = cfg[:data_cfg][:n_classes]
        model = M.discretebagvae_constructor_from_named_tuple(; idim=idim, model_cfg...)
        @test model.query_prior === MLUtils.randn_like
        state = JLD2.load(joinpath(run, "model_state", "model_state_final.jld2"), "model_state")
        Flux.loadmodel!(model, state)
        # loaded parameters equal the stored ones (compare via a model rebuilt from the same state)
        model2 = M.discretebagvae_constructor_from_named_tuple(; idim=idim, model_cfg...)
        Flux.loadmodel!(model2, state)
        @test params_vec(model) == params_vec(model2)
        x, x_mask = make_batch(; n_classes=idim, n_max=16, bs=4)
        x̂, _, n̂ = model(x, x_mask)
        @test size(x̂) == size(x)
        @info "loaded old checkpoint OK: $(basename(run)) (m_z = $(model_cfg[:m_z]))"
    end
end

# ----------------------------------------------------------------------------------------------
@testset "default constructor is unchanged (no extra parameters, same init with init_seed)" begin
    a = make_model(; init_seed=7)
    b = make_model(; init_seed=7, n_codes=999, qp_layers=5)   # cmog-only kwargs must be ignored by :gaussian
    @test params_vec(a) == params_vec(b)
    @test Flux.state(a.query_prior) == Flux.state(b.query_prior)
    @test_throws ArgumentError make_model(; query_prior="nope")
end

# ----------------------------------------------------------------------------------------------
function run_suite(device::Function, devname::String)
    configs = [
        (name="gaussian m_z=1",      kw=(query_prior="gaussian", m_z=1)),
        (name="gaussian m_z=3",      kw=(query_prior="gaussian", m_z=3)),
        (name="cmog m_z=1",          kw=(query_prior="cmog", m_z=1, n_codes=12)),
        (name="cmog m_z=3",          kw=(query_prior="cmog", m_z=3, n_codes=12, qp_pre_layers=2, qp_layers=2)),
        (name="cmog m_z=3 AE",       kw=(query_prior="cmog", m_z=3, n_codes=12, gaussian_mlp=false)),
    ]
    n_max, bs = 8, 5
    for c in configs
        @testset "$devname | $(c.name)" begin
            model = make_model(; c.kw...) |> device
            devname == "GPU" && @test model.z_to_kv.weight isa CuArray   # really on the GPU
            iscmog = model.query_prior isa ConditionalMixtureOfGaussians
            x, x_mask = make_batch(; n_max=n_max, bs=bs)
            x, x_mask = device(x), device(x_mask)

            # --- forward: training path (ground-truth cardinality) and generation path (predicted)
            x̂, hₑ, n̂ = model(x, x_mask; gt_card=true, τ=0.5f0, σ_min=0.05f0)
            @test size(x̂) == (10, n_max, bs)
            @test size(n̂) == (1, 1, bs)
            @test all_finite(x̂)
            μz = hₑ isa Tuple ? hₑ[1] : hₑ
            x̂g, qmask, _ = M.decode(model, μz, n_max; card_mask=nothing)
            @test size(x̂g) == (10, n_max, bs) && size(qmask) == (1, n_max, bs)
            if iscmog
                q = M.sample_queries(model.query_prior, μz, model.z_to_kv(μz), n_max; τ=1f0, σ_min=0.1f0, β=1f0)  # extra kwarg swallowed
                @test size(q) == (16, n_max, bs)
                @test size(model.query_prior.α_net(μz)) == (12, 1, bs)    # one logit vector per bag
            end

            # --- backward
            use_elbo = hₑ isa Tuple
            ℒ, (∇,) = Zygote.withgradient(model) do m
                use_elbo ? M.elbo_with_logging(m, x, x_mask, logpdf; β=0.1f0, λ=1f0, τ=0.5f0, σ_min=0.05f0)[1] :
                           M.loss_with_logging(m, x, x_mask, logpdf; λ=1f0, τ=0.5f0, σ_min=0.05f0)[1]
            end
            @test all_finite(ℒ)
            @test any_nonzero_leaf(∇.encoder)
            @test nonzero(∇.z_to_kv.weight)
            @test nonzero(∇.output_head.weight)
            if iscmog
                g = ∇.query_prior
                @test nonzero(g.μ)                   # only sampled codes get gradient, but some must
                @test nonzero(g.Σ)
                @test any_nonzero_leaf(g.α_net)      # through the straight-through gumbel-softmax
            end

            # --- one optimiser step changes the parameters
            opt = Optimisers.setup(Optimisers.Adam(1f-3), model)
            p0 = params_vec(model)
            μ0 = iscmog ? Array(model.query_prior.μ) : nothing
            model2, opt, logs = M.optim_step(model, (cpu(x), cpu(x_mask)), opt, logpdf, device;
                use_elbo=use_elbo, β=0.1f0, λ=1f0, τ=0.5f0, σ_min=0.05f0)
            @test all_finite(logs.ℒ_rec)
            @test params_vec(model2) != p0
            iscmog && @test Array(model2.query_prior.μ) != μ0   # the codebook is actually trained
        end
    end
end

run_suite(cpu, "CPU")
if CUDA.functional()
    @info "CUDA functional: $(CUDA.name(CUDA.device()))"
    run_suite(cu, "GPU")   # Flux.gpu needs cuDNN (not loaded here, see CLAUDE.md) -> use cu like the train script
else
    @info "CUDA not functional, GPU tests skipped"
end
