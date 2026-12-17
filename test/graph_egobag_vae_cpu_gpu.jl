# Run: julia --project test/graph_egobag_vae_cpu_gpu.jl
# GraphEgoBagVAE (src/models/HSTreeSpecialized/Graph2Tree) on synthetic ego-bags: matching on known permutations, and
# for every registry entry forward / backward / generation / optim_step / valid_step, on CPU and (if available) GPU.
using Test, Random, Statistics, Flux, CUDA, Zygote, Optimisers, MLUtils
using GenerativeMIL
const G = GenerativeMIL
using GenerativeMIL: _node_mask, _node_match_cost, _egobag_losses, _pred_inst_mask, _decode_slots, _last, _loss_fn, hungarian_match, pairwise_lin_card_distance
include(joinpath(@__DIR__, "..", "experiments", "HSTreesGeneration", "model_registry.jl"))

Random.seed!(1)
nonzero(x) = x !== nothing && any(!iszero, Array(x))
leaf_nonzero(g::AbstractArray{<:Number}) = nonzero(g)
leaf_nonzero(g::AbstractArray) = any(leaf_nonzero, g)
leaf_nonzero(g::Union{NamedTuple,Tuple}) = any(leaf_nonzero, values(g))
leaf_nonzero(::Any) = false
pvec(m) = vcat([vec(Array(p)) for p in Flux.trainables(m)]...)

# hand-made graphs with known answers: predictions = scaled one-hot of a node- and instance-permuted copy of x
function toy_batch()
    K₂, P, N, bs = 6, 4, 5, 2
    x = zeros(Float32, K₂, P, N, bs); mask = falses(1, P, N, bs)
    bags = [[[1, 4, 5], [2, 4], [3], [1, 6, 6, 4]], [[2, 5], [3, 4, 4], [1]]]   # tokens per node, center first
    for (b, g) in enumerate(bags), (j, toks) in enumerate(g), (i, t) in enumerate(toks)
        x[t, i, j, b] = 1f0; mask[1, i, j, b] = true
    end
    return x, mask
end

@testset "matching on known permutations" begin
    x, mask = toy_batch()
    perm_nodes = [[3, 1, 4, 2, 5], [2, 3, 1, 4, 5]]
    x̂ = similar(x)
    for b in 1:2
        xb = x[:, :, perm_nodes[b], b]
        for j in 1:5
            k = count(mask[1, :, perm_nodes[b][j], b])
            p = vcat(reverse(1:k), k+1:4)                                # also permute instances inside the bag
            x̂[:, :, j, b] = xb[:, p, j]
        end
    end
    x̂ = 20f0 .* (2 .* x̂ .- 1)                                          # confident logits; padding nodes -> all -20
    node_mask = falses(1, 5, 2)
    for b in 1:2; node_mask[1, :, b] .= vec(any(mask[1, :, perm_nodes[b], b]; dims=1)); end

    C = _node_match_cost(x̂, x, mask)
    @test size(C) == (5, 5, 2)
    c_ml, _ = hungarian_match(C, _node_mask(mask), node_mask)
    for c in c_ml
        @test perm_nodes[c[3]][c[1]] == c[2]                              # predicted node m is GT node perm[m]
    end
    @test length(c_ml) == 4 + 3

    n̂_inst = zeros(Float32, 1, 1, 5, 2)
    # sized version (transformer decoder): also exact when the predicted sizes are right
    inst_mask = falses(size(mask))
    for b in 1:2; inst_mask[:, :, :, b] .= mask[:, :, perm_nodes[b], b]; end
    c_sized, _ = hungarian_match(_node_match_cost(x̂, inst_mask, x, mask), _node_mask(mask), node_mask)
    @test length(c_sized) == 7 && all(c -> perm_nodes[c[3]][c[1]] == c[2], c_sized)

    ℒ_rec, ℒ_card, n_unm, acc, bag_acc = _egobag_losses(x̂, node_mask, n̂_inst, x, mask; α₂=0f0, card_distance=pairwise_lin_card_distance, card_after_hm=true)
    @test ℒ_rec < 1f-6
    @test acc == 1f0 && bag_acc == 1f0 && n_unm == 0
end

const CFG = Dict{Symbol,Any}(
    :e_hdim => 32, :e_pre_depth => 2, :e_pma_heads => 4, :e_pma_mz => 2, :e_post_depth => 1, :e_pma_attention_fn => "slot_attention",
    :dbv_emb_dim => 32, :dbv_hdim => 32, :dbv_depth => 1, :dbv_indices => 2, :dbv_heads => 4, :dbv_pma_attention_fn => "slot_attention",
    :dbv_zdim => 16, :dbv_n_attn_layers => 1, :d_mha_layers => 1, :d_heads => 4, :o_hdim => 32, :o_depth => 1,
    :cp_pre_layers => 1, :cp_layers => 1, :e_pma_card_pooling => "linear", :dbv_pma_card_pooling => "linear", :activation => "gelu",
)

# random ego-bags: K labels -> 2K tokens, center token first, instances and nodes packed first
function random_batch(; K=3, P=7, N=12, bs=8)
    x = zeros(Float32, 2K, P, N, bs); mask = falses(1, P, N, bs)
    for b in 1:bs, j in 1:rand(2:N), i in 1:rand(1:P)
        x[i == 1 ? rand(1:K) : K + rand(1:K), i, j, b] = 1f0
        mask[1, i, j, b] = true
    end
    return x, mask
end

@testset "registry guards" begin
    @test_throws ArgumentError build_model("graph_egobagvae", merge(CFG, Dict(:query_prior => "cmog")); idim=6)
    @test_throws ArgumentError build_model("graph_egobagae", merge(CFG, Dict(:variational => true)); idim=6)
    @test_throws ArgumentError build_model("graph_egobagvae", merge(CFG, Dict(:d_type => "foo")); idim=6)
end

@testset "slot mask of the transformer decoder, linear AE latent" begin
    n̂ = reshape(Float32[-20, 0.5, 20], 1, 1, 3, 1)                          # sizes: clamped to 1, round(7 * softplus(0.5)) = 7, 7
    @test vec(sum(_pred_inst_mask(n̂, 7); dims=2)) == [1, 7, 7]
    m = build_model("graph_mqegobagae", merge(CFG, Dict(:n_codes => 8, :d_type => "transformer")); idim=6)
    h, q, mk = randn(Float32, 32, 2, 3), randn(Float32, 32, 7, 3), falses(1, 7, 3)
    mk[1, 1:4, :] .= true
    q2 = copy(q); q2[:, 5:7, :] .= 10 .* randn(Float32, 32, 3, 3)            # valid slots must not see the masked ones
    @test _decode_slots(m, q, h, mk)[:, 1:4, :] ≈ _decode_slots(m, q2, h, mk)[:, 1:4, :]
    @test _last(m.disc_bagvae.encoder.postpool).σ === identity
end

function check(device, devname)
    x, mask = random_batch()
    loader = DataLoader((x, mask); batchsize=4)
    for (mt, extra) in [("graph_egobagvae", Dict()), ("graph_egobagvae", Dict(:d_type => "transformer")), ("graph_egobagae", Dict()),
                        ("graph_mqegobagvae", Dict(:n_codes => 8)), ("graph_mqegobagae", Dict(:n_codes => 8)),
                        ("graph_mqegobagvae", Dict(:n_codes => 8, :d_type => "transformer")), ("graph_mqegobagae", Dict(:n_codes => 8, :d_type => "transformer"))]
        @testset "$devname | $mt $(get(extra, :d_type, "cross"))" begin
            m = build_model(mt, merge(CFG, extra); idim=6) |> device
            @test m isa GraphEgoBagVAE
            @test G.is_variational(m) == endswith(mt, "vae")
            @test (m.disc_bagvae.query_prior isa ConditionalMixtureOfGaussians) == occursin("_mq", mt)
            xd, md = device(x), device(mask)
            lossf = _loss_fn(m)
            kw = G.is_variational(m) ? (; β=1f-3) : (; γ=1f-3)
            (ℒ, logs), (∇,) = Zygote.withgradient(mm -> lossf(mm, xd, md; α₁=1f0, α₂=1f0, σ_min=0.05f0, kw...), m)
            @test isfinite(ℒ) && logs.n_unmatched == 0 && 0 <= logs.egobag_acc <= logs.token_acc <= 1
            @test leaf_nonzero(∇.encoder) && leaf_nonzero(∇.decoder) && leaf_nonzero(∇.output) && leaf_nonzero(∇.egobag_cardinality)
            @test_throws ArgumentError lossf(m, xd, md; λ=1f0)
            @test size(m(xd, md; gt_card=false, σ_min=0.05f0)[1]) == size(x)     # generation path: predicted node count
            @test size(reconstruct(m, xd, md; σ_min=0.05f0)[1]) == size(x)
            @test size(embed(m, xd, md)) == (16 * 2, 8)
            opt = Optimisers.setup(Optimisers.Adam(1f-3), m)
            p0 = pvec(m)
            m2, _, _ = G.optim_step(m, (x, mask), opt, nothing, device; α₁=1f0, α₂=1f0, σ_min=0.05f0, ∇skip=false, kw...)
            @test pvec(m2) != p0
            _, vℒ = G.valid_step(m2, loader, nothing; device=device, α₁=1f0, α₂=1f0, σ_min=0.05f0, kw...)
            @test isfinite(vℒ)
        end
    end
end

check(cpu, "CPU")
CUDA.functional() ? check(cu, "GPU") : @info "no GPU"
