# GraphEgoBagVAE: StructuredMnistBagVAE (and its MQ variant) for graphs as bags of ego-bags of discrete tokens.
#
#   graph (root bag) -> node v (child bag = ego-bag) -> instances = one-hot tokens (node label × center/neighbor)
#
# Same architecture as ../StructuredMNIST/StructuredMnistBagVAE.jl (included before this file; `_last` comes from there):
#   inner PoolEncoder (per ego-bag) -> outer DiscreteBagVAE (node set; query_prior "gaussian" = BagVAE, "cmog" = MQ)
#   -> per-node instance decoder -> output logits (K₂ tokens).
# Differences:
#   - output = token logits, inner reconstruction = Hungarian matching + cross-entropy (as DiscreteBagVAE), not Chamfer;
#   - outer (node) matching cost = token-histogram distance (+ α₂ · ego-bag size term), see `_node_match_cost`;
#   - d_type = "cross" (BagVAE's CrossAttentionDecoder, slots decoded independently) or "transformer" (+ self-attention
#     among the instance slots of a node, masked to its valid slots, as in DiscreteBagVAE). The mask is needed: slots are
#     exchangeable noise, so without it a slot can't know if it is one of the k that count, and the slots can't agree on
#     "one center + these neighbors" (ego-bag autoencoding test 2026-12-15, exact ego-bags: cross 25 %, unmasked
#     self-attention 34 %, masked 97 %). Training masks with the GT size of the matched node, generation / reconstruction
#     with the size predicted by egobag_cardinality;
#   - AE (variational = false): z is the output of a linear layer (in DiscreteBagVAE the activation is applied to z too).
#
# Data layout: x (K₂, P, N, bs), x_mask (1, P, N, bs); instances and nodes packed first.
#
# GPU: matching runs on the CPU (Hungarian.jl) under Zygote.@ignore; it only produces indices. All differentiable
# terms are computed on the device by gathering with those indices.

struct GraphEgoBagVAE{E<:PoolEncoder, DBV<:DiscreteBagVAE, D, C, O} <: AbstractGenModel
    encoder::E               # inner: ego-bag -> m_z tokens
    disc_bagvae::DBV         # outer: node set -> z -> node embeddings (+ node-count head)
    decoder::D               # inner: node embedding + instance queries -> instance embeddings
    egobag_cardinality::C    # ego-bag size (deg + 1) head
    output::O                # instance embedding -> K₂ token logits
end

Flux.@layer GraphEgoBagVAE

# (1, P, N, bs) instance mask -> (1, N, bs) node mask
_node_mask(x_mask::AbstractArray{Bool,4}) = dropdims(any(x_mask; dims=2); dims=2)

is_variational(m::GraphEgoBagVAE) = _last(m.disc_bagvae.encoder.postpool) isa SplitLayer
_inner_emb_dim(m::GraphEgoBagVAE) = size(first(l for l in Flux.modules(m.output) if l isa Flux.Dense).weight, 2)

# gt_card=true (training): teacher forcing of the node count (GT node mask); false: predicted node count.
function (m::GraphEgoBagVAE)(x::AbstractArray{T,4}, x_mask::AbstractArray{Bool,4}; gt_card::Bool=true, no_grad_card::Bool=false, τ=1f0, σ_min=0f0, kwargs...) where T <: AbstractFloat
    μ_z, Σ_z = encode(m, x, x_mask)
    z = isnothing(Σ_z) ? μ_z : μ_z + Σ_z .* MLUtils.randn_like(μ_z)
    _, P, N, _ = size(x)
    x̂, node_mask, n̂_nodes, n̂_inst = decode(m, z, N, P; card_mask = gt_card ? _node_mask(x_mask) : nothing, no_grad_card=no_grad_card, τ=τ, σ_min=σ_min, kwargs...)
    return x̂, μ_z, Σ_z, node_mask, n̂_nodes, n̂_inst
end

function encode(m::GraphEgoBagVAE, x::AbstractArray{T,4}, x_mask::AbstractArray{Bool,4}) where T <: AbstractFloat
    K₂, P, N, bs = size(x)
    size(x_mask) == (1, P, N, bs) || throw(DimensionMismatch("x $(size(x)) and x_mask $(size(x_mask)) don't match"))
    h = m.encoder(reshape(x, K₂, P, N*bs), reshape(x_mask, 1, P, N*bs))   # (dₕ, m_z, N*bs)
    dₕ, dmz, _ = size(h)
    h = reshape(h, dₕ*dmz, N, bs)
    hz = m.disc_bagvae.encoder(h, _node_mask(x_mask))                      # (μ, Σ) or z
    return hz isa Tuple ? hz : (hz, nothing)
end

"graph embedding for downstream tasks: μ_z flattened to (d_z * m_z, bs)"
function embed(m::GraphEgoBagVAE, x::AbstractArray{T,4}, x_mask::AbstractArray{Bool,4}) where T <: AbstractFloat
    μ_z, _ = encode(m, x, x_mask)
    return reshape(μ_z, :, size(μ_z, 3))
end

_masks_slots(m::GraphEgoBagVAE) = m.decoder isa TransformerDecoder

# ego-bag size head (1, 1, N, bs) -> (1, P, N, bs) mask of the first k̂ ∈ 1:P slots (no gradient)
_pred_inst_mask(n̂_inst::AbstractArray{<:AbstractFloat,4}, P::Int) =
    reshape(_device_index(n̂_inst, collect(1:P)), 1, P, 1, 1) .<= clamp.(round.(P .* Flux.softplus.(n̂_inst)), 1, P)

# z -> node embeddings h (dₕ, m_z, N*bs), node mask (1, N, bs), node-count head, ego-bag size head (1, 1, N, bs)
function _decode_nodes(m::GraphEgoBagVAE, z::AbstractArray{T,3}, n_nodes::Int; card_mask=nothing, no_grad_card::Bool=false, τ=1f0, σ_min=0f0, kwargs...) where T <: AbstractFloat
    h, node_mask, n̂_nodes = decode(m.disc_bagvae, z, n_nodes; card_mask=card_mask, no_grad_card=no_grad_card, τ=T(τ), σ_min=T(σ_min), kwargs...)  # (dₕ*m_z, N, bs)
    bs = size(h, 3)
    dₕ = _inner_emb_dim(m)
    dmz = size(h, 1) ÷ dₕ
    h = reshape(h, dₕ, dmz, n_nodes*bs)
    n̂_inst = reshape(m.egobag_cardinality(h), 1, 1, n_nodes, bs)          # ego-bag size head (scaled by P)
    return h, node_mask, n̂_nodes, n̂_inst
end

# instance queries q (dₕ, P, n), node embeddings h (dₕ, m_z, n) -> token logits (K₂, P, n); inst_mask (1, P, n) is only
# used by the transformer decoder
_decode_slots(m::GraphEgoBagVAE, q, h, inst_mask) = m.output(_masks_slots(m) ? m.decoder(q, h, inst_mask) : m.decoder(q, h))

# transformer decoder: slots beyond the predicted ego-bag size are masked (zero logits)
function decode(m::GraphEgoBagVAE, z::AbstractArray{T,3}, n_nodes::Int, n_inst::Int; kwargs...) where T <: AbstractFloat
    h, node_mask, n̂_nodes, n̂_inst = _decode_nodes(m, z, n_nodes; kwargs...)
    bs = size(z, 3)
    q = MLUtils.randn_like(h, (size(h, 1), n_inst, n_nodes*bs))
    inst_mask = _masks_slots(m) ? (Zygote.@ignore _pred_inst_mask(n̂_inst, n_inst)) : nothing
    x̂ = _decode_slots(m, q, h, isnothing(inst_mask) ? nothing : reshape(inst_mask, 1, n_inst, n_nodes*bs))
    x̂ = reshape(x̂, :, n_inst, n_nodes, bs) .* reshape(node_mask, 1, 1, n_nodes, bs)        # (K₂, P, N, bs) logits
    isnothing(inst_mask) || (x̂ = x̂ .* inst_mask)
    return x̂, node_mask, n̂_nodes, n̂_inst
end

"reconstruction from μ_z; returns token logits (K₂, P, N, bs), the node mask and the ego-bag size head output"
function reconstruct(m::GraphEgoBagVAE, x::AbstractArray{T,4}, x_mask::AbstractArray{Bool,4}; gt_card::Bool=true, kwargs...) where T <: AbstractFloat
    μ_z, _ = encode(m, x, x_mask)
    _, P, N, _ = size(x)
    x̂, node_mask, _, n̂_inst = decode(m, μ_z, N, P; card_mask = gt_card ? _node_mask(x_mask) : nothing, kwargs...)
    return x̂, node_mask, n̂_inst
end


# ---- matching ---------------------------------------------------------------------------------------------------------

"""
`_node_match_cost(x̂, x, x_mask)` -> `(M, L, bs)`, no gradient (call under `Zygote.@ignore`).

Cost of matching predicted node m to ground-truth node l: total-variation distance between token histograms,
`Σ_k |ĥ_m(k_l) - h_l| / k_l ∈ [0, 2]`, where `h_l` = token counts of GT ego-bag l (k_l instances) and `ĥ_m(k_l)` =
summed softmax over the first k_l instance slots of predicted node m, i.e. exactly the slots the inner loss uses
when m is matched to l. A multiset of discrete tokens is fully described by its counts, so for confident predictions
this equals the inner matching cost up to scale, without M × L inner Hungarian solves.
"""
function _node_match_cost(x̂::AbstractArray{T,4}, x::AbstractArray{T,4}, x_mask::AbstractArray{Bool,4}) where T <: AbstractFloat
    K₂, P, M, bs = size(x̂)
    L = size(x, 3)
    S = cumsum(softmax(x̂; dims=1); dims=2)                       # (K₂, P, M, bs): histogram of the first p slots
    S = reshape(permutedims(S, (1, 3, 2, 4)), K₂*M, P, bs)
    last = copy(x_mask)                                           # one-hot of k_l along P: last valid slot of each bag
    last[:, 1:end-1, :, :] .&= .!x_mask[:, 2:end, :, :]
    sel = T.(reshape(last, P, L, bs))
    Ĥ = reshape(batched_mul(S, sel), K₂, M, L, bs)               # Ĥ[:, m, l, b] = ĥ_m(k_l)
    H = sum(x; dims=2)                                            # (K₂, 1, L, bs) GT counts
    k = reshape(T.(sum(x_mask; dims=2)), 1, L, bs)
    return dropdims(sum(abs.(Ĥ .- H); dims=1); dims=1) ./ max.(k, one(T))
end

"""
`_node_match_cost(x̂, inst_mask, x, x_mask)` -> `(M, L, bs)`, no gradient. Version for the transformer decoder, whose
slots beyond the predicted size (`inst_mask (1, P, M, bs)`) are not decoded: total-variation distance of the token
proportions, `Σ_k |ĥ_m / k̂_m - h_l / k_l| ∈ [0, 2]`. The size itself enters through the α₂ term.
"""
function _node_match_cost(x̂::AbstractArray{T,4}, inst_mask::AbstractArray{Bool,4}, x::AbstractArray{T,4}, x_mask::AbstractArray{Bool,4}) where T <: AbstractFloat
    K₂, _, M, bs = size(x̂)
    L = size(x, 3)
    Ĥ = sum(softmax(x̂; dims=1) .* inst_mask; dims=2) ./ max.(T.(sum(inst_mask; dims=2)), one(T))
    H = sum(x; dims=2) ./ max.(T.(sum(x_mask; dims=2)), one(T))
    return dropdims(sum(abs.(reshape(Ĥ, K₂, M, 1, bs) .- reshape(H, K₂, 1, L, bs)); dims=1); dims=1)
end

# device index vector (CuArray on GPU), for gathering on the device
_device_index(like, idx::Vector{Int}) = copyto!(similar(like, Int, length(idx)), idx)

"""
`_egobag_losses(x̂, node_mask, n̂_inst, x, x_mask; α₂, card_distance, card_after_hm)`

1. outer: Hungarian matching of active predicted nodes to GT nodes on `_node_match_cost` (+ α₂ · ego-bag size cost
   unless `card_after_hm`);
2. gather the matched pairs on the device: (K₂, P, n_matched);
3. inner: per matched pair, Hungarian matching of the first k_l predicted slots to the k_l GT tokens on the pairwise
   cross-entropy (as DiscreteBagVAE); ℒ_rec = mean CE over all matched instances.

Returns `(ℒ_rec, ℒ_card_egobag, n_unmatched, token_acc, egobag_acc)`; the last three are logging only.
"""
function _egobag_losses(x̂::AbstractArray{T,4}, node_mask, n̂_inst, x::AbstractArray{T,4}, x_mask::AbstractArray{Bool,4}; α₂, card_distance::Function, card_after_hm::Bool) where T <: AbstractFloat
    K₂, P, M, bs = size(x̂)
    L = size(x, 3)
    gt_node_mask = _node_mask(x_mask)
    C_card = card_distance(n̂_inst, x_mask)                                       # (M, L, bs), differentiable
    c_ml = Zygote.@ignore _match_nodes(_node_match_cost(x̂, x, x_mask), C_card, gt_node_mask, node_mask; α₂=α₂, card_after_hm=card_after_hm)
    n_unmatched = Zygote.@ignore sum(Array(gt_node_mask)) - length(c_ml)
    isempty(c_ml) && return zero(T), zero(T), n_unmatched, zero(T), zero(T)

    pred_idx, x_sel, m_sel = Zygote.@ignore _select_matched(c_ml, M, x, x_mask)
    x̂_sel = Flux.NNlib.gather(reshape(x̂, K₂, P, M*bs), pred_idx)                 # (K₂, P, n_matched)
    ℒ_rec, token_acc, egobag_acc = _inner_loss(x̂_sel, x_sel, m_sel)
    return ℒ_rec, mean(C_card[c_ml]), n_unmatched, token_acc, egobag_acc
end

# outer Hungarian matching, CPU indices (m, l, b)
_match_nodes(C, C_card, gt_node_mask, node_mask; α₂, card_after_hm::Bool) =
    first(hungarian_match(card_after_hm ? C : C .+ α₂ .* C_card, gt_node_mask, node_mask))

# matched pairs -> device indices of the predicted nodes, GT tokens (K₂, P, n) on the device, GT mask (1, P, n) on the CPU
function _select_matched(c_ml, M::Int, x, x_mask)
    K₂, P, L, bs = size(x)
    gi = [c[2] + (c[3] - 1) * L for c in c_ml]
    pred_idx = _device_index(x, [c[1] + (c[3] - 1) * M for c in c_ml])
    return pred_idx, Flux.NNlib.gather(reshape(x, K₂, P, L*bs), _device_index(x, gi)), reshape(Array(x_mask), 1, P, L*bs)[:, :, gi]
end

# per matched pair: Hungarian matching of the first k_l predicted slots to the k_l GT tokens (teacher forcing; slots are
# exchangeable), mean cross-entropy. Also token accuracy and the share of ego-bags with every token right (logging only)
function _inner_loss(x̂_sel::AbstractArray{T,3}, x_sel, m_sel) where T <: AbstractFloat
    C_in = pairwise_logitcrossentropy(x̂_sel, x_sel)                               # (P_pred, P_gt, n_matched)
    c_in = Zygote.@ignore first(hungarian_match(C_in, m_sel, m_sel))
    token_acc, egobag_acc = Zygote.@ignore begin
        ŷ, y = Array(x̂_sel), Array(x_sel)
        ok = [argmax(ŷ[:, c[1], c[3]]) == argmax(y[:, c[2], c[3]]) for c in c_in]
        bag_ok = trues(size(y, 3))
        for (c, o) in zip(c_in, ok); o || (bag_ok[c[3]] = false); end
        T(mean(ok)), T(mean(bag_ok))
    end
    return mean(C_in[c_in]), token_acc, egobag_acc
end

"""
`_masked_egobag_losses(m, h, node_mask, n̂_inst, x, x_mask; α₂, card_distance, card_after_hm)`

`_egobag_losses` for the transformer decoder. The slot mask of a node needs its GT ego-bag size, which is known only after
the node matching, so the instance slots are decoded twice with the same queries:
1. all nodes, masked by the predicted size, no gradient -> node matching;
2. matched nodes only, masked by the GT size -> inner Hungarian matching + cross-entropy.
"""
function _masked_egobag_losses(m::GraphEgoBagVAE, h::AbstractArray{T,3}, node_mask, n̂_inst, x::AbstractArray{T,4}, x_mask::AbstractArray{Bool,4}; α₂, card_distance::Function, card_after_hm::Bool) where T <: AbstractFloat
    K₂, P, M, bs = size(x)
    gt_node_mask = _node_mask(x_mask)
    C_card = card_distance(n̂_inst, x_mask)                                       # (M, L, bs), differentiable
    q = Zygote.@ignore MLUtils.randn_like(h, (size(h, 1), P, M*bs))
    c_ml = Zygote.@ignore begin
        inst_mask = _pred_inst_mask(n̂_inst, P)
        x̂ = reshape(_decode_slots(m, q, h, reshape(inst_mask, 1, P, M*bs)), K₂, P, M, bs)
        _match_nodes(_node_match_cost(x̂, inst_mask, x, x_mask), C_card, gt_node_mask, node_mask; α₂=α₂, card_after_hm=card_after_hm)
    end
    n_unmatched = Zygote.@ignore sum(Array(gt_node_mask)) - length(c_ml)
    isempty(c_ml) && return zero(T), zero(T), n_unmatched, zero(T), zero(T)

    pred_idx, x_sel, m_sel, q_sel, m_dev = Zygote.@ignore begin
        pred_idx, x_sel, m_sel = _select_matched(c_ml, M, x, x_mask)
        pred_idx, x_sel, m_sel, Flux.NNlib.gather(q, pred_idx), copyto!(similar(x, Bool, size(m_sel)), Array(m_sel))
    end
    x̂_sel = _decode_slots(m, q_sel, Flux.NNlib.gather(h, pred_idx), m_dev)        # (K₂, P, n_matched)
    ℒ_rec, token_acc, egobag_acc = _inner_loss(x̂_sel, x_sel, m_sel)
    return ℒ_rec, mean(C_card[c_ml]), n_unmatched, token_acc, egobag_acc
end


# ---- losses ---------------------------------------------------------------------------------------------------------
#
# ℒ = ℒ_rec + α₁ ℒ_card_nodes + α₂ ℒ_card_egobag + β ℒₖₗ   (VAE, elbo_with_logging)
# ℒ = ℒ_rec + α₁ ℒ_card_nodes + α₂ ℒ_card_egobag + γ ℒ_z   (AE,  loss_with_logging)
# ℒ_card_nodes: node count per graph (outer head, MSE on count / N); ℒ_card_egobag: ego-bag size of matched nodes.

function _check_egobag_loss_kwargs(kwargs)
    for k in (:λ, :λ_exist, :α)
        haskey(kwargs, k) && throw(ArgumentError("GraphEgoBagVAE: unknown loss weight $k; use α₁ (node count), α₂ (ego-bag size), β (VAE) / γ (AE)"))
    end
end

function _egobag_loss_terms(model::GraphEgoBagVAE, x, x_mask; α₂, card_distance, card_after_hm, gt_card, no_grad_card, τ, σ_min, kwargs...)
    loss_kw = (; α₂=α₂, card_distance=card_distance, card_after_hm=card_after_hm)
    fwd_kw = (; no_grad_card=no_grad_card, τ=τ, σ_min=σ_min, kwargs...)
    if _masks_slots(model)
        μ_z, Σ_z = encode(model, x, x_mask)
        z = isnothing(Σ_z) ? μ_z : μ_z + Σ_z .* MLUtils.randn_like(μ_z)
        h, node_mask, n̂_nodes, n̂_inst = _decode_nodes(model, z, size(x, 3); card_mask = gt_card ? _node_mask(x_mask) : nothing, fwd_kw...)
        ℒ_rec, ℒ_card_egobag, n_unmatched, token_acc, egobag_acc = _masked_egobag_losses(model, h, node_mask, n̂_inst, x, x_mask; loss_kw...)
    else
        x̂, μ_z, Σ_z, node_mask, n̂_nodes, n̂_inst = model(x, x_mask; gt_card=gt_card, fwd_kw...)
        ℒ_rec, ℒ_card_egobag, n_unmatched, token_acc, egobag_acc = _egobag_losses(x̂, node_mask, n̂_inst, x, x_mask; loss_kw...)
    end
    ℒ_card_nodes, card_mae_nodes = cardinality_loss(n̂_nodes, _node_mask(x_mask))
    return μ_z, Σ_z, ℒ_rec, ℒ_card_nodes, ℒ_card_egobag, (; n_unmatched, token_acc, egobag_acc, card_mae_nodes)
end

function elbo_with_logging(model::GraphEgoBagVAE, x::AbstractArray{T,4}, x_mask::AbstractArray{Bool,4}, distance=nothing; β::AbstractFloat=1f0, α₁::AbstractFloat=1f0, α₂::AbstractFloat=1f0, card_distance::Function=pairwise_lin_card_distance, card_after_hm::Bool=false, gt_card::Bool=true, no_grad_card::Bool=false, τ=1f0, σ_min=0f0, kwargs...) where T <: AbstractFloat
    _check_egobag_loss_kwargs(kwargs)
    is_variational(model) || throw(ArgumentError("elbo_with_logging: deterministic (AE) GraphEgoBagVAE; use loss_with_logging"))
    μ_z, Σ_z, ℒ_rec, ℒ_cn, ℒ_ce, info = _egobag_loss_terms(model, x, x_mask; α₂=α₂, card_distance=card_distance, card_after_hm=card_after_hm, gt_card=gt_card, no_grad_card=no_grad_card, τ=τ, σ_min=σ_min, kwargs...)
    ℒₖₗ = mean(kl_divergence(μ_z, Σ_z))
    ℒ = ℒ_rec + α₁ * ℒ_cn + α₂ * ℒ_ce + β * ℒₖₗ
    logs = (ℒ = ℒ, ℒ_rec = ℒ_rec, ℒ_card_nodes = ℒ_cn, ℒ_card_egobag = ℒ_ce, ℒₖₗ = ℒₖₗ, β = β, α₁ = α₁, α₂ = α₂, βℒₖₗ = β * ℒₖₗ, α₁ℒ_card_nodes = α₁ * ℒ_cn, α₂ℒ_card_egobag = α₂ * ℒ_ce, info...)
    return ℒ, logs
end

function loss_with_logging(model::GraphEgoBagVAE, x::AbstractArray{T,4}, x_mask::AbstractArray{Bool,4}, distance=nothing; γ::AbstractFloat=0f0, α₁::AbstractFloat=1f0, α₂::AbstractFloat=1f0, card_distance::Function=pairwise_lin_card_distance, card_after_hm::Bool=false, gt_card::Bool=true, no_grad_card::Bool=false, τ=1f0, σ_min=0f0, kwargs...) where T <: AbstractFloat
    _check_egobag_loss_kwargs(kwargs)
    is_variational(model) && throw(ArgumentError("loss_with_logging: variational GraphEgoBagVAE; use elbo_with_logging"))
    z, _, ℒ_rec, ℒ_cn, ℒ_ce, info = _egobag_loss_terms(model, x, x_mask; α₂=α₂, card_distance=card_distance, card_after_hm=card_after_hm, gt_card=gt_card, no_grad_card=no_grad_card, τ=τ, σ_min=σ_min, kwargs...)
    ℒ_z = mean(sum(z .^ 2; dims=1)) / 2
    ℒ = ℒ_rec + α₁ * ℒ_cn + α₂ * ℒ_ce + γ * ℒ_z
    logs = (ℒ = ℒ, ℒ_rec = ℒ_rec, ℒ_card_nodes = ℒ_cn, ℒ_card_egobag = ℒ_ce, ℒ_z = ℒ_z, α₁ = α₁, α₂ = α₂, γ = γ, α₁ℒ_card_nodes = α₁ * ℒ_cn, α₂ℒ_card_egobag = α₂ * ℒ_ce, γℒ_z = γ * ℒ_z, info...)
    return ℒ, logs
end

_loss_fn(m::GraphEgoBagVAE) = is_variational(m) ? elbo_with_logging : loss_with_logging


# ---- training / validation steps (called by train_model!) -------------------------------------------------------------
# The trainer's loss_function (logpdf) is unused: the reconstruction cost is fixed (Hungarian + cross-entropy).

function optim_step(model::GraphEgoBagVAE, batch::Tuple{X, M, L}, opt::NamedTuple, logpdf, device::Function=cpu; kwargs...) where {X <: AbstractArray{<:AbstractFloat,4}, M <: AbstractArray{Bool,4}, L <: AbstractArray{Int}}
    return optim_step(model, (batch[1], batch[2]), opt, logpdf, device; kwargs...)
end

function optim_step(model::GraphEgoBagVAE, batch::Tuple{X, M}, opt::NamedTuple, logpdf, device::Function=cpu; β=1f0, α₁=1f0, α₂=1f0, γ=0f0, ∇skip=false, kwargs...) where {X <: AbstractArray{<:AbstractFloat,4}, M <: AbstractArray{Bool,4}}
    x, x_mask = device.(batch)
    lossf = _loss_fn(model)
    (loss, logs), (∇model,) = Zygote.withgradient(model) do m
        lossf(m, x, x_mask, logpdf; β=β, α₁=α₁, α₂=α₂, γ=γ, kwargs...)
    end
    opt, model = Optimisers.update(opt, model, ∇model)
    return model, opt, logs
end

function valid_step(model::GraphEgoBagVAE, dataloader::DataLoader, logpdf; β=1f0, α₁=1f0, α₂=1f0, γ=0f0, device::Function=cpu, ∇skip=false, kwargs...)
    variational = is_variational(model)
    lossf = _loss_fn(model)
    keys_ = (:ℒ_rec, :ℒ_card_nodes, :card_mae_nodes, :ℒ_card_egobag, :token_acc, :egobag_acc, :n_unmatched)
    acc = Dict(k => 0f0 for k in keys_)
    ℒ, ℒ_lat = 0f0, 0f0
    for batch in dataloader
        x, x_mask = device(batch[1]), device(batch[2])
        loss, logs = lossf(model, x, x_mask, logpdf; β=β, α₁=α₁, α₂=α₂, γ=γ, kwargs...)
        ℒ += loss
        for k in keys_; acc[k] += Float32(getproperty(logs, k)); end
        ℒ_lat += variational ? logs.ℒₖₗ : logs.ℒ_z
    end
    n = length(dataloader)
    common = (; ℒᵥ = ℒ/n, ℒᵥ_rec = acc[:ℒ_rec]/n, ℒᵥ_card_nodes = acc[:ℒ_card_nodes]/n, ℒᵥ_card_mae_nodes = acc[:card_mae_nodes]/n,
               ℒᵥ_card_egobag = acc[:ℒ_card_egobag]/n, ℒᵥ_token_acc = acc[:token_acc]/n, ℒᵥ_egobag_acc = acc[:egobag_acc]/n, ℒᵥ_n_unmatched = acc[:n_unmatched]/n)
    logs = variational ? merge(common, (; ℒᵥₖₗ = ℒ_lat/n)) : merge(common, (; ℒᵥ_z = ℒ_lat/n))
    return logs, ℒ/n
end


# ---- constructor (same keys as StructuredMnistBagVAE; output_activation is fixed to identity = logits) -----------------

_resolve_attention_fn(f) = f isa AbstractString ? getfield(GenerativeMIL, Symbol(f)) : f

# AE only: same parameters, but z = output of the last encoder layer without activation (gelu would cut z off near 0)
function _linear_latent(dbv::DiscreteBagVAE)
    e = dbv.encoder
    l = e.postpool[end]
    postpool = Flux.Chain(e.postpool.layers[1:end-1]..., Flux.Dense(l.weight, l.bias, identity))
    return DiscreteBagVAE(PoolEncoder(e.prepool, e.pooling, postpool), dbv.query_prior, dbv.z_to_kv, dbv.decoder, dbv.output_head, dbv.cardinality_head)
end

function GraphEgoBagVAE(;
    idim::Int, e_hdim::Int, e_pre_depth::Int, e_pma_heads::Int, e_pma_mz::Int, e_post_depth::Int, e_pma_attention_fn, dbv_emb_dim::Int, dbv_hdim::Int, dbv_depth::Int, dbv_indices::Int, dbv_heads::Int, dbv_pma_attention_fn, dbv_zdim::Int, dbv_n_attn_layers::Int, d_mha_layers::Int, d_heads::Int, o_hdim::Int, o_depth::Int, cp_pre_layers::Int, cp_layers::Int,
    activation=relu, e_pma_card_pooling=nothing, dbv_pma_card_pooling=nothing, e_dropout::Real=0.0, dbv_dropout::Real=0.0, cp_dropout::Real=0.0, variational::Bool=true,
    d_type="cross", query_prior="gaussian", n_codes::Int=64, qp_pre_layers::Int=1, qp_layers::Int=1, qp_hdim::Int=dbv_hdim, kwargs...)

    e_pma_card_pooling = isnothing(e_pma_card_pooling) ? nothing : Symbol(e_pma_card_pooling)
    dbv_pma_card_pooling = isnothing(dbv_pma_card_pooling) ? nothing : Symbol(dbv_pma_card_pooling)
    e_pma_attention_fn, dbv_pma_attention_fn = _resolve_attention_fn(e_pma_attention_fn), _resolve_attention_fn(dbv_pma_attention_fn)
    activation = activation isa AbstractString ? getfield(Flux, Symbol(activation)) : activation

    # inner encoder (per ego-bag)
    e_pma = PMA(e_pma_mz, e_hdim, e_pma_heads; attention_fn=e_pma_attention_fn)
    e_pma = isnothing(e_pma_card_pooling) ? e_pma : CardinalityPooling(e_pma, e_pma_card_pooling)
    e_cfd = isnothing(e_pma_card_pooling) ? 0 : feature_dim(e_pma)
    encoder = PoolEncoder(
        create_mlp(idim, e_hdim, e_pre_depth, e_hdim, activation; dropout=e_dropout),
        e_pma,
        create_mlp(e_hdim + e_cfd, e_hdim, e_post_depth, dbv_emb_dim, activation, dropout=e_dropout)
    )

    # outer: node set
    dbv = DiscreteBagVAE(;
        dₓ=dbv_emb_dim*e_pma_mz, dₕ=dbv_hdim, m_z=dbv_indices, d_z=dbv_zdim, n_heads=dbv_heads, pma_attention_fn=dbv_pma_attention_fn, n_layers=dbv_depth, att_layers=dbv_n_attn_layers, cp_layers=cp_layers, activation=activation, dropout=dbv_dropout, gaussian_mlp=variational, cp_pre_layers=cp_pre_layers, cp_out_dim=1,
        card_pooling=dbv_pma_card_pooling, query_prior=Symbol(query_prior), n_codes=n_codes, qp_pre_layers=qp_pre_layers, qp_layers=qp_layers, qp_hdim=qp_hdim
    )

    variational || (dbv = _linear_latent(dbv))

    # inner decoder: instance slots of one node
    mab() = MultiheadAttentionBlock(dbv_emb_dim, d_heads; activation=activation, attention_fn=attention)
    decoder = if d_type == "cross"
        CrossAttentionDecoder([mab() for _ in 1:d_mha_layers])
    elseif d_type == "transformer"
        TransformerDecoder([mab() for _ in 1:d_mha_layers], [mab() for _ in 1:d_mha_layers])
    else
        throw(ArgumentError("GraphEgoBagVAE: unknown d_type $d_type, expected \"cross\" or \"transformer\""))
    end

    output = create_mlp(dbv_emb_dim, o_hdim, o_depth, idim, identity)

    egobag_cardinality = if e_pma_mz > 1
        PoolEncoder(
            create_mlp(dbv_emb_dim, dbv_hdim, cp_pre_layers, dbv_hdim, activation, dropout=cp_dropout),
            PMA(1, dbv_hdim, d_heads),
            create_mlp(dbv_hdim, dbv_hdim, cp_layers, 1, activation, out_identity=true, dropout=cp_dropout)
        )
    else
        create_mlp(dbv_emb_dim, dbv_hdim, cp_layers, 1, activation, out_identity=true, dropout=cp_dropout)
    end

    return GraphEgoBagVAE(encoder, dbv, decoder, egobag_cardinality, output)
end
