"""
    AbstractPriorDistribution

Abstract base type for prior probability distributions.
"""
abstract type AbstractPriorDistribution end


"""
    MixtureOfGaussians{T, A1, A3}

Mixture of Gaussians prior: p(x| α, μ, Σ) = ∑ αₖ ⋅ N(x| μₖ, Σₖ).

`A1` is the concrete vector type for logits, `A3` is the concrete 3D tensor type
for component means and variances.

# Fields
- `α::A1`: mixture weights (logits), shape `(K,)`.
- `μ::A3`: component means, shape `(Ds, K, 1)`.
- `Σ::A3`: component log-stds, shape `(Ds, K, 1)` (diagonal).
- `trainable::Bool`: whether parameters are trainable.
"""
struct MixtureOfGaussians{T <: AbstractFloat, A1 <: AbstractVector{T}, A3 <: AbstractArray{T, 3}} <: AbstractPriorDistribution
    α::A1
    μ::A3
    Σ::A3
    trainable::Bool

    function MixtureOfGaussians(
        α::A1,
        μ::A3,
        Σ::A3,
        trainable::Bool,
    ) where {T <: AbstractFloat, A1 <: AbstractVector{T}, A3 <: AbstractArray{T, 3}}
        Ds, K, D3 = size(μ)
        D3 == 1 || throw(ArgumentError("MixtureOfGaussians: expected size(μ, 3) == 1, got $(D3)."))
        length(α) == K || throw(ArgumentError("MixtureOfGaussians: expected length(α) == K ($K), got $(length(α))."))
        size(Σ) == (Ds, K, 1) || throw(ArgumentError("MixtureOfGaussians: expected size(Σ) == ($Ds, $K, 1), got $(size(Σ))."))
        return new{T, A1, A3}(α, μ, Σ, trainable)
    end
end

Flux.@layer MixtureOfGaussians

Flux.trainable(MoG::MixtureOfGaussians) = MoG.trainable ? (α = MoG.α, μ = MoG.μ, Σ = MoG.Σ) : ()

"""
    sample_sphere(dim, n_points)

Sample n_points uniformly from the unit sphere in dim dimensions.
Used for initializing mixture component means.
"""
function sample_sphere(dim::Int, n_points::Int)
    norm_(x, d=1) = sqrt.(sum(abs2, x, dims=d))
    x = randn(Float32, dim, n_points)
    return x ./ norm_(x, 1)
end

"""
    MixtureOfGaussians(dim, n_mixtures, trainable=true; downscale=10f0, ϵ=1e-3)

Convenience constructor for a spherical Gaussian mixture prior.

The constructor initializes:
- `α` as uniform logits over `n_mixtures`,
- `μ` by sampling points on the unit sphere in `dim` dimensions,
- `Σ` so that the components are initially well separated,
- `trainable` as requested.

# Arguments
- `dim::Int`: latent dimensionality.
- `n_mixtures::Int`: number of mixture components.
- `trainable::Bool=true`: whether the parameters should be returned by `Flux.trainable`.
- `downscale`: scales the initial component variance.
- `ϵ`: small positive constant added for numerical stability.

# Returns
- `MixtureOfGaussians`: initialized mixture prior with shapes `α::(n_mixtures,)`, `μ::(dim, n_mixtures, 1)`, `Σ::(dim, n_mixtures, 1)`.
"""
function MixtureOfGaussians(dim::Int, n_mixtures::Int, trainable::Bool=true; downscale=10f0, ϵ=1f-3) #Union{Int, Tuple}
    # initial α ∈ 1^{k} ~ (n_mixtures, bs)
    # random initial μ ∈ R^{d, k} ~ (dim, n_mixtures, bs)
    # random initial Σ ∈ R₊^{d, k} ~ (dim, n_mixtures, bs)  

    # Original dummy random initialization
    #μs = randn(Float32, dim, n_mixtures, 1)
    #Σs = abs.(randn(Float32, dim, n_mixtures, 1))   

    # Spherical random initialization   
    ## much easier is to sample from shpere then constructing Fibonacci sphere lattice
    μs_2d = sample_sphere(dim, n_mixtures)
    ## pick general vairance, so gaussians don't overlap
    pp = Distances.pairwise(Distances.euclidean, μs_2d)
    var_ = pp .+ LinearAlgebra.Diagonal(LinearAlgebra.diag(pp) .+ Inf) |> minimum
    μs = Flux.unsqueeze(μs_2d, 3)
    Σs = ones(Float32, dim, n_mixtures, 1) .* Float32(var_ / downscale + ϵ)
    Σs = log.(exp.(Σs) .- 1f0) # inverse to softplus in forward/sampling function 
    ## alpha is kept uniform at start
    αs = ones(Float32, n_mixtures)
    return MixtureOfGaussians(αs, μs, Σs, trainable)
end

"""
    _sample_mog(α_logits, μ, Σ, sample_size, batch_size; τ=1f0, σ_min=0f0)

Shared sampling core for `MixtureOfGaussians` and `ConditionalMixtureOfGaussians`.
Picks one component per (sample, batch) position via hard gumbel-softmax, then draws
a reparametrized sample from it: z = μₖ + (softplus(Σₖ) + σ_min) ⋅ ϵ.

`α_logits` has shape (K, ss, 1, bs); `μ`, `Σ` have shape (Ds, K, 1).
`τ` must have the same eltype as `α_logits` (required by `gumbel_softmax`).
"""
function _sample_mog(α_logits, μ, Σ, sample_size, batch_size; τ=1f0, σ_min=0f0)
    Ds, K, _ = size(μ)
    αₒₕ = gumbel_softmax(α_logits; τ=τ, hard=true)
    αₒₕ = permutedims(αₒₕ, (3, 2, 1, 4)) # (K, ss, 1, bs) -> (1, ss, K, bs)
    μ = reshape(μ, (Ds, 1, K, 1)); # (Ds, K, 1) -> (Ds, 1, K, 1)
    Σ = reshape(Σ, (Ds, 1, K, 1)); # (Ds, K, 1) -> (Ds, 1, K, 1)
    # (1, ss, K, bs) * (Ds, 1, K, 1) -> (Ds, ss, K, bs) -> (Ds, ss, 1, bs) -> (Ds, ss, bs)
    μ_mixed = reshape(sum(μ .* αₒₕ, dims=3), (:, sample_size, batch_size))
    Σ_mixed = reshape(sum(Σ .* αₒₕ, dims=3), (:, sample_size, batch_size))
    # samples from N(0,1) -> (Ds, ss, bs)
    ϵ = MLUtils.randn_like(μ_mixed)
    # (Ds, ss, bs) + (Ds, ss, bs) * (Ds, ss, bs) -> (Ds, ss, bs)
    # σ_min = 0 (default) keeps the original unconditional MoG behaviour exactly
    return μ_mixed .+ (softplus.(Σ_mixed) .+ σ_min) .* ϵ
end

"""
    (MoG::MixtureOfGaussians)(sample_size, batch_size)

Sample from mixture of Gaussians.
Selects component via gumbel-softmax, then samples from selected Gaussians.

# Arguments
- `sample_size::Int`: number of samples per component.
- `batch_size::Int`: batch size.

# Returns
- `AbstractArray`: samples of shape (Ds, sample_size, batch_size).
"""
(MoG::MixtureOfGaussians)(ss::Int, bs::Int) = _sample_mog(repeat(reshape(MoG.α, (:, 1, 1, 1)), 1, ss, 1, bs), MoG.μ, MoG.Σ, ss, bs)


"""
    gumbel_softmax(logits; τ=1.0, hard=false, ϵ=1e-10)

Gumbel-softmax trick for differentiable categorical sampling.
Reference: https://arxiv.org/pdf/1611.01144.pdf

# Arguments
- `logits::AbstractArray{T}`: input logits of shape (n_classes) or (n_classes, batch).
- `τ::T`: temperature (greater than 0, lower is sharper).
- `hard::Bool`: if true, use straight-through estimator for hard one-hot samples.
- `ϵ::Real`: numerical stability constant.

# Returns
- `AbstractArray{T}`: soft (or hard) categorical samples same shape as logits.
"""
function gumbel_softmax(logits::AbstractArray{T}; τ::T=1f0, hard::Bool=false, ϵ=T(1.0e-10)) where T <: AbstractFloat
    g = -log.(-log.(MLUtils.rand_like(logits) .+ ϵ) .+ ϵ)
    y = Flux.softmax((logits .+ g) ./ τ)

    if !hard
        return y
    else
        y_hard = zero(y)
        Zygote.ignore() do
            _, ind = findmax(y, dims=1)
            y_hard[ind] .= one(T)
        end
        # Straight-through estimator: forward returns one-hot, backward uses soft gradient
        return y + Zygote.ignore(y_hard - y)
    end
end

"""
    ConditionalMixtureOfGaussians{A3, N}

Mixture of Gaussians whose mixture weights depend on a latent z:
p(x | z) = ∑ₖ αₖ(z) ⋅ N(x | μₖ, Σₖ), with αₖ(z) = softmax(α_net(z))ₖ.
The component means μ act as a learnable codebook of queries/slots.

# Fields
- `α_net::N`: maps z (zdim, bs) -> logits (K, bs), e.g. `Dense` or a small MLP.
- `μ::A3`: component means ("codebook"), shape `(Ds, K, 1)`.
- `Σ::A3`: component log-stds (pre-softplus), shape `(Ds, K, 1)`.
"""
struct ConditionalMixtureOfGaussians{A3, N} <: AbstractPriorDistribution
    α_net::N      # z (zdim, bs) -> logits (K, bs), e.g. Dense or a small MLP
    μ::A3         # (Ds, K, 1)  — the learned "codebook"
    Σ::A3         # (Ds, K, 1)
end

Flux.@layer ConditionalMixtureOfGaussians

"""
    (c::ConditionalMixtureOfGaussians)(z, sample_size; τ=1, σ_min=0)

Draw `sample_size` points per batch element, components chosen by gumbel-softmax
(straight-through) from α(z). For variable cardinality, use `sample_size = n_max` and mask.

# Arguments
- `z::AbstractArray{T}`: latent, shape (zdim, bs) (last dim = batch).
- `sample_size::Int`: number of samples per batch element.
- `τ`: gumbel-softmax temperature (converted to `T`).
- `σ_min`: floor on the component std; > 0 keeps duplicates of one code distinguishable.

# Returns
- `AbstractArray{T}`: samples of shape (Ds, sample_size, bs).
"""
function (c::ConditionalMixtureOfGaussians)(z::AbstractArray{T}, ss::Int; τ=one(T), σ_min=zero(T)) where T <: AbstractFloat
    K, bs = size(c.μ, 2), size(z)[end]
    logits = repeat(reshape(c.α_net(z), (K, 1, 1, bs)), 1, ss, 1, 1)
    return _sample_mog(logits, c.μ, c.Σ, ss, bs; τ=T(τ), σ_min=T(σ_min))
end

function (c::ConditionalMixtureOfGaussians)(z::AbstractArray{T}, dims::Tuple{Int, Int, Int}; τ=one(T), σ_min=zero(T)) where T <: AbstractFloat
    dₕ, ss, bs = dims
    K = size(c.μ, 2)
    logits = repeat(reshape(c.α_net(z), (K, 1, 1, bs)), 1, ss, 1, 1)
    return _sample_mog(logits, c.μ, c.Σ, ss, bs; τ=T(τ), σ_min=T(σ_min))
end

"""
    ConstGaussPrior{T, A3}

Constant Gaussian prior (independent of context).
Used in models where latent distribution is fixed across batch.

`A3` is the concrete 3D tensor type used for both parameters.

# Fields
- `μ::A3`: mean tensor, shape `(dimension, n_slots, 1)`.
- `Σ::A3`: log-std tensor, shape `(dimension, n_slots, 1)`.
"""
struct ConstGaussPrior{T <: AbstractFloat, A3 <: AbstractArray{T, 3}}
    μ::A3
    Σ::A3

    function ConstGaussPrior(μ::A3, Σ::A3) where {T <: AbstractFloat, A3 <: AbstractArray{T, 3}}
        size(μ, 3) == 1 || throw(ArgumentError("ConstGaussPrior: expected size(μ, 3) == 1, got $(size(μ, 3))."))
        size(Σ, 3) == 1 || throw(ArgumentError("ConstGaussPrior: expected size(Σ, 3) == 1, got $(size(Σ, 3))."))
        size(μ) == size(Σ) || throw(ArgumentError("ConstGaussPrior: expected size(μ) == size(Σ), got $(size(μ)) and $(size(Σ))."))
        return new{T, A3}(μ, Σ)
    end
end

Flux.@layer ConstGaussPrior

"""
    ConstGaussPrior(n_slots, dimension)

Construct a constant Gaussian prior with learnable parameters.

# Arguments
- `n_slots::Int`: number of latent slots.
- `dimension::Int`: latent dimension.

# Returns
- `ConstGaussPrior`: initialized constant prior.
"""
function ConstGaussPrior(n_slots::Int, dimension::Int)
    μ = randn(Float32, dimension, n_slots, 1)
    Σ = ones(Float32, dimension, n_slots, 1)
    return ConstGaussPrior(μ, Σ)
end

"""
    (cgp::ConstGaussPrior)(h)

Return constant prior parameters, ignoring context h.
Outputs are broadcast to match h's batch dimension.

# Arguments
- `h::AbstractArray{Real}`: context tensor (ignored), used for batch/device inference.

# Returns
- `Tuple{AbstractArray, AbstractArray}`: (μ, Σ_softplus) with same batch size as h.
"""
function (cgp::ConstGaussPrior)(h::AbstractArray{T}) where T
    bs = size(h, ndims(h))
    if bs == 1
        return cgp.μ, Flux.softplus.(cgp.Σ)
    end
    return repeat(cgp.μ, 1, 1, bs), repeat(Flux.softplus.(cgp.Σ), 1, 1, bs)
end

