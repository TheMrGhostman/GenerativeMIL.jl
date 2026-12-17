# Model switch for HSTree generation: model_cfg[:model_type] -> constructor. Shared by model_training.jl (and later
# the evaluation scripts), so training and evaluation build models the same way. Expects `using GenerativeMIL`.
# Each constructor takes keyword arguments only: the data-derived sizes (idim, ...) plus every key of the model:
# block, and must swallow keys it doesn't use via kwargs... (model_type is passed too).
# The model_type also names the output folder: data/HSTreeGenExperiments/<dataset>/<model_type>/..., so a model
# variant that should be evaluated separately gets its own entry here, even if it shares a constructor.
# Loss weights go in train.loss_kwargs; their names are model-specific (λ_exist for HSQVAE, λ/α (+γ for the AE) for StructuredMnistHSQVAE, α₁/α₂ (+γ) for StructuredMnistBagVAE; a wrong name is
# silently ignored by the model's kwargs...).
const MODEL_CONSTRUCTORS = Dict(
    "hsqvae" => HierarchicalSlotQueryVAE,   # kwargs constructor in src/models/HierarchicalSlotQueryVAE.jl
    # src/models/HSTreeSpecialized/StructuredMNIST/; needs a point mask (mnist_clock with point_mask: true, or mnist_clock_unbalanced).
    # VAE and its deterministic AE variant share the constructor; model_type is the only switch (so they land in different folders).
    "structured_mnist_hsqvae" => (; variational=true, kw...) -> (variational === true ||
        throw(ArgumentError("model_type structured_mnist_hsqvae is the VAE; use model_type structured_mnist_hsqae for the AE")); StructuredMnistHSQVAE(; kw...)),
    "structured_mnist_hsqae" => (; variational=false, kw...) -> (variational === false ||
        throw(ArgumentError("model_type structured_mnist_hsqae is the AE; don't set variational")); StructuredMnistHSQVAE(; kw..., variational=false)),
    # StructuredMnistBagVAE (hierarchical DiscreteBagVAE, no slot-query middle / existence head): same VAE/AE switch.
    # query_prior is fixed by the model_type (gaussian here, cmog below), so a run can't land in the wrong folder.
    "structured_mnist_bagvae" => (; variational=true, query_prior="gaussian", kw...) -> (variational === true ||
        throw(ArgumentError("model_type structured_mnist_bagvae is the VAE; use model_type structured_mnist_bagae for the AE"));
        _check_query_prior(query_prior, "gaussian", "structured_mnist_bagvae"); StructuredMnistBagVAE(; kw...)),
    "structured_mnist_bagae" => (; variational=false, query_prior="gaussian", kw...) -> (variational === false ||
        throw(ArgumentError("model_type structured_mnist_bagae is the AE; don't set variational"));
        _check_query_prior(query_prior, "gaussian", "structured_mnist_bagae"); StructuredMnistBagVAE(; kw..., variational=false)),
    # MQ-BagVAE (Mixture-Query BagVAE): StructuredMnistBagVAE whose digit queries ~ ConditionalMixtureOfGaussians
    # (query_prior "cmog"), mixture weights α(z) from the bag latent, component chosen per query by straight-through
    # gumbel-softmax. model keys: n_codes (K), qp_pre_layers, qp_layers, qp_hdim; loss_kwargs: τ (gumbel temperature),
    # σ_min (std floor).
    "structured_mnist_mqbagvae" => (; variational=true, query_prior="cmog", kw...) -> (variational === true ||
        throw(ArgumentError("model_type structured_mnist_mqbagvae is the VAE; use model_type structured_mnist_mqbagae for the AE"));
        _check_query_prior(query_prior, "cmog", "structured_mnist_mqbagvae"); StructuredMnistBagVAE(; kw..., query_prior="cmog")),
    "structured_mnist_mqbagae" => (; variational=false, query_prior="cmog", kw...) -> (variational === false ||
        throw(ArgumentError("model_type structured_mnist_mqbagae is the AE; don't set variational"));
        _check_query_prior(query_prior, "cmog", "structured_mnist_mqbagae"); StructuredMnistBagVAE(; kw..., variational=false, query_prior="cmog")),
    # GraphEgoBagVAE (src/models/HSTreeSpecialized/Graph2Tree/): graphs as bags of ego-bags of one-hot tokens. Same VAE/AE
    # and gaussian/cmog switches as above; extra model key d_type ("cross" | "transformer" instance decoder);
    # loss_kwargs: α₁ (node count), α₂ (ego-bag size), γ (AE), τ, σ_min (cmog).
    "graph_egobagvae" => (; variational=true, query_prior="gaussian", kw...) -> (variational === true ||
        throw(ArgumentError("model_type graph_egobagvae is the VAE; use model_type graph_egobagae for the AE"));
        _check_query_prior(query_prior, "gaussian", "graph_egobagvae"); GraphEgoBagVAE(; kw..., variational=true, query_prior="gaussian")),
    "graph_egobagae" => (; variational=false, query_prior="gaussian", kw...) -> (variational === false ||
        throw(ArgumentError("model_type graph_egobagae is the AE; don't set variational"));
        _check_query_prior(query_prior, "gaussian", "graph_egobagae"); GraphEgoBagVAE(; kw..., variational=false, query_prior="gaussian")),
    "graph_mqegobagvae" => (; variational=true, query_prior="cmog", kw...) -> (variational === true ||
        throw(ArgumentError("model_type graph_mqegobagvae is the VAE; use model_type graph_mqegobagae for the AE"));
        _check_query_prior(query_prior, "cmog", "graph_mqegobagvae"); GraphEgoBagVAE(; kw..., variational=true, query_prior="cmog")),
    "graph_mqegobagae" => (; variational=false, query_prior="cmog", kw...) -> (variational === false ||
        throw(ArgumentError("model_type graph_mqegobagae is the AE; don't set variational"));
        _check_query_prior(query_prior, "cmog", "graph_mqegobagae"); GraphEgoBagVAE(; kw..., variational=false, query_prior="cmog")),
)

# a query_prior in the config must agree with the one the model_type implies (it may also be left out)
_check_query_prior(given, expected, model_type) = string(given) == expected ||
    throw(ArgumentError("model_type $model_type uses query_prior \"$expected\", but the config sets query_prior \"$given\""))

function build_model(model_type::AbstractString, model_cfg; data_dims...)
    key = lowercase(model_type)
    haskey(MODEL_CONSTRUCTORS, key) || error("Unknown model_type: $model_type (known: $(join(keys(MODEL_CONSTRUCTORS), ", ")))")
    return MODEL_CONSTRUCTORS[key](; data_dims..., dict2nt(model_cfg)...)
end
