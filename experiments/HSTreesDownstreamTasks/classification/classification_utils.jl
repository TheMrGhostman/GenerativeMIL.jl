# Features, classifier training and metrics for graph classification on frozen embeddings (used by train_classifier.jl).
# Expects: using GenerativeMIL, Flux, Optimisers, Random, Statistics, MLUtils

const METRICS = (:accuracy, :balanced_accuracy, :f1_macro, :f1_pos)

# ---- data and splits ---------------------------------------------------------------------------------------------------

"""
`pool_graphs(parts)`

`parts`: named tuple of the splits `(x, mask, y, index)` an encoder was trained with. Returns all graphs together as
`(; x, mask, y, index)`, sorted by `index` (so they don't depend on the encoder's split), and the positions of each split.
"""
function pool_graphs(parts::NamedTuple)
    index = reduce(vcat, [p[4] for p in parts])
    order = sortperm(index)
    all_graphs = (; x=cat([p[1] for p in parts]...; dims=4)[:, :, :, order], mask=cat([p[2] for p in parts]...; dims=4)[:, :, :, order],
                    y=reduce(vcat, [p[3] for p in parts])[order], index=index[order])
    return all_graphs, map(p -> [searchsortedfirst(all_graphs.index, i) for i in p[4]], parts)
end

"new stratified splits `(; train, valid, test)` (positions), one per seed in `splits`; the same for every encoder and baseline"
new_splits(y, splits; ratio::Real=0.2, test_ratio::Real=0.2) =
    [NamedTuple{(:train, :valid, :test)}(GenerativeMIL._stratified_split(y, s; validation=true, ratio=ratio, test_ratio=test_ratio)) for s in splits]

"checkpoint name in `<run>/models` (without .jls); `\"last\"` = the model_ep=<n> with the largest epoch"
function resolve_checkpoint(run::String, checkpoint::String)
    checkpoint == "last" || return checkpoint
    ms = filter(!isnothing, match.(r"^model_ep=(\d+)\.jls$", readdir(joinpath(run, "models"))))
    isempty(ms) && error("no model_ep=*.jls in $run/models")
    return "model_ep=" * argmax(s -> parse(Int, s), [String(m[1]) for m in ms])
end

# ---- features ---------------------------------------------------------------------------------------------------------

"frozen embeddings `(d_z * m_z, G)` of all graphs: μ_z for the VAE, z for the AE"
function embedding_features(model, x::AbstractArray{<:AbstractFloat,4}, mask::AbstractArray{Bool,4}; batch_size::Int=32)
    Flux.testmode!(model)                                  # no dropout (the d1 encoders have dropout layers)
    parts = [embed(model, x[:, :, :, idx], Array(mask[:, :, :, idx])) for idx in Iterators.partition(1:size(x, 4), batch_size)]
    return reduce(hcat, parts)
end

"""
baseline without any encoder: number of nodes with each label, `(K, G)`. Only the center tokens `1:K` are counted (one per
node), so no edge information is used: sum pooling of the node features, as the structure-agnostic baseline of Errica et
al. (ICLR 2020, arXiv 1912.09893) for PROTEINS.
"""
label_count_features(x::AbstractArray{<:AbstractFloat,4}) = dropdims(sum(x[1:size(x, 1)÷2, :, :, :]; dims=(2, 3)); dims=(2, 3))

# ---- classifier -------------------------------------------------------------------------------------------------------

"mean cross-entropy; `w` = one weight per class (all ones = plain mean)"
function weighted_ce(logits::AbstractMatrix{T}, Y::AbstractMatrix{Bool}, w::AbstractVector{T}) where T
    wᵢ = vec(w' * Y)
    return -sum(wᵢ .* vec(sum(Y .* logsoftmax(logits; dims=1); dims=1))) / sum(wᵢ)
end

"""
`train_classifier(Xtr, ytr, Xva, yva; seed, ...)`

MLP on fixed features (`depth = 1`: logistic regression). Features are standardised with the training mean / std.
Returns `(; model, μ, σ, classes, best_epoch)`:
- `early_stopping = true`: stops after `patience` epochs without a better validation loss, weights of the best epoch;
- `early_stopping = false`: exactly `epochs` epochs, final weights (`best_epoch = epochs`); the validation data are not used.
"""
function train_classifier(Xtr::AbstractMatrix{Float32}, ytr, Xva::AbstractMatrix{Float32}, yva; seed::Int, hdim::Int=64, depth::Int=2,
    activation="relu", dropout::Real=0.0, lr::Real=1e-3, weight_decay::Real=1e-2, epochs::Int=500, batch_size::Int=32, patience::Int=50, early_stopping::Bool=true, class_weights::Bool=false)

    Random.seed!(seed)
    classes = sort(unique(ytr))
    μ, σ = mean(Xtr; dims=2), std(Xtr; dims=2) .+ 1f-6
    Ztr, Zva = (Xtr .- μ) ./ σ, (Xva .- μ) ./ σ
    Ytr, Yva = Matrix(Flux.onehotbatch(ytr, classes)), Matrix(Flux.onehotbatch(yva, classes))
    w = class_weights ? Float32[length(ytr) / (length(classes) * count(==(c), ytr)) for c in classes] : ones(Float32, length(classes))

    model = create_mlp(size(Xtr, 1), hdim, depth, length(classes), getfield(Flux, Symbol(activation)); out_identity=true, dropout=dropout)

    opt = Optimisers.setup(Optimisers.AdamW(; eta=lr, lambda=weight_decay), model)
    
    best, best_loss, best_epoch = deepcopy(model), Inf, 0
    
    for epoch in 1:epochs
        for (xb, yb) in DataLoader((Ztr, Ytr); batchsize=batch_size, shuffle=true)
            ∇ = first(Flux.gradient(m -> weighted_ce(m(xb), yb, w), model))
            opt, model = Optimisers.update(opt, model, ∇)
        end
        early_stopping || continue
        loss = weighted_ce(model(Zva), Yva, w)
        if loss < best_loss
            best, best_loss, best_epoch = deepcopy(model), loss, epoch
        end
        epoch - best_epoch >= patience && break
    end
    early_stopping || ((best, best_epoch) = (model, epochs))     # final weights
    return (; model=Flux.testmode!(best), μ, σ, classes, best_epoch)
end

predict(clf, X) = [clf.classes[i[1]] for i in vec(argmax(clf.model((X .- clf.μ) ./ clf.σ); dims=1))]

# ---- metrics ----------------------------------------------------------------------------------------------------------

"""
`classification_metrics(ŷ, y, classes)`

- `accuracy`, `balanced_accuracy` (mean recall over classes);
- `f1_macro` (mean F1 over classes), `f1_pos` (F1 of the last class; for PROTEINS label 1);
- `confusion[i][j]` = number of graphs of true class i predicted as class j.
A class that is never predicted has F1 = 0.
"""
function classification_metrics(ŷ::AbstractVector, y::AbstractVector, classes)
    M = [count((y .== t) .& (ŷ .== p)) for t in classes, p in classes]
    tp = [M[i, i] for i in eachindex(classes)]
    support, predicted = vec(sum(M; dims=2)), vec(sum(M; dims=1))
    f1 = 2 .* tp ./ max.(support .+ predicted, 1)
    present = support .> 0
    return (; accuracy=sum(tp) / length(y), balanced_accuracy=mean(tp[present] ./ support[present]), f1_macro=mean(f1), f1_pos=f1[end],
              confusion=[M[i, :] for i in axes(M, 1)])
end

"""
`summarise(scores)`, `scores[split][seed]` = metrics of one classifier

`mean`: over everything. `std`: with several splits, over splits (after averaging the classifier seeds of each split);
with one split, over classifier seeds. `values[split][seed]`.
"""
function summarise(scores)
    stat(k) = begin
        values = [Float64[getfield(m, k) for m in split] for split in scores]
        spread = length(values) > 1 ? mean.(values) : values[1]
        (mean=mean(mean.(values)), std=length(spread) > 1 ? std(spread) : 0.0, values=values)
    end
    return (; (k => stat(k) for k in METRICS)..., confusion=[[m.confusion for m in split] for split in scores])
end

"always predict the most frequent training class"
majority_prediction(ytr, n::Int) = fill(argmax(c -> count(==(c), ytr), sort(unique(ytr))), n)
