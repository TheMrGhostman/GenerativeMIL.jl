# Graphs as bags of ego-bags (TUDataset graphs converted by Development/GraphToTree/graph2tree.py): proteins, enzymes
# (included from DataProcessing.jl; dispatcher and create_dataloaders are in load_datasets.jl)
#
# graph = bag of its nodes, node v = ego-bag {[x_v, 1]} ∪ {[x_u, 0] : u ∈ N(v)} with the center first. Each instance
# (one-hot node label with K classes + center flag) is recoded into a single one-hot token with 2K classes:
#   center   [e_k, 1] -> token k        (1..K)
#   neighbor [e_k, 0] -> token K + k    (K+1..2K)

"""
`_egobag_token(inst, K)`

Token index in `1:2K` of one instance `[f_1, ..., f_K, flag]`. Errors unless `f` is one-hot (only discrete node labels
are supported).
"""
function _egobag_token(inst, K::Int)
    f = inst[1:K]
    (all(v -> v == 0 || v == 1, f) && sum(f) == 1) ||
        throw(ArgumentError("node features are not one-hot ($f); only discrete node labels are supported"))
    k = findfirst(==(1), f)
    return inst[K+1] == 1 ? k : K + k
end

"""
`_read_graph_egobags(path)`

Read a graph2tree.py JSON file into padded arrays `(x, mask, y, index)`, see [`load_graph_egobags`](@ref). Slot counts
`P` (instances) and `N` (nodes) are the maxima over the whole file, so they are the same for every split.
"""
function _read_graph_egobags(path::AbstractString)
    d = JSON3.read(read(path, String))
    graphs = d.graphs
    K = Int(d.meta.feature_dim) - 1                      # number of node labels (feature_dim includes the center flag)
    P = maximum(length(bag) for g in graphs for bag in g.bags)
    N = maximum(length(g.bags) for g in graphs)

    x = zeros(Float32, 2K, P, N, length(graphs))
    mask = falses(1, P, N, length(graphs))
    for (b, g) in enumerate(graphs), (j, bag) in enumerate(g.bags), (i, inst) in enumerate(bag)
        x[_egobag_token(inst, K), i, j, b] = 1f0
        mask[1, i, j, b] = true
    end
    return x, mask, [Int(g.y) for g in graphs], [Int(g.index) for g in graphs]
end

"""
`_stratified_split(y, seed; validation, ratio, test_ratio=0.2)`

Split of each class of `y` separately, so every part keeps the class proportions: `test_ratio` of the class goes to test
(0 = empty test set), then `ratio` of the rest to validation. Returns sorted `(train_idx, val_idx, test_idx)`. The default
`test_ratio` gives the same split as [`_instance_split`](@ref) applied to each class.
"""
function _stratified_split(y::AbstractVector, seed::Int; validation::Bool, ratio::Real, test_ratio::Real=0.2)
    0 <= test_ratio < 1 || throw(ArgumentError("test_ratio must be in [0, 1), got $test_ratio"))
    parts = (Int[], Int[], Int[])
    for c in sort(unique(y))
        idx = findall(==(c), y)
        perm = idx[randperm(MersenneTwister(seed), length(idx))]
        n_rest = round(Int, (1 - test_ratio) * length(idx))                       # train + validation
        n_train = validation ? round(Int, (1 - ratio) * n_rest) : n_rest
        append!(parts[1], perm[1:n_train])
        append!(parts[2], perm[n_train+1:n_rest])
        append!(parts[3], perm[n_rest+1:end])
    end
    return map(sort, parts)
end

"""
`load_graph_egobags(npoints=nothing; type="PROTEINS", max_nodes=128, path=_graph_egobags_path(type, max_nodes), validation=true, ratio=0.2, test_ratio=0.2, sample_on_fly=false, seed=666, kwargs...)`

Graph classification dataset as bags of ego-bags, for `GraphEgoBagVAE`. Each split is `(data, mask, labels, index)`:
- `data (2K, P, N, G)` `Float32`: one-hot tokens (center tokens `1:K`, neighbor tokens `K+1:2K`), `P` instance slots per
  ego-bag, `N` node slots, `G` graphs. Nodes and instances are packed first, the center is instance 1.
- `mask (1, P, N, G)` `Bool`: valid instances; a node exists iff its ego-bag has an instance.
- `labels::Vector{Int}`: graph classes as in TUDataset (PROTEINS: 0/1, ENZYMES: 0-5), not used in unsupervised training.
- `index::Vector{Int}`: original 0-based TUDataset index of each graph.

With `x_only=true`, `create_dataloaders` keeps `(data, mask)` as for the other bag datasets.

Arguments:
- `npoints`: ignored (kept so `create_dataloaders` can call every loader the same way).
- `type`: TUDataset name; `max_nodes`: graph-size filter used in graph2tree.py. Together they select the file.
- `validation`, `ratio`, `test_ratio`, `seed`: `test_ratio` of the graphs go to test (default 20 % as in the other loaders),
  `ratio` of the rest to validation, stratified by class. The same arguments always give the same split. `test_ratio=0`:
  no test graphs (unsupervised pretraining on everything except validation; the classifier makes its own splits).
- `sample_on_fly`: must be `false` (the dataset is fixed).

Returns:
- `(train_data, valid_data, test_data)` if `validation=true`, else `(train_data, test_data)`.
"""
function load_graph_egobags(npoints=nothing; type::AbstractString="PROTEINS", max_nodes::Int=128, path::AbstractString=_graph_egobags_path(type, max_nodes), validation::Bool=true, ratio::Real=0.2, test_ratio::Real=0.2, sample_on_fly::Bool=false, seed::Int=666, kwargs...)
    sample_on_fly && throw(ArgumentError("graph ego-bag datasets are fixed; set sample_on_fly: false"))
    isfile(path) || throw(ArgumentError("missing $path; create it with: python Development/GraphToTree/graph2tree.py --dataset $type --max-nodes $max_nodes"))
    x, mask, y, index = _read_graph_egobags(path)
    train_idx, val_idx, test_idx = _stratified_split(y, seed; validation=validation, ratio=ratio, test_ratio=test_ratio)
    part(idx) = (x[:, :, :, idx], mask[:, :, :, idx], y[idx], index[idx])
    validation && return part(train_idx), part(val_idx), part(test_idx)
    return part(train_idx), part(test_idx)
end
