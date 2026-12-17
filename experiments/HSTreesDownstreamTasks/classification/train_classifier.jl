# Downstream graph classification: a classifier on frozen embeddings of trained AEs / VAEs (GraphEgoBagVAE).
#
#   julia --project train_classifier.jl <config.yml> <run> [<run> ...] [--overwrite]
#
# <run>  a generative run folder, or any folder above it (all runs inside are used); also relative to
#        data/HSTreeGenExperiments/, e.g. "proteins" = every PROTEINS run. Runs on CPU.
#
# Splits, set by the classifier config:
# - with `splits: [1, 2, ...]`: new stratified train / valid / test splits of all graphs, one per number, the same for every
#   encoder and baseline. The encoder may have seen the test graphs, but never their labels (it is trained without labels).
# - without `splits`: the split the encoder was trained with, so test was seen by neither model (needs a run with a test set).
# The classifier trains on train and stops early on valid (unless early_stopping: false).
#
# Output, per run:  <run>/downstream_tasks/classification/<config name>/
#   metrics.json              mean / std / values for valid and test; majority-class baseline. std: over splits (classifier
#                             seeds averaged first), or over classifier seeds when there is only the split of the encoder
#   classifier_[split=<n>_]seed=<s>.jls   (model, μ, σ, classes, best_epoch, test_index, test_pred, test_true)
#   config.yml                copy of the classifier config
# and a table over all runs of this call: data/HSTreeDownstreamTasks/<dataset>/classification/<config name>.csv
# Finished runs (metrics.json exists) are not recomputed without --overwrite, but are included in the table.

using DrWatson
@quickactivate

using ArgParse, YAML, JSON3, Serialization
using Random, Statistics, Printf
using GenerativeMIL, Flux, Optimisers, MLUtils

include(joinpath(@__DIR__, "..", "..", "HSTreesGeneration", "model_registry.jl"))   # build_model (random_encoder baseline)
include(joinpath(@__DIR__, "classification_utils.jl"))

is_run(dir) = isfile(joinpath(dir, "models", "best_model.jls")) && isfile(joinpath(dir, "run_config.jls"))

function find_runs(path::String)
    dir = isdir(path) ? path : datadir("HSTreeGenExperiments", path)
    isdir(dir) || error("no such folder: $path (also tried $dir)")
    runs = is_run(dir) ? [dir] : sort([root for (root, _, _) in walkdir(dir) if is_run(root)])
    isempty(runs) && error("no finished runs in $dir")
    return abspath.(runs)
end

# features (d, G) of all graphs for one classifier seed
function make_features(kind::String, run::String, checkpoint::String, run_cfg, graphs, seed::Int)
    kind == "label_counts" && return label_count_features(graphs.x)
    model = if kind == "embedding"
        deserialize(joinpath(run, "models", "$checkpoint.jls")).model
    elseif kind == "random_encoder"                                # same architecture, untrained weights
        Random.seed!(seed)
        build_model(run_cfg.model_cfg[:model_type], run_cfg.model_cfg; idim=size(graphs.x, 1))
    else
        error("unknown features \"$kind\" (embedding | random_encoder | label_counts)")
    end
    return embedding_features(model, graphs.x, graphs.mask)
end

function classify_run(run::String, cfg, out_dir::String)
    run_cfg = deserialize(joinpath(run, "run_config.jls"))
    dls = create_dataloaders(run_cfg.data_cfg; batch_size=32, x_only=false)
    parts = (; (k => dl.data for (k, dl) in pairs(dls) if !isnothing(dl))...)      # (x, mask, y, index) per split, in fixed order
    graphs, run_split = pool_graphs(parts)
    folds = if haskey(cfg, :splits)                                                # new splits, independent of the encoder's
        new_splits(graphs.y, cfg[:splits]; ratio=get(cfg, :ratio, 0.2), test_ratio=get(cfg, :test_ratio, 0.2))
    else                                                                           # the split the encoder was trained with
        haskey(run_split, :valid) && haskey(run_split, :test) ||
            error("$run was trained without a validation or test set; use a classifier config with `splits`")
        [run_split]
    end
    for f in folds
        isempty(intersect(f.test, vcat(f.train, f.valid))) || error("test graphs overlap with train / valid")
    end

    kind, seeds = get(cfg, :features, "embedding"), collect(Int, get(cfg, :seeds, 1:10))
    checkpoint = kind == "embedding" ? resolve_checkpoint(run, get(cfg, :checkpoint, "best_model")) : "none"
    clf_kw = dict2nt(merge(cfg[:classifier], cfg[:train]))
    per_seed = kind == "random_encoder"                            # other features don't depend on the classifier seed
    X = per_seed ? nothing : make_features(kind, run, checkpoint, run_cfg, graphs, 0)

    mkpath(out_dir)
    scores = (valid=[[] for _ in folds], test=[[] for _ in folds])                 # [split][classifier seed]
    for seed in seeds
        Xs = per_seed ? make_features(kind, run, checkpoint, run_cfg, graphs, seed) : X
        for (i, f) in enumerate(folds)
            clf = train_classifier(Xs[:, f.train], graphs.y[f.train], Xs[:, f.valid], graphs.y[f.valid]; seed=seed, clf_kw...)
            for s in (:valid, :test)
                push!(scores[s][i], classification_metrics(predict(clf, Xs[:, f[s]]), graphs.y[f[s]], clf.classes))
            end
            file = haskey(cfg, :splits) ? "classifier_split=$(cfg[:splits][i])_seed=$seed.jls" : "classifier_seed=$seed.jls"
            serialize(joinpath(out_dir, file), merge(clf, (; test_index=graphs.index[f.test], test_pred=predict(clf, Xs[:, f.test]), test_true=graphs.y[f.test])))
        end
    end

    # majority class of the training graphs, mean over splits
    function majority(s)
        ms = [classification_metrics(majority_prediction(graphs.y[f.train], length(f[s])), graphs.y[f[s]], sort(unique(graphs.y))) for f in folds]
        return (; (k => mean(getfield.(ms, k)) for k in METRICS)...)
    end
    result = (; gen_run=run, dataset=run_cfg.data_cfg[:dataset], data_seed=run_cfg.data_cfg[:seed], features=kind, checkpoint=checkpoint, seeds=seeds,
                splits=get(cfg, :splits, "split of the encoder"), n_graphs=map(length, folds[1]),
                valid=summarise(scores.valid), test=summarise(scores.test), majority=(valid=majority(:valid), test=majority(:test)))
    open(io -> JSON3.pretty(io, result), joinpath(out_dir, "metrics.json"), "w")     # written last: marks the run as done
end

function write_table(results, name::String, spread::String)
    for dataset in unique(r.dataset for r in results)
        rs = [r for r in results if r.dataset == dataset]
        file = datadir("HSTreeDownstreamTasks", String(dataset), "classification", "$name.csv"); mkpath(dirname(file))
        open(file, "w") do io
            println(io, join(["run", "data_seed", "features", ("$(s)_$(k)_$(st)" for s in (:valid, :test) for k in METRICS for st in (:mean, :std))...], ","))
            for r in rs
                println(io, join([basename(r.gen_run), r.data_seed, r.features, (r[s][k][st] for s in (:valid, :test) for k in METRICS for st in (:mean, :std))...], ","))
            end
        end
        cell(m) = @sprintf("%.1f ± %.1f", 100m.mean, 100m.std)
        println("\n$dataset, classifier config $name, mean ± std over $spread [%]\n")
        println("| run | seed | valid acc | test acc | test bal. acc | test F1 macro | test F1 last class |\n|---|---|---|---|---|---|---|")
        for r in rs
            println("| ", join([basename(r.gen_run), r.data_seed, cell(r.valid.accuracy), (cell(r.test[k]) for k in METRICS)...], " | "), " |")
        end
        for (seed, m) in unique((r.data_seed, (r.majority.valid.accuracy, (r.majority.test[k] for k in METRICS)...)) for r in rs)
            println("| majority class | ", join([seed, (@sprintf("%.1f", 100v) for v in m)...], " | "), " |")
        end
        println("\nsaved: ", file)
    end
end

function main()
    s = ArgParseSettings()
    @add_arg_table! s begin
        "config_file"
            arg_type = String
            required = true
            help = "classifier YAML config"
        "runs"
            arg_type = String
            nargs = '+'
            help = "generative run folders, or folders that contain them"
        "--overwrite"
            action = :store_true
            help = "recompute runs that already have metrics.json"
    end
    args = parse_args(ARGS, s; as_symbols=true)
    cfg = YAML.load_file(args[:config_file]; dicttype=Dict{Symbol,Any})
    name = splitext(basename(args[:config_file]))[1]

    results = map(unique(reduce(vcat, find_runs.(args[:runs])))) do run
        out_dir = joinpath(run, "downstream_tasks", "classification", name)
        metrics_file = joinpath(out_dir, "metrics.json")
        if isfile(metrics_file) && !args[:overwrite]
            @info "already done, skipped" run=basename(run)
        else
            t = @elapsed classify_run(run, cfg, out_dir)
            cp(args[:config_file], joinpath(out_dir, "config.yml"); force=true)
            @info "done in $(round(t; digits=1)) s" run=basename(run)
        end
        JSON3.read(read(metrics_file, String))
    end
    write_table(results, name, haskey(cfg, :splits) ? "splits" : "classifier seeds")
end

main()
