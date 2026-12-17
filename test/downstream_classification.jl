# Run: julia --project test/downstream_classification.jl
# metrics and classifier training of experiments/HSTreesDownstreamTasks/classification. CPU only.
using Test, Random, Statistics, GenerativeMIL, Flux, Optimisers, MLUtils
include(joinpath(@__DIR__, "..", "experiments", "HSTreesDownstreamTasks", "classification", "classification_utils.jl"))

@testset "metrics" begin
    y = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]                                       # class 0: 5 of 6 right, class 1: 2 of 4 right
    ŷ = [0, 0, 0, 0, 0, 1, 1, 1, 0, 0]
    m = classification_metrics(ŷ, y, [0, 1])
    @test m.confusion == [[5, 1], [2, 2]]
    @test m.accuracy ≈ 0.7
    @test m.balanced_accuracy ≈ (5/6 + 2/4) / 2
    @test m.f1_pos ≈ 2 * (2/3) * (1/2) / (2/3 + 1/2)                         # precision 2/3, recall 1/2
    @test m.f1_macro ≈ (m.f1_pos + 2 * (5/7) * (5/6) / (5/7 + 5/6)) / 2
    maj = classification_metrics(majority_prediction(y, 10), y, [0, 1])
    @test maj.accuracy ≈ 0.6 && maj.balanced_accuracy ≈ 0.5 && maj.f1_pos == 0
end

@testset "label counts" begin
    x = zeros(Float32, 4, 3, 2, 1)                                            # K = 2 labels: center tokens 1:2, neighbors 3:4
    x[1, 1, 1, 1] = x[4, 2, 1, 1] = x[4, 3, 1, 1] = 1                         # node 1: label 1, two neighbors of label 2
    x[2, 1, 2, 1] = x[3, 2, 2, 1] = 1                                         # node 2: label 2, one neighbor of label 1
    @test label_count_features(x) == [1; 1;;]
end

@testset "classifier" begin
    rng = MersenneTwister(1)
    X = randn(rng, Float32, 5, 600) .* Float32[1, 10, 0.1, 1, 1] .+ 3f0
    y = Int.(X[1, :] .> 3)                                                    # linearly separable
    for depth in (1, 2), cw in (false, true)
        fit() = train_classifier(X[:, 1:400], y[1:400], X[:, 401:500], y[401:500]; seed=1, depth=depth, dropout=0.1, epochs=200, class_weights=cw)
        clf = fit()
        acc = classification_metrics(predict(clf, X[:, 501:600]), y[501:600], clf.classes).accuracy
        @test acc > 0.9
        @test predict(clf, X) == predict(fit(), X)                            # reproducible
    end
    # without early stopping: all epochs, final weights, validation data have no influence
    final(yva) = train_classifier(X[:, 1:400], y[1:400], X[:, 401:500], yva; seed=1, dropout=0.1, epochs=20, patience=1, early_stopping=false)
    a, b = final(y[401:500]), final(1 .- y[401:500])
    @test a.best_epoch == 20
    @test a.model(X) == b.model(X)
end

@testset "pooling, splits, summary" begin
    index = [0, 2, 3, 5, 7, 8, 11, 12, 13, 20]                               # encoder split: 6 / 2 / 2 graphs, x stores the index
    part(i) = (reshape(Float32.(repeat(index[i]; inner=4)), 2, 1, 2, :), trues(1, 1, 2, length(i)), index[i] .% 2, index[i])
    parts = (train=part([1, 3, 4, 7, 8, 10]), valid=part([2, 9]), test=part([5, 6]))
    g, pos = pool_graphs(parts)
    @test g.index == index && g.y == index .% 2 && g.x[1, 1, 1, :] == index && size(g.mask) == (1, 1, 2, 10)
    @test pos == (train=[1, 3, 4, 7, 8, 10], valid=[2, 9], test=[5, 6])
    g2, pos2 = pool_graphs((train=part([1, 3, 4, 5, 6, 7, 8, 10]), valid=part([2, 9])))   # no test set: same graphs
    @test g2 == g && keys(pos2) == (:train, :valid)

    y = repeat(0:5; inner=100)
    folds = new_splits(y, 1:3)
    @test all(f -> map(length, f) == (train=384, valid=96, test=120) && sort(vcat(f...)) == 1:600, folds)
    @test folds[1].test != folds[2].test && folds == new_splits(y, 1:3)

    m(a) = (accuracy=a, balanced_accuracy=a, f1_macro=a, f1_pos=a, confusion=[[1]])
    s = summarise([[m(0.5), m(0.7)], [m(0.7), m(0.9)]])                       # std over the split means 0.6 and 0.8
    @test s.accuracy.mean ≈ 0.7 && s.accuracy.std ≈ std([0.6, 0.8])
    @test summarise([[m(0.5), m(0.7)]]).accuracy.std ≈ std([0.5, 0.7])        # one split: over classifier seeds
end

@testset "last checkpoint" begin
    run = mktempdir(); mkdir(joinpath(run, "models"))
    foreach(f -> touch(joinpath(run, "models", f)), ["best_model.jls", "model_ep=0950.jls", "model_ep=1300.jls", "model_ep=1000.jls"])
    @test resolve_checkpoint(run, "last") == "model_ep=1300" && resolve_checkpoint(run, "best_model") == "best_model"
end
