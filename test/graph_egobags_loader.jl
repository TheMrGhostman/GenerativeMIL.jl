# Run: julia --project test/graph_egobags_loader.jl
# load_graph_egobags / create_dataloaders(dataset = "proteins" / "enzymes"): a small hand-made JSON file, then the real PROTEINS file
# (skipped when data/datasets/graph_egobags/PROTEINS_egobags_maxnodes128.json is missing). CPU only.
using Test, Statistics, Random, JSON3, MLUtils
using GenerativeMIL
using GenerativeMIL: _graph_egobags_path, _egobag_token, _stratified_split, _instance_split

# K = 2 labels; graph b has 2 nodes joined by an edge (labels 1 and 2), odd graphs also an isolated node of label 2
toy_graph(b) = (index=10b, y=b % 2, bags=vcat([[[1, 0, 1], [0, 1, 0]], [[0, 1, 1], [1, 0, 0]]], isodd(b) ? [[[0, 1, 1]]] : []))

@testset "stratified split" begin
    y = rand(MersenneTwister(1), 0:2, 101)
    for seed in 1:3, validation in (true, false), ratio in (0.1, 0.2)
        old = [Int[], Int[], Int[]]                                        # default test_ratio = _instance_split per class
        for c in 0:2
            idx = findall(==(c), y)
            foreach((p, s) -> append!(p, idx[s]), old, _instance_split(length(idx), seed; validation=validation, ratio=ratio))
        end
        @test collect(_stratified_split(y, seed; validation=validation, ratio=ratio)) == sort.(old)
        tr, va, te = _stratified_split(y, seed; validation=validation, ratio=ratio, test_ratio=0)
        @test isempty(te) && sort(vcat(tr, va)) == 1:101
    end
    @test_throws ArgumentError _stratified_split(y, 1; validation=true, ratio=0.2, test_ratio=1)
end

@testset "toy file" begin
    path = joinpath(mktempdir(), "toy.json")
    write(path, JSON3.write((meta=(feature_dim=3,), graphs=[toy_graph(b) for b in 1:40])))
    tr, va, te = load_graph_egobags(; path=path, seed=1)
    @test size(tr[1]) == (4, 2, 3, 26) && size(tr[2]) == (1, 2, 3, 26)     # per class 20 -> 13 / 3 / 4
    @test length(va[3]) == 6 && length(te[3]) == 8
    @test sort(vcat(tr[4], va[4], te[4])) == 10 .* (1:40)                  # disjoint and complete
    @test mean(tr[3]) == mean(va[3]) == mean(te[3]) == 0.5                 # stratified
    for (x, m, y, index) in (tr, va, te), b in eachindex(y)
        @test y[b] == (index[b] ÷ 10) % 2                                  # labels stay with their graphs
        @test x[:, :, 1, b] == [1 0; 0 0; 0 0; 0 1]                        # center label 1, neighbor label 2
        @test x[:, :, 2, b] == [0 0; 1 0; 0 1; 0 0]                        # center label 2, neighbor label 1
        @test x[:, :, 3, b] == (y[b] == 1 ? [0 0; 1 0; 0 0; 0 0] : zeros(4, 2))
        @test vec(m[1, :, 3, b]) == [y[b] == 1, false]
    end
    @test load_graph_egobags(; path=path, seed=1)[3][4] == te[4]           # same seed, same split
    @test load_graph_egobags(; path=path, seed=2)[3][4] != te[4]
    @test length(load_graph_egobags(; path=path, seed=1, validation=false)) == 2
    @test load_graph_egobags(; path=path, seed=1, validation=false)[2][4] == te[4]
    @test_throws ArgumentError load_graph_egobags(; path=path, sample_on_fly=true)
    @test_throws ArgumentError load_graph_egobags(; path=path * "x")
    @test_throws ArgumentError _egobag_token([0.3, 0.7, 1], 2)
end

if isfile(_graph_egobags_path("PROTEINS", 128))
    @testset "create_dataloaders proteins" begin
        cfg = Dict{Symbol,Any}(:dataset => "proteins", :max_nodes => 128, :ratio => 0.2, :seed => 1)
        dls = create_dataloaders(cfg; batch_size=16, x_only=true)
        x, m = first(dls.train)
        @test size(x) == (6, 13, 126, 16) && size(m) == (1, 13, 126, 16)
        @test x isa Array{Float32,4} && m isa AbstractArray{Bool,4}
        @test map(dl -> numobs(dl.data), dls) == (train=684, valid=172, test=214)
        for dl in dls, (x, m) in dl
            @test all(sum(x; dims=1) .== m)                                # one token per valid instance, none in padding
            node = any(m; dims=2)
            @test sum(x[1:3, :, :, :]; dims=(1, 2)) == node                # one center per node ...
            @test sum(x[1:3, 1:1, :, :]; dims=1) == node                   # ... in slot 1
            @test all(diff(Int.(m); dims=2) .<= 0) && all(diff(Int.(node); dims=3) .<= 0)   # packed first
        end
        full = create_dataloaders(cfg; batch_size=16)                      # labels and indices kept
        @test length(first(full.train)) == 4
        @test first(full.valid)[1] == first(dls.valid)[1]
        novalid = create_dataloaders(merge(cfg, Dict(:validation => false)); batch_size=16, x_only=true)
        @test isnothing(novalid.valid) && numobs(novalid.train.data) == 856
    end
else
    @info "PROTEINS file missing, skipping"
end

if isfile(_graph_egobags_path("ENZYMES", 128))
    @testset "create_dataloaders enzymes" begin
        cfg = Dict{Symbol,Any}(:dataset => "enzymes", :max_nodes => 128, :ratio => 0.1, :test_ratio => 0.0, :seed => 1)
        dls = create_dataloaders(cfg; batch_size=32, x_only=true)
        @test isnothing(dls.test) && numobs(dls.train.data) == 540 && numobs(dls.valid.data) == 60 && length(dls.train) == 17
        @test size(first(dls.train)[1]) == (6, 10, 126, 32)
        y = create_dataloaders(cfg; batch_size=32).valid.data[3]
        @test [count(==(c), y) for c in 0:5] == fill(10, 6)
        withtest = create_dataloaders(delete!(copy(cfg), :test_ratio); batch_size=32, x_only=true)
        @test numobs(withtest.test.data) == 120
    end
else
    @info "ENZYMES file missing, skipping"
end
@test_throws ArgumentError create_dataloaders(Dict{Symbol,Any}(:dataset => "mnist", :test_ratio => 0.0))
