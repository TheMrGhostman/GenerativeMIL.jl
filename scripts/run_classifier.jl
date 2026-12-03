using DrWatson
using GenerativeMIL
using Flux
using MLDataPattern
using ProgressMeter: Progress, next!
using BSON
using Dates
using GenerativeMIL: transform_batch
using GenerativeMIL.Models: check, loss
using CUDA

BS = 64
CLASSES = 10
EPOCHS = 200
CHECK_EVERY = 50

max_iters = EPOCHS * fld(60000,BS)
# Prepare Data
(x_train, y_train), (x_test, y_test) = GenerativeMIL.load_and_standardize_mnist();
y_train = Flux.onehotbatch(y_train, 0:CLASSES-1)
y_train = Flux.label_smoothing(y_train, 1f0/CLASSES)
dataloader = RandomBatches((x_train, y_train), size=BS, count=max_iters)

# Define model
clf = GenerativeMIL.Models.SetClassifier(
    size(x_train[1], 1), # input_dim
    64, # hidden_dim
    4, # heads::Int, 
    [32, 16, 8], # induced_set_sizes::Array{Int,1}, 
    2, #reduction_depth::Int=1, 
    CLASSES, #classes::Int=10, 
    0.3, # dropout::Int=0, 
    Flux.swish, # activation::Function=Flux.relu
)

# Set optimiser and logging
ps = Flux.params(clf);
losses = []
learning_rate = 1e-3
opt = ADAM(learning_rate)

# Training loop 
progress = Progress(iters)
for (i, (xs, y)) in enumerate(dataloader)

    x, x_mask = transform_batch(xs, true)
    x, x_mask, y = x|>gpu, x_mask|>gpu, y|>gpu
    
    loss_, back = Flux.pullback(ps) do 
        loss(clf, x, y, x_mask, const_module=CUDA) 
    end;
    grad = back(1f0);
    Flux.Optimise.update!(opt, ps, grad);
    #@info "loss = $(loss)"
    push!(losses, loss_)
    next!(progress; showvalues=[(:iters, "$(i)/$(iters)"),(:loss, loss_)])
    # TODO add validation 
    if mod(i, CHECK_EVERY)==0
    end

end

save_model = deepcopy(sv |> cpu)
tagsave(datadir("models/SetClassifier_$(now()).bson"), Dict(:model => save_model, :loss => losses, :lr => learning_rate, :iters => max_iters), safe=true)
