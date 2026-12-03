using Revise
using Random
using Serialization
using YAML
using Flux
using MLUtils
using Zygote
using GenerativeMIL

using CairoMakie

pth = joinpath(@__DIR__)
include(joinpath(pth, "functions.jl"))



o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/predictions_ep=1000.jls")


o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/mnist/poolmodel/cd_c001_predictions_ep=030.jls")
o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/mnist/poolmodel/cd_c003_predictions_ep=150.jls")


o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/mnist/poolmodel/mmd_c001_predictions_ep=030.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/mnist/poolmodel/sh_c001_predictions_ep=0030.jls")
o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/mnist/poolmodel/sh_c003_predictions_ep=150.jls")
o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/mnist/poolmodel/sh_c001_predictions_ep=0140.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/mnist/setvae/mnist-sh-c003-predictions_ep=210.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/mnist/poolmodel/dcd_c001_predictions_ep=0080.jls")
o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/mnist/poolmodel/dcd_c001_predictions_ep=0850.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/mnist/poolmodel/dcd_c103_predictions_ep=0440.jls")

plot_mnist_samples(o.x[1:2,:,:], o.xhat[1:2,:,:], 4)
plot_mnist_samples(o.x, o.xhat, 4)


o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/modelnet10-predictions_ep=0940.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/modelnet10-bigmodel-predictions_ep=0580.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/modelnet10-tinymodel-predictions_ep_1000.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/ setvae_debugging/ins/modelnet10-mediummodel-predictions_ep=1000.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/modelnet10_c021_predictions_ep=0100.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/modelnet10_c021_predictions_ep=0600.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/modelnet10-c028-predictions_ep=0520.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/modelnet10-c004-predictions_ep=0970.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/airplane-predictions_ep=0150.jls")
o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/airplane-predictions_ep=0870.jls")
o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/airplane-predictions_ep=0970.jls")


o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/airplane-c005-predictions_ep=0100.jls")
o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/airplane-c001-reconstructions_final.jls")
o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/airplane-c004-reconstructions_final.jls")
o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/airplane-c010-reconstructions_final.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/airplane-c201-reconstructions_final.jls")
o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/airplane-c301v2-reconstructions_final.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/airplane-c301v2-predictions_ep=1070.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/airplane-pm-c003-predictions_ep=1090.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/airplane-c401-predictions_ep=1330.jls")
o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/airplane-c401-predictions_ep=1680.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/airplane-mmd-pm-predictions_ep=0300.jls")


o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/airplane-cd-pm-predictions_ep=0300.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/airplane/ns/airplane-c001-mmd-reconstructions_final.jls")
o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/airplane/ns/airplane-c006-mmd-reconstructions_final.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/core5/setvae/c112-predictions_ep=0710.jls")
o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/core5/setvae/c112-reconstructions_720epochs.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/core5/setvae/c104-reconstructions_final.jls")
o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/core5/setvae/c108-reconstructions_final.jls")

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/core5/setvae/c414-reconstructions_final.jls")
o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/core5/setvae/ec508_reconstructions_final.jls")

#o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/core5/setvae/c414-predictions_ep=0500.jls")


f = plot_pointcloud_samples(o.x, o.xhat, 5)

idxs = rand(1:size(o.x, 3), 10)
#idxs = [3884, 2478, 4735, 1510, 3892, 5010, 558, 1202, 538, 3941]
f = plot_pointcloud_samples(o.x[:,:,idxs], o.xhat[:,:,idxs], 10)
#save("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/outputs/core5-c108-reconstructions_final_part=$(hash(idxs)).png", f)

#save("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/outputs/airplane-c010-reconstructions_final.png", f)

# looking and β scaling 

β_init = 0.0001
sum([18.972324,122.19743,1061.6853,907.07935,2836.942,10351.592,30314.14]) * β_init


sum([32, 16, 8, 4, 2, 1, 1] .* [16, 16, 16, 16, 16, 16, 16])
sum([32, 16, 8, 4, 2, 1, 1])

reverse([18.972324,122.19743,1061.6853,907.07935,2836.942,10351.592,30314.14]) ./ ([32, 16, 8, 4, 2, 1, 1] .* [16, 16, 16, 16, 16, 16, 16])

# 8*32 = 256 -> 0.001
# 1034 * 0.0001 = 0.1034 
sum([32, 16, 8])
sum([32, 16, 8] .* [16, 16, 32])

sum([236.90912,56999.574,14923.981]) * β_init

reverse([236.90912,56999.574,14923.981]) ./ ([32, 16, 8] .* [16, 16, 32])

reverse([18.683374,124.78936,899.3616,896.2291,3269.6782,9767.279,28000.078]) ./ ([32, 16, 8, 4, 2, 1, 1] .* [16, 16, 16, 16, 16, 16, 16])

o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/mnist/ns/nc_c001_predictions_ep=0080.jls")
o = deserialize("/Users/ghosty/AI_Center/GenerativeMIL.jl/dev/setvae_debugging/ins/mnist/ns/ns_c010_predictions_ep=0020.jls")

plot_mnist_samples(o.x, o.xhat, 4)