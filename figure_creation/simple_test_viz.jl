using Serialization, CarioMakie


pth = "/Users/ghosty/AI_Center/GenerativeMIL.jl/data/GenResults(Copies)/mnist/poolmodel/mmd_predictions_ep=170.jls"
pm_mmd = deserialize(pth);
plot_mnist_samples(pm_mmd.x[1:2, :, :], pm_mmd.xhat[1:2,:,:], 3)


pth = "/Users/ghosty/AI_Center/GenerativeMIL.jl/data/GenResults(Copies)/mnist/poolmodel/predictions_ep=500.jls"
pm_mmd = deserialize(pth);
plot_mnist_samples(pm_mmd.x[1:2, :, :], pm_mmd.xhat[1:2,:,:], 3)





