include("StructuredMNIST/StructuredMnistHSQVAE.jl")
include("StructuredMNIST/StructuredMnistBagVAE.jl")
include("Graph2Tree/GraphEgoBagVAE.jl")   # uses _last from StructuredMnistBagVAE.jl
export StructuredMnistHSQVAE, StructuredMnistBagVAE
export GraphEgoBagVAE, embed   # embed: flattened μ_z, graph embedding for downstream tasks
export encode, is_variational   # encode/decode: latent <-> bag; is_variational: VAE (true) or AE (false)
