# structure of the data processing module
# this module will contain functions to process the data, such as building point clouds from images,
# and also functions to load and save the datasets, and to split the datasets into train and test sets


_mnist_balanced_path() = datadir("datasets/mnist_pc/mnist_4x_point_clouds_3x900_matrix.jls")
_mnist_natural_path() = datadir("datasets/mnist_pc/mnist_4x_point_clouds_all_vec.jls")
_modelnet10_flux3d_path(npoints) = datadir("datasets/modelnet10_flux3d/modelnet10_$(npoints).h5")
_modelnet10_path(balanced=false) = datadir("datasets/modelnet10/modelnet10_selected_" * (balanced ? "balanced" : "unbalanced") * "_8196.jls")
_shapenet_class_15K_path(classname::AbstractString) = datadir("datasets/shapenetcore/$(classname)_15K.jls")
_graph_egobags_path(name::AbstractString, max_nodes::Int) = datadir("datasets/graph_egobags/$(name)_egobags_maxnodes$(max_nodes).json")


#include("grayscale2pointcloud.jl")
#export build_point_cloud_from_grayscale_image

include("data_utils.jl")
export normalize_point_cloud, on_fly_collate_fn, bag_collate_fn
export sample_fixed_n_from_matrix, sample_fixed_n_unsqueeze, sample_fixed_n, _stack_point_clouds

# one file per dataset family; load_datasets.jl holds the dispatcher (load_dataset) and create_dataloaders
include("datasets/mnist.jl")         # load_mnist (+ _instance_split, shared with mnist_clock)
include("datasets/mnist_clock.jl")   # load_mnist_clock, load_mnist_clock_unbalanced
include("datasets/bag_digits.jl")    # load_bag_digits
include("datasets/shapenet.jl")      # load_shapenet_class, load_shapenet_multiple_classes
include("datasets/modelnet.jl")      # load_modelnet10, load_modelnet10_flux3d
include("datasets/topic_bags.jl")    # topic_bags dataset: load_topic_bags + exact likelihood
include("datasets/graph_egobags.jl") # load_graph_egobags (TUDataset graphs as bags of ego-bags: proteins, enzymes)
include("load_datasets.jl")
export load_modelnet10, load_mnist, load_mnist_clock, load_mnist_clock_unbalanced, load_shapenet_class, load_shapenet_multiple_classes, create_dataloaders
export sample_one_bag
export load_graph_egobags


export load_topic_bags, sample_one_topic_bag, topic_bags_logpdf, topic_bags_posterior, topic_bags_counts, TOPIC_BAGS_TOPICS, TOPIC_BAGS_NAMES