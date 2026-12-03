import kagglehub

# Download latest version
path = kagglehub.dataset_download("hajareddagni/shapenetcorev2", output_dir= "/Users/ghosty/AI_Center/GenerativeMIL.jl/data/datasets/shapenetcorev2")

print("Path to dataset files:", path)