# Personalized Spatial Trajectory Compression & Reconstruction Kit

An integrated trajectory compression and reconstruction suite using personalized density-based clustering and elastic medoid pulling route refinement. It compresses raw trajectory sequences (`uid`, `d`, `t`, `x`, `y`) into highly compressed stay episodes while maintaining full timeline reconstructive capabilities without floating-point coordinates.

---

## Directory Structure

```text
mobility_llm/
├── module/
│   ├── clustering.py        # Personalized local hubs extraction algorithms
│   ├── reconstruction.py    # Refined medoid routes calculations
│   └── integration.py       # Unified MobilityCompressionKit class
├── test_notebooks/
│   ├── test.ipynb           # Demonstration notebook with visualization plots
│   └── semantic_compression_experiments.ipynb # Experimental notebook
├── build_data.py            # CLI script to fit model and compress raw data
├── data_paths.txt           # Config file specifying data path and parameters
├── data/
│   └── cityD-dataset_filtered.parquet # Raw trajectory sample dataset
├── README.md                # Documentation and setup instructions
```

---

## Setup & CLI Usage

### Build and Compress Trajectories via CLI

You can run the build script `build_data.py` to automate fitting and compression.

#### Option A: Using `data_paths.txt` (Default)
Modify `data_paths.txt` to specify your raw data path and hyperparameters:
```yaml
data: ./data/cityD-dataset_filtered.parquet
params:
  cluster_eps: 2.0
  cluster_min_samples: 3
  cluster_merge_dist: 4.0
  cluster_max_radius: 5.0
  snapping_radius: 5.0
  grid_size: 5.0
```
Then run:
```bash
python build_data.py
```

#### Option B: Overriding via CLI Argument
You can directly pass the raw dataset path as a command-line argument:
```bash
python build_data.py ./data/cityD-dataset_filtered.parquet
```

Upon successful execution, the script will output two files in the project root:
- `mobility_kit.pkl`: The serialized fitted model with all cached centroids and routes.
- `compressed_stays.parquet`: The compressed stay records.

---

## Python API Usage

Below is a complete example showing how to import, fit, compress, serialize, and reconstruct trajectories in Python:

```python
import pandas as pd
from module.integration import MobilityCompressionKit

# 1. Load raw trajectory data
df = pd.read_parquet('./data/cityD-dataset_filtered.parquet')

# 2. Initialize the compression kit
kit = MobilityCompressionKit(
    cluster_eps=2.0,
    cluster_min_samples=3,
    cluster_merge_dist=4.0,
    cluster_max_radius=5.0,
    snapping_radius=5.0,
    grid_size=5.0
)

# 3. Fit the spatial trajectory model
kit.fit(df)

# 4. Compress raw trajectories to stay segments (all coordinates are rounded to integers)
compressed_df = kit.compress(df)
print("Compressed stays columns:")
print(compressed_df.columns)
# Output columns: ['uid', 'd_start', 'd_end', 't_start', 't_end', 'centroid_id', 'center_x', 'center_y']

# 5. Export model parameters
kit.export_model('my_model.pkl')

# 6. Load model and reconstruct full trajectories
loaded_kit = MobilityCompressionKit.load_model('my_model.pkl')
reconstructed_df = loaded_kit.reconstruct(compressed_df)
print("Reconstructed trajectory columns:")
print(reconstructed_df.columns)
# Output columns: ['uid', 'd', 't', 'x', 'y'] (all coordinates x, y are int32/int64)
```

---

## Demonstration Notebooks

All development notebooks have been moved to `test_notebooks/`.
- Open and run [test_notebooks/test.ipynb](file:///c:/Users/ss348/Desktop/mobility_llm/test_notebooks/test.ipynb) to inspect compression rates, save models, and visualize reconstructed vs. actual trajectory waveforms over 74 days.
