# `src.data` — Leak-Free `DatasetSplitter`

`DatasetSplitter` creates deterministic, recording-grouped dataset splits once on file metadata and materializes aligned `(X, y, meta)` arrays for **BirdNET v2 (`1,024`-D)** and **BirdNET v3 (`1,280`-D)** (plus optional PyTorch `DataLoader`s).

---

## Key Guarantees
1. **Identical audio across v2 & v3**: Splits on `(species, file)` metadata first, then joins onto `v2/` and `v3/` regardless of internal row order.
2. **Zero recording leakage**: Groups by `recording_id` (e.g., Xeno-canto ID `XC845718`) inside every folder using size-balanced bin packing, and verifies zero `(species, recording_id)` overlap across `query`, `train`, `val`, and `test`.
3. **Reference-call holdout**: Passing `reference_files=[...]` extracts the reference embedding(s) into `data.query_X` and excludes all other slices from that same `recording_id` from `train`/`val`/`test`.
4. **Automatic negative deduplication**: In binary mode, removes from `Class 0` any clip sharing an MD5 hash with `Class 1` (e.g. `winter_wren` vs. `eurasian_wren`) or any folder sharing the same scientific name (`species_aliases.csv`).

---

## Usage Examples

### 1. Paper-Exact Binary `70% Train / 30% Test` + Reference Call
```python
from src.data import DatasetSplitter

splitter = DatasetSplitter("data/birdnet-embeddings")

split_df = splitter.make_binary_split(
    target_species="white_throated_kingfisher_halcyon_smyrnensis",
    reference_files=["XC845718 - White-throated Kingfisher - Halcyon smyrnensis fokiensis_80.wav"],
    train_ratio=0.70,
    val_ratio=0.0,     # 0.0 -> 70% train / 30% test (or set 0.15 for 70/15/15)
    seed=42,
)

v2 = splitter.load_arrays(split_df, version="v2")
v3 = splitter.load_arrays(split_df, version="v3")

# v3.query_X -> (1, 1280) float32
# v3.train.X, v3.train.y -> (N_train, 1280), (N_train,)
# v3.test.X,  v3.test.y  -> (N_test,  1280), (N_test,)
```

### 2. 3-Way Multi-Class Split (`70% / 15% / 15%`) + PyTorch `DataLoader`s
```python
split_mc = splitter.make_multiclass_split(train_ratio=0.70, val_ratio=0.15, seed=42)
data_v3 = splitter.load_arrays(split_mc, version="v3")

# Lazy PyTorch bridge (only imports torch when called)
train_loader, val_loader, test_loader = data_v3.to_dataloaders(batch_size=64)
```

### 3. Stratified Recording-Grouped K-Fold
```python
for fold_idx, fold_df in enumerate(splitter.make_binary_kfold(
    target_species="white_throated_kingfisher_halcyon_smyrnensis",
    n_splits=5,
    seed=42,
)):
    fold_v3 = splitter.load_arrays(fold_df, version="v3")
```

---

## Running Unit Tests
```bash
/home/amir/envs/bn3/bin/python tests/test_splitter.py
```
