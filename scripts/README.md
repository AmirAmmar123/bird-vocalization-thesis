# `scripts/` — Pipeline Entry-Point Scripts

Executable CLI scripts organized by stage of the bioacoustic thesis pipeline. Every script uses `src.utils.logger` and writes outputs to `data/` or `outputs/` (gitignored).

---

## Directory Map

| Subfolder | Script | Environment | Purpose |
|---|---|---|---|
| `scripts/data/` | `google_drive_extractor.py` | `bn24` / `bn3` | Exports per-species Google Drive audio file manifests (`File Name`, `File ID`, `MIME Type`). |
| `scripts/data/` | `sample_reference_calls.py` | `bn3` (Drive) / `bn24` (`--dry-run`) | Selects & downloads `3` (`<300` clips) or `5` (`>=300` clips) cleanest Zero-Shot calls from distinct `XC` recordings into `data/reference_calls/<species>/`. |
| `scripts/inference/` | `run_birdnet_both.py` | Orchestrates `bn24` + `bn3` | Runs zero-shot species classification across both **BirdNET v2.4** and **BirdNET v3.0 ONNX** with resume support. |
| `scripts/evaluation/` | `compare_v2_v3.py` | `bn24` / `bn3` | Computes per-species and overall zero-shot accuracy/recall comparisons (`species_aliases.csv` taxonomy-aware). |
| `scripts/embeddings/` | `extract_embeddings_both.py` | Orchestrates `bn24` + `bn3` | Extracts `1,024`-D (`v2`) and `1,280`-D (`v3`) embeddings + MD5 metadata per species (`extract_v2_batch.py` is its internal `bn24` worker). |
| `scripts/embeddings/` | `verify_embeddings.py` | `bn24` / `bn3` | Audits 100% of extracted `.npz` and `metadata.csv` files (`NaN`/`Inf`, zero vectors, shapes, MD5 parity across `v2` & `v3`). |
| `scripts/embeddings/` | `run_sigmoid_experiment.py` | `bn24` / `bn3` | Runs single- or $N$-query distance/similarity retrieval + 1-D Sigmoid threshold calibration (`70/30` split) into `outputs/embeddings_baseline/sigmoid_<protocol>/<species>/`. |
| `scripts/embeddings/` | `run_svm_experiment.py` | `bn24` (`scikit-learn`) | Trains & evaluates **Linear SVM** (`1,024`-D `v2` & `1,280`-D `v3`) with recording-grouped Platt calibration on the exact saved `70:30` splits (**Allen-Ankins et al., 2025, Case Study 3, Fig. 6B–C**). |
| `scripts/reporting/` | `plot_v2_v3_accuracies.py` | `bn24` (`matplotlib`) | Generates zero-shot v2 vs. v3 per-species accuracy bar charts and summary boxplots. |
| `scripts/reporting/` | `plot_sigmoid_evaluation.py` | `bn24` (`matplotlib`) | Renders per-species ground-truth evaluation figures (`TP/FP/FN/TN` histograms, Paper Fig. 2B Sigmoid fit, Paper Fig. 6C PR curves + sweeps, Paper Fig. 6A violins + top confounders). |
| `scripts/reporting/` | `plot_svm_evaluation.py` | `bn24` (`matplotlib`) | Renders Linear SVM evaluation figures (**Paper Fig. 6B** `Model confidence` violins, **Paper Fig. 6C** head-to-head SVM vs. Cosine Sigmoid PR curves, margin/Platt plots, and top confounders). |

---

## Common CLI Workflows

### 1. Verify Extracted Embeddings (`50,251` Clips, `107` Folders)
```bash
/home/amir/envs/bn24/bin/python scripts/embeddings/verify_embeddings.py
```

### 2. Run Sigmoid Embedding Experiment (Euclidean vs. Cosine Similarity)
Outputs are automatically isolated per test (`sigmoid_euclidean/`, `sigmoid_cosine_similarity/`) and per species (`<test_dir>/<species>/`):
```bash
# Default targets (N=1 reference clip), Euclidean or Cosine Similarity:
/home/amir/envs/bn24/bin/python scripts/embeddings/run_sigmoid_experiment.py --protocols euclidean
/home/amir/envs/bn24/bin/python scripts/embeddings/run_sigmoid_experiment.py --protocols cosine_similarity

# Auto-discover every species folder containing .wav files in data/reference_calls/<species>/:
/home/amir/envs/bn24/bin/python scripts/embeddings/run_sigmoid_experiment.py \
  --from-ref-dir \
  --protocols euclidean cosine_similarity \
  --aggregate best

# Or run only specific species folder(s) inside data/reference_calls/:
/home/amir/envs/bn24/bin/python scripts/embeddings/run_sigmoid_experiment.py \
  --from-ref-dir \
  --species eurasian_wren_troglodytes_troglodytes \
  --protocols cosine_similarity \
  --aggregate best

# Or pass explicit semicolon-separated reference clips manually:
/home/amir/envs/bn24/bin/python scripts/embeddings/run_sigmoid_experiment.py \
  --protocols cosine_similarity \
  --aggregate best \
  --target-spec "white_throated_kingfisher_halcyon_smyrnensis=ref1.wav;ref2.wav"
```

### 3. Generate Per-Species Sigmoid Evaluation Plots
```bash
# Plot all sigmoid_* experiment folders:
/home/amir/envs/bn24/bin/python scripts/reporting/plot_sigmoid_evaluation.py

# Or plot one specific experiment / species:
/home/amir/envs/bn24/bin/python scripts/reporting/plot_sigmoid_evaluation.py \
  --sig-dir outputs/embeddings_baseline/sigmoid_cosine_similarity \
  --species white_throated_kingfisher_halcyon_smyrnensis
```

### 4. Run Linear SVM Embedding Experiment & Paper Fig. 6B–C Plots
Reuses the exact saved `70:30` split CSVs (`outputs/embeddings_baseline/splits/<species>/`) for a 100% controlled comparison against Sigmoid:
```bash
# Run Linear SVM (L2-normalized and/or raw embeddings, optional inner-CV --tune-c):
/home/amir/envs/bn24/bin/python scripts/embeddings/run_svm_experiment.py \
  --from-ref-dir \
  --feature-norms l2 none \
  --tune-c

# Render Paper Fig. 6B (Model confidence violins) & Fig. 6C (SVM vs. Cosine Sigmoid PR overlay):
/home/amir/envs/bn24/bin/python scripts/reporting/plot_svm_evaluation.py
```
