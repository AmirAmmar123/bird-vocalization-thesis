# Bird Vocalization Classification — MSc Thesis

MSc thesis repository (Tel-Hai University & University of Haifa, supervised by Prof. Yizhar Lavner): **automated bird species identification and few-shot acoustic retrieval** comparing **BirdNET v2.4.0 (`1,024`-D)** and **BirdNET v3.0 ONNX (`1,280`-D)** representations across a 107-folder (`50,251`-clip) vocalization corpus.

---

## Repository Structure & Module Guides

```text
bird-vocalization-thesis/
├── envs/                     # Locked pip specs & freeze files for bn24 and bn3 -> see envs/README.md
├── src/                      # Core reusable Python library
│   ├── data/                 # Leak-free recording-grouped DatasetSplitter      -> see src/data/README.md
│   ├── metrics/              # Generic distance/similarity Protocol             -> see src/metrics/README.md
│   ├── models/               # SigmoidCalibrator & EmbeddingLinearSVM           -> see src/models/README.md
│   └── utils/                # Centralized rotating logger & debug isolation    -> see src/utils/README.md
├── scripts/                  # CLI pipelines (inference, embeddings, plots)     -> see scripts/README.md
│   ├── data/                 # Dataset download, manifest & reference sampling
│   ├── inference/            # Zero-shot BirdNET v2.4 & v3.0 inference
│   ├── evaluation/           # Taxonomy-aware v2 vs. v3 evaluation
│   ├── embeddings/           # Embedding extraction, QA, Sigmoid & Linear SVM
│   └── reporting/            # Publication & evaluation plotting suites
├── tests/                    # Unit & integration tests                         -> see tests/README.md
├── working-strategy/         # Research strategy plans, SVM/PR-AUC deep-dives & 96-species summary
├── data/                     # Audio, labels, aliases & extracted embeddings (gitignored)
└── outputs/                  # Per-experiment & per-species results + logs (gitignored)
```

### Detailed Documentation Links
- **Environments (`bn24` & `bn3`)**: [`envs/README.md`](envs/README.md)
- **Leak-Free Splitting (`DatasetSplitter`)**: [`src/data/README.md`](src/data/README.md)
- **Distance & Similarity (`Protocol`)**: [`src/metrics/README.md`](src/metrics/README.md)
- **Calibration & Models (`SigmoidCalibrator`, `EmbeddingLinearSVM`)**: [`src/models/README.md`](src/models/README.md)
- **Global Logging (`setup_logger` / `get_logger`)**: [`src/utils/README.md`](src/utils/README.md)
- **CLI Pipelines & Plotting (`scripts/`)**: [`scripts/README.md`](scripts/README.md)
- **Unit & Integration Tests (`tests/`)**: [`tests/README.md`](tests/README.md)
- **Working Strategy & 96-Species Linear SVM Deep-Dive (PDF / MD / CSV)**:
  - [`working-strategy/baseline-validation/BirdNET_Embeddings_Strategy_Plan.pdf`](working-strategy/baseline-validation/BirdNET_Embeddings_Strategy_Plan.pdf)
  - [`working-strategy/svm-methodology-and-results/Linear_SVM_and_PR_AUC_Deep_Dive_HE.pdf`](working-strategy/svm-methodology-and-results/Linear_SVM_and_PR_AUC_Deep_Dive_HE.pdf)
  - [`working-strategy/svm-methodology-and-results/Linear_SVM_and_PR_AUC_Deep_Dive_HE.md`](working-strategy/svm-methodology-and-results/Linear_SVM_and_PR_AUC_Deep_Dive_HE.md)
  - [`working-strategy/svm-methodology-and-results/svm_vs_sigmoid_96species_comparison.csv`](working-strategy/svm-methodology-and-results/svm_vs_sigmoid_96species_comparison.csv)

---

## Quick Start

### 1. Run the Unit Test Suite
```bash
/home/amir/envs/bn24/bin/python -m unittest discover -s tests -p "test_*.py" -v
```

### 2. Run Few-Shot Embedding Retrieval + Sigmoid Calibration (`v2` vs. `v3`)
```bash
# Run Multi-Query Cosine & Euclidean Sigmoid across populated data/reference_calls/ species
/home/amir/envs/bn24/bin/python scripts/embeddings/run_sigmoid_experiment.py \
  --from-ref-dir --protocols euclidean cosine_similarity --aggregate best

# Render ground-truth evaluation figures into each <species>/plots/ folder
/home/amir/envs/bn24/bin/python scripts/reporting/plot_sigmoid_evaluation.py
```

### 3. Run Supervised Linear SVM on BirdNET Embeddings (`Paper Fig. 6B–C`)
```bash
# Train Linear SVM with recording-grouped Platt calibration on the exact saved 70:30 splits
/home/amir/envs/bn24/bin/python scripts/embeddings/run_svm_experiment.py \
  --from-ref-dir --feature-norms l2 none --tune-c

# Render Paper Fig. 6B (Model confidence violins) & Fig. 6C (SVM vs. Cosine Sigmoid PR curves)
/home/amir/envs/bn24/bin/python scripts/reporting/plot_svm_evaluation.py
```
