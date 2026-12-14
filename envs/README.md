# `envs/` — Locked Python Virtual Environments

BirdNET v2.4 and BirdNET v3.0 rely on incompatible deep-learning runtimes (`tensorflow` vs. `birdnet` ONNX Runtime) and Python package constraints, so they are isolated into two separate, reproducible virtual environments stored on the host at `/home/amir/envs/{bn24,bn3}`.

---

## Environment Summary

| Environment | Host Interpreter Path | Primary Packages | Embedding Dim | Also Used For |
|---|---|---|---|---|
| **`bn24`** | `/home/amir/envs/bn24/bin/python` | `birdnet-analyzer==2.4.0`, `tensorflow==2.21.0`, `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib` | `1,024`-D (`float32`) | Plotting (`matplotlib`), `scikit-learn` classifiers (Linear SVM), Sigmoid experiments |
| **`bn3`** | `/home/amir/envs/bn3/bin/python` | `birdnet==1.5.0`, `onnxruntime`, `numpy`, `scipy`, `pandas` | `1,280`-D (`float32`) | BirdNET v3.0 ONNX zero-shot inference & embedding extraction |

---

## Files in This Folder
- `bn24.in` / `bn24.lock.txt` — Top-level spec and exact `pip freeze` lockfile for **`bn24`**.
- `bn3.in` / `bn3.lock.txt` — Top-level spec and exact `pip freeze` lockfile for **`bn3`**.

> **Important**: Treat `/home/amir/envs/bn24` and `/home/amir/envs/bn3` as **locked** environments for experimental reproducibility. If any package version is intentionally upgraded, immediately refresh the corresponding `*.lock.txt` file.

---

## Recreating an Environment from Lockfiles
```bash
python3.12 -m venv /home/amir/envs/bn24
/home/amir/envs/bn24/bin/pip install -r envs/bn24.lock.txt

python3.12 -m venv /home/amir/envs/bn3
/home/amir/envs/bn3/bin/pip install -r envs/bn3.lock.txt
```
