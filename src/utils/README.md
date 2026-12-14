# `src.utils` — Global Rotating Logger

Provides a unified, zero-boilerplate logging configuration (`logger.py`) across all `src/` modules and `scripts/` entry points so no pipeline run ever fails silently.

---

## Features
1. **Clean Console Output (`INFO` by default)**: Prints timestamped progress (`YYYY-MM-DD HH:MM:SS | LEVEL | name | message`). Switch to `DEBUG` via `--debug` or `THESIS_LOG_LEVEL=DEBUG`.
2. **Rotating Master Log (`outputs/logs/pipeline.log`)**: Captures `DEBUG+` events across all runs with `funcName:lineno` context (`10 MB` $\times$ `5` rotated backups).
3. **Rotating Error Log (`outputs/logs/errors.log`)**: Isolates `WARNING+` and `CRITICAL` events (`5 MB` $\times$ `5` backups) for rapid debugging.
4. **Optional Per-Experiment Run Log (`run_log_file=...`)**: Writes a dedicated `run.log` inside a specific experiment folder (e.g., `outputs/embeddings_baseline/sigmoid_cosine_similarity/run.log`).
5. **Uncaught Exception Hooks**: Installs `sys.excepthook` and `threading.excepthook` so unhandled tracebacks are persisted to `errors.log` and `pipeline.log`.
6. **Third-Party Noise Suppression**: Silences verbose `DEBUG`/`INFO` chatter from `matplotlib`, `tensorflow`, `onnxruntime`, `urllib3`, and `googleapiclient`.
7. **Automatic Debug Output Sandbox (`outputs/debug/`)**: `is_debug_mode()` and `resolve_output_dir()` automatically detect `--debug`, `THESIS_DEBUG=1`, or an attached IDE debugger (`debugpy` / `pdb`) and route both logs (`outputs/debug/logs/`) and experiment outputs (`outputs/debug/<experiment>/`) away from production research results.

---

## Usage

### Inside Entry-Point Scripts (`scripts/...`)
```python
from src.utils.logger import is_debug_mode, resolve_output_dir, setup_logger

debug_active = is_debug_mode(args.debug)
out_dir = resolve_output_dir("embeddings_baseline", args.out_dir, debug=debug_active)
logger = setup_logger(
    "my_experiment",
    run_log_file=out_dir / "run.log",
    debug=debug_active,
)
logger.info("Starting run with %d files -> %s", n_files, out_dir)
```

### Inside Library Modules (`src/...`)
```python
from src.utils.logger import get_logger

logger = get_logger("my_module")
logger.debug("Computed shape=%s", arr.shape)
```
