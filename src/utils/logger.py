"""Centralized global logger for the Bird Vocalization Thesis repository.

Features:
  - Console handler (INFO by default, or DEBUG via --debug / THESIS_LOG_LEVEL=DEBUG)
  - Rotating master log:  outputs/logs/pipeline.log (DEBUG+, 10 MB x 5)
  - Rotating error log:   outputs/logs/errors.log   (WARNING+, 5 MB x 5)
  - Optional per-run log: e.g., outputs/.../run.log (DEBUG+)
  - Global sys.excepthook + threading.excepthook so unhandled crashes are logged as CRITICAL
  - Silences noisy third-party libraries (matplotlib, urllib3, googleapiclient, httplib2, etc.)
"""
import logging
import os
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUTPUTS_DIR = REPO_ROOT / "outputs"
DEBUG_OUTPUTS_DIR = DEFAULT_OUTPUTS_DIR / "debug"
DEFAULT_LOG_DIR = DEFAULT_OUTPUTS_DIR / "logs"
DEBUG_LOG_DIR = DEBUG_OUTPUTS_DIR / "logs"

CONSOLE_FMT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
FILE_FMT = "%(asctime)s | %(levelname)-8s | %(name)s | %(funcName)s:%(lineno)d | %(message)s"
DATE_FMT = "%Y-%m-%d %H:%M:%S"

NOISY_LOGGERS = (
    "matplotlib",
    "PIL",
    "urllib3",
    "httplib2",
    "googleapiclient",
    "google.auth",
    "google_auth_httplib2",
    "absl",
    "tensorflow",
    "onnxruntime",
)

_HOOKS_INSTALLED = False


def is_debug_mode(cli_debug: bool = False) -> bool:
    """Detect active debug mode via CLI `--debug`, `THESIS_DEBUG=1`, or attached debugger (`debugpy`/`pdb`)."""
    if cli_debug:
        return True
    if os.environ.get("THESIS_DEBUG", "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    if sys.gettrace() is not None:
        return True
    if hasattr(sys, "monitoring"):
        try:
            if sys.monitoring.get_tool(sys.monitoring.DEBUGGER_ID) is not None:
                return True
        except Exception:
            pass
    if "debugpy" in sys.modules or "pydevd" in sys.modules:
        return True
    return False


def resolve_output_dir(
    default_subpath: str | os.PathLike = "",
    cli_out_dir: str | os.PathLike | None = None,
    *,
    debug: bool = False,
) -> Path:
    """Resolve output directory, routing automatically to `outputs/debug/<subpath>` in debug mode."""
    if cli_out_dir is not None:
        return Path(cli_out_dir)
    base = DEBUG_OUTPUTS_DIR if is_debug_mode(debug) else DEFAULT_OUTPUTS_DIR
    return base / default_subpath if str(default_subpath) else base


def _resolve_console_level(debug: bool) -> int:
    if is_debug_mode(debug):
        return logging.DEBUG
    env_lvl = os.environ.get("THESIS_LOG_LEVEL", "INFO").strip().upper()
    return getattr(logging, env_lvl, logging.INFO)


def _install_exception_hooks(logger: logging.Logger) -> None:
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return

    orig_excepthook = sys.excepthook

    def handle_exception(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            logger.warning("Interrupted by user (KeyboardInterrupt).")
            orig_excepthook(exc_type, exc_value, exc_tb)
            return
        logger.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_tb))
        orig_excepthook(exc_type, exc_value, exc_tb)

    def handle_thread_exception(args):
        if issubclass(args.exc_type, KeyboardInterrupt):
            return
        logger.critical(
            "Uncaught exception in thread %s",
            getattr(args.thread, "name", "unknown"),
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = handle_exception
    threading.excepthook = handle_thread_exception
    _HOOKS_INSTALLED = True


def setup_logger(
    name: str,
    *,
    run_log_file: str | os.PathLike | None = None,
    debug: bool = False,
    log_dir: str | os.PathLike | None = None,
    capture_exceptions: bool = True,
) -> logging.Logger:
    """Configure and return a named logger wired to console + global rotating logs."""
    effective_debug = is_debug_mode(debug)
    if log_dir is not None:
        target_log_dir = Path(log_dir)
    else:
        target_log_dir = DEBUG_LOG_DIR if effective_debug else DEFAULT_LOG_DIR
    target_log_dir.mkdir(parents=True, exist_ok=True)

    for noisy in NOISY_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    # Clear existing handlers if setup_logger is called again (avoids duplicate lines)
    if logger.handlers:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass

    console_fmt = logging.Formatter(CONSOLE_FMT, datefmt=DATE_FMT)
    file_fmt = logging.Formatter(FILE_FMT, datefmt=DATE_FMT)

    # 1. Console handler
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(_resolve_console_level(effective_debug))
    sh.setFormatter(console_fmt)
    logger.addHandler(sh)

    # 2. Global rotating master log (DEBUG+)
    master_handler = RotatingFileHandler(
        target_log_dir / "pipeline.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    master_handler.setLevel(logging.DEBUG)
    master_handler.setFormatter(file_fmt)
    logger.addHandler(master_handler)

    # 3. Global rotating error log (WARNING+)
    err_handler = RotatingFileHandler(
        target_log_dir / "errors.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    err_handler.setLevel(logging.WARNING)
    err_handler.setFormatter(file_fmt)
    logger.addHandler(err_handler)

    # 4. Optional per-run log file (DEBUG+)
    if run_log_file:
        run_path = Path(run_log_file)
        run_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(run_path, mode="a", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(file_fmt)
        logger.addHandler(fh)

    if capture_exceptions:
        _install_exception_hooks(logger)

    logger.debug(
        "Logger initialized | debug_mode=%s | log_dir=%s | pid=%d | python=%s | argv=%s",
        effective_debug,
        target_log_dir,
        os.getpid(),
        sys.executable,
        sys.argv,
    )
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return an already-configured logger (or initialize with defaults if not yet set up)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        return setup_logger(name)
    return logger
