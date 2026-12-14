"""Leak-free, version-aligned dataset splitter for BirdNET embeddings (NumPy + optional PyTorch).

Splits on canonical file/recording metadata ONCE so BirdNET v2 (1024-D) and v3 (1280-D)
receive the exact same audio clips in query / train / val / test, with:
  - Per-species size-balanced recording_id grouping (zero recording/microphone leakage)
  - Reference-call (query) extraction + automatic holdout of same-recording slices
  - Automatic MD5 & same-species alias deduplication in binary Class 0 negatives
  - Holdout (2-way 70/30 or 3-way 70/15/15) and Stratified Group K-Fold modes
  - Lazy PyTorch TensorDataset / DataLoader adapter (.to_dataloaders()) for neural models
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Literal, Sequence
import hashlib
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.utils.logger import get_logger

logger = get_logger("splitter")

DEFAULT_EMB_DIR = REPO_ROOT / "data" / "birdnet-embeddings"
DEFAULT_ALIASES_CSV = REPO_ROOT / "data" / "species_aliases.csv"
EXPECTED_DIM = {"v2": 1024, "v3": 1280}


def _norm_sci(s: str) -> str:
    return str(s).lower().replace("_", " ").strip()


def _default_sci_name(folder: str) -> tuple[str, ...]:
    return (" ".join(folder.lower().strip().split("_")[-2:]),)


def _load_species_targets(aliases_csv: Path | None) -> dict[str, set[str]]:
    """Map folder -> set of normalized scientific names (across v2/v3 aliases) to spot same-species folders."""
    out: dict[str, set[str]] = {}
    if aliases_csv and aliases_csv.exists():
        df = pd.read_csv(aliases_csv)
        if "v2_name" in df.columns and "v3_name" in df.columns:
            for f, v2, v3 in zip(df["folder"], df["v2_name"], df["v3_name"]):
                parts = [p for col in (v2, v3) for p in str(col).split("|") if _norm_sci(p)]
                out[str(f).strip()] = {_norm_sci(p) for p in parts}
        elif "scientific_name" in df.columns:
            for f, sn in zip(df["folder"], df["scientific_name"]):
                out[str(f).strip()] = {_norm_sci(p) for p in str(sn).split("|") if _norm_sci(p)}
    return out


def _stable_species_seed(base_seed: int, species: str) -> int:
    digest = hashlib.blake2b(f"{base_seed}:{species}".encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little")


@dataclass
class SplitPart:
    """One partition (train, val, or test) holding aligned embeddings X, labels y, and metadata."""
    X: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame

    def __len__(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_positives(self) -> int:
        return int((self.y == 1).sum())

    @property
    def n_negatives(self) -> int:
        return int((self.y == 0).sum())

    @property
    def n_recordings(self) -> int:
        return int(self.meta["recording_id"].nunique()) if len(self.meta) else 0

    def to_torch_dataset(self):
        """Lazily wrap (X, y) into a PyTorch TensorDataset (requires torch only when called)."""
        import torch
        from torch.utils.data import TensorDataset
        return TensorDataset(torch.from_numpy(self.X), torch.from_numpy(self.y))


@dataclass
class SplitData:
    """Materialized embeddings & labels for a specific BirdNET version ('v2' or 'v3')."""
    version: str
    query_X: np.ndarray
    query_meta: pd.DataFrame
    train: SplitPart
    val: SplitPart
    test: SplitPart
    class_to_idx: dict[str, int]

    def summary(self) -> dict[str, dict[str, int]]:
        return {
            "query": {"segments": int(self.query_X.shape[0]), "files": int(self.query_meta["file"].nunique()) if len(self.query_meta) else 0},
            "train": {"segments": len(self.train), "pos": self.train.n_positives, "neg": self.train.n_negatives, "recordings": self.train.n_recordings},
            "val":   {"segments": len(self.val),   "pos": self.val.n_positives,   "neg": self.val.n_negatives,   "recordings": self.val.n_recordings},
            "test":  {"segments": len(self.test),  "pos": self.test.n_positives,  "neg": self.test.n_negatives,  "recordings": self.test.n_recordings},
        }

    def to_dataloaders(
        self,
        batch_size: int = 64,
        *,
        shuffle_train: bool = True,
        num_workers: int = 0,
        **loader_kwargs,
    ):
        """Lazily build PyTorch (train_loader, val_loader_or_None, test_loader)."""
        from torch.utils.data import DataLoader

        train_loader = DataLoader(
            self.train.to_torch_dataset(),
            batch_size=batch_size,
            shuffle=shuffle_train,
            num_workers=num_workers,
            **loader_kwargs,
        )
        val_loader = (
            DataLoader(
                self.val.to_torch_dataset(),
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                **loader_kwargs,
            )
            if len(self.val) > 0
            else None
        )
        test_loader = DataLoader(
            self.test.to_torch_dataset(),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            **loader_kwargs,
        )
        return train_loader, val_loader, test_loader


class DatasetSplitter:
    """Builds leak-free file/recording splits and materializes aligned BirdNET v2/v3 arrays."""

    def __init__(
        self,
        emb_dir: str | os.PathLike = DEFAULT_EMB_DIR,
        *,
        aliases_csv: str | os.PathLike | None = DEFAULT_ALIASES_CSV,
        canonical_version: str = "v2",
    ) -> None:
        self.emb_dir = Path(emb_dir)
        self.aliases_csv = Path(aliases_csv) if aliases_csv else None
        self.canonical_version = canonical_version
        self._alias_targets = _load_species_targets(self.aliases_csv)
        self._file_index = self._build_file_index(canonical_version)
        self._corpus_cache: dict[str, tuple[np.ndarray, pd.DataFrame]] = {}
        logger.info(
            "DatasetSplitter ready | %d folders | %d unique files indexed from %s",
            self._file_index["species"].nunique(),
            len(self._file_index),
            self.emb_dir / canonical_version,
        )

    def _species_sci_set(self, folder: str) -> set[str]:
        return self._alias_targets.get(folder.strip(), set(_default_sci_name(folder)))

    def _build_file_index(self, version: str) -> pd.DataFrame:
        v_dir = self.emb_dir / version
        if not v_dir.exists():
            raise FileNotFoundError(f"Embeddings directory not found: {v_dir}")

        frames = []
        for sp_dir in sorted(p for p in v_dir.iterdir() if p.is_dir()):
            meta_p = sp_dir / "metadata.csv"
            man_p = sp_dir / "_manifest.csv"
            if not meta_p.exists():
                continue
            meta = pd.read_csv(meta_p, usecols=["file", "recording_id"]).drop_duplicates("file")
            if man_p.exists():
                man = pd.read_csv(man_p, usecols=["file", "md5"]).drop_duplicates("file")
                meta = meta.merge(man, on="file", how="left")
            else:
                meta["md5"] = None
            meta.insert(0, "species", sp_dir.name)
            frames.append(meta)

        if not frames:
            raise RuntimeError(f"No species metadata found under {v_dir}")
        return pd.concat(frames, ignore_index=True)

    @property
    def available_species(self) -> list[str]:
        return sorted(self._file_index["species"].unique().tolist())

    @staticmethod
    def _validate_ratios(
        train_ratio: float,
        val_ratio: float,
        test_ratio: float | None,
    ) -> tuple[float, float, float]:
        if test_ratio is None:
            test_ratio = round(1.0 - train_ratio - val_ratio, 10)
        if train_ratio <= 0 or val_ratio < 0 or test_ratio <= 0:
            raise ValueError(
                f"Expected train_ratio > 0, val_ratio >= 0, test_ratio > 0; got "
                f"({train_ratio}, {val_ratio}, {test_ratio})."
            )
        total = train_ratio + val_ratio + test_ratio
        if not np.isclose(total, 1.0, atol=1e-5):
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}.")
        return float(train_ratio), float(val_ratio), float(test_ratio)

    @staticmethod
    def _assign_groups_holdout(
        df_sp: pd.DataFrame,
        group_col: str,
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
        seed: int,
    ) -> pd.Series:
        """Assign groups inside one species to 'train' / 'val' / 'test' matching clip-count ratios."""
        rng = np.random.default_rng(seed)
        grp_sizes = df_sp.groupby(group_col, sort=False).size()
        groups = grp_sizes.index.to_numpy().copy()
        sizes = grp_sizes.to_numpy().copy()

        # Shuffle first for random tie-breaking, then stable-sort largest groups first
        perm = rng.permutation(len(groups))
        groups, sizes = groups[perm], sizes[perm]
        order = np.argsort(-sizes, kind="mergesort")
        groups, sizes = groups[order], sizes[order]

        active_splits = [("train", train_ratio)]
        if val_ratio > 0:
            active_splits.append(("val", val_ratio))
        active_splits.append(("test", test_ratio))

        n_total = int(sizes.sum())
        targets = {name: ratio * n_total for name, ratio in active_splits}
        counts = {name: 0 for name, _ in active_splits}
        n_groups_assigned = {name: 0 for name, _ in active_splits}
        group_to_split: dict[object, str] = {}

        # Ensure every active split gets at least 1 group when enough groups exist (smallest splits seeded from tail if needed)
        for idx, (g, sz) in enumerate(zip(groups, sizes)):
            remaining_groups = len(groups) - idx
            empty_splits = [name for name, _ in active_splits if n_groups_assigned[name] == 0]
            if len(empty_splits) >= remaining_groups and empty_splits:
                chosen = empty_splits[-1]
            else:
                # Greedy deficit: pick split furthest below its target clip count (normalized by target)
                chosen = max(
                    active_splits,
                    key=lambda item: (targets[item[0]] - counts[item[0]]) / max(targets[item[0]], 1.0),
                )[0]
            group_to_split[g] = chosen
            counts[chosen] += int(sz)
            n_groups_assigned[chosen] += 1

        return df_sp[group_col].map(group_to_split)

    @staticmethod
    def _assign_groups_kfold(
        df_sp: pd.DataFrame,
        group_col: str,
        n_splits: int,
        seed: int,
    ) -> pd.Series:
        """Assign groups inside one species to balanced folds 0 .. n_splits-1."""
        rng = np.random.default_rng(seed)
        grp_sizes = df_sp.groupby(group_col, sort=False).size()
        groups = grp_sizes.index.to_numpy().copy()
        sizes = grp_sizes.to_numpy().copy()

        perm = rng.permutation(len(groups))
        groups, sizes = groups[perm], sizes[perm]
        order = np.argsort(-sizes, kind="mergesort")
        groups, sizes = groups[order], sizes[order]

        fold_counts = np.zeros(n_splits, dtype=np.int64)
        group_to_fold: dict[object, int] = {}
        for g, sz in zip(groups, sizes):
            f = int(np.argmin(fold_counts))
            group_to_fold[g] = f
            fold_counts[f] += int(sz)
        return df_sp[group_col].map(group_to_fold)

    def _filter_pool(
        self,
        include_species: Sequence[str] | None,
        exclude_species: Sequence[str] | None,
    ) -> pd.DataFrame:
        df = self._file_index.copy()
        if include_species is not None:
            inc = set(include_species)
            df = df[df["species"].isin(inc)]
        if exclude_species is not None:
            exc = set(exclude_species)
            df = df[~df["species"].isin(exc)]
        return df.reset_index(drop=True)

    def make_binary_split(
        self,
        target_species: str,
        *,
        reference_files: Sequence[str] | None = None,
        train_ratio: float = 0.70,
        val_ratio: float = 0.0,
        test_ratio: float | None = None,
        group_by: Literal["recording_id", "file"] = "recording_id",
        deduplicate_negatives: bool = True,
        include_species: Sequence[str] | None = None,
        exclude_species: Sequence[str] | None = None,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Build a leak-free binary split table (`label=1` for `target_species`, `0` for others)."""
        tr, vr, te = self._validate_ratios(train_ratio, val_ratio, test_ratio)
        df = self._filter_pool(include_species, exclude_species)
        if target_species not in set(df["species"]):
            raise ValueError(f"target_species {target_species!r} not found in filtered species pool.")

        df["label"] = (df["species"] == target_species).astype(np.int64)
        df["split"] = "unassigned"
        df["query_order"] = -1

        # 1. Handle reference (query) files + hold out same-recording slices
        if reference_files:
            ref_basenames = [os.path.basename(f) for f in reference_files]
            target_files = set(df.loc[df["label"] == 1, "file"])
            missing_refs = [f for f in ref_basenames if f not in target_files]
            if missing_refs:
                raise ValueError(
                    f"Reference file(s) not found in target_species {target_species!r}: {missing_refs}"
                )

            ref_mask = (df["label"] == 1) & df["file"].isin(set(ref_basenames))
            df.loc[ref_mask, "split"] = "query"
            order_map = {fn: idx for idx, fn in enumerate(ref_basenames)}
            df.loc[ref_mask, "query_order"] = df.loc[ref_mask, "file"].map(order_map)

            if group_by == "recording_id":
                ref_recs = set(df.loc[ref_mask, "recording_id"])
                same_rec_mask = (df["label"] == 1) & (~ref_mask) & df["recording_id"].isin(ref_recs)
                n_held = int(same_rec_mask.sum())
                if n_held:
                    df.loc[same_rec_mask, "split"] = "excluded_query_recording"
                    logger.info(
                        "Held out %d additional slice(s) sharing recording_id %s with reference call(s).",
                        n_held, sorted(ref_recs),
                    )

        # 2. Deduplicate negatives (exclude same-scientific-name folders + MD5 duplicates of Class 1)
        if deduplicate_negatives:
            target_sci = self._species_sci_set(target_species)
            same_sci_folders = {
                sp for sp in df.loc[df["label"] == 0, "species"].unique()
                if bool(self._species_sci_set(sp) & target_sci)
            }
            target_md5s = set(df.loc[df["label"] == 1, "md5"].dropna())
            dup_mask = (df["label"] == 0) & (
                df["species"].isin(same_sci_folders) | df["md5"].isin(target_md5s)
            )
            n_dup = int(dup_mask.sum())
            if n_dup:
                dup_folders = sorted(df.loc[dup_mask, "species"].unique().tolist())
                df.loc[dup_mask, "split"] = "excluded_duplicate"
                logger.info(
                    "Excluded %d duplicate/same-species negative file(s) from folders: %s",
                    n_dup, dup_folders,
                )

        # 3. Stratified group assignment inside each folder
        active_mask = df["split"] == "unassigned"
        for sp, sub in df[active_mask].groupby("species", sort=True):
            sp_seed = _stable_species_seed(seed, sp)
            assigned = self._assign_groups_holdout(sub, group_by, tr, vr, te, sp_seed)
            df.loc[sub.index, "split"] = assigned

        counts = df[df["split"].isin(["query", "train", "val", "test"])].groupby(["split", "label"]).size().unstack(fill_value=0)
        logger.info("Binary split built for %r (ratios=%.2f/%.2f/%.2f, seed=%d):\n%s",
                    target_species, tr, vr, te, seed, counts.to_string())
        return df

    def make_binary_kfold(
        self,
        target_species: str,
        *,
        n_splits: int = 5,
        reference_files: Sequence[str] | None = None,
        val_fold: bool = False,
        group_by: Literal["recording_id", "file"] = "recording_id",
        deduplicate_negatives: bool = True,
        include_species: Sequence[str] | None = None,
        exclude_species: Sequence[str] | None = None,
        seed: int = 42,
    ) -> Iterator[pd.DataFrame]:
        """Yield `n_splits` leak-free binary split DataFrames (each with 'train', optional 'val', 'test')."""
        if n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {n_splits}.")
        if val_fold and n_splits < 3:
            raise ValueError("n_splits must be >= 3 when val_fold=True.")

        base = self.make_binary_split(
            target_species,
            reference_files=reference_files,
            train_ratio=0.8,
            val_ratio=0.0,
            test_ratio=0.2,
            group_by=group_by,
            deduplicate_negatives=deduplicate_negatives,
            include_species=include_species,
            exclude_species=exclude_species,
            seed=seed,
        )
        active_mask = base["split"].isin(["train", "val", "test"])
        base["fold"] = -1
        for sp, sub in base[active_mask].groupby("species", sort=True):
            sp_seed = _stable_species_seed(seed, sp)
            base.loc[sub.index, "fold"] = self._assign_groups_kfold(sub, group_by, n_splits, sp_seed)

        for k in range(n_splits):
            fold_df = base.copy()
            test_m = active_mask & (fold_df["fold"] == k)
            fold_df.loc[active_mask, "split"] = "train"
            fold_df.loc[test_m, "split"] = "test"
            if val_fold:
                val_k = (k + 1) % n_splits
                fold_df.loc[active_mask & (fold_df["fold"] == val_k), "split"] = "val"
            yield fold_df

    def make_multiclass_split(
        self,
        *,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float | None = None,
        group_by: Literal["recording_id", "file"] = "recording_id",
        include_species: Sequence[str] | None = None,
        exclude_species: Sequence[str] | None = None,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Build a leak-free multi-class split table (`label = 0..C-1` across selected folders)."""
        tr, vr, te = self._validate_ratios(train_ratio, val_ratio, test_ratio)
        df = self._filter_pool(include_species, exclude_species)
        species_sorted = sorted(df["species"].unique().tolist())
        sp_to_idx = {sp: idx for idx, sp in enumerate(species_sorted)}

        df["label"] = df["species"].map(sp_to_idx).astype(np.int64)
        df["split"] = "unassigned"
        df["query_order"] = -1

        for sp, sub in df.groupby("species", sort=True):
            sp_seed = _stable_species_seed(seed, sp)
            df.loc[sub.index, "split"] = self._assign_groups_holdout(sub, group_by, tr, vr, te, sp_seed)

        logger.info(
            "Multiclass split built across %d classes (%d files, ratios=%.2f/%.2f/%.2f, seed=%d).",
            len(species_sorted), len(df), tr, vr, te, seed,
        )
        return df

    def _get_version_corpus(self, version: str) -> tuple[np.ndarray, pd.DataFrame]:
        """Load and cache the full stacked `(X_all, meta_all)` corpus for `'v2'` or `'v3'` once in RAM."""
        if version in self._corpus_cache:
            return self._corpus_cache[version]

        v_dir = self.emb_dir / version
        if not v_dir.exists():
            raise FileNotFoundError(f"Embeddings directory not found: {v_dir}")

        arrays: list[np.ndarray] = []
        frames: list[pd.DataFrame] = []
        for sp_dir in sorted(p for p in v_dir.iterdir() if p.is_dir()):
            sp = sp_dir.name
            npz_p = sp_dir / "embeddings.npz"
            meta_p = sp_dir / "metadata.csv"
            if not npz_p.exists() or not meta_p.exists():
                raise FileNotFoundError(f"Missing embeddings or metadata for {version}/{sp}")
            with np.load(npz_p) as data:
                arr = data["embeddings"].astype(np.float32, copy=False)
            meta = pd.read_csv(meta_p)
            meta.insert(0, "species", sp)
            arrays.append(arr)
            frames.append(meta)

        X_all = np.concatenate(arrays, axis=0)
        X_all.flags.writeable = False
        meta_all = pd.concat(frames, ignore_index=True)
        meta_all["_global_idx"] = np.arange(len(meta_all), dtype=np.int64)
        self._corpus_cache[version] = (X_all, meta_all)
        logger.info(
            "Cached %s embeddings corpus in memory | shape=%s (%.1f MB)",
            version,
            X_all.shape,
            X_all.nbytes / 1e6,
        )
        return X_all, meta_all

    def load_arrays(
        self,
        split_df: pd.DataFrame,
        *,
        version: Literal["v2", "v3"] = "v3",
        verify_no_leakage: bool = True,
    ) -> SplitData:
        """Materialize a split DataFrame into aligned `(X, y, meta)` arrays for `'v2'` or `'v3'`."""
        if version not in EXPECTED_DIM:
            raise ValueError(f"Unknown version {version!r}; expected 'v2' or 'v3'.")
        dim = EXPECTED_DIM[version]
        X_all, meta_all = self._get_version_corpus(version)

        active_df = split_df[split_df["split"].isin(["query", "train", "val", "test"])][
            ["species", "file", "md5", "label", "split", "query_order"]
        ]
        merged_all = meta_all.merge(active_df, on=["species", "file"], how="inner")
        meta_cols = ["species", "row_idx", "file", "recording_id", "start_s", "end_s", "md5", "label", "split"]

        def _pack(name: str) -> SplitPart:
            part_df = merged_all[merged_all["split"] == name]
            if part_df.empty:
                return SplitPart(
                    X=np.empty((0, dim), dtype=np.float32),
                    y=np.empty((0,), dtype=np.int64),
                    meta=pd.DataFrame(columns=meta_cols),
                )
            g_idx = part_df["_global_idx"].to_numpy(dtype=np.int64)
            m_clean = part_df[meta_cols].reset_index(drop=True)
            y_cat = m_clean["label"].to_numpy(dtype=np.int64)
            return SplitPart(X=X_all[g_idx], y=y_cat, meta=m_clean)

        q_df = merged_all[merged_all["split"] == "query"]
        if not q_df.empty:
            q_df = q_df.sort_values(["query_order", "start_s"], kind="mergesort")
            q_idx = q_df["_global_idx"].to_numpy(dtype=np.int64)
            q_X = X_all[q_idx]
            q_meta = q_df[meta_cols + ["query_order"]].reset_index(drop=True)
        else:
            q_X = np.empty((0, dim), dtype=np.float32)
            q_meta = pd.DataFrame(columns=["species", "row_idx", "file", "recording_id", "start_s", "end_s", "md5", "label", "split"])

        train_part = _pack("train")
        val_part = _pack("val")
        test_part = _pack("test")

        if verify_no_leakage:
            self._assert_no_recording_leakage(q_meta, train_part.meta, val_part.meta, test_part.meta)

        # Build class_to_idx mapping
        unique_labels = sorted(active_df["label"].unique().tolist())
        if set(unique_labels) <= {0, 1} and active_df.loc[active_df["label"] == 1, "species"].nunique() == 1:
            tgt = active_df.loc[active_df["label"] == 1, "species"].iloc[0]
            class_to_idx = {"non_target": 0, tgt: 1}
        else:
            pairs = active_df[["species", "label"]].drop_duplicates().sort_values("label")
            class_to_idx = {str(s): int(l) for s, l in zip(pairs["species"], pairs["label"])}

        out = SplitData(
            version=version,
            query_X=q_X,
            query_meta=q_meta,
            train=train_part,
            val=val_part,
            test=test_part,
            class_to_idx=class_to_idx,
        )
        logger.debug("Loaded %s arrays | summary=%s", version, out.summary())
        return out

    @staticmethod
    def _assert_no_recording_leakage(
        q_meta: pd.DataFrame,
        train_meta: pd.DataFrame,
        val_meta: pd.DataFrame,
        test_meta: pd.DataFrame,
    ) -> None:
        parts = [("query", q_meta), ("train", train_meta), ("val", val_meta), ("test", test_meta)]
        non_empty = [(name, set(zip(m["species"], m["recording_id"]))) for name, m in parts if len(m) > 0]
        for i in range(len(non_empty)):
            for j in range(i + 1, len(non_empty)):
                n1, s1 = non_empty[i]
                n2, s2 = non_empty[j]
                overlap = s1 & s2
                if overlap:
                    sample = list(overlap)[:5]
                    raise RuntimeError(
                        f"Recording leakage detected between {n1!r} and {n2!r} ({len(overlap)} shared): {sample}"
                    )

    @staticmethod
    def save_split_csv(split_df: pd.DataFrame, path: str | os.PathLike) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        split_df.to_csv(p, index=False)
        logger.info("Saved split table (%d rows) to %s", len(split_df), p)

    @staticmethod
    def load_split_csv(path: str | os.PathLike) -> pd.DataFrame:
        return pd.read_csv(path)
