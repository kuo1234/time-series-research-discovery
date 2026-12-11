"""Frozen-token feature preparation and overlap stitching for W2-R."""
from __future__ import annotations

import importlib.util
import hashlib
import json
import mmap
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from w2r_selection import (
    K_REFERENCES,
    PATCH_COUNT,
    PairSelection,
    cross_sequence_shuffle_selection,
    gather_selected_reference_tokens,
    l2_normalize,
    natural_shuffle_selection,
    pack_selected_reference_candidates,
    pack_selection_cache,
    selected_reference_file_offsets,
    slice_pair_selection,
    select_reference_pairs,
    unpack_selection_cache,
)
from w2r_model import E_DIM, N_COLS, TOKEN_DIM
from w2r_training import W2RFoldStandardizer

HERE = Path(__file__).resolve().parent
P5_RR_FEATURES_PATH = HERE.parents[2] / "stage5" / "agents" / "S5_P5" / "rr_features.py"
if not P5_RR_FEATURES_PATH.is_file():
    raise FileNotFoundError(f"frozen P5 RR implementation missing: {P5_RR_FEATURES_PATH}")
_SPEC = importlib.util.spec_from_file_location("s6_w2r_p5_rr_features", P5_RR_FEATURES_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load P5 RR module from {P5_RR_FEATURES_PATH}")
_P5_RR = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _P5_RR
_SPEC.loader.exec_module(_P5_RR)

WINDOW = 240
STRIDE = 60
REFERENCE_LIMIT = 400
TOKEN_STORE_FORMAT = "S6_W2R_PCW_TOKEN_MEMMAP_V1"
DEFAULT_RSS_LIMIT_GIB = None


def current_rss_bytes() -> int:
    """Read resident memory without counting mmap's untouched virtual pages."""
    statm = Path("/proc/self/statm")
    if statm.is_file():
        resident_pages = int(statm.read_text().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE")
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except ImportError:
        import resource

        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return value if sys.platform == "darwin" else value * 1024


def assert_rss_limit(max_rss_gib: float | None = DEFAULT_RSS_LIMIT_GIB) -> int:
    rss = current_rss_bytes()
    if max_rss_gib is None:
        return rss
    if not np.isfinite(max_rss_gib) or max_rss_gib <= 0:
        raise ValueError("RSS limit must be finite and positive")
    if rss > max_rss_gib * (1024**3):
        raise MemoryError(
            f"W2-R process RSS {rss / 1024**3:.2f} GiB exceeds "
            f"the {max_rss_gib:.2f} GiB guard"
        )
    return rss


@dataclass(frozen=True)
class W2RSequenceFeatures:
    sequence: str
    starts: np.ndarray
    query_tokens: np.ndarray  # [n,225,896], PCW whitened and per-patch L2 normed
    reference_tokens: np.ndarray  # [R,225,896], same sequence representation
    reference_starts: np.ndarray
    selection: PairSelection
    e_features: np.ndarray  # [n,15,42], unscaled
    valid_windows: np.ndarray
    pcw_state: tuple[np.ndarray, np.ndarray, np.ndarray]
    reference_window_indices: np.ndarray | None = None

    def validate(self) -> None:
        n = len(self.starts)
        if self.starts.shape != (n,) or self.query_tokens.shape != (n, 225, TOKEN_DIM):
            raise ValueError("malformed W2-R query token bank")
        if (
            self.reference_tokens.ndim != 3
            or self.reference_tokens.shape[1:] != (225, TOKEN_DIM)
            or not len(self.reference_tokens)
        ):
            raise ValueError("malformed W2-R reference token bank")
        if self.reference_window_indices is None:
            if self.reference_tokens.shape[0] != len(self.reference_starts):
                raise ValueError("sampled reference bank does not match reference starts")
        else:
            ref_map = np.asarray(self.reference_window_indices, dtype=np.int64)
            if (
                ref_map.shape != (len(self.reference_starts),)
                or np.any(ref_map < 0)
                or np.any(ref_map >= len(self.reference_tokens))
            ):
                raise ValueError("reference token index map is malformed")
        if self.pcw_state:
            if len(self.pcw_state) != 3:
                raise ValueError("PCW state must contain position mean, mean, whitening")
            position_mean, mean, whitening = self.pcw_state
            if (
                position_mean.shape != (1, 225, TOKEN_DIM)
                or mean.shape != (TOKEN_DIM,)
                or whitening.shape != (TOKEN_DIM, TOKEN_DIM)
                or any(
                    value.dtype != np.float64 or not np.isfinite(value).all()
                    for value in self.pcw_state
                )
            ):
                raise ValueError("PCW state must be finite float64 with frozen shapes")
        if self.selection.mask.shape != (n, 225, 8):
            raise ValueError("selection cache does not match query window count")
        if self.e_features.shape != (n, N_COLS, E_DIM):
            raise ValueError("W2-R e features must have shape [n,15,42]")
        if self.valid_windows.shape != (n,) or not self.valid_windows.any():
            raise ValueError("W2-R sequence has no valid training/scoring windows")
        # The disk store records a full finite-value scan at write time. Avoid
        # rescanning an 80+ GB mmap whenever a fold/arm opens its index; batches
        # are checked after gathering in the selector/model path.
        if not isinstance(self.query_tokens, np.memmap) and (
            not np.isfinite(self.query_tokens).all()
        ):
            raise ValueError("W2-R query token features must be finite")
        if (
            self.reference_window_indices is None
            and not isinstance(self.reference_tokens, np.memmap)
            and not np.isfinite(self.reference_tokens).all()
        ):
            raise ValueError("W2-R reference token features must be finite")
        if not np.isfinite(self.e_features[self.valid_windows]).all():
            raise ValueError("valid W2-R e features must be finite")
        self.selection.validate(allow_empty_patch=True, allow_empty_query=True)


class DiskBackedW2RStore:
    """PCW token memmaps with compact label-free selection arrays.

    A sequence is mapped once in full. Its reference-bank indices point into
    that same token bank, so sampled references are not duplicated on disk or
    in RAM. Float32 is the preregistered store; a validated float16 backing
    store is also accepted as an explicitly disclosed storage-only variant.
    ``folds/fold_N.json`` records the train/held-out sequence index.
    """

    TOKEN_SHAPE = (225, TOKEN_DIM)
    E_SHAPE = (N_COLS, E_DIM)
    SELECTION_SHAPE = (225, 8)
    ARRAY_FILES = {
        "tokens": ("pcw_tokens.float32", np.float32, (225, TOKEN_DIM)),
        "e_features": ("e_features.float32", np.float32, (N_COLS, E_DIM)),
        "starts": ("window_starts.int32", np.int32, ()),
        "valid": ("valid_windows.uint8", np.uint8, ()),
        "reference_index": ("selection_reference_index.int16", np.int16, (225, 8)),
        "patch_index": ("selection_argmax_patch_index.uint8", np.uint8, (225, 8)),
        "distance": ("selection_distance.float32", np.float32, (225, 8)),
    }

    @classmethod
    def estimated_bytes(
        cls, total_windows: int, sequence_count: int = 0
    ) -> dict[str, int]:
        if int(total_windows) < 1:
            raise ValueError("disk store requires at least one window")
        if int(sequence_count) < 0:
            raise ValueError("sequence_count must be nonnegative")
        n, n_sequences = int(total_windows), int(sequence_count)
        values = {
            "pcw_tokens_float32": n * 225 * TOKEN_DIM * 4,
            "e_features_float32": n * N_COLS * E_DIM * 4,
            "window_starts_int32": n * 4,
            "valid_windows_uint8": n,
            "selection_compact_indices_distance": n * 225 * 8 * 7,
            "pcw_state_float64": n_sequences
            * (225 * TOKEN_DIM + TOKEN_DIM + TOKEN_DIM * TOKEN_DIM)
            * np.dtype(np.float64).itemsize,
        }
        values["total"] = sum(values.values())
        return values

    @classmethod
    def build(
        cls,
        root: str | Path,
        sequence_records,
        *,
        total_windows: int,
        expected_sequences: int | None = None,
        max_rss_gib: float | None = DEFAULT_RSS_LIMIT_GIB,
        disk_reserve_fraction: float = 0.20,
        resume_existing: bool = False,
    ) -> dict:
        """Build the store from a one-pass iterable of (features, group, fold)."""
        root = Path(root)
        if root.exists():
            if any(root.iterdir()) and not resume_existing:
                raise FileExistsError(f"refusing to overwrite nonempty W2-R store: {root}")
            if resume_existing and not root.is_dir():
                raise NotADirectoryError(root)
        parent = root.parent
        parent.mkdir(parents=True, exist_ok=True)
        estimate = cls.estimated_bytes(
            total_windows,
            int(expected_sequences) if expected_sequences is not None else 0,
        )
        if (
            not np.isfinite(disk_reserve_fraction)
            or disk_reserve_fraction < 0
        ):
            raise ValueError("disk reserve fraction must be finite and nonnegative")
        required_free = int(estimate["total"] * (1.0 + disk_reserve_fraction))
        free = shutil.disk_usage(parent).free
        if free < required_free:
            raise OSError(
                f"W2-R float32 store needs {required_free} bytes including reserve, "
                f"but only {free} bytes are free on {parent}"
            )
        assert_rss_limit(max_rss_gib)
        root.mkdir(parents=True, exist_ok=True)

        n = int(total_windows)
        map_mode = "r+" if resume_existing else "w+"
        maps = {}
        for name, (filename, dtype, trailing_shape) in cls.ARRAY_FILES.items():
            path = root / filename
            expected_file_bytes = (
                int(np.prod((n, *trailing_shape))) * np.dtype(dtype).itemsize
            )
            if resume_existing and (
                not path.is_file() or path.stat().st_size != expected_file_bytes
            ):
                raise ValueError(
                    f"cannot resume W2-R store with a missing/malformed map: {path}"
                )
            maps[name] = np.memmap(
                path,
                dtype=dtype,
                mode=map_mode,
                shape=(n, *trailing_shape),
            )
        records: dict[str, dict] = {}
        group_fold: dict[str, int] = {}
        pcw_state_dir = root / "pcw_state"
        pcw_state_dir.mkdir(exist_ok=resume_existing)
        cursor = 0
        for feature, group, fold in sequence_records:
            if not isinstance(feature, W2RSequenceFeatures):
                raise TypeError("disk store records must contain W2RSequenceFeatures")
            feature.validate()
            name = str(feature.sequence)
            group = str(group)
            fold = int(fold)
            if not name or name in records or fold not in (1, 2, 3, 4, 5):
                raise ValueError("disk store sequence names/folds must be unique and frozen")
            if group in group_fold and group_fold[group] != fold:
                raise ValueError(f"group {group} crosses frozen folds")
            group_fold[group] = fold
            count = len(feature.starts)
            stop = cursor + count
            if stop > n:
                raise ValueError("disk store records exceed declared total_windows")
            if feature.query_tokens.dtype != np.float32:
                raise ValueError("PCW token memmap contract requires float32 tokens")

            reference_indices = np.searchsorted(
                np.asarray(feature.starts, dtype=np.int64),
                np.asarray(feature.reference_starts, dtype=np.int64),
            )
            if (
                reference_indices.shape != (len(feature.reference_starts),)
                or np.any(reference_indices >= count)
                or not np.array_equal(
                    np.asarray(feature.starts, dtype=np.int64)[reference_indices],
                    np.asarray(feature.reference_starts, dtype=np.int64),
                )
            ):
                raise ValueError(f"{name}: reference starts do not index query token bank")
            if feature.reference_tokens.shape[0] != len(reference_indices):
                raise ValueError(f"{name}: sampled reference-bank size mismatch")
            if not np.allclose(
                feature.reference_tokens,
                np.asarray(feature.query_tokens)[reference_indices],
                rtol=0.0,
                atol=1e-6,
            ):
                raise ValueError(f"{name}: sampled references differ from query token bank")

            packed = pack_selection_cache(feature.selection)
            existing_state_path = pcw_state_dir / (
                f"{hashlib.sha256(name.encode('utf-8')).hexdigest()}.npz"
            )
            reusable = False
            if resume_existing and existing_state_path.is_file():
                try:
                    with np.load(existing_state_path, allow_pickle=False) as state:
                        reusable = (
                            set(state.files)
                            == {"position_mean", "mean", "whitening"}
                            and len(feature.pcw_state) == 3
                            and all(
                                np.array_equal(
                                    np.asarray(state[field]), expected_state
                                )
                                for field, expected_state in zip(
                                    ("position_mean", "mean", "whitening"),
                                    feature.pcw_state,
                                )
                            )
                        )
                    reusable = reusable and (
                        np.array_equal(
                            maps["tokens"][cursor:stop], feature.query_tokens
                        )
                        and np.array_equal(
                            maps["e_features"][cursor:stop], feature.e_features
                        )
                        and np.array_equal(maps["starts"][cursor:stop], feature.starts)
                        and np.array_equal(
                            maps["valid"][cursor:stop],
                            feature.valid_windows.astype(np.uint8),
                        )
                        and np.array_equal(
                            maps["reference_index"][cursor:stop],
                            packed["reference_index"],
                        )
                        and np.array_equal(
                            maps["patch_index"][cursor:stop],
                            packed["argmax_patch_index"],
                        )
                        and np.array_equal(
                            maps["distance"][cursor:stop], packed["distance"]
                        )
                    )
                except (OSError, ValueError, KeyError):
                    reusable = False
            if not reusable:
                maps["tokens"][cursor:stop] = feature.query_tokens
                maps["e_features"][cursor:stop] = feature.e_features
                maps["starts"][cursor:stop] = feature.starts
                maps["valid"][cursor:stop] = feature.valid_windows.astype(np.uint8)
                maps["reference_index"][cursor:stop] = packed["reference_index"]
                maps["patch_index"][cursor:stop] = packed["argmax_patch_index"]
                maps["distance"][cursor:stop] = packed["distance"]
            records[name] = {
                "sequence": name,
                "group": group,
                "fold": fold,
                "window_offset": cursor,
                "window_count": count,
                "reference_window_indices": reference_indices.astype(int).tolist(),
                "reference_starts": np.asarray(
                    feature.reference_starts, dtype=np.int64
                ).astype(int).tolist(),
                "tokens_finite_at_write": True,
                "pcw_state_file": None,
                "selection_cache_fields": [
                    "reference_index",
                    "argmax_patch_index",
                    "distance",
                ],
            }
            if feature.pcw_state:
                state_key = hashlib.sha256(name.encode("utf-8")).hexdigest()
                state_path = pcw_state_dir / f"{state_key}.npz"
                if not reusable:
                    with state_path.open("wb") as stream:
                        np.savez(
                            stream,
                            position_mean=feature.pcw_state[0],
                            mean=feature.pcw_state[1],
                            whitening=feature.pcw_state[2],
                        )
                        stream.flush()
                        os.fsync(stream.fileno())
                records[name]["pcw_state_file"] = str(
                    Path("pcw_state") / state_path.name
                )
            cursor = stop
            token_map_handle = getattr(maps["tokens"], "_mmap", None)
            if (
                token_map_handle is not None
                and hasattr(token_map_handle, "madvise")
                and hasattr(mmap, "MADV_DONTNEED")
            ):
                token_map_handle.madvise(mmap.MADV_DONTNEED)
            assert_rss_limit(max_rss_gib)

        if cursor != n:
            raise ValueError(
                f"disk store wrote {cursor} windows but declared {n}"
            )
        if expected_sequences is not None and len(records) != int(expected_sequences):
            raise ValueError(
                f"disk store wrote {len(records)} sequences, expected {expected_sequences}"
            )
        for mapped in maps.values():
            mapped.flush()
        del maps

        folds_dir = root / "folds"
        folds_dir.mkdir(exist_ok=resume_existing)
        fold_indices = {}
        for heldout in range(1, 6):
            fold_indices[str(heldout)] = {
                "training_sequences": sorted(
                    name for name, row in records.items() if row["fold"] != heldout
                ),
                "heldout_sequences": sorted(
                    name for name, row in records.items() if row["fold"] == heldout
                ),
            }
            (folds_dir / f"fold_{heldout}.json").write_text(
                json.dumps(fold_indices[str(heldout)], indent=2, sort_keys=True)
                + "\n"
            )
        index = {
            "format": TOKEN_STORE_FORMAT,
            "status": "PASS_FLOAT32_MEMMAP_STORE",
            "token_dtype": "float32",
            "token_shape_per_window": [225, TOKEN_DIM],
            "total_windows": n,
            "sequence_count": len(records),
            "estimated_bytes": estimate,
            "disk_reserve_fraction": float(disk_reserve_fraction),
            "all_tokens_finite_at_write": True,
            "selection_cache_contract": "indices and float32 distances only",
            "sequences": records,
            "fold_indices": fold_indices,
        }
        index_tmp = root / "index.json.tmp"
        index_tmp.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
        os.replace(index_tmp, root / "index.json")
        assert_rss_limit(max_rss_gib)
        return {
            "status": index["status"],
            "root": str(root),
            "total_windows": n,
            "sequence_count": len(records),
            "estimated_bytes": estimate,
            "current_rss_bytes": current_rss_bytes(),
            "max_rss_gib": (
                float(max_rss_gib) if max_rss_gib is not None else None
            ),
        }

    def __init__(
        self,
        root: str | Path,
        *,
        max_rss_gib: float | None = DEFAULT_RSS_LIMIT_GIB,
    ):
        self.root = Path(root)
        self.max_rss_gib = (
            float(max_rss_gib) if max_rss_gib is not None else None
        )
        index_path = self.root / "index.json"
        if not index_path.is_file():
            raise FileNotFoundError(f"W2-R memmap index missing: {index_path}")
        self.index = json.loads(index_path.read_text())
        if (
            self.index.get("format")
            not in (TOKEN_STORE_FORMAT, "S6_W2R_PCW_TOKEN_MEMMAP_F16_V1")
            or self.index.get("status")
            not in ("PASS_FLOAT32_MEMMAP_STORE", "PASS_FLOAT16_MEMMAP_STORE")
            or self.index.get("all_tokens_finite_at_write") is not True
        ):
            raise ValueError("W2-R token memmap receipt failed closed validation")
        token_dtype = self.index.get("token_dtype")
        if token_dtype not in ("float32", "float16"):
            raise ValueError(f"unsupported W2-R token storage dtype: {token_dtype}")
        expected_contract = (
            ("PASS_FLOAT32_MEMMAP_STORE", TOKEN_STORE_FORMAT)
            if token_dtype == "float32"
            else ("PASS_FLOAT16_MEMMAP_STORE", "S6_W2R_PCW_TOKEN_MEMMAP_F16_V1")
        )
        if (self.index.get("status"), self.index.get("format")) != expected_contract:
            raise ValueError("W2-R token dtype/status/format contract disagrees")
        self.token_dtype = np.dtype(token_dtype)
        n = int(self.index["total_windows"])
        self.maps = {}
        for name, (filename, dtype, trailing_shape) in self.ARRAY_FILES.items():
            if name == "tokens":
                filename = str(
                    self.index.get(
                        "token_file",
                        "pcw_tokens.float32"
                        if token_dtype == "float32"
                        else "pcw_tokens.float16",
                    )
                )
                dtype = self.token_dtype
            path = self.root / filename
            expected_bytes = int(np.prod((n, *trailing_shape))) * np.dtype(dtype).itemsize
            if not path.is_file() or path.stat().st_size != expected_bytes:
                raise ValueError(f"W2-R memmap file size mismatch: {path}")
            self.maps[name] = np.memmap(
                path, dtype=dtype, mode="r", shape=(n, *trailing_shape)
            )
        self.records = self.index["sequences"]
        spans = []
        for name, row in self.records.items():
            begin = int(row["window_offset"])
            end = begin + int(row["window_count"])
            if (
                str(row.get("sequence")) != str(name)
                or int(row.get("fold", 0)) not in (1, 2, 3, 4, 5)
                or begin < 0
                or end <= begin
                or end > n
                or row.get("tokens_finite_at_write") is not True
            ):
                raise ValueError(f"malformed sequence row in W2-R index: {name}")
            spans.append((begin, end, str(name)))
        spans.sort()
        cursor = 0
        for begin, end, _name in spans:
            if begin != cursor:
                raise ValueError("W2-R sequence index has a gap or overlapping row")
            cursor = end
        if cursor != n or len(self.records) != int(self.index["sequence_count"]):
            raise ValueError("W2-R sequence index does not cover its token bank")
        state_files = [
            row.get("pcw_state_file")
            for row in self.records.values()
            if row.get("pcw_state_file") is not None
        ]
        if len(set(state_files)) != len(state_files):
            raise ValueError("W2-R PCW state paths are not unique")
        for state_file in state_files:
            state_path = (self.root / state_file).resolve()
            if not state_path.is_relative_to(self.root.resolve()) or not state_path.is_file():
                raise ValueError(f"W2-R PCW state file is absent or escapes store: {state_file}")
        assert_rss_limit(self.max_rss_gib)

    def release_mmap_residency(self) -> None:
        """Drop this process's file-backed token PTEs after data was copied out."""
        mapped = self.maps["tokens"]
        handle = getattr(mapped, "_mmap", None)
        if (
            handle is not None
            and hasattr(handle, "madvise")
            and hasattr(mmap, "MADV_DONTNEED")
        ):
            handle.madvise(mmap.MADV_DONTNEED)
        assert_rss_limit(self.max_rss_gib)

    def load_sequence(
        self, sequence: str, *, load_pcw_state: bool = True
    ) -> W2RSequenceFeatures:
        name = str(sequence)
        if name not in self.records:
            raise KeyError(f"sequence {name} is absent from the W2-R memmap index")
        row = self.records[name]
        begin = int(row["window_offset"])
        end = begin + int(row["window_count"])
        ref_map = np.asarray(row["reference_window_indices"], dtype=np.int64)
        ref_starts = np.asarray(row["reference_starts"], dtype=np.int64)
        if (
            ref_map.ndim != 1
            or not len(ref_map)
            or np.any(ref_map < 0)
            or np.any(ref_map >= end - begin)
            or not np.array_equal(
                np.asarray(self.maps["starts"][begin:end], dtype=np.int64)[ref_map],
                ref_starts,
            )
        ):
            raise ValueError(f"{name}: stored reference-index receipt is malformed")
        packed = {
            "reference_index": self.maps["reference_index"][begin:end],
            "argmax_patch_index": self.maps["patch_index"][begin:end],
            "distance": self.maps["distance"][begin:end],
        }
        selection = unpack_selection_cache(
            packed,
            ref_starts,
            np.asarray(self.maps["starts"][begin:end], dtype=np.int64),
        )
        pcw_state = ()
        state_file = row.get("pcw_state_file")
        if state_file is not None and load_pcw_state:
            state_path = (self.root / state_file).resolve()
            if not state_path.is_relative_to(self.root.resolve()):
                raise ValueError(f"{name}: PCW state path escapes disk store")
            with np.load(state_path, allow_pickle=False) as state:
                if set(state.files) != {"position_mean", "mean", "whitening"}:
                    raise ValueError(f"{name}: PCW state fields are malformed")
                pcw_state = tuple(
                    np.asarray(state[field], dtype=np.float64)
                    for field in ("position_mean", "mean", "whitening")
                )
        feature = W2RSequenceFeatures(
            sequence=name,
            starts=self.maps["starts"][begin:end],
            query_tokens=self.maps["tokens"][begin:end],
            reference_tokens=self.maps["tokens"][begin:end],
            reference_starts=ref_starts,
            selection=selection,
            e_features=self.maps["e_features"][begin:end],
            valid_windows=self.maps["valid"][begin:end].astype(bool),
            pcw_state=pcw_state,
            reference_window_indices=ref_map,
        )
        feature.validate()
        assert_rss_limit(self.max_rss_gib)
        return feature

    def load_fold(
        self,
        heldout_fold: int,
        partition: str,
        *,
        load_pcw_state: bool = True,
    ) -> dict[str, W2RSequenceFeatures]:
        if int(heldout_fold) not in (1, 2, 3, 4, 5):
            raise ValueError("heldout_fold must be one of the frozen five folds")
        if partition not in ("training", "heldout"):
            raise ValueError("partition must be training or heldout")
        fold_file = self.root / "folds" / f"fold_{int(heldout_fold)}.json"
        if not fold_file.is_file():
            raise FileNotFoundError(f"per-fold W2-R index missing: {fold_file}")
        fold_index = json.loads(fold_file.read_text())
        names = fold_index[f"{partition}_sequences"]
        loaded = {
            name: self.load_sequence(name, load_pcw_state=load_pcw_state)
            for name in names
        }
        assert_rss_limit(self.max_rss_gib)
        return loaded

    def group_map(self, sequences: Sequence[str]) -> dict[str, str]:
        names = [str(name) for name in sequences]
        if any(name not in self.records for name in names):
            raise KeyError("group map requested for a sequence absent from disk index")
        return {name: str(self.records[name]["group"]) for name in names}


def reference_pool_indices(n_windows: int, limit: int = REFERENCE_LIMIT) -> np.ndarray:
    if n_windows < 0 or limit < 1:
        raise ValueError("invalid reference pool size")
    if n_windows <= limit:
        return np.arange(n_windows, dtype=np.int64)
    return np.unique(np.linspace(0, n_windows - 1, limit).round().astype(np.int64))


def assemble_e_features(
    rr_features: np.ndarray,
    pcw_k3_grid: np.ndarray,
    pcw_x30_grid: np.ndarray,
) -> np.ndarray:
    """Concatenate P5's 40 RR column summaries with PCW k3/x30 column maxima."""
    rr = np.asarray(rr_features, dtype=np.float32)
    k3 = np.asarray(pcw_k3_grid, dtype=np.float32)
    x30 = np.asarray(pcw_x30_grid, dtype=np.float32)
    if rr.ndim != 3 or rr.shape[1:] != (N_COLS, 40):
        raise ValueError("RR features must have shape [n,15,40]")
    expected = (len(rr), 225)
    if k3.shape != expected or x30.shape != expected:
        raise ValueError("PCW k3/x30 grids must have shape [n,225]")
    k3_columns = k3.reshape(len(rr), 15, 15).max(axis=1)
    x30_columns = x30.reshape(len(rr), 15, 15).max(axis=1)
    result = np.concatenate(
        (rr, k3_columns[..., None], x30_columns[..., None]), axis=-1
    ).astype(np.float32)
    return result


def prepare_sequence_features(
    sequence: str,
    layer12_tokens: np.ndarray,
    starts: Sequence[int],
    sequence_length: int,
    *,
    device: str = "cpu",
    precomputed_rr_features: np.ndarray | None = None,
    precomputed_rr_valid: np.ndarray | None = None,
) -> W2RSequenceFeatures:
    """Fit sequence-local PCW once, compute P5 RR and W2-R pair selections."""
    tokens = np.asarray(layer12_tokens, dtype=np.float32)
    start_array = np.asarray(starts, dtype=np.int64)
    if (
        tokens.ndim != 3
        or tokens.shape[1:] != (225, TOKEN_DIM)
        or len(tokens) != len(start_array)
        or not len(tokens)
        or not np.isfinite(tokens).all()
        or start_array.ndim != 1
        or np.any(np.diff(start_array) < 0)
    ):
        raise ValueError("sequence needs finite [n,225,896] tokens and sorted starts")
    pcw_state = _P5_RR.fit_pcw_transform(tokens)
    pcw = _P5_RR.apply_pcw_transform(tokens, pcw_state)
    if precomputed_rr_features is None:
        if precomputed_rr_valid is not None:
            raise ValueError("precomputed RR valid mask requires precomputed RR features")
        rr = _P5_RR.compute_rr_features(
            {"RAW": tokens, "PCW": pcw},
            start_array,
            int(sequence_length),
            device=device,
            batch_windows=2,
        )
        rr_values = rr.features
        rr_valid = rr.valid
    else:
        rr_values = np.asarray(precomputed_rr_features, dtype=np.float32)
        rr_valid = np.asarray(precomputed_rr_valid, dtype=bool)
        if (
            rr_values.shape != (len(tokens), N_COLS, 40)
            or rr_valid.shape != (len(tokens),)
            or not rr_valid.any()
            or not np.isfinite(rr_values[rr_valid]).all()
        ):
            raise ValueError("precomputed P5 RR features/valid mask are malformed")
    grids = _P5_RR.e21_k3_x30_grids(
        pcw, start_array, device=device, batch_windows=2
    )
    e_features = assemble_e_features(
        rr_values, grids["k3"], grids["x30"]
    )

    pool = reference_pool_indices(len(tokens))
    reference_tokens = l2_normalize(pcw[pool])
    query_tokens = l2_normalize(pcw)
    selection = select_reference_pairs(
        query_tokens,
        reference_tokens,
        start_array[pool],
        start_array,
        device=device,
    )
    valid = rr_valid & selection.mask.reshape(len(tokens), -1).any(axis=1)
    result = W2RSequenceFeatures(
        sequence=str(sequence),
        starts=start_array.astype(np.int32),
        query_tokens=query_tokens,
        reference_tokens=reference_tokens,
        reference_starts=start_array[pool].astype(np.int32),
        selection=selection,
        e_features=e_features,
        valid_windows=valid.astype(bool),
        pcw_state=pcw_state,
    )
    result.validate()
    return result


def selected_pair_batch(
    sequence: W2RSequenceFeatures,
    window_indices: Sequence[int],
    *,
    selection: PairSelection | None = None,
    reference_tokens: np.ndarray | None = None,
    reference_window_indices: Sequence[int] | None = None,
    max_rss_gib: float | None = DEFAULT_RSS_LIMIT_GIB,
) -> dict[str, np.ndarray]:
    """Materialize only a sampled batch; q-r remains computed by the model."""
    source = sequence.selection if selection is None else selection
    indexes = np.asarray(window_indices, dtype=np.int64)
    if indexes.ndim != 1 or not len(indexes) or np.any(indexes < 0) or np.any(
        indexes >= len(sequence.starts)
    ):
        raise ValueError("selected batch indices are empty or outside the sequence")
    source.validate(allow_empty_patch=True, allow_empty_query=True)
    batch_selection = slice_pair_selection(source, indexes)
    reference_bank = (
        sequence.reference_tokens
        if reference_tokens is None
        else np.asarray(reference_tokens)
    )
    reference_map = (
        sequence.reference_window_indices
        if reference_window_indices is None and reference_tokens is None
        else reference_window_indices
    )
    ref_tokens = gather_selected_reference_tokens(
        batch_selection, reference_bank, reference_map
    )
    result = {
        "query_tokens": sequence.query_tokens[indexes].astype(np.float32, copy=False),
        "reference_tokens": ref_tokens,
        "distances": batch_selection.distances.astype(np.float32, copy=False),
        "delta_t_points": batch_selection.delta_t.astype(np.float32, copy=False),
        "mask": batch_selection.mask,
        "e_features": sequence.e_features[indexes].astype(np.float32, copy=False),
    }
    assert_rss_limit(max_rss_gib)
    return result


def window_column_targets(
    point_labels: Sequence[int], starts: Sequence[int]
) -> np.ndarray:
    labels = np.asarray(point_labels)
    start_array = np.asarray(starts, dtype=np.int64)
    if (
        labels.ndim != 1
        or not len(labels)
        or not np.isin(labels, (0, 1)).all()
        or start_array.ndim != 1
        or np.any(start_array < 0)
        or np.any(start_array + WINDOW > len(labels))
    ):
        raise ValueError("point labels and starts cannot define 240-point windows")
    windows = np.stack(
        [labels[int(start) : int(start) + WINDOW] for start in start_array]
    ).astype(np.float32)
    return windows.reshape(len(windows), N_COLS, 16).mean(axis=-1, dtype=np.float32)


def stitch_window_probabilities(
    window_probabilities: np.ndarray,
    starts: Sequence[int],
    sequence_length: int,
    valid_windows: Sequence[bool] | None = None,
) -> np.ndarray:
    probabilities = np.asarray(window_probabilities, dtype=np.float32)
    start_array = np.asarray(starts, dtype=np.int64)
    valid = (
        np.ones(len(start_array), dtype=bool)
        if valid_windows is None
        else np.asarray(valid_windows, dtype=bool)
    )
    if (
        probabilities.shape != (len(start_array), WINDOW)
        or valid.shape != (len(start_array),)
        or sequence_length < 1
        or not np.isfinite(probabilities[valid]).all()
        or np.any(probabilities[valid] < 0)
        or np.any(probabilities[valid] > 1)
    ):
        raise ValueError("stitching requires finite [n,240] probabilities and valid mask")
    total = np.zeros(int(sequence_length), dtype=np.float64)
    count = np.zeros(int(sequence_length), dtype=np.int32)
    for index in np.flatnonzero(valid):
        start = int(start_array[index])
        stop = start + WINDOW
        if start < 0 or stop > sequence_length:
            raise ValueError("valid scoring window extends outside the sequence")
        total[start:stop] += probabilities[index]
        count[start:stop] += 1
    if not count.any():
        raise ValueError("no valid query windows to stitch")
    stitched = np.full(int(sequence_length), np.nan, dtype=np.float32)
    covered = count > 0
    stitched[covered] = (total[covered] / count[covered]).astype(np.float32)
    return stitched


def selection_cache_arrays(sequence: W2RSequenceFeatures) -> dict[str, np.ndarray]:
    """Cache only selection indices/distances plus starts needed for time offsets."""
    sequence.validate()
    return {
        **pack_selection_cache(sequence.selection),
        "starts": sequence.starts.astype(np.int32),
        "reference_starts": sequence.reference_starts.astype(np.int32),
        "sequence": np.asarray(sequence.sequence),
    }


def cyclic_sequence_donors(sequence_names: Sequence[str]) -> dict[str, str]:
    """A deterministic sequence-level derangement within a single fold."""
    names = sorted(str(name) for name in sequence_names)
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("cross-sequence shuffle requires at least two unique sequences")
    return {name: names[(index + 1) % len(names)] for index, name in enumerate(names)}


def build_selection_interventions(
    feature_by_sequence: dict[str, W2RSequenceFeatures],
    arm: str,
    *,
    sequence_indices: dict[str, int] | None = None,
    donor_by_sequence: dict[str, str] | None = None,
) -> tuple[dict[str, PairSelection], dict[str, np.ndarray], dict[str, dict]]:
    """Freeze C, natural C-shuffle, or same-fold C-xshuffle selection blocks."""
    from w2r_model import ARM_NAMES

    if arm not in ARM_NAMES:
        raise ValueError(f"unknown W2-R arm: {arm}")
    names = sorted(feature_by_sequence)
    if not names:
        raise ValueError("selection intervention needs at least one sequence")
    selection_by_sequence: dict[str, PairSelection] = {}
    reference_bank_by_sequence: dict[str, np.ndarray] = {}
    receipts: dict[str, dict] = {}
    if arm in ("A", "B"):
        return selection_by_sequence, reference_bank_by_sequence, receipts
    if arm in ("C", "C-scalar"):
        for name in names:
            feature = feature_by_sequence[name]
            feature.validate()
            selection_by_sequence[name] = feature.selection
            reference_bank_by_sequence[name] = feature.reference_tokens
            receipts[name] = {"status": "CORRECT_PAIRING"}
        return selection_by_sequence, reference_bank_by_sequence, receipts

    donors = donor_by_sequence or cyclic_sequence_donors(names)
    if set(donors) != set(names) or any(
        donor not in feature_by_sequence or donor == target
        for target, donor in donors.items()
    ):
        raise ValueError("shuffle donors must be a same-fold sequence derangement")
    if len(set(donors.values())) != len(names):
        raise ValueError("shuffle donor map must be one-to-one within the fold")
    if arm == "C-shuffle" and sequence_indices is None:
        raise ValueError(
            "C-shuffle requires frozen P5 sequence indices for preregistered seeds"
        )
    if sequence_indices is None:
        indices = {name: index for index, name in enumerate(names)}
    else:
        if not set(names).issubset(sequence_indices):
            raise ValueError(
                "natural shuffle sequence indices are missing fold sequences"
            )
        # The frozen P5 index is global; restrict it to this fold before the
        # per-fold shuffle checks. Extra keys belong to other folds.
        indices = {name: int(sequence_indices[name]) for name in names}
    if arm == "C-shuffle" and (
        any(int(value) < 0 for value in indices.values())
        or len({int(value) for value in indices.values()}) != len(names)
    ):
        raise ValueError("C-shuffle sequence indices must be unique nonnegative integers")

    for name in names:
        feature = feature_by_sequence[name]
        feature.validate()
        if arm == "C-shuffle":
            selection, receipt = natural_shuffle_selection(
                feature.selection,
                feature.starts,
                feature.valid_windows,
                int(indices[name]),
            )
            if selection is not None:
                selection_by_sequence[name] = selection
                reference_bank_by_sequence[name] = feature.reference_tokens
                receipts[name] = receipt
                continue
            receipt = {**receipt, "fallback_to": "C-xshuffle"}
        else:
            receipt = {"status": "C-XSHUFFLE"}

        donor_name = donors[name]
        donor = feature_by_sequence[donor_name]
        transferred, mapping = cross_sequence_shuffle_selection(
            donor.selection, len(feature.starts)
        )
        selection_by_sequence[name] = transferred
        reference_bank_by_sequence[name] = donor.reference_tokens
        receipts[name] = {
            **receipt,
            "donor_sequence": donor_name,
            "source_window_mapping": mapping.tolist(),
        }
    return selection_by_sequence, reference_bank_by_sequence, receipts


class W2RBatchSource:
    """Fold-local, group-equal sample source with on-demand pair-token gathering."""

    def __init__(
        self,
        feature_by_sequence: dict[str, W2RSequenceFeatures],
        labels_by_sequence: dict[str, Sequence[int]],
        group_by_sequence: dict[str, str],
        arm: str,
        *,
        sequence_indices: dict[str, int] | None = None,
        donor_by_sequence: dict[str, str] | None = None,
        standardizer: W2RFoldStandardizer | None = None,
        max_rss_gib: float | None = DEFAULT_RSS_LIMIT_GIB,
        token_bank: np.ndarray | None = None,
        token_window_offsets: Mapping[str, int] | None = None,
    ):
        if str(arm) not in ("A", "B", "C", "C-shuffle", "C-xshuffle", "C-scalar"):
            raise ValueError(f"unknown W2-R arm: {arm}")
        if arm != "A" and not isinstance(standardizer, W2RFoldStandardizer):
            raise ValueError("all non-A training arms require the training-fold e scaler")
        if set(feature_by_sequence) != set(labels_by_sequence) or set(
            feature_by_sequence
        ) != set(group_by_sequence):
            raise ValueError("fold features, labels, and group map must match")
        self.features = dict(feature_by_sequence)
        self.arm = str(arm)
        self.max_rss_gib = (
            float(max_rss_gib) if max_rss_gib is not None else None
        )
        self.token_bank = token_bank
        self.token_window_offsets = (
            {str(key): int(value) for key, value in token_window_offsets.items()}
            if token_window_offsets is not None
            else None
        )
        if (self.token_bank is None) != (self.token_window_offsets is None):
            raise ValueError("global token-bank reads require sequence file offsets")
        if self.token_bank is not None:
            if (
                self.token_bank.ndim != 3
                or self.token_bank.shape[1:] != (PATCH_COUNT, TOKEN_DIM)
                or self.token_bank.dtype
                not in (np.dtype(np.float16), np.dtype(np.float32))
            ):
                raise ValueError("global token bank has an unsupported shape or dtype")
            if set(self.token_window_offsets or {}) != set(self.features):
                raise ValueError("global token offsets must cover every fold sequence")
        assert_rss_limit(self.max_rss_gib)
        self.groups = {str(key): str(value) for key, value in group_by_sequence.items()}
        self.targets: dict[str, np.ndarray] = {}
        self.e_features: dict[str, np.ndarray] = {}
        self.samples_by_group: dict[str, list[tuple[str, int]]] = {}
        for name in sorted(self.features):
            feature = self.features[name]
            feature.validate()
            labels = np.asarray(labels_by_sequence[name])
            targets = window_column_targets(labels, feature.starts)
            self.targets[name] = targets
            self.e_features[name] = (
                feature.e_features
                if arm == "A"
                else standardizer.transform(
                    feature.e_features, feature.valid_windows
                )
            )
            valid = np.flatnonzero(feature.valid_windows)
            self.samples_by_group.setdefault(self.groups[name], []).extend(
                (name, int(index)) for index in valid
            )
        if not self.samples_by_group or any(
            not samples for samples in self.samples_by_group.values()
        ):
            raise ValueError("every training source group needs valid labeled windows")
        (
        self.selection_by_sequence,
        self.reference_bank_by_sequence,
        self.intervention_receipts,
        ) = build_selection_interventions(
            self.features,
            self.arm,
            sequence_indices=sequence_indices,
            donor_by_sequence=donor_by_sequence,
        )
        self.reference_window_indices_by_sequence: dict[str, np.ndarray | None] = {}
        for name, receipt in self.intervention_receipts.items():
            bank_sequence = str(receipt.get("donor_sequence", name))
            self.reference_window_indices_by_sequence[name] = (
                self.features[bank_sequence].reference_window_indices
            )
        assert_rss_limit(self.max_rss_gib)

    def _build_batch(self, samples: Sequence[tuple[str, int]], weights: np.ndarray) -> dict:
        assert_rss_limit(self.max_rss_gib)
        queries = []
        e_values = []
        targets = []
        use_pairs = self.arm not in ("A", "B")
        grouped_pair_rows: dict[str, list[tuple[int, int]]] = {}
        for batch_index, (sequence, window_index) in enumerate(samples):
            feature = self.features[sequence]
            index = int(window_index)
            queries.append(feature.query_tokens[index])
            e_values.append(self.e_features[sequence][index])
            targets.append(self.targets[sequence][index])
            if use_pairs:
                grouped_pair_rows.setdefault(sequence, []).append(
                    (batch_index, index)
                )
        batch = {
            "query_tokens": np.stack(queries).astype(np.float32, copy=False),
            "e_features": np.stack(e_values).astype(np.float32, copy=False),
            "targets": np.stack(targets).astype(np.float32, copy=False),
            "weights": np.asarray(weights, dtype=np.float32),
        }
        if use_pairs:
            batch_size = len(samples)
            candidate_chunks = []
            candidate_count = 0
            global_row_chunks = []
            global_destination_chunks = []
            token_read_seconds = 0.0
            candidate_ids = np.zeros(
                (batch_size, PATCH_COUNT, K_REFERENCES), dtype=np.int32
            )
            distances = np.zeros(
                (batch_size, PATCH_COUNT, K_REFERENCES), dtype=np.float32
            )
            delta_t = np.zeros_like(distances)
            masks = np.zeros(
                (batch_size, PATCH_COUNT, K_REFERENCES), dtype=bool
            )
            for sequence, rows in sorted(
                grouped_pair_rows.items(),
                key=lambda item: (
                    self.token_window_offsets.get(item[0], 0)
                    if self.token_window_offsets is not None
                    else 0,
                    item[0],
                ),
            ):
                batch_positions = np.asarray(
                    [row[0] for row in rows], dtype=np.int64
                )
                query_indices = [row[1] for row in rows]
                row_selection = slice_pair_selection(
                    self.selection_by_sequence[sequence],
                    query_indices,
                    validate_source=False,
                )
                bank_sequence = str(
                    self.intervention_receipts.get(sequence, {}).get(
                        "donor_sequence", sequence
                    )
                )
                if self.token_bank is not None:
                    query_i, patch_i, rank_i, file_rows = (
                        selected_reference_file_offsets(
                            row_selection,
                            self.reference_window_indices_by_sequence[sequence],
                            sequence_window_offset=self.token_window_offsets[
                                bank_sequence
                            ],
                        )
                    )
                    if len(file_rows):
                        destinations = np.ravel_multi_index(
                            (
                                batch_positions[query_i],
                                patch_i,
                                rank_i,
                            ),
                            candidate_ids.shape,
                        )
                        global_row_chunks.append(file_rows)
                        global_destination_chunks.append(destinations)
                else:
                    candidates, local_ids = pack_selected_reference_candidates(
                        row_selection,
                        self.reference_bank_by_sequence[sequence],
                        self.reference_window_indices_by_sequence[sequence],
                    )
                    valid = row_selection.mask
                    candidate_ids[batch_positions] = np.where(
                        valid, local_ids + candidate_count, 0
                    )
                    candidate_chunks.append(candidates)
                    candidate_count += len(candidates)
                distances[batch_positions] = row_selection.distances
                delta_t[batch_positions] = row_selection.delta_t
                masks[batch_positions] = row_selection.mask
            if self.token_bank is not None:
                if global_row_chunks:
                    all_file_rows = np.concatenate(global_row_chunks)
                    all_destinations = np.concatenate(global_destination_chunks)
                    unique_file_rows, inverse = np.unique(
                        all_file_rows, return_inverse=True
                    )
                    read_started = time.perf_counter()
                    candidate_tokens = np.ascontiguousarray(
                        self.token_bank.reshape(-1, TOKEN_DIM)[unique_file_rows]
                    )
                    token_read_seconds = time.perf_counter() - read_started
                    candidate_ids.reshape(-1)[all_destinations] = inverse.astype(
                        np.int32, copy=False
                    )
                else:
                    unique_file_rows = np.zeros(0, dtype=np.int64)
                    candidate_tokens = np.zeros(
                        (1, TOKEN_DIM), dtype=self.token_bank.dtype
                    )
            else:
                candidate_dtype = (
                    candidate_chunks[0].dtype if candidate_chunks else np.float16
                )
                candidate_tokens = (
                    np.concatenate(candidate_chunks, axis=0)
                    if candidate_chunks
                    else np.zeros((1, TOKEN_DIM), dtype=candidate_dtype)
                )
            batch.update(
                {
                    "reference_candidate_tokens": candidate_tokens,
                    "reference_candidate_indices": candidate_ids,
                    "distances": distances,
                    "delta_t_points": delta_t,
                    "mask": masks,
                }
            )
            if self.token_bank is not None:
                batch["_pair_token_read_seconds"] = token_read_seconds
                batch["_pair_selected_row_count"] = int(
                    sum(len(rows) for rows in global_row_chunks)
                )
                batch["_pair_unique_file_row_count"] = int(len(unique_file_rows))
                batch["_pair_io_mode"] = "global-sorted-deduplicated-memmap"
        if self.max_rss_gib is not None:
            self._release_token_map_residency()
        assert_rss_limit(self.max_rss_gib)
        return batch

    def _release_token_map_residency(self) -> None:
        seen = set()
        for feature in self.features.values():
            handle = getattr(feature.query_tokens, "_mmap", None)
            if (
                handle is not None
                and id(handle) not in seen
                and hasattr(handle, "madvise")
                and hasattr(mmap, "MADV_DONTNEED")
            ):
                handle.madvise(mmap.MADV_DONTNEED)
                seen.add(id(handle))

    def batches_for_seed(self, seed: int):
        """Return retry-safe epoch callback with P5's sequential seeded draws."""
        from w2r_training import group_epoch_batches

        seed = int(seed)
        rng = np.random.default_rng(seed)
        last_epoch = -1

        def batches_for_epoch(epoch: int):
            nonlocal rng, last_epoch
            if epoch <= last_epoch:
                rng = np.random.default_rng(seed)
                last_epoch = -1
            if epoch != last_epoch + 1:
                raise ValueError("W2-R epochs must be requested in order from zero")
            last_epoch = epoch
            return group_epoch_batches(
                self.samples_by_group,
                rng,
                self._build_batch,
            )

        return batches_for_epoch


__all__ = [
    "DiskBackedW2RStore",
    "W2RBatchSource",
    "W2RSequenceFeatures",
    "assemble_e_features",
    "assert_rss_limit",
    "build_selection_interventions",
    "cyclic_sequence_donors",
    "current_rss_bytes",
    "prepare_sequence_features",
    "reference_pool_indices",
    "selected_pair_batch",
    "selection_cache_arrays",
    "stitch_window_probabilities",
    "window_column_targets",
]
