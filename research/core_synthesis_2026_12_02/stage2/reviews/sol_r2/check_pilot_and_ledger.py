"""CPU-only audit of planned view counts, sham feasibility, and ledger locking."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Lock

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AGENTS = HERE.parents[1] / "agents"
sys.path[:0] = [str(AGENTS / "S2B_routing"), str(AGENTS / "S2C_forkenc")]
import ledger_protocol as ledger
import s2_harness as h


def simulate_two_coordinators():
    """Separate local locks, one remote mirror, both snapshot before either append."""
    mirror = {}
    mirror_lock = Lock()
    ready = Barrier(2, timeout=5)
    def read():
        with mirror_lock:
            snapshot = deepcopy(mirror)
        ready.wait()
        return snapshot
    def append(row):
        with mirror_lock:
            mirror.setdefault(row["agent"], []).append(row)
    with TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp)
        coord = [
            ledger.Stage2LedgerCoordinator(root / name, total_cap=10, agent_cap=10,
                                           remote_reader=read, remote_writer=append,
                                           allow_legacy_coordinator_for_tests=True)
            for name in ("gpu-host-workdir", "local-worktree")
        ]
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda c: c.dispatch_batch(
                lambda: "no encode", n_forward=6, n_new_input_images=0,
                purpose="mock", code_sha256="mock", inputs_sha256="mock"), coord))
        charged = ledger.ledger_total(root / "gpu-host-workdir", remote_ledgers=mirror)
    assert len(results) == 2 and charged == 12
    print("Independent coordinator locks: both mock dispatches passed; shared mirror charges 12 against cap 10")


def check_planned_views():
    source = AGENTS / "S2C_forkenc/raster_footprint_by_view.csv"
    frames = pd.read_csv(source, keep_default_na=False)
    frame = frames[frames.method == "GATE_DET_TRIM_NUM"].copy()
    frame["ct_raster"] = ~frame.ctilde_patch_columns.isin(("", "[]"))
    frame["repair_raster"] = ~frame.repair_patch_columns.isin(("", "[]"))
    selection = frame[frame.cond.str.startswith("S|")]
    gold = selection[selection.ct_raster]
    n = len(gold)
    shift = int(gold.cond.str.contains("SHIFT128").sum())
    print("Block M existing S raster views / SHIFT128 subset:", n, shift,
          "planned if same eligibility:", 6 * n + 2 * shift,
          "if ID3 all SHIFT views:", 6 * n + 2 * 18 * 21)
    counts = frame.groupby(["base", "cond"]).repair_raster.sum()
    print("Block D archive changed-render views; both arms:", int(counts.sum()), int(counts.sum() * 2))
    items, labels, _, _ = h.build_data()
    gates = h.normal_calibrations(items)
    normal_masks = 0
    no_contig = []
    no_translation = []
    for (base, cond), item in items.items():
        gates_for_input = gates.values() if cond in ("N0", "N1") else [gates[base]]
        for gate in gates_for_input:
            mask, _ = h.make_mask("DET_TRIM", h.make_cond_inputs(item, gate), "num")
            if cond in ("N0", "N1"):
                normal_masks += bool(mask.any())
        mask, _ = h.make_mask("DET_TRIM", h.make_cond_inputs(item, gates[base]), "num")
        if not mask.any():
            continue
        target = int(counts[base, cond])
        gate = item["lmp"] > gates[base]["lmp_hi"]
        length = int(mask.sum())
        starts = np.arange(h.T - length + 1)
        ends = starts + length
        overlap = (starts[:, None] < h.STARTS + h.WIN) & (ends[:, None] > h.STARTS)
        safe = (np.r_[0, gate.cumsum()][ends] - np.r_[0, gate.cumsum()][starts]) == 0
        # Original renderer only depends on the view's raw slice with the same Own fit.
        # Hence actual changed-raster views cannot exceed raw-overlap view counts.
        max_contig = int(overlap[safe].sum(axis=1).max()) if safe.any() else 0
        if max_contig < target:
            no_contig.append((base, cond, length, target, max_contig))
        ix = np.flatnonzero(mask)
        shape = ix - ix[0]
        allowed = np.arange(h.T - shape[-1])[:, None] + shape[None, :]
        allowed = allowed[~gate[allowed].any(axis=1)]
        max_translation = max((len(h.views_for_mask(np.isin(np.arange(h.T), pts), 0))
                               for pts in allowed), default=0)
        if max_translation < target:
            no_translation.append((base, cond, length, target, max_translation))
    print("Nonempty candidate DET_NUM masks on 12 normals × 6 frozen gates:", normal_masks)
    print("Impossible same raster-count sham by geometric upper bound; contiguous placement:",
          len(no_contig), "example", no_contig[:1], "; translated same shape:", len(no_translation),
          "example", no_translation[:1])


if __name__ == "__main__":
    simulate_two_coordinators()
    check_planned_views()
