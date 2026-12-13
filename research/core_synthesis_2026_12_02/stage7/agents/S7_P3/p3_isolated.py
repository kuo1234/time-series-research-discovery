"""One Linux child per GPU job; no CUDA context survives a wait or evaluation."""
import multiprocessing
import os
from pathlib import Path
import pickle
import signal
import tempfile
import time

import torch

import p3_model
import p3_preflight
import p3_runner as guard
from encode_s7_p2_tokens import active_fraction_report, free_available_gib

LEDGER = Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"
CAP = guard.DEFAULT_MEMORY_FRACTION
LIMIT = guard.DEFAULT_MAX_RUNTIME_SECONDS


def check_ram():
    if free_available_gib() < guard.PAUSE_RAM_GIB:
        raise guard.P3RunBlocked("P3 runtime RAM below 4 GiB")


def _claim(run_id):
    while True:
        slot = next((i for i in guard.SLOT_CHOICES
                     if not (LEDGER.parent / f"gpu_slot{i}.lock").exists()), None)
        if (slot is not None and free_available_gib() >= guard.START_MIN_RAM_GIB
                and active_fraction_report(LEDGER, requested_fraction=CAP)["allowed"]):
            return slot, guard.acquire_p3_slot(LEDGER, slot, run_id=run_id)
        print("Waiting for shared GPU/RAM capacity", flush=True)
        time.sleep(30)


def _child(stream, label, cuda, operation):
    run_id = f"S7_P3_20261212-{os.getpid()}"
    lock = None
    last = -100.0

    def timeout(*_):
        raise guard.P3RunBlocked(f"{label}: runtime limit exceeded")

    def check(force=False):
        nonlocal last
        elapsed = time.monotonic() - started
        if elapsed > LIMIT:
            timeout()
        if force or elapsed - last >= 30:
            if cuda:
                guard.check_p3_resources(
                    central_ledger=LEDGER, lock_path=lock, run_id=run_id,
                    slot=slot, memory_fraction=CAP, elapsed_seconds=elapsed,
                    max_runtime_seconds=LIMIT,
                )
            else:
                check_ram()
            last = elapsed

    try:
        if cuda:
            slot, lock = _claim(run_id)
            print(label, run_id, "slot", slot, flush=True)
        started = time.monotonic()
        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(LIMIT)
        if cuda:
            torch.cuda.set_per_process_memory_fraction(CAP, device=0)
        check(True)
        try:
            result = ("ok", operation(check))
        except FloatingPointError as exc:
            result = ("FloatingPointError", str(exc))
        check(True)
        pickle.dump(result, stream, protocol=5)
        stream.flush()
    finally:
        signal.alarm(0)
        if lock is not None and not guard.release_p3_slot(lock, run_id=run_id):
            raise guard.P3RunBlocked("cannot release owned GPU slot")


def isolated(label, cuda, operation):
    # Fork only from the single-thread CPU coordinator. Share the read-only
    # token mappings by copy-on-write instead of serializing the full pool.
    if torch.cuda.is_initialized() or torch.get_num_threads() != 1:
        raise RuntimeError("P3 coordinator must stay single-threaded and CPU-only")
    with tempfile.TemporaryFile() as stream:
        worker = multiprocessing.get_context("fork").Process(
            target=_child, args=(stream, label, cuda, operation))
        worker.start()
        worker.join()
        if worker.exitcode:
            raise RuntimeError(f"{label}: worker exit {worker.exitcode}; see run.log")
        stream.seek(0)
        kind, payload = pickle.load(stream)
        if kind == "FloatingPointError":
            raise ChildNumericalError(f"{label}: {payload}")
        if kind != "ok":
            raise RuntimeError(f"{label}: invalid child response")
        return payload


class ChildNumericalError(FloatingPointError):
    """Only raised for a clean child exit with an explicit numerical failure."""


def benchmark(dry):
    return isolated("benchmark", not dry, lambda check:
                    p3_preflight.run_synthetic_preflight(
                        device="cpu" if dry else "cuda", batch_size=8 if dry else 256,
                        timed_steps=3 if dry else 50))


def fit_once(arm, kwargs):
    label = f"{arm}/{kwargs['checkpoint_path']}"
    for attempt in (1, 2):
        print(label, "seed", kwargs["seed"], "attempt", attempt, flush=True)
        try:
            result = isolated(label, kwargs["device"] == "cuda", lambda check:
                              p3_model._train_predict_seed_once(
                                  arm=arm, runtime_check=check, **kwargs))
        except ChildNumericalError as exc:
            print("FloatingPointError", exc, flush=True)
            if attempt == 2:
                raise ChildNumericalError(f"{exc}; attempts=2") from exc
            continue
        result[2].update(numerical_retry_count=attempt - 1, attempt_count=attempt)
        print("finished", label, flush=True)
        return result
