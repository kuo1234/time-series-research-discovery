"""Pinned external series. Separate the value projection from annotation parsing."""

import hashlib
import struct
import subprocess
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE = "https://www.thedatum.org/datasets/TSB-UAD-Public"
V1 = "ff4aa83a5a111835d410d962152e8dbebcda1039b778bae45b6b9c3f46dd49a1"
# ZIP local record ranges, inclusive, with room for local header.
V2 = {
    "CreditCard": (
        "TSB-UAD-Public-v2/CreditCard/processed_phpKo8OWT_col_1.csv",
        215381687,
        217836325,
        "564d7d181a629a598e0fadb4da97ac0a9552ebd79d5e1ef1dba11d8cc0ced857",
    ),
    "GECCO": (
        "TSB-UAD-Public-v2/GECCO/processed_1_gecco2018_water_quality_col_2.csv",
        674009271,
        674054325,
        "884f3b7aab4986a127799e4af87a48533addac3aa5e8e81064e5a6eed96a9918",
    ),
}
SOURCES = ["Dodgers", "Genesis", "Occupancy", "SensorScope", "CreditCard", "GECCO"]
FAMILIES = ["sin", "square", "chirp", "ar"]
LENGTHS = (1440, 2880, 5760)
WIDTHS = (1, 2, 8, 24, 60, 120)
SEED = 61987123


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(folder):
    folder.mkdir(exist_ok=True, parents=True)
    cmd = ["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "3"]
    path = folder / "public.zip"
    if not path.exists():
        tmp = folder / "public.part"
        subprocess.run([*cmd, BASE + ".zip", "-o", str(tmp)], check=True)
        assert digest(tmp) == V1
        tmp.replace(path)
    assert digest(path) == V1
    for family, (name, a, b, h) in V2.items():
        src = folder / (family + ".csv")
        if not src.exists():
            full = folder / "public2.zip"
            if full.exists():
                with zipfile.ZipFile(full) as archive:
                    raw = archive.read(name)
            else:
                res = subprocess.run(
                    [
                        *cmd,
                        "--max-filesize",
                        "4000000",
                        "--range",
                        f"{a}-{b}",
                        BASE + "-v2.zip",
                    ],
                    check=True,
                    capture_output=True,
                )
                raw = unpack(res.stdout, name, b - a + 1)
            assert sha(raw) == h
            src.write_bytes(raw)
        assert digest(src) == h


def unpack(data, name, length):
    assert len(data) == length and data[:4] == b"PK\x03\x04"
    n, e = struct.unpack_from("<HH", data, 26)
    assert data[30 : 30 + n].decode() == name
    return zlib.decompress(data[30 + n + e :], -15)


def real(folder, labels=False):
    path = folder / "public.zip"
    assert digest(path) == V1
    with zipfile.ZipFile(path) as bundle:
        for source in SOURCES:
            if source in V2:
                names = [V2[source][0]]
            else:
                names = sorted(
                    k
                    for k in bundle.namelist()
                    if k.startswith("TSB-UAD-Public/" + source + "/")
                    and k.endswith(".out")
                )
            for name in names:
                if source in V2:
                    raw = (folder / (source + ".csv")).read_bytes()
                    assert sha(raw) == V2[source][-1]
                else:
                    raw = bundle.read(name)
                lines = raw.splitlines()[int(source in V2) :]
                assert all(line.count(b",") == 1 for line in lines)
                x = np.array([line.partition(b",")[0] for line in lines], dtype="<f8")
                assert (
                    x.ndim == 1
                    and len(x) >= 660
                    and np.isfinite(x).all()
                    and x.std() > 0
                )
                y = None
                if labels:
                    flags = [line.rpartition(b",")[2].strip().lower() for line in lines]
                    boolean = {b"true": 1, b"false": 0}
                    y = np.array([boolean.get(v, v) for v in flags], float)
                    assert np.isin(y, [0, 1]).all()
                    y = y.astype(bool)
                yield info(source, name, x, sha(raw)), x, y


def info(source, name, x, raw):
    return {
        "source": source,
        "key": sha(name.encode())[:24],
        "T": len(x),
        "windows": 1 + (len(x) - 240) // 60,
        "input_sha": sha(x.tobytes()),
        "file_sha": raw,
    }


def stress():
    # Matched, independent backgrounds. Exactly one deterministic injection
    # and one untouched control per pair. Only the value array is encoded.
    for family in FAMILIES:
        for n in LENGTHS:
            for i in range(24):
                name = f"test/{family}/{n}/{i}"
                rng = np.random.default_rng([SEED, FAMILIES.index(family), n, i])
                t = np.arange(n, dtype=float)
                phase = 2 * np.pi * t / rng.integers(43, 156) + rng.uniform(
                    0, 2 * np.pi
                )
                x = rng.normal(0, 0.16, n)
                if family == "sin":
                    x += np.sin(phase) + 0.3 * np.cos(phase * 2)
                elif family == "square":
                    x += np.sign(np.cos(phase))
                elif family == "chirp":
                    x += np.sin(phase * (1 + 0.55 * t / n)) + 0.6 * t / n
                else:
                    for j in range(1, n):
                        x[j] += 0.91 * x[j - 1]
                width = WIDTHS[i % 6]
                start = int(rng.integers(240, n - width - 239))
                delta = (
                    (1 if i < 12 else -1) * (2 if (i // 6) % 2 == 0 else 4) * x.std()
                )
                for flag in (0, 1):
                    v = x.copy()
                    y = np.zeros(n, bool)
                    if flag:
                        v[start : start + width] += delta
                        y[start : start + width] = 1
                    meta = info(family, name + "/" + str(flag), v, "generated")
                    meta.update(pair=sha(name.encode())[:24])
                    yield meta, v, y


def inputs(folder, labels=False):
    actual = []
    for r, x, y in real(folder, labels):
        actual.append(r)
        yield {**r, "cohort": "external", "pair": r["key"]}, x, y
    pd.testing.assert_frame_equal(
        pd.DataFrame(actual), pd.read_csv(ROOT / "external.csv"), check_dtype=False
    )
    for r, x, y in stress():
        yield {**r, "cohort": "stress"}, x, y if labels else None
