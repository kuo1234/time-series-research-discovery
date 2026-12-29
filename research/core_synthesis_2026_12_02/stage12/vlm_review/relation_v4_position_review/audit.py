"""Independent arithmetic on the public REL4 position archive. Requires NumPy."""
import csv
import io
import json
import sys
from collections import defaultdict
from hashlib import sha256
from math import comb
from pathlib import Path
from zipfile import ZipFile

import numpy as np


PIN = "469fefb273d6836e7d0daae3c0b4d97599f54f93cf68419a32442293ec3e088c"
REV = "7e650d0498c9858b9d139e95e96216ca6a57e46f"
PREFIX = "rel4_position_cpu_v1/"
PANEL = "Full822"
NAMES = [f"S{i:02d}" for i in range(23)]


def check(condition, key):
    if not condition:
        raise ValueError(key)


def read_archive(path):
    check(sha256(path.read_bytes()).hexdigest() == PIN ==
          Path(str(path) + ".sha256").read_text().split()[0], "archive checksum")
    with ZipFile(path) as z:
        names = z.namelist()
        check(len(names) == len(set(names)) and z.testzip() is None, "duplicate or CRC")
        check(all(n.startswith(PREFIX) and ".." not in Path(n).parts for n in names), "paths")
        data = {n[len(PREFIX):]: z.read(n) for n in names if not n.endswith("/")}
    lines = data.pop("SHA256SUMS").decode().splitlines()
    expected = {n: h for h, n in (r.split("  ", 1) for r in lines)}
    check(len(lines) == len(data) == 44 and
          expected == {n: sha256(b).hexdigest() for n, b in data.items()}, "members")
    m = json.loads(data["manifest.json"])
    check(m["commit"] == REV and m["announcement"] == 8144749277, "revision")
    check(m["freeze"] == "3afc84ae9dd9b1290228e6123af8f2a0d26897204fdd4941d5072c09d14dd990"
          and m["blind"] == "936e6889585eac39b2f8e3b38ec064cc71f5aa5a66e5aab54967961f4922bcef", "PR pins")
    check(m["freeze_utc"] < m["blind_utc"] < m["posted_utc"] == 1798447692 <
          m["open_utc"] < m["a1_utc"] < m["analysis_utc"], "ordering")
    check(m["requests"] == m["official_changes"] == 0 and m["D"] == "NOT_RUN", "scope")
    check(set(m["identical_to_V"].values()) == {822}, "declared agreement")
    print("Verified", REV, "44 members, requests=0, D=NOT_RUN")
    return data


def rows(data, table):
    stream = io.TextIOWrapper(io.BytesIO(data[table + ".csv"]), encoding="utf-8-sig")
    yield from csv.DictReader(stream)


def source_totals(data):
    raw = defaultdict(dict)
    counts = {}
    for table in ("source", "attribution_source"):
        for row in rows(data, table):
            if row["panel"] != PANEL:
                continue
            source, n = row["source"], int(row["n"])
            check(counts.setdefault(source, n) == n and n > 0, "sample sizes")
            if table == "source":
                pairs = [((row["table"], row["arm"], row["measure"]), row["total"])]
            else:
                pairs = [(("attribution", "", k), v) for k, v in row.items()
                         if k not in {"panel", "source", "n"}]
            for key, value in pairs:
                check(source not in raw[key], ("duplicate", key))
                raw[key][source] = value
    check(sorted(counts) == NAMES and sum(counts.values()) == 822, "panel")
    sizes = np.array([counts[s] for s in NAMES])
    refs = {}
    for table in sorted({t for t, _, _ in raw}):
        for row in rows(data, table):
            if row["panel"] == PANEL:
                key = table, row.get("arm", "")
                check(key not in refs, ("duplicate arm", key))
                refs[key] = row

    def get(t, a, k):
        vector = np.array([int(raw[t, a, k][s]) for s in NAMES])
        check(vector.min() >= 0 and vector.sum() == int(refs[t, a][k]), (t, a, k))
        return vector
    return get, sizes


def opportunity_distribution(counts, population, draws):
    """Exact without-replacement distribution of represented opportunity sources."""
    # Each file with a positive upper-bound gap belongs to one source.
    states = {(0, 0): 1}
    for n in map(int, counts):
        if not n:
            continue
        new = defaultdict(int)
        for (used, distinct), ways in states.items():
            for j in range(min(n, draws - used) + 1):
                new[used + j, distinct + (j > 0)] += ways * comb(n, j)
        states = new
    rest = population - int(sum(counts))
    result = defaultdict(int)
    for (used, distinct), ways in states.items():
        result[distinct] += ways * comb(rest, draws - used)
    total = comb(population, draws)
    check(sum(result.values()) == total, "sampling weights")
    return result[0] / total, sum(w for n, w in result.items() if n >= 3) / total


def audit(data):
    g, size = source_totals(data)

    def cap(a, key="single"):
        return g("capacity", "O_safe/" + a, key)

    def forced(k):
        return g("ties", "forced", k)

    def att(k):
        return g("attribution", "", k)

    def show(label, v):
        check(not np.any(v[~active]), label)
        print(f"{label:30s} {v.sum():4d}", *(f"{x:4d}" for x in v[active]))

    active = g("index", "grid", "visible") > 0
    print("Active sources:", *(s for s, keep in zip(NAMES, active) if keep))
    print("Counts below: total, then active sources in that order")
    tested, close, double = forced("tested"), forced("near1"), forced("blocked_both")
    blocked = tested - forced("no_block")
    check(np.array_equal(tested, g("paid", "V", "loss_single")), "loss")
    check(np.array_equal(close, g("near", "V_paired1", "pairs")), "radius one")
    check(np.array_equal(forced("blocked1") + forced("blocked2"), blocked + double),
          "a removed mark has at most two blockers")
    # Both sets are contained in the events having at least one blocker.
    width3 = np.maximum(0, close + double - blocked)
    # If the nearest other event is at least two normal samples away,
    # both flanking marks within two ticks must be normal.
    normal_pair = np.maximum(0, width3 - forced("gap_1"))
    for key, values in [("V loss", tested), ("nearest V at 1", close),
                        ("both sides within 2", double), ("width 3 lower", width3),
                        ("width 3 both normal lower", normal_pair)]:
        show(key, values)
    far = g("near", "missing_nearest", "over2")
    outside = att("outside")
    # A mandatory O singleton within two ticks cannot block a far target.
    check(np.array_equal(outside, att("possible") + att("direct_spacing") +
                         att("other_infeasible")), "forced accounting")
    near_eligible = outside - far - att("direct_spacing")
    check((near_eligible >= 0).all(), "spacing")
    extra_min = g("capacity", "outside/min", "z")
    extra_max = g("capacity", "outside/max", "z")
    safe_witness = cap("full", "z")
    check((cap("full") == g("capacity", "O_free/full", "single")).all(), "same S")
    check(((extra_min <= safe_witness) & (safe_witness <= extra_max)).all(), "witness")
    for key, values in [
            ("outside U", outside), ("far (>2 from O)", far),
            ("far individually feasible min", np.maximum(0, far - att("other_infeasible"))),
            ("far individually feasible max", np.minimum(far, att("possible"))),
            ("far in any maximum lower", np.maximum(0, extra_min - near_eligible)),
            ("far in any maximum upper", np.minimum(far, extra_max)),
            ("far in safe witness lower", np.maximum(0, safe_witness - near_eligible)),
            ("far in safe witness upper", np.minimum(far, safe_witness)),
            ("required outside U", g("witness_checks", "solver", "required")),
            ("V2 proposed outside", att("proposed")), ("V2 in some safe U optimum", att("U_optimal")),
            ("V2 outside in safe witness", cap("U_V2", "z")), ("paid by U_V2", att("paid_U"))]:
        show(key, values)

    peers = ["U_" + name + "2" for name in ("V", "ink", "local", "L", "radius", "uniform")]
    check(max(peers, key=lambda a: cap(a).sum()) == "U_V2", "prespecified tie order")
    for a in ["O", "U", "U_V1", *peers, "U_near2", "U_free1", "full"]:
        show("S: " + a, cap(a))
    for a in ("U", "U_V2", "U_near2", "U_free1"):
        show("full minus " + a, cap("full") - cap(a))
    for a in ("O", "V", "O_V2", "U_V2", "guard_U_V2"):
        def paid(k):
            return g("paid", a, k)
        check((paid("normal") + paid("repeat") + paid("new") == 25 * size).all(), a)
        print(a, "exact/gain/loss/normal/repeat/edges/dense loss",
              *(paid(k).sum() for k in ("single", "gain_single", "loss_single", "normal", "repeat")),
              *(g("guards", a, k).sum() for k in ("edge_loss", "dense_loss")))
    for a in ("V1", "V2", "radius2"):
        print(a, "outside/exact outside/normal/coexistent windows",
              *(g("supply", a, k).sum() for k in ("outside", "outside_single", "normal", "together")))
    check((g("supply", "V2", "outside_single") == att("proposed")).all(), "proposals")
    check((g("supply", "V1", "outside_single") + att("second") == att("proposed")).all(), "second")

    samples = np.random.Generator(np.random.PCG64(4218430)).integers(23, size=(10000, 23))
    print("Exploratory cluster bootstrap: file mean [lo hi], equal source [lo hi], outside S17-19")
    for a in ("U", "U_V2", "U_near2", "U_free1"):
        d = cap("full") - cap(a)
        check((d >= 0).all(), "nested pools")
        boot = d[samples].sum(1) / size[samples].sum(1)
        eq = d / size
        values = [d.sum() / size.sum(), *np.quantile(boot, [.025, .975]),
                  eq.mean(), *np.quantile(eq[samples].mean(1), [.025, .975])]
        print("full minus", a, *(f"{x:.8f}" for x in values), d.sum() - d[17:20].sum())
        if a not in ("U", "U_V2"):
            continue
        ref, = (r for r in rows(data, "paired")
                if (r["panel"], r["table"], r["arm"], r["reference"], r["measure"]) ==
                (PANEL, "capacity", "O_safe/full", "O_safe/" + a, "single"))
        cols = ("file_mean", "lo", "hi", "source_mean", "source_lo", "source_hi")
        check(np.allclose(values, [float(ref[c]) for c in cols], atol=1e-10, rtol=0), "CI")
        counts = cap(a, "remaining_files")
        check((counts <= d).all() and (counts <= size).all(), "opportunity strata")
        show("opportunity files", counts)
        for k in (24, 72, 96):
            p0, p3 = opportunity_distribution(counts, 822, k)
            print(f"  SRS {k}: E[gap]={k*d.sum()/822:.4f}, P(no opportunity)={p0:.6f},"
                  f" P(>=3 opportunity sources)={p3:.6f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 -IB audit.py /path/to/rel4_position_cpu_v1.zip")
    audit(read_archive(Path(sys.argv[1])))
