"""Check four public archives and project their existing tables. No scoring or fitting."""
import argparse
import csv
import hashlib
import io
import json
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

ARCHIVES = {
    "paper11_tsb_v1.zip": "25b8d195a9bbaa1e24fd333d3ecccaf553f1bad7a0a729798604cb251968e06b",
    "nf_v1_tsb_v1.zip": "c082c159f9efde58d5c79e53e27a3c1b8abb66777221463756a081acbe7e3f96",
    "paper11_all.zip": "99d7ff928cca02fb984ac31165143685e14d8dac2ea8eeff9dc945262258cccf",
    "nf_v1_results.zip": "6a39fee8cd92c28c20838b350f5d5a8b35b47d5dfea9adac277d1a9bfe7de639",
}
SPEC = Path(__file__).resolve().parents[1]
ALIASES = json.loads((SPEC / "protocol.json").read_bytes())["aliases"]
ARM = "method seed direction"
FIXED = ARM + " alpha"
KEY = "source " + FIXED
RISK = ("series TP FP FN alerts inside outside normal_points pure_normal_series "
        "pure_normal_alerted pure_normal_fp missed_all_series one_events one_covered "
        "one_peak two60_events two60_covered two60_peak tail_coverage_diff")
FIRST = {"0", "26011"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        h.update(block)
    return h.hexdigest()


def checked(dir_, name, stack):
    path = dir_ / name
    with path.open("rb") as stream:
        require(digest(stream) == ARCHIVES[name], name)
    z = stack.enter_context(ZipFile(path))
    lines = z.read("SHA256SUMS").decode().splitlines()
    names = z.namelist()
    require(len(names) == len(set(names)) == len(lines) + 1, "member count")
    require(set(names) == {s[66:] for s in lines} | {"SHA256SUMS"}, "members")
    for line in lines:
        with z.open(line[66:]) as f:
            require(digest(f) == line[:64], line[66:])
    print(name, "OK")
    return z


def rows(z, name):
    with z.open(name + ".csv") as stream:
        for r in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8", newline="")):
            for field in ("method", "ref_method"):
                if field in r:
                    r[field] = ALIASES.get(r[field], r[field])
            yield r


def key(r, columns):
    return tuple(r[c] for c in columns.split())


def take(r, columns):
    return {c: r[c] for c in columns.split()}


def index(records, cols):
    d = {}
    for r in records:
        k = key(r, cols)
        require(k not in d, k)
        d[k] = r
    return d


def export(out, name, records):
    with (out / (name + ".csv")).open("x", encoding="utf-8", newline="") as f:
        writer = None
        for r in records:
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(r), lineterminator="\n")
                writer.writeheader()
            require(list(r) == writer.fieldnames, name)
            writer.writerow(r)
        require(writer is not None, name)


def check_versions(paper, synth, author, original):
    for z in (paper, synth):
        for name in ("tsb_score.py", "lab_check.py", "upstream.sha256", "protocol.json"):
            require(z.read("code/" + name) == (SPEC / name).read_bytes(), name)
        require(z.read("protocol.json") == z.read("code/protocol.json"), "protocol")
        require(not list(rows(z, "errors")), "reported errors")
    p = json.loads(paper.read("checks.json"))["inputs"]["P11"]
    a = json.loads(author.read("checks.json"))
    require(p["predictions"]["sha256"] == a["predictions_sha256"], "predictions")
    require(p["registry"]["sha256"] == [a["registry_sha256"]], "weights registry")
    for k in ["nf_code", "v2_code"]:
        require(p["code"][k] == a[k], k)
    require(p["code"]["runner_run_py"] == a["runner_sha256"], "PAPER11 runner")
    n = json.loads(synth.read("checks.json"))
    for b, info in n["inputs"].items():
        rec = info["integrity"]
        for name in ("seal", "manifest"):
            ext = ".json" if name == "seal" else ".csv"
            with original.open(b + "/" + name + ext) as f:
                require(digest(f) == rec[name + "_sha256"], name)
        for name, h in rec["predictions"].items():
            with original.open(b + "/predictions/" + name) as f:
                require(digest(f) == h["sha256"] == h["seal"], name)
    with synth.open("per_series.csv.gz") as f:
        require(digest(f) == n["per_series_sha256"], "synthetic series")


def check_counts(risk, author):
    prior = index(rows(author, "counts"), KEY)
    fixed = index(rows(author, "fixed"), FIXED)
    require(len(prior) == 2178 and len(fixed) == 198, "PAPER11 inventory")
    require(set(risk) == set(prior) | {("ALL", *k) for k in fixed}, "PAPER11 keys")
    for k, r in risk.items():
        ref = fixed[k[1:]] if k[0] == "ALL" else prior[k]
        for field in RISK.split() + ["events", "tp11"]:
            source = {"pure_normal_series": "normal_n", "pure_normal_alerted": "normal_alerted",
                      "pure_normal_fp": "normal_fp"}.get(field, field)
            if source in ref:
                require(ref[source] == r[field], (k, field))
        if k[1] in ("N0", "N1", "V2"):
            for ref in ("N0", "N1", "V2"):
                other = risk[k[0], ref, *k[2:]]
                for v in ("one_covered", "one_peak", "two60_covered", "two60_peak"):
                    require(r[v + "_new_only_vs_" + ref] == other[v + "_old_only_vs_" + k[1]], k)
    return prior, fixed


def project(paper, author, out):
    risk = index(rows(paper, "risk_and_peaks"), KEY)
    prior, fixed = check_counts(risk, author)
    best = index(rows(author, "macro"), ARM)
    selected = index(rows(author, "selected"), "source " + ARM)
    metrics = "source " + ARM + " mode alpha metric"
    macro = index(rows(paper, "macro"), metrics)
    detail = index(rows(paper, "by_group"), metrics)
    subset = index(rows(paper, "subset_macro"), "scope " + metrics)
    cuts = index(rows(paper, "subset_risk_and_peaks"), "scope " + KEY)

    def score(t, k, alpha):
        return {metric: t[*k, mode, a, metric]["value"]
                for mode, a, mets in [("rank", "", ["VUS-PR", "AUC-PR"]),
                                      ("fixed", alpha, ["Standard-F1", "R-based-F1", "VUS-F"])]
                for metric in mets}

    def combined(all_groups):
        for k, r in risk.items():
            src, *arm, alpha = k
            if (src == "ALL") != all_groups or (not all_groups and r["seed"] not in FIRST):
                continue
            u = take(r, KEY)
            if all_groups:
                u.update(score(macro, ("equal_group", *arm), alpha))
                u["series_VUS-PR"] = macro["equal_series", *arm, "rank", "", "VUS-PR"]["value"]
                u["author_F1max"] = best[tuple(arm)]["F1max"]
                u["match_F1max"] = best[tuple(arm)]["match_F1max"]
                u["author_fixed"] = fixed[tuple(k[1:])]["F1"]
            else:
                u.update(score(detail, k[:-1], alpha))
                s = selected[k[:-1]]
                u.update(author_F1max=s["F1"], best_alpha=s["alpha"], author_fixed=prior[k]["F1"])
                u.update(take(prior[k], "covered repeated tp11"))
                u.update({c: v for c, v in r.items() if c.endswith("_vs_V2")})
            yield {**u, **take(r, RISK)}

    def slices():
        for k, r in cuts.items():
            if r["source"] == "ALL":
                yield {**take(r, "scope " + FIXED), **score(subset, (k[0], "equal_group", *k[2:-1]), k[-1]),
                       **take(r, RISK), **{c: v for c, v in r.items() if c.endswith("_vs_N0")}}

    export(out, "paper11", combined(True))
    export(out, "sources", combined(False))
    export(out, "subsets", slices())
    export(out, "exchanges", (r for r in risk.values() if r["source"] == "ALL"
                              and r["direction"] == "Bi" and r["alpha"] == "0.1"))
    export(out, "tsb_intervals", (r for r in rows(paper, "stability") if r["ref_method"] == "N0"
                                  or r["seed"] in FIRST or (r["method"] == "N6" and r["ref_method"] == "V2")))
    export(out, "author_intervals", (r for r in rows(author, "contrasts")
                                     if r["ref_method"] == "N0" or r["seed"] in FIRST))
    export(out, "rank_and_oracle", (r for r in macro.values() if r["mode"] in ("rank", "oracle")
                                     and r["source"] == "equal_group" and r["seed"] in FIRST))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    with ExitStack() as stack:
        p, n, a, o = (checked(args.archives, f, stack) for f in ARCHIVES)
        check_versions(p, n, a, o)
        project(p, a, args.out)
        export(args.out, "n2_registry", (r for r in rows(o, "model_registry") if r["model"] == "N2"))
        export(args.out, "synthetic_intervals", (r for r in rows(n, "stability") if r["scope"] == "S"
                and r["seed"] in FIRST and r["direction"] == r["ref_direction"] == "Bi"
                and r["metric"] in ("VUS-PR", "VUS-F")))
        export(args.out, "synthetic", (r for r in rows(n, "macro") if r["source"] == "equal_group"
                and r["direction"] == "Bi" and r["seed"] in FIRST and r["scope"] in ("S", "CLOSE3", "Q4")
                and (r["metric"] == "VUS-PR" or (r["alpha"] == "0.1" and r["metric"] == "VUS-F"))))


if __name__ == "__main__":
    main()
