"""Verify and re-score a synthetic v4 return using trusted local files, no ZIP code."""
import csv
import gzip
import io
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from batch import FILES, csv_bytes
from suite import CFG, HERE, MAIN, diagnostics, digest, encode, jobs, meaning, next_arms, score


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_stage(z, stage, arms):
    def obj(name):
        return json.loads(z.read(stage + "/" + name + ".json"))

    raw = gzip.decompress(z.read(stage + "/answers.csv.gz"))
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    design = sorted(jobs(stage, arms), key=lambda q: digest("send/" + q["qid"]))
    require(len(rows) == len(design), "view count")
    by_id = {}
    for row, q in zip(rows, design):
        for k in ("f", "b", "view"):
            row[k] = int(row[k])
        require(all(row[k] == q[k] for k in q), "input mapping")
        for k in ("file", "image_sha256", "body_sha256"):
            q[k] = row[k]
        require(row["answer"] in CFG["prompts"][q["prompt"]]["answers"] + ["!INVALID", "!TRANSPORT"],
                "unrecognized code")
        require(row["meaning"] == meaning(q, row["answer"]), "wrong mapping")
        key = row["qid"] if stage == "REPEAT" else row["body_sha256"]
        fingerprint = tuple(row[k] for k in ("answer", "body_sha256", "image_sha256", "text_sha256", "utc"))
        require(key == row["request_id"] and by_id.setdefault(key, fingerprint) == fingerprint, "shared receipt")
    require(obj("queue") == dict(arms=list(arms), count=len(rows), sha256=digest(encode(design))), "queue seal")
    require(obj("totals") == dict(logical=len(rows), images=len({r["image_sha256"] for r in rows}),
                                  bodies=len({r["body_sha256"] for r in rows}), requests=len(by_id),
                                  answers=Counter(r["answer"] for r in rows)), "totals")
    for h in {q["image_sha256"] for q in design if q["f"] == q["b"] == 0 and q["view"] < 2}:
        require(digest(z.read(f"{stage}/examples/{h}.png")) == h, "wrong example")
    if stage == "REPEAT":
        counts = defaultdict(Counter)
        for r in rows:
            require(not r["answer"].startswith("!"), "failed technical repeat")
            counts[r["case"] + ("_serial" if r["view"] < 8 else "_parallel")][r["answer"]] += 1
        require(all(len({r["body_sha256"] for r in rows if r["case"] == c}) == 1
                    for c in ("blank", "000", "100")), "replicate bodies differ")
        result = dict(counts)
    else:
        result = score(stage, arms, rows)
        require(csv_bytes(diagnostics(rows)) == z.read(stage + "/diagnostics.csv"), "diagnostics")
    require(result == obj("decision"), "stage decision")
    return result


def verify(path):
    raw = path.read_bytes()
    require(digest(raw) == Path(str(path) + ".sha256").read_text().split()[0], "outer SHA-256")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.namelist()
        require(len(set(names)) == len(names), "duplicate entries")
        sums = z.read("SHA256SUMS").decode().splitlines()
        require(sorted(sums) == sorted(f"{digest(z.read(n))}  {n}" for n in names if n != "SHA256SUMS"), "manifest")
        freeze = json.loads(z.read("freeze.json"))
        for f in FILES:
            require(z.read("code/" + f) == (HERE / f).read_bytes(), "not this protocol revision")
            require(freeze["code"][f] == digest(z.read("code/" + f)), "code freeze")
        read_stage(z, "REPEAT", MAIN)
        screen = read_stage(z, "SCREEN", MAIN)
        chosen = next_arms(screen)
        passed = [k for k, v in screen.items() if v["passed"]]
        status, confirmed = "STOP_SCREEN", []
        if chosen and not freeze["screen_only"]:
            check = read_stage(z, "CHECK", chosen)
            confirmed = [k for k in passed if check[k]["passed"]]
            status = "SYNTHETIC_ONLY" if confirmed else "STOP_CHECK"
        else:
            require(not any(n.startswith("CHECK/") for n in names), "unexpected follow-up")
            if chosen:
                status = "DEFERRED_CHECK"
        expected = dict(screen_pass=passed, nominated=list(chosen), status=status, confirmed=confirmed)
        require(expected == json.loads(z.read("summary.json")), "inconsistent progression")
        return expected


if __name__ == "__main__":
    print("VERIFIED", verify(Path(sys.argv[1])))
