"""v2 prompts, schemas and strict parser (PROMPTS.md). Templates are cut from the pinned plan and checked by SHA-256.

    $PY -B vlm2.py extract      write code/prompts2/ once from $VPLAN
"""
import hashlib, json, os, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIR = HERE / "prompts2"
KIND = dict(R1="R1", FR1="R1", R2="R2", FR2="R2", smokeR2="R2", G="G", FG="G", smokeG="G", L="L", FL="L", smokeL="L")
BLOCKS = dict(R1=("v1:1", "v1:2"), R2=("v1:1", "v2:2"), G=("v2:1", "v2:3"), L=("v2:1", "v2:4"))
TECH = ("invalid", "no_http", "timeout", "other")
PROMPT_VERSION = "vlm_parallel_v2/PROMPTS.md@ebc827ce"
CHANGES = ("missing", "extra", "displaced", "sustained")


def sha(b):
    return hashlib.sha256(b.encode() if isinstance(b, str) else b).hexdigest()


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"))


def extract():
    plan = Path(os.environ["VPLAN"])
    proto = json.loads((plan / "protocol.json").read_text())
    DIR.mkdir()
    for v, p in (("v1", plan / "../vlm_parallel_v1"), ("v2", plan)):
        for i, t in enumerate(re.findall(r"~~~text\n(.*?)~~~", (p / "PROMPTS.md").read_text(encoding="utf-8"), re.S), 1):
            k = f"{v}:{i}"
            if k in proto["vlm"]["template_sha256"]:
                (DIR / f"{v}_{i}.txt").write_bytes(t.encode())
    s = dict(R1=json.loads((plan / "../vlm_parallel_v1/protocol.json").read_text())["vlm"]["schemas"]["R"], R2=proto["vlm"]["schema_R2"],
             G=proto["vlm"]["schema_G"], L=proto["vlm"]["schema_L_by_count"])
    (DIR / "schemas.json").write_text(json.dumps(s, indent=1, sort_keys=True) + "\n")
    (DIR / "template_sha256.json").write_text(json.dumps(proto["vlm"]["template_sha256"], indent=1, sort_keys=True) + "\n")


_T, _S = {}, {}


def _load():
    if not _T:
        for k, h in json.loads((DIR / "template_sha256.json").read_text()).items():
            b = (DIR / (k.replace(":", "_") + ".txt")).read_bytes()
            if sha(b) != h or not b.endswith(b"\n") or b.endswith(b"\n\n"):
                raise ValueError("prompt template differs from the plan: " + k)
            _T[k] = b.decode()
        _S.update(json.loads((DIR / "schemas.json").read_text()))


def system_text(task):
    _load()
    return _T[BLOCKS[KIND[task]][0]]


def user_text(task, ids=()):
    _load()
    t = _T[BLOCKS[KIND[task]][1]]
    if KIND[task] == "L":
        if list(ids) != [f"b{i + 1}" for i in range(len(ids))] or not 1 <= len(ids) <= 3:
            raise ValueError("bad ids")
        return t.replace("{ids}", ", ".join(ids))
    return t


def schema(task, ids=()):
    _load()
    k = KIND[task]
    return _S["L"][str(len(ids))] if k == "L" else _S[k]


def _nodup(pairs):
    if len({k for k, _ in pairs}) != len(pairs):
        raise KeyError("duplicate")
    return dict(pairs)


def parse_text(text, task, ids=()):
    """-> (object or None, status, detail); status: ok, abstain, conflict, contradiction, invalid."""
    if text is None or not text.strip():
        return None, "invalid", "EMPTY"
    try:
        o, end = json.JSONDecoder(object_pairs_hook=_nodup).raw_decode(text.strip())
    except KeyError:
        return None, "invalid", "DUPLICATE_KEY"
    except ValueError:
        return None, "invalid", "NOT_JSON"
    if text.strip()[end:].strip():
        return None, "invalid", "TRAILING_TEXT"
    s = schema(task, ids)
    if not isinstance(o, dict) or set(o) != set(s["required"]):
        return None, "invalid", "KEYS"
    for k, v in o.items():
        if not isinstance(v, str) or v not in s["properties"][k]["enum"]:
            return None, "invalid", "UNKNOWN_CODE:" + k
    k = KIND[task]
    if "unsure" in o.values():
        bad = k == "L" and not (o["choice"] == "unsure" and o["recovery"] == "unsure")
        return o, "contradiction" if bad else "abstain", ""
    if k == "R1":
        ok = (o["b1"], o["b2"], o["extra"]) in (("match", "match", "no"), ("mismatch", "mismatch", "yes"))
    elif k == "R2":
        if o["context"] == "conflict":
            return o, "conflict", ""
        ok = action(o, task) != 0
    elif k == "G":
        ok = o["candidate"] == "unsupported" or o["gap"] == "returned"
    else:
        ok = o["recovery"] == ("no" if o["choice"] == "none" else "yes")
    return o, "ok" if ok else "contradiction", ""


def action(o, task, id_map=None):
    """R1/R2: e in {-1, 0, 1}. G: 1 = add. L: chosen position or None."""
    k = KIND[task]
    if k == "L":
        return None if o is None or o["choice"] not in (id_map or {}) or o["recovery"] != "yes" else int(id_map[o["choice"]])
    if o is None:
        return 0
    if k == "R1":
        return {("match", "match", "no"): -1, ("mismatch", "mismatch", "yes"): 1}.get((o["b1"], o["b2"], o["extra"]), 0)
    if k == "R2":
        if o["context"] != "agree" or o["b1"] != o["b2"]:
            return 0
        return -1 if o["b1"] == "match" and o["change"] == "same" else 1 if o["b1"] == "mismatch" and o["change"] in CHANGES else 0
    return int((o["anchor"], o["gap"], o["candidate"]) == ("credible", "returned", "supported"))


if __name__ == "__main__":
    if sys.argv[1:] == ["extract"]:
        extract(); _load(); print("PROMPTS_OK", sorted(p.name for p in DIR.iterdir()))
