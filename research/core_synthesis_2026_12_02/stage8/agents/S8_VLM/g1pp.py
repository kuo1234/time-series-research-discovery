"""Lab2 G1 double-prime prompt exploration and one held-out evaluation."""
from itertools import combinations
import json
import os
from pathlib import Path
from statistics import mean
import sys
import time
from urllib.request import Request, urlopen

import g1prime_a4_client_once as client
import g1prime_a4_analysis as metrics

ROOT = Path(__file__).resolve().parent
GEO = Path.home() / "geo_pilot"
sys.path.insert(0, str(client.SOURCE))
import build_packet_manifest as sampler
from build_recall_manifest_v2 import build_candidate_layers
from g0_ledger import select_fixed_candidates
from g1prime_contract import SYSTEM_PROMPT, make_request, parse_exact_k, fallback_b0
from profile_g1prime_processor_qwen4 import _numeric_evidence, _render_images

SEED = 20261214
TASK = (
    "You are a time-series anomaly detection analyst. Each candidate is a time interval. "
    "Identify intervals most likely to contain a real anomaly. The whole-series chart "
    "shows the global context and marked candidates. Each independently scaled crop "
    "highlights one interval with up to 240 samples of context on either side. "
    "Compare shape and dynamics to normal patterns, not just amplitude. "
)
FIELDS = (
    "candidate_id links the interval and crop; evidence_id identifies its measurements. "
    "reference_n counts finite samples in the surrounding context excluding the interval. "
    "reference_median is its typical level, reference_mad the median absolute deviation, "
    "reference_iqr the interquartile range. max_abs_robust_z is the largest absolute "
    "departure inside the interval from that median, scaled by 1.4826*MAD (IQR/1.349 "
    "if MAD is zero). Larger means more extreme, not necessarily anomalous. "
    "missing_fraction is the missing share inside the interval. Null means unavailable. "
)
RANK = (
    "Tier T1 denotes current alerts at 1% budget, T2 additional candidates at 5%. "
    "pcw_rank is the descending rank of the PCW window mean among retained candidates "
    "(1 strongest). Use it as a prior, not ground truth. "
)
CHOOSE = (
    "Choose exactly k distinct IDs most likely to contain anomalies. If evidence is "
    "insufficient, keep the listed baseline alerts. Return only JSON "
    '{"selected_candidate_ids":["..."]}.'
)
PROMPTS = {
    "P0": SYSTEM_PROMPT, "P1": TASK + CHOOSE, "P2": TASK + FIELDS + CHOOSE,
    "P3": TASK + FIELDS + RANK + CHOOSE,
    "P4": TASK + FIELDS + RANK + (
        "Score EVERY candidate independently from 0 (normal) to 10 (clearly anomalous). "
        "Return only JSON with one integer per candidate in the supplied candidate order, "
        'e.g. {"scores":[2,9,4]}. Do not select IDs yourself.'
    ),
}


def read(path):
    return json.loads(Path(path).read_text())


def exploration():
    manifest = read(client.MANIFEST_PATH)["packetization"]
    packets = manifest["packets"]
    v1 = read(ROOT / "PACKET_MANIFEST_S8_VLM_v1.json")["packetization"]["packets"]
    assert len(packets) == len({p["series_id"] for p in packets}) == 64
    assert {p["series_id"] for p in packets} == {p["series_id"] for p in v1}
    return packets, manifest["repeat_packet_ids"]


def layers(series, length):
    scores = sampler._read_h0_x30(GEO / "headroom_a1_full/scores", series, length)
    first, _, rows = build_candidate_layers(
        select_fixed_candidates(scores, fraction_percent=1),
        select_fixed_candidates(scores, fraction_percent=5),
    )
    return rows, len(first)


def validation(old):
    pool = sampler._load_metadata_pool(GEO / "research/core_synthesis_2026_12_02/stage6/agents/S6_HEADROOM")
    used = {p["group_id"] for p in old}
    remaining = [r for r in pool if r["group_id"] not in used]
    d, c, _ = sampler.select_label_free_rows(remaining, seed=SEED)
    packets = []
    for r in d + c:
        series, length = r["series"], int(r["T"])
        rows, k = layers(series, length)
        packets.append(dict(packet_id=sampler._packet_id(series, 0, length), series_id=series,
                            source_sequence_length=length, crop=r["crop"], stratum=r["stratum"],
                            group_id=r["group_id"], candidates=rows, k_fixed_output_count=k))
    assert len({p["series_id"] for p in packets}) == len(packets) == 64
    assert not {p["series_id"] for p in old} & {p["series_id"] for p in packets}
    return packets


def evidence(p):
    rows = [{key: r[key] for key in ("candidate_id", "start", "end")} for r in p["candidates"]]
    signal = sampler._read_signal(client.DATA_DIR, p["series_id"], p["source_sequence_length"], p["crop"])
    chart, crops = _render_images(signal, rows, (512, 256))
    return dict(candidates=rows, global_chart=chart, candidate_crops=crops,
                numeric_evidence=_numeric_evidence(signal, rows),
                baseline_candidate_ids=[r["candidate_id"] for r in p["candidates"] if r["tier"] == "T1"],
                k=p["k_fixed_output_count"], served_model=client.MODEL_ID)


def build(p, inputs, name):
    body = make_request("V1", **inputs)
    body["messages"][0]["content"] = PROMPTS[name]
    if name in ("P3", "P4"):
        ranks = [dict(candidate_id=r["candidate_id"], tier=r["tier"], pcw_rank=i)
                 for i, r in enumerate(p["candidates"], 1)]
        body["messages"][1]["content"].insert(1, {"type": "text", "text": "PCW: " + json.dumps(ranks)})
    if name == "P4":
        n = len(p["candidates"])
        body["response_format"]["json_schema"] = {
            "name": "candidate_scores",
            "schema": {"type": "object", "additionalProperties": False, "required": ["scores"],
                       "properties": {"scores": {"type": "array", "minItems": n, "maxItems": n,
                                                 "items": {"type": "integer", "enum": list(range(11))}}}},
        }
    return body


def parse(text, name, inputs):
    ids = [r["candidate_id"] for r in inputs["candidates"]]
    k, baseline = inputs["k"], inputs["baseline_candidate_ids"]
    if name != "P4":
        return parse_exact_k(text, ids, k=k, baseline_candidate_ids=baseline)
    try:
        obj = json.loads(text)
        scores = obj["scores"]
        if (set(obj) != {"scores"} or not isinstance(scores, list) or len(scores) != len(ids)
                or any(type(x) is not int or not 0 <= x <= 10 for x in scores)):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        return fallback_b0(baseline, reason="invalid score vector")
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], i))
    return dict(status="OK", scores=scores, selected_candidate_ids=[ids[i] for i in order[:k]])


def call(body, key, ctx):
    request = Request(client.BASE_URL + "/v1/chat/completions", data=client.canonical_json(body),
                      headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urlopen(request, timeout=180, context=ctx) as response:
        result = json.load(response)
    return result["choices"][0]["message"]["content"], result.get("usage")


def execute(phase, packets, names, repeat_ids, key, ctx):
    by_id = {p["packet_id"]: p for p in packets}
    selections = {}
    with (ROOT / "calls.jsonl").open("a") as stream:
        for repeat, ids in ((False, list(by_id)), (True, repeat_ids)):
            for pid in ids:
                p = by_id[pid]
                inputs = evidence(p)
                for name in names:
                    if (ROOT / "STOP").exists():
                        raise RuntimeError("service stopping")
                    body = build(p, inputs, name)
                    start = time.monotonic()
                    text, usage = call(body, key, ctx)
                    row = dict(phase=phase, prompt=name, packet_id=pid, repeat=repeat,
                               latency=time.monotonic()-start, usage=usage, response=text,
                               **parse(text, name, inputs))
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                    selections[pid, name, repeat] = row
                    print(phase, pid, name, repeat, row["status"], flush=True)
    return selections


def evaluate(packets, names, calls):
    # Only join the already-computed G0′ event ranges and numeric ranks after prediction.
    report = read(Path.home() / "vlm4ts_stage8/g1prime_a4_20261212_r2/frozen/G0P_REPORT.json")
    lookup = {s["series_id"]: s for s in report["per_sequence"]}
    hits = {}
    arms = ["B0", "B1_prime", *names]
    for packet in packets:
        pid = packet["packet_id"]
        s = lookup[packet["series_id"]]
        assert [{key: r[key] for key in ("candidate_id", "start", "end", "tier")}
                for r in s["candidates"]] == packet["candidates"]
        assert packet["group_id"] == s["group_id"]
        packet["event_count"] = s["event_count"]
        selected = {"B0": [r["candidate_id"] for r in s["candidates"] if r["tier"] == "T1"],
                    "B1_prime": s["b1_prime_selected_candidate_ids"]}
        selected.update({name: calls[pid, name, False]["selected_candidate_ids"] for name in names})
        for arm, ids in selected.items():
            assert len(ids) == s["k_fixed"]
            hits[pid, arm] = metrics.candidate_event_hits(s["candidates"], ids, s["event_count"])
    result = {}
    for arm in arms:
        mapped = {(p["packet_id"], alias): hits[p["packet_id"], arm if alias == "V1" else alias]
                  for p in packets for alias in ("B0", "B1_prime", "V1")}
        change = metrics._recall_turnover(packets, mapped, arms=("V1",))["arms"]["V1"]
        groups = metrics._group_recall_by_arm(packets, mapped, arms=("B0", "B1_prime", "V1"))
        result[arm] = dict(**change, r_del=metrics._r_del_by_group(packets, mapped),
                           vs_b0=metrics._effect(groups, "V1", "B0"),
                           vs_b1=metrics._effect(groups, "V1", "B1_prime"),
                           recall=mean(g["V1"] for g in groups.values()))
    return result


def agreement(pids, calls, left, right):
    values = []
    for pid in pids:
        a = set(calls[pid, left, False]["selected_candidate_ids"])
        b = set(calls[pid, right, left == right]["selected_candidate_ids"])
        values.append(len(a & b) / len(a | b))
    return dict(mean_jaccard=mean(values), exact=values.count(1), n=len(values),
                per_packet=dict(zip(pids, values)))


def run():
    (ROOT / "RUNNING").touch(exist_ok=False)
    key = (ROOT / "api_key").read_text().strip()
    client.CERT_PATH = ROOT / "server.crt"
    ctx = client.get_tls_context()
    assert client.http_request("/health", key=None, context=ctx)[0] == 200
    status, data, _ = client.http_request("/v1/models", key=key, context=ctx)
    assert status == 200 and client.MODEL_ID in [r["id"] for r in json.loads(data)["data"]]
    assert client.http_request("/v1/models", key="invalid", context=ctx)[0] == 401
    packets, repeats = exploration()
    calls = execute("exploration", packets, PROMPTS, repeats, key, ctx)
    results = evaluate(packets, PROMPTS, calls)
    best = min(PROMPTS, key=lambda n: (-results[n]["vs_b0"]["group_equal_difference"],
                                       results[n]["r_del"]["group_equal_rate"], n))
    summary = dict(prompts=PROMPTS, exploration=results, winner=best, validation_seed=SEED,
                   repeats={n: agreement(repeats, calls, n, n) for n in PROMPTS},
                   pairwise={a+"-"+b: agreement([p["packet_id"] for p in packets], calls, a, b)
                             for a, b in combinations(PROMPTS, 2)})
    client.atomic_json(ROOT / "winner.json", summary)
    print("winner", best, flush=True)
    fresh = validation(packets)
    client.atomic_json(ROOT / "validation_packets.json", fresh)
    predictions = execute("validation", fresh, [best], [], key, ctx)
    summary["validation"] = evaluate(fresh, [best], predictions)
    client.atomic_json(ROOT / "results.json", summary)
    (ROOT / "DONE").touch()


if __name__ == "__main__":
    if sys.argv[1] == "run":
        try:
            run()
        except BaseException:
            (ROOT / "ERROR").touch()
            raise
    elif sys.argv[1] == "check":
        packets, repeats = exploration()
        fake = {}
        for p in packets:
            assert layers(p["series_id"], p["source_sequence_length"]) == (p["candidates"], p["k_fixed_output_count"])
            inputs = evidence(p)
            for name in PROMPTS:
                body = build(p, inputs, name)
                text = json.dumps({"scores": [5]*len(p["candidates"])} if name == "P4"
                                  else {"selected_candidate_ids": inputs["baseline_candidate_ids"]})
                row = parse(text, name, inputs)
                assert row["status"] == "OK" and row["selected_candidate_ids"] == inputs["baseline_candidate_ids"]
                fake[p["packet_id"], name, False] = row
        assert evaluate(packets, PROMPTS, fake)["P4"]["pooled"]["net_hits"] == 0
        print("offline client check OK")
