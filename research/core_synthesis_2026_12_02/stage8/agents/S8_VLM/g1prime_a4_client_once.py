#!/usr/bin/env python3
"""One-shot S8-A4 lab2 client; never retries a submitted model request."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import ssl
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

HOME = Path.home()
PROFILE_BASE = HOME / "geo_pilot/s8_vlm_processor_profile_20261211"
SOURCE = PROFILE_BASE / "source"
PROFILE_PATH = PROFILE_BASE / "output/QWEN4_G1P_PROCESSOR_PROFILE.json"
MANIFEST_PATH = SOURCE / "PACKET_MANIFEST_S8_VLM_v2.json"
DATA_DIR = HOME / "geo_pilot/core2612/S4_MAIN/lab_remote/sp/data/tsbadu/TSB-AD-U"
RUN_DIR = Path(
    os.environ.get(
        "S8_G1P_CLIENT_DIR",
        str(HOME / "vlm4ts_stage8/g1prime_a4_20261212_r2/client"),
    )
).expanduser()
KEY_PATH = RUN_DIR / "api_key"
CERT_PATH = RUN_DIR / "server.crt"
SERVICE_RECEIPT_PATH = RUN_DIR / "service_receipt.json"
PRECHECK_PATH = RUN_DIR / "preflight_receipt.json"
SMOKE_LOCK_PATH = RUN_DIR / "SYNTHETIC_SMOKE_STARTED"
PLAN_PATH = RUN_DIR / "request_plan.json"
LOCK_PATH = RUN_DIR / "RUN_STARTED"
CALLS_PATH = RUN_DIR / "calls.jsonl"
RUN_RECEIPT_PATH = RUN_DIR / "run_receipt.json"
STOP_PATH = RUN_DIR / "STOP"

HOST = "192.168.65.11"
PORT = 8000
BASE_URL = f"https://{HOST}:{PORT}"
EXPECTED_SOURCE_IP = "140.116.82.35"
MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
MODEL_REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
MANIFEST_SHA256 = "1dcb6650344f2a027629f75638899b4e2e54373620c10e8c3b8e5b070aebad94"
CONTRACT_SHA256 = "df22d85c337745cc82d5d6480228bd49e11860c119366c7a5fdd92540e984fcc"
PACKET_CONTRACT_SHA256 = "ff15bc03fecf106f668c6728e62b7f631db00400a2e490d4b9f7322f358d74ba"
RENDERER_SHA256 = "f5eb6234cc5b08dd8bbdd8d484194c9f17bfa788285ec182f6486946a68b947e"
PROFILE_DRIVER_SHA256 = "968ab820ed7fff2a5589013be5732a2e8a322d850996b869c796f38b1d291b78"
REPEAT_SEED = "stage8-repeat-20261211"
ARM_ORDER = ("B2", "V0", "V1")
LOCAL_SIZE = (512, 256)
EXPECTED_CALLS = 216


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_json(value) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    temp.write_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8") + b"\n")
    os.replace(temp, path)


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_static_inputs():
    os.umask(0o077)
    RUN_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(RUN_DIR, 0o700)
    if not PROFILE_PATH.is_file() or not MANIFEST_PATH.is_file() or not DATA_DIR.is_dir():
        raise RuntimeError("frozen profile, manifest, or raw data directory is missing")
    profile = json.loads(PROFILE_PATH.read_text())
    if (
        profile.get("decision") != "READY_FOR_FREEZE_REVIEW"
        or profile.get("model_id") != MODEL_ID
        or profile.get("model_revision") != MODEL_REVISION
        or profile.get("manifest_sha256") != MANIFEST_SHA256
        or profile.get("max_model_len") != 32768
        or profile.get("selected_highest_common_local_resolution_px") != [512, 256]
        or profile.get("cuda_initialized") is not False
    ):
        raise RuntimeError("Qwen4 processor profile does not match the frozen run")
    if sha_file(MANIFEST_PATH) != MANIFEST_SHA256:
        raise RuntimeError("frozen packet manifest SHA-256 mismatch")
    expected_hashes = {
        "g1prime_contract.py": CONTRACT_SHA256,
        "packet_contract.py": PACKET_CONTRACT_SHA256,
        "render_packet.py": RENDERER_SHA256,
        "profile_g1prime_processor_qwen4.py": PROFILE_DRIVER_SHA256,
    }
    for filename, expected in expected_hashes.items():
        actual = sha_file(SOURCE / filename)
        if actual != expected:
            raise RuntimeError(f"{filename} hash mismatch: {actual}")
    return profile


def check_inputs():
    profile = check_static_inputs()
    for path in (KEY_PATH, CERT_PATH, SERVICE_RECEIPT_PATH):
        if not path.is_file():
            raise RuntimeError(f"missing S8-A4 preflight input: {path}")
    for path in (KEY_PATH,):
        if path.stat().st_uid != os.getuid() or (path.stat().st_mode & 0o777) != 0o600:
            raise RuntimeError(f"secret must be user-owned mode 0600: {path}")
    if CERT_PATH.stat().st_uid != os.getuid():
        raise RuntimeError("TLS certificate is not user-owned")
    service = json.loads(SERVICE_RECEIPT_PATH.read_text())
    if (
        service.get("status") != "READY_BEFORE_FIRST_REQUEST"
        or service.get("model", {}).get("revision") != MODEL_REVISION
        or service.get("image", {}).get("id")
        != "sha256:b20a53a612d55298b1c4fe27af64c9e41216928120adce6166129fbd0cfb56a2"
    ):
        raise RuntimeError("Kuo startup receipt does not show the pinned, ready service")
    key = KEY_PATH.read_text().strip()
    if len(key) < 40 or "\n" in key:
        raise RuntimeError("invalid API key file format")
    return key, profile, service


def get_tls_context() -> ssl.SSLContext:
    return ssl.create_default_context(cafile=str(CERT_PATH))


def http_request(path: str, *, key: str | None, context: ssl.SSLContext, timeout=20):
    headers = {"Accept": "application/json"}
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    request = Request(BASE_URL + path, headers=headers, method="GET")
    started = time.monotonic()
    try:
        with urlopen(request, timeout=timeout, context=context) as response:
            body = response.read()
            return response.status, body, time.monotonic() - started
    except HTTPError as error:
        body = error.read()
        return error.code, body, time.monotonic() - started


def source_ip() -> str:
    with socket.create_connection((HOST, PORT), timeout=10) as connection:
        return connection.getsockname()[0]


def run_preflight() -> int:
    key, profile, service = check_inputs()
    if not PLAN_PATH.is_file():
        raise RuntimeError("prepare the frozen request plan before network/model preflight")
    existing_plan = json.loads(PLAN_PATH.read_text())
    if (
        existing_plan.get("manifest_sha256") != MANIFEST_SHA256
        or existing_plan.get("planned_model_requests") != EXPECTED_CALLS
    ):
        raise RuntimeError("prepared request plan does not match the frozen manifest/budget")
    if (
        PRECHECK_PATH.exists()
        or SMOKE_LOCK_PATH.exists()
        or LOCK_PATH.exists()
        or CALLS_PATH.exists()
    ):
        raise RuntimeError("preflight/run output already exists; refusing to overwrite or repeat")
    local_ip = source_ip()
    if local_ip != EXPECTED_SOURCE_IP:
        raise RuntimeError(f"route source IP changed: expected {EXPECTED_SOURCE_IP}, got {local_ip}")
    context = get_tls_context()

    health_status, health_body, health_latency = http_request(
        "/health", key=None, context=context
    )
    if health_status != 200:
        raise RuntimeError(f"TLS /health failed with HTTP {health_status}")

    models_status, models_body, models_latency = http_request(
        "/v1/models", key=key, context=context
    )
    if models_status != 200:
        raise RuntimeError(f"authenticated /v1/models failed with HTTP {models_status}")
    models_json = json.loads(models_body)
    model_ids = [
        row.get("id")
        for row in models_json.get("data", [])
        if isinstance(row, dict)
    ]
    if MODEL_ID not in model_ids:
        raise RuntimeError(f"expected served model {MODEL_ID!r} not in /v1/models")

    wrong_status, wrong_body, wrong_latency = http_request(
        "/v1/models",
        key="invalid-preflight-key-not-a-secret",
        context=context,
    )
    if wrong_status != 401:
        raise RuntimeError(f"wrong-key test returned HTTP {wrong_status}, expected 401")

    sys.path.insert(0, str(SOURCE))
    from g1prime_contract import make_request, parse_exact_k
    from profile_g1prime_processor_qwen4 import _png_data_uri
    from render_packet import render_chart_png

    synthetic = np.sin(np.linspace(0, 16 * np.pi, 4096)) + 0.08 * np.cos(
        np.linspace(0, 2 * np.pi, 4096)
    )
    candidate = {"candidate_id": "SYN-C1", "start": 1800, "end": 2040}
    png = render_chart_png(
        synthetic,
        [candidate],
        width=1024,
        height=512,
    )
    smoke_request = make_request(
        "V0",
        [candidate],
        baseline_candidate_ids=["SYN-C1"],
        k=1,
        global_chart=_png_data_uri(png),
        served_model=MODEL_ID,
    )
    smoke_body = canonical_json(smoke_request)
    smoke_request_hash = digest(smoke_body)
    with SMOKE_LOCK_PATH.open("x") as stream:
        json.dump(
            {
                "state": "SYNTHETIC_SMOKE_STARTED",
                "created_at_utc": utc_now(),
                "request_sha256": smoke_request_hash,
                "classification": "PREFLIGHT_ONLY_NOT_G1_PRIME",
            },
            stream,
            indent=2,
            sort_keys=True,
        )
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    smoke_started = time.monotonic()
    smoke_utc_started = utc_now()
    smoke_status = None
    smoke_raw = b""
    smoke_error = None
    try:
        request = Request(
            BASE_URL + "/v1/chat/completions",
            data=smoke_body,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        with urlopen(request, timeout=180, context=context) as response:
            smoke_status = response.status
            smoke_raw = response.read()
    except HTTPError as error:
        smoke_status = error.code
        smoke_raw = error.read()
        smoke_error = f"HTTP_{error.code}"
    except (URLError, TimeoutError, OSError) as error:
        smoke_error = type(error).__name__
    smoke_latency = time.monotonic() - smoke_started
    smoke_selected = None
    smoke_usage = None
    smoke_fallback_reason = None
    if smoke_status == 200:
        try:
            envelope = json.loads(smoke_raw)
            smoke_usage = envelope.get("usage")
            content = envelope["choices"][0]["message"]["content"]
            parsed = parse_exact_k(
                content,
                ["SYN-C1"],
                k=1,
                baseline_candidate_ids=["SYN-C1"],
            )
            if parsed.get("status") != "OK":
                smoke_fallback_reason = parsed.get("reason", parsed.get("status"))
            else:
                smoke_selected = parsed["selected_candidate_ids"]
        except Exception as error:
            smoke_fallback_reason = f"SMOKE_PARSE_{type(error).__name__}"
    else:
        smoke_fallback_reason = smoke_error or f"HTTP_{smoke_status}"
    receipt = {
        "schema": "s8-a4-lab2-preflight-v1",
        "status": "PASSED" if smoke_selected == ["SYN-C1"] else "FAILED_SMOKE",
        "completed_at_utc": utc_now(),
        "host": socket.gethostname(),
        "source_ip": local_ip,
        "endpoint": BASE_URL,
        "tls": {
            "verified_by": str(CERT_PATH),
            "self_signed_certificate_sha256": (
                hashlib.sha256(CERT_PATH.read_bytes()).hexdigest()
            ),
            "health": {
                "status": health_status,
                "latency_seconds": round(health_latency, 6),
                "response_sha256": digest(health_body),
            },
        },
        "authentication": {
            "api_key_file": str(KEY_PATH),
            "api_key_file_mode": "0600",
            "api_key_value_recorded": False,
            "authenticated_models_status": models_status,
            "model_ids": model_ids,
            "models_latency_seconds": round(models_latency, 6),
            "models_response_sha256": digest(models_body),
            "invalid_key_status": wrong_status,
            "invalid_key_response_sha256": digest(wrong_body),
            "invalid_key_latency_seconds": round(wrong_latency, 6),
        },
        "synthetic_image_smoke": {
            "classification": "PREFLIGHT_ONLY_NOT_G1_PRIME",
            "request_sha256": smoke_request_hash,
            "response_sha256": digest(smoke_raw) if smoke_raw else None,
            "http_status": smoke_status,
            "latency_seconds": round(smoke_latency, 6),
            "started_at_utc": smoke_utc_started,
            "finished_at_utc": utc_now(),
            "selected_candidate_ids": smoke_selected,
            "fallback_reason": smoke_fallback_reason,
            "usage": smoke_usage,
            "image_count": 1,
        },
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION},
        "manifest_sha256": MANIFEST_SHA256,
        "processor_profile_sha256": sha_file(PROFILE_PATH),
        "service_receipt_sha256": sha_file(SERVICE_RECEIPT_PATH),
        "request_plan_sha256": sha_file(PLAN_PATH),
        "service_receipt_status": service.get("status"),
        "profile_decision": profile.get("decision"),
        "api_calls_outside_g1prime_budget": 1,
        "authorization_header_values_recorded": False,
    }
    atomic_json(PRECHECK_PATH, receipt)
    if receipt["status"] != "PASSED":
        raise RuntimeError(
            f"synthetic image / exact-k smoke failed: status={smoke_status}, "
            f"fallback={smoke_fallback_reason}"
        )
    print(json.dumps({"status": "PASSED", "preflight_receipt": str(PRECHECK_PATH), "synthetic_http": smoke_status}))
    return 0


def make_unique_requests(profile: dict):
    sys.path.insert(0, str(SOURCE))
    from build_packet_manifest import _read_signal
    from g1prime_contract import make_request
    from packet_contract import seeded_repeat_ids
    from profile_g1prime_processor_qwen4 import (
        _decode_data_uri,
        _numeric_evidence,
        _render_images,
    )

    manifest_bytes = MANIFEST_PATH.read_bytes()
    if digest(manifest_bytes) != MANIFEST_SHA256:
        raise RuntimeError("frozen manifest SHA-256 mismatch")
    manifest = json.loads(manifest_bytes)
    if manifest["packetization"]["call_budget"]["planned_requests"] != EXPECTED_CALLS:
        raise RuntimeError("manifest call-budget receipt is not 216")
    packets = manifest["packetization"]["packets"]
    if len(packets) != 64 or any(packet["empty_candidate_packet"] for packet in packets):
        raise RuntimeError("manifest does not contain 64 nonempty unique packets")
    repeat_ids = seeded_repeat_ids(
        [packet["packet_id"] for packet in packets],
        repeat_count=8,
    )
    if (
        repeat_ids != manifest["packetization"]["repeat_packet_ids"]
        or repeat_ids != manifest["selection"]["repeat_packet_ids"]
    ):
        raise RuntimeError("seeded repeat IDs differ from the frozen manifest")

    profile_rows = {}
    for arm in ("B2", "V0"):
        profile_rows[arm] = {
            row["packet_id"]: row
            for row in profile["per_packet"][arm]
        }
    profile_rows["V1"] = {
        row["packet_id"]: row
        for row in profile["per_packet"]["V1_by_local_resolution"]["512x256"]
    }

    request_bodies: dict[tuple[str, str], bytes] = {}
    diagnostics = {}
    for packet in packets:
        candidates = [
            {
                "candidate_id": str(row["candidate_id"]),
                "start": int(row["start"]),
                "end": int(row["end"]),
            }
            for row in packet["candidates"]
        ]
        baseline_ids = [
            str(row["candidate_id"]) for row in packet["tier1_candidates"]
        ]
        k = int(packet["k_fixed_output_count"])
        if k != len(baseline_ids):
            raise RuntimeError(f"{packet['packet_id']}: baseline count differs from k")
        signal = _read_signal(
            DATA_DIR,
            str(packet["series_id"]),
            int(packet["source_sequence_length"]),
            bool(packet["crop"]),
        )
        evidence = _numeric_evidence(signal, candidates)
        global_uri, crop_uris = _render_images(signal, candidates, LOCAL_SIZE)
        artifacts = packet["image_artifacts"]
        if digest(_decode_data_uri(global_uri)) != artifacts["global_chart_sha256"]:
            raise RuntimeError(f"{packet['packet_id']}: global image hash mismatch")
        crop_hashes = artifacts["candidate_crop_sha256"]
        if set(crop_uris) != set(crop_hashes):
            raise RuntimeError(f"{packet['packet_id']}: crop ID set mismatch")
        for candidate_id, uri in crop_uris.items():
            if digest(_decode_data_uri(uri)) != crop_hashes[candidate_id]:
                raise RuntimeError(
                    f"{packet['packet_id']}/{candidate_id}: crop image hash mismatch"
                )

        requests = {
            "B2": make_request(
                "B2",
                candidates,
                baseline_candidate_ids=baseline_ids,
                k=k,
                numeric_evidence=evidence,
                served_model=MODEL_ID,
            ),
            "V0": make_request(
                "V0",
                candidates,
                baseline_candidate_ids=baseline_ids,
                k=k,
                global_chart=global_uri,
                served_model=MODEL_ID,
            ),
            "V1": make_request(
                "V1",
                candidates,
                baseline_candidate_ids=baseline_ids,
                k=k,
                numeric_evidence=evidence,
                global_chart=global_uri,
                candidate_crops=crop_uris,
                served_model=MODEL_ID,
            ),
        }
        for arm, request_body in requests.items():
            body = canonical_json(request_body)
            request_bodies[(packet["packet_id"], arm)] = body
            row = profile_rows[arm][packet["packet_id"]]
            diagnostics[(packet["packet_id"], arm)] = {
                "profiled_input_tokens": row["input_tokens"],
                "profiled_image_token_count": row.get("image_token_count"),
                "profiled_image_count": row.get("image_count"),
                "profiled_total_context_tokens": row["total_context_tokens"],
                "candidate_count": len(candidates),
                "k": k,
                "image_resolution": (
                    "1024x512+512x256-per-candidate" if arm == "V1"
                    else ("1024x512" if arm == "V0" else None)
                ),
            }
        del signal

    worklist = []
    index = 0
    for packet in packets:
        for arm in ARM_ORDER:
            index += 1
            body = request_bodies[(packet["packet_id"], arm)]
            worklist.append(
                {
                    "call_index": index,
                    "packet_id": packet["packet_id"],
                    "series_id": packet["series_id"],
                    "split": packet["split"],
                    "arm": arm,
                    "repeat": False,
                    "request_sha256": digest(body),
                    **diagnostics[(packet["packet_id"], arm)],
                }
            )
    packet_by_id = {packet["packet_id"]: packet for packet in packets}
    for packet_id in repeat_ids:
        packet = packet_by_id[packet_id]
        for arm in ARM_ORDER:
            index += 1
            body = request_bodies[(packet_id, arm)]
            worklist.append(
                {
                    "call_index": index,
                    "packet_id": packet_id,
                    "series_id": packet["series_id"],
                    "split": packet["split"],
                    "arm": arm,
                    "repeat": True,
                    "request_sha256": digest(body),
                    **diagnostics[(packet_id, arm)],
                }
            )
    if len(worklist) != EXPECTED_CALLS or index != EXPECTED_CALLS:
        raise RuntimeError(f"prepared {len(worklist)} requests, expected 216")
    if any(item["profiled_total_context_tokens"] > 32768 for item in worklist):
        raise RuntimeError("a frozen request exceeds max-model-len")
    plan = {
        "schema": "s8-a4-g1prime-request-plan-v1",
        "manifest_sha256": MANIFEST_SHA256,
        "profile_sha256": sha_file(PROFILE_PATH),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "max_model_len": 32768,
        "max_num_seqs": 1,
        "arms": list(ARM_ORDER),
        "packet_count": 64,
        "repeat_packet_ids": repeat_ids,
        "repeat_count": len(repeat_ids),
        "planned_model_requests": len(worklist),
        "maximum_allowed_model_requests": EXPECTED_CALLS,
        "image_hash_validation": {
            "global_charts_checked": 64,
            "local_crops_checked": 832,
            "all_match": True,
            "local_resolution_px": list(LOCAL_SIZE),
        },
        "worklist": worklist,
    }
    return request_bodies, plan


def request_contract_info(body: bytes) -> tuple[list[str], list[str], int]:
    request_obj = json.loads(body)
    constraint_text = next(
        part["text"]
        for part in request_obj["messages"][1]["content"]
        if part.get("type") == "text"
        and part.get("text", "").startswith("Packet selection constraints:\n")
    )
    constraints = json.loads(constraint_text.partition("\n")[2])
    allowed = [row["candidate_id"] for row in constraints["candidates"]]
    baseline = constraints["baseline_candidate_ids"]
    k = constraints["k"]
    if len(baseline) != k or len(allowed) < k:
        raise RuntimeError("request body violates its frozen exact-k contract")
    return allowed, baseline, k


def call_one(item: dict, body: bytes, key: str, context: ssl.SSLContext) -> dict:
    allowed, baseline, k = request_contract_info(body)
    started_mono = time.monotonic()
    started_utc = utc_now()
    raw = b""
    status = None
    error_name = None
    network_attempted = True
    try:
        request = Request(
            BASE_URL + "/v1/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        with urlopen(request, timeout=180, context=context) as response:
            status = response.status
            raw = response.read()
    except HTTPError as error:
        status = error.code
        raw = error.read()
        error_name = f"HTTP_{error.code}"
    except Exception as error:
        error_name = type(error).__name__
    latency = time.monotonic() - started_mono

    selected_ids = None
    parse_status = None
    fallback_reason = None
    usage = None
    finish_reason = None
    if status == 200:
        try:
            envelope = json.loads(raw)
            usage = envelope.get("usage")
            choice = envelope["choices"][0]
            finish_reason = choice.get("finish_reason")
            content = choice["message"]["content"]
            if not isinstance(content, str):
                fallback_reason = "NON_TEXT_RESPONSE_CONTENT"
                parse_status = "FALLBACK_B0"
                selected_ids = list(baseline)
            else:
                from g1prime_contract import parse_exact_k
                parsed = parse_exact_k(
                    content,
                    allowed,
                    k=k,
                    baseline_candidate_ids=baseline,
                )
                parse_status = parsed["status"]
                selected_ids = parsed["selected_candidate_ids"]
                fallback_reason = parsed.get("reason")
        except Exception as error:
            parse_status = "FALLBACK_B0"
            fallback_reason = f"RESPONSE_SHAPE_{type(error).__name__}"
            selected_ids = list(baseline)
    else:
        parse_status = "FALLBACK_B0"
        fallback_reason = error_name or f"HTTP_{status}"
        selected_ids = list(baseline)

    result = {
        **item,
        "started_at_utc": started_utc,
        "finished_at_utc": utc_now(),
        "latency_seconds": round(latency, 6),
        "request_sha256": digest(body),
        "response_sha256": digest(raw) if raw else None,
        "http_status": status,
        "network_attempted": network_attempted,
        "parse_status": parse_status,
        "fallback_reason": fallback_reason,
        "selected_candidate_ids": selected_ids,
        "finish_reason": finish_reason,
        "usage": usage,
        "prompt_tokens": usage.get("prompt_tokens") if isinstance(usage, dict) else None,
        "completion_tokens": usage.get("completion_tokens") if isinstance(usage, dict) else None,
        "total_tokens": usage.get("total_tokens") if isinstance(usage, dict) else None,
        "api_error_type": error_name,
    }
    return result


def run_experiment() -> int:
    key, profile, service = check_inputs()
    if not PRECHECK_PATH.is_file():
        raise RuntimeError("preflight must pass before any G1-prime request")
    preflight = json.loads(PRECHECK_PATH.read_text())
    if preflight.get("status") != "PASSED":
        raise RuntimeError("lab2 preflight receipt is not PASSED")
    if not PLAN_PATH.is_file():
        raise RuntimeError("frozen request plan is missing")
    if LOCK_PATH.exists() or CALLS_PATH.exists() or RUN_RECEIPT_PATH.exists():
        raise RuntimeError("one-shot run marker/output exists; refusing retries or overwrite")

    request_bodies, plan = make_unique_requests(profile)
    prepared_plan = json.loads(PLAN_PATH.read_text())
    if prepared_plan != plan:
        raise RuntimeError("rebuilt request plan differs from precomputed frozen plan")
    lock = {
        "schema": "s8-a4-g1prime-one-shot-lock-v1",
        "state": "RUN_STARTED",
        "created_at_utc": utc_now(),
        "manifest_sha256": MANIFEST_SHA256,
        "request_plan_sha256": sha_file(PLAN_PATH),
        "planned_calls": EXPECTED_CALLS,
        "note": "This marker permanently prevents resuming/retrying the run after any call may have been sent.",
    }
    with LOCK_PATH.open("x") as stream:
        json.dump(lock, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())

    context = get_tls_context()
    completed = 0
    fallbacks = 0
    worklist = plan["worklist"]
    with CALLS_PATH.open("x", encoding="utf-8", buffering=1) as output:
        for item in worklist:
            if STOP_PATH.exists():
                raise RuntimeError("client stop requested; no further calls will be sent")
            body = request_bodies[(item["packet_id"], item["arm"])]
            if digest(body) != item["request_sha256"]:
                raise RuntimeError(f"request hash changed for call {item['call_index']}")
            result = call_one(item, body, key, context)
            output.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
            output.flush()
            os.fsync(output.fileno())
            completed += 1
            if result["parse_status"] != "OK":
                fallbacks += 1
            print(
                f"call={completed}/{EXPECTED_CALLS} arm={item['arm']} "
                f"packet={item['packet_id']} http={result['http_status']} "
                f"parse={result['parse_status']} latency={result['latency_seconds']:.3f}s",
                flush=True,
            )

    receipt = {
        "schema": "s8-a4-g1prime-run-receipt-v1",
        "status": "COMPLETE",
        "completed_at_utc": utc_now(),
        "manifest_sha256": MANIFEST_SHA256,
        "profile_sha256": sha_file(PROFILE_PATH),
        "service_receipt_sha256": sha_file(SERVICE_RECEIPT_PATH),
        "preflight_receipt_sha256": sha_file(PRECHECK_PATH),
        "request_plan_sha256": sha_file(PLAN_PATH),
        "calls_jsonl_sha256": sha_file(CALLS_PATH),
        "planned_model_requests": EXPECTED_CALLS,
        "completed_model_requests": completed,
        "fallback_or_invalid_responses": fallbacks,
        "api_key_value_recorded": False,
        "retries": 0,
        "arms": list(ARM_ORDER),
        "repeat_packet_ids": plan["repeat_packet_ids"],
        "note": "B0 and B1-prime are local baselines and received no model requests.",
    }
    if completed != EXPECTED_CALLS:
        receipt["status"] = "INCOMPLETE"
    atomic_json(RUN_RECEIPT_PATH, receipt)
    print(json.dumps({"status": receipt["status"], "completed": completed, "fallbacks": fallbacks}))
    return 0 if completed == EXPECTED_CALLS else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "preflight", "run"))
    args = parser.parse_args()
    if args.command == "prepare":
        profile = check_static_inputs()
        if any(
            path.exists()
            for path in (PLAN_PATH, PRECHECK_PATH, SMOKE_LOCK_PATH, LOCK_PATH, CALLS_PATH)
        ):
            raise RuntimeError("prepare outputs already exist; refusing to overwrite")
        _, plan = make_unique_requests(profile)
        atomic_json(PLAN_PATH, plan)
        print(
            json.dumps(
                {
                    "status": "PREPARED_NO_MODEL_REQUESTS",
                    "plan": str(PLAN_PATH),
                    "plan_sha256": sha_file(PLAN_PATH),
                    "planned_model_requests": plan["planned_model_requests"],
                    "global_images_checked": plan["image_hash_validation"]["global_charts_checked"],
                    "local_images_checked": plan["image_hash_validation"]["local_crops_checked"],
                    "repeat_packet_ids": plan["repeat_packet_ids"],
                }
            )
        )
        return 0
    if args.command == "preflight":
        return run_preflight()
    return run_experiment()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
