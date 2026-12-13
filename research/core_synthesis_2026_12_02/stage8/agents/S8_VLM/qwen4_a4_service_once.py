#!/usr/bin/env python3
"""User-owned, one-shot Qwen4 vLLM service for S8-A4."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from urllib.error import URLError
from urllib.request import Request, urlopen


MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
IMAGE = "vllm/vllm-openai:qwen4"
IMAGE_ID = "sha256:b20a53a612d55298b1c4fe27af64c9e41216928120adce6166129fbd0cfb56a2"
VLLM_BUILD_COMMIT = "f247de72ba79b767ef778ec3b8ae042f77f56c13"
VLLM_VERSION = "0.1.dev26393+gf247de72b"
HOST = "192.168.65.11"
PORT = 8000
MAX_MODEL_LEN = 32768
MAX_NUM_SEQS = 1
GPU_MEMORY_UTILIZATION = 0.60
MAX_GPU_RATIO = 0.95
MIN_MEM_GIB = 6.0
READY_TIMEOUT_SECONDS = 15 * 60
SERVICE_TTL_SECONDS = 12 * 60 * 60
POLL_SECONDS = 5
OWNER_LABEL = "s8-a4-g1prime-20261212-r2"
TASK_LABEL = REVISION

BASE = Path(
    os.environ.get(
        "S8_G1P_RUN_BASE",
        str(Path.home() / "vlm4ts_stage8/g1prime_a4_20261212_r2"),
    )
).expanduser()
STATUS_PATH = BASE / "service_status.json"
RECEIPT_PATH = BASE / "service_receipt.json"
STOP_PATH = BASE / "STOP"
MODEL_CACHE = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8"
MODEL_PATH = f"/model-cache/snapshots/{REVISION}"
KEY_PATH = BASE / "api_key"
CERT_PATH = BASE / "server.crt"
TLS_KEY_PATH = BASE / "server.key"
ENTRYPOINT_PATH = BASE / "entrypoint.sh"
CONTAINER_NAME = "s8a4-qwen4-g1prime-20261212-r2"
SERVER_LOG_PATH = BASE / "vllm_server.log"
RESOURCE_TELEMETRY_PATH = BASE / "resource_samples.jsonl"

_STATE: dict = {}
_STOP = threading.Event()


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    print(f"[{now()}] {message}", flush=True)


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def save_status(**updates) -> None:
    _STATE.update(updates)
    _STATE["updated_at_local"] = now()
    atomic_json(STATUS_PATH, _STATE)


def run(argv: list[str], *, timeout: int = 30, check: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    if check and result.returncode:
        raise RuntimeError(
            f"command rc={result.returncode}: {argv!r}; stderr={result.stderr[-1500:]}"
        )
    return result


def read_meminfo() -> dict[str, int]:
    found = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, rest = line.partition(":")
        if key in {"MemTotal", "MemAvailable"}:
            found[key] = int(rest.split()[0]) * 1024
    if set(found) != {"MemTotal", "MemAvailable"}:
        raise RuntimeError("missing MemTotal/MemAvailable")
    return found


def gpu_rows() -> list[str]:
    result = run(
        ["nvidia-smi", "--query-gpu=index,name,utilization.gpu", "--format=csv,noheader,nounits"],
        timeout=20,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def gpu_process_rows() -> list[tuple[int, int]]:
    result = run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        timeout=20,
    )
    rows = []
    for raw in result.stdout.splitlines():
        raw = raw.strip()
        if not raw or "No running processes" in raw:
            continue
        fields = [field.strip() for field in raw.split(",")]
        if len(fields) < 2 or not fields[0].isdigit() or not fields[1].isdigit():
            raise RuntimeError(f"cannot safely parse GPU compute-app row: {raw!r}")
        rows.append((int(fields[0]), int(fields[1])))
    return rows


def container_host_pids(container_id: str | None) -> set[int]:
    if not container_id:
        return set()
    result = run(["docker", "top", container_id, "-eo", "pid"], timeout=20)
    pids = {
        int(match.group(1))
        for line in result.stdout.splitlines()
        if (match := re.fullmatch(r"\s*(\d+)\s*", line))
    }
    if not pids:
        raise RuntimeError("docker top returned no host PIDs; resource guard fails closed")
    return pids


def resource_sample(container_id: str | None = None) -> dict:
    mem = read_meminfo()
    rows = gpu_rows()
    if len(rows) != 1 or not rows[0].startswith("0, NVIDIA GB10,"):
        raise RuntimeError(f"expected one NVIDIA GB10 at GPU 0; got {rows!r}")

    app_rows = gpu_process_rows()
    own_pids = container_host_pids(container_id)
    own_mib = sum(mib for pid, mib in app_rows if pid in own_pids)
    other_rows = [(pid, mib) for pid, mib in app_rows if pid not in own_pids]
    other_mib = sum(mib for _, mib in other_rows)
    total_mib = mem["MemTotal"] / (1024 * 1024)
    other_fraction = other_mib / total_mib
    combined = GPU_MEMORY_UTILIZATION + other_fraction
    available_gib = mem["MemAvailable"] / (1024**3)
    utilization_field = rows[0].split(",")[-1].strip().rstrip("%")
    gpu_utilization = int(utilization_field) if utilization_field.isdigit() else None
    return {
        "sampled_at_local": now(),
        "sampled_at_utc": utc_now(),
        "mem_total_gib": round(total_mib / 1024, 3),
        "mem_available_gib": round(available_gib, 3),
        "gpu_count": len(rows),
        "gpu_status": rows[0],
        "gpu_utilization_percent": gpu_utilization,
        "gpu_memory_total_source": "GB10 unified memory; process MiB divided by /proc/meminfo MemTotal, as in completed Qwen4 smoke",
        "gpu_compute_process_count": len(app_rows),
        "gpu_compute_process_memory_mib": sum(mib for _, mib in app_rows),
        "service_gpu_process_memory_mib": own_mib,
        "other_gpu_process_count": len(other_rows),
        "other_gpu_process_memory_mib": other_mib,
        "other_gpu_process_memory_fraction": round(other_fraction, 6),
        "requested_gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
        "combined_gpu_ratio_estimate": round(combined, 6),
        "gpu_ratio_limit": MAX_GPU_RATIO,
        "memory_gate_pass": available_gib >= MIN_MEM_GIB,
        "gpu_ratio_gate_pass": combined <= MAX_GPU_RATIO,
        "container_host_pid_count": len(own_pids),
        "container_gpu_memory_mib": own_mib,
        "other_gpu_pids": [pid for pid, _ in other_rows],
    }


def socket_is_listening() -> bool:
    try:
        with socket.create_connection((HOST, PORT), timeout=0.5):
            return True
    except OSError:
        return False


def port_is_free() -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((HOST, PORT))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def inspect_image() -> dict:
    raw = run(["docker", "image", "inspect", IMAGE], timeout=30)
    image = json.loads(raw.stdout)[0]
    labels = image.get("Config", {}).get("Labels") or {}
    result = {
        "reference": IMAGE,
        "id": image.get("Id"),
        "architecture": image.get("Architecture"),
        "os": image.get("Os"),
        "size_bytes": image.get("Size"),
        "entrypoint": image.get("Config", {}).get("Entrypoint"),
        "labels": labels,
        "vllm_build_commit": labels.get("ai.vllm.build.commit"),
    }
    if result["id"] != IMAGE_ID or result["architecture"] != "arm64":
        raise RuntimeError(f"pinned Qwen4 image mismatch: {result}")
    if result["vllm_build_commit"] != VLLM_BUILD_COMMIT:
        raise RuntimeError(f"unexpected vLLM build commit: {result['vllm_build_commit']}")
    version = run(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--entrypoint",
            "python3",
            IMAGE,
            "-c",
            "import vllm; print(vllm.__version__)",
        ],
        timeout=60,
    ).stdout.strip()
    if version != VLLM_VERSION:
        raise RuntimeError(f"vLLM version does not match image commit: {version!r}")
    result["vllm_version"] = version
    return result


def inspect_snapshot() -> dict:
    cache = MODEL_CACHE.resolve(strict=True)
    snapshot = MODEL_CACHE / "snapshots" / REVISION
    config = json.loads((snapshot / "config.json").read_text())
    shards = sorted(snapshot.glob("*.safetensors"))
    size_bytes = 0
    for shard in shards:
        resolved = shard.resolve(strict=True)
        if not resolved.is_relative_to(cache):
            raise RuntimeError(f"model shard escaped read-only HF cache: {shard}")
        size_bytes += resolved.stat().st_size
    if (
        config.get("model_type") != "qwen4_moe"
        or "Qwen4MoeForConditionalGeneration" not in config.get("architectures", [])
        or len(shards) != 33
        or size_bytes != 60165780266
    ):
        raise RuntimeError("pinned Qwen4 snapshot does not match the smoke receipt")
    return {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "model_type": config["model_type"],
        "architectures": config["architectures"],
        "snapshot_path": str(snapshot),
        "model_cache_root": str(cache),
        "safetensors_shards": len(shards),
        "weight_bytes": size_bytes,
        "weight_gib": round(size_bytes / (1024**3), 3),
        "read_only_mount": True,
    }


def check_owned_files() -> dict:
    for path in (KEY_PATH, TLS_KEY_PATH, CERT_PATH, ENTRYPOINT_PATH):
        if not path.is_file():
            raise RuntimeError(f"required user-owned service file is missing: {path}")
        stat = path.stat()
        if stat.st_uid != os.getuid():
            raise RuntimeError(f"service file is not user-owned: {path}")
        if path in (KEY_PATH, TLS_KEY_PATH) and (stat.st_mode & 0o777) != 0o600:
            raise RuntimeError(f"secret file must have mode 0600: {path}")
        if path == ENTRYPOINT_PATH and (stat.st_mode & 0o777) & 0o077:
            raise RuntimeError(f"entrypoint wrapper must not be group/world-accessible: {path}")
    key = KEY_PATH.read_text().strip()
    if len(key) < 40 or "\n" in key:
        raise RuntimeError("API key file must contain one high-entropy token")
    cert_info = run(
        ["openssl", "x509", "-in", str(CERT_PATH), "-noout", "-fingerprint", "-sha256", "-subject", "-dates"],
        timeout=15,
    ).stdout.strip()
    cert_text = run(["openssl", "x509", "-in", str(CERT_PATH), "-noout", "-ext", "subjectAltName"], timeout=15).stdout
    if f"IP Address:{HOST}" not in cert_text:
        raise RuntimeError("self-signed TLS certificate is missing the bound IP SAN")
    return {
        "api_key_file": str(KEY_PATH),
        "api_key_file_mode": "0600",
        "api_key_file_owner_uid": os.getuid(),
        "api_key_value_recorded": False,
        "tls_certificate_file": str(CERT_PATH),
        "tls_private_key_file": str(TLS_KEY_PATH),
        "tls_private_key_mode": "0600",
        "tls_certificate_identity": cert_info,
        "entrypoint_wrapper": str(ENTRYPOINT_PATH),
        "entrypoint_wrapper_mode": oct(ENTRYPOINT_PATH.stat().st_mode & 0o777),
    }


def build_startup_receipt(image: dict, snapshot: dict, files: dict, pre: dict) -> dict:
    args = [
        MODEL_PATH,
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--served-model-name",
        MODEL_ID,
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        str(MAX_NUM_SEQS),
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        f"{GPU_MEMORY_UTILIZATION:.2f}",
        "--trust-remote-code",
        "--enforce-eager",
        "--default-chat-template-kwargs",
        '{"enable_thinking":false}',
        "--ssl-certfile",
        "/run/s8a4-tls/server.crt",
        "--ssl-keyfile",
        "/run/s8a4-tls/server.key",
        "--disable-fastapi-docs",
        "--disable-uvicorn-access-log",
    ]
    return {
        "schema": "s8-a4-qwen4-service-receipt-v1",
        "status": "CONFIGURED_BEFORE_FIRST_REQUEST",
        "created_at_local": now(),
        "created_at_utc": utc_now(),
        "host": {
            "hostname": socket.gethostname(),
            "os": sys.platform,
            "kernel": os.uname().release,
            "architecture": os.uname().machine,
            "bind_ip": HOST,
            "port": PORT,
            "host_firewall": "none; explicitly disclosed by S8-A4",
        },
        "image": image,
        "model": snapshot,
        "resource_gate_before_start": pre,
        "resource_guard": {
            "minimum_mem_available_gib": MIN_MEM_GIB,
            "maximum_combined_gpu_ratio": MAX_GPU_RATIO,
            "gpu_ratio_method": "requested vLLM fraction plus non-service nvidia-smi compute-app MiB divided by GB10 unified MemTotal; service PIDs excluded after launch; GPU memory.total reports N/A on this GB10",
            "requested_gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
            "memory_cap_interpretation": "same vLLM gpu-memory-utilization setting as successful synthetic smoke",
        },
        "credentials": files,
        "service": {
            "container_name": CONTAINER_NAME,
            "container_owner_label": OWNER_LABEL,
            "container_task_label": TASK_LABEL,
            "network_mode": "host",
            "docker_entrypoint": "/bin/sh mounted-entrypoint.sh; wrapper reads the 0600 key file into VLLM_API_KEY at runtime",
            "startup_arguments_redacted": args,
            "api_key_argument": "not present in Docker command/config; key loaded from read-only mounted file into process environment",
            "max_model_len": MAX_MODEL_LEN,
            "max_num_seqs": MAX_NUM_SEQS,
            "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
            "thinking_mode": "enable_thinking=false via default chat template kwargs; processor profile also used enable_thinking=false",
            "request_body_logging": "uvicorn access logging disabled; vLLM request logging not enabled",
            "model_mount": f"{snapshot['model_cache_root']}:/model-cache:ro",
            "offline_mode": True,
            "restart_policy": "no",
        },
        "source_ip_expected_from_lab2": "140.116.82.35" if HOST != "127.0.0.1" else None,
    }


def inspect_existing_container() -> None:
    result = run(
        ["docker", "ps", "-a", "--filter", f"name=^{CONTAINER_NAME}$", "--format", "{{.ID}}"],
        timeout=20,
    )
    if result.stdout.strip():
        raise RuntimeError(f"container name already exists; refusing to touch it: {result.stdout.strip()}")


def preflight() -> tuple[dict, dict, dict, dict]:
    BASE.mkdir(parents=True, exist_ok=True)
    os.chmod(BASE, 0o700)
    stale_outputs = [
        path
        for path in (
            STATUS_PATH,
            RECEIPT_PATH,
            STOP_PATH,
            SERVER_LOG_PATH,
            RESOURCE_TELEMETRY_PATH,
        )
        if path.exists()
    ]
    if stale_outputs:
        raise RuntimeError(f"refusing to overwrite existing run outputs: {stale_outputs}")
    if socket_is_listening() or not port_is_free():
        raise RuntimeError(f"refusing to start: {HOST}:{PORT} is already occupied")
    inspect_existing_container()
    image = inspect_image()
    snapshot = inspect_snapshot()
    files = check_owned_files()
    resources = resource_sample()
    if not resources["memory_gate_pass"] or not resources["gpu_ratio_gate_pass"]:
        raise RuntimeError(f"resource guard blocked startup: {resources}")
    return image, snapshot, files, resources


def docker_command() -> list[str]:
    return [
        "docker",
        "run",
        "-d",
        "--pull=never",
        "--name",
        CONTAINER_NAME,
        "--label",
        f"com.vtc.owner={OWNER_LABEL}",
        "--label",
        f"com.vtc.task={TASK_LABEL}",
        "--restart=no",
        "--network",
        "host",
        "--gpus",
        "device=0",
        "--mount",
        f"type=bind,src={MODEL_CACHE.resolve(strict=True)},dst=/model-cache,readonly",
        "--mount",
        f"type=bind,src={KEY_PATH},dst=/run/s8a4-secrets/api_key,readonly",
        "--mount",
        f"type=bind,src={CERT_PATH},dst=/run/s8a4-tls/server.crt,readonly",
        "--mount",
        f"type=bind,src={TLS_KEY_PATH},dst=/run/s8a4-tls/server.key,readonly",
        "--mount",
        f"type=bind,src={ENTRYPOINT_PATH},dst=/run/s8a4-entrypoint.sh,readonly",
        "--env",
        "CUDA_VISIBLE_DEVICES=0",
        "--env",
        "NVIDIA_VISIBLE_DEVICES=0",
        "--env",
        "HF_HUB_OFFLINE=1",
        "--env",
        "TRANSFORMERS_OFFLINE=1",
        "--env",
        "HF_HUB_DISABLE_TELEMETRY=1",
        "--env",
        "VLLM_NO_USAGE_STATS=1",
        "--env",
        "TOKENIZERS_PARALLELISM=false",
        "--entrypoint",
        "/bin/sh",
        IMAGE,
        "/run/s8a4-entrypoint.sh",
        MODEL_PATH,
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--served-model-name",
        MODEL_ID,
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        str(MAX_NUM_SEQS),
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        f"{GPU_MEMORY_UTILIZATION:.2f}",
        "--trust-remote-code",
        "--enforce-eager",
        "--default-chat-template-kwargs",
        '{"enable_thinking":false}',
        "--ssl-certfile",
        "/run/s8a4-tls/server.crt",
        "--ssl-keyfile",
        "/run/s8a4-tls/server.key",
        "--disable-fastapi-docs",
        "--disable-uvicorn-access-log",
    ]


def verify_ownership(container_id: str) -> dict | None:
    proc = subprocess.run(["docker", "inspect", container_id], capture_output=True, text=True, timeout=20)
    if proc.returncode:
        return None
    data = json.loads(proc.stdout)[0]
    labels = data.get("Config", {}).get("Labels") or {}
    if labels.get("com.vtc.owner") != OWNER_LABEL or labels.get("com.vtc.task") != TASK_LABEL:
        raise RuntimeError("container ownership labels do not match; refusing to stop it")
    return data


def parse_docker_memory(text: str) -> int:
    match = re.search(r"([0-9.]+)\s*(B|kB|KB|KiB|MB|MiB|GB|GiB|TB|TiB)", text, re.I)
    if not match:
        return 0
    value = float(match.group(1))
    factors = {
        "b": 1,
        "kb": 1000,
        "kib": 1024,
        "mb": 1000**2,
        "mib": 1024**2,
        "gb": 1000**3,
        "gib": 1024**3,
        "tb": 1000**4,
        "tib": 1024**4,
    }
    return int(value * factors[match.group(2).lower()])


def container_stats(container_id: str) -> tuple[float | None, int]:
    result = run(
        [
            "docker",
            "stats",
            "--no-stream",
            "--format",
            "{{.CPUPerc}}|{{.MemUsage}}",
            container_id,
        ],
        timeout=15,
    )
    cpu_text, _, memory_text = result.stdout.strip().partition("|")
    cpu_match = re.fullmatch(r"\s*([0-9.]+)%\s*", cpu_text)
    cpu_percent = float(cpu_match.group(1)) if cpu_match else None
    memory_bytes = parse_docker_memory(memory_text.split("/")[0].strip())
    return cpu_percent, memory_bytes


def collect_live_sample(container_id: str) -> dict:
    """Collect and persist one supervisor sample, including the container peak."""
    sample = resource_sample(container_id)
    cpu_percent, memory_bytes = container_stats(container_id)
    sample["container_cpu_percent"] = cpu_percent
    sample["container_memory_bytes"] = memory_bytes
    _STATE.setdefault("resource_samples", []).append(sample)
    with RESOURCE_TELEMETRY_PATH.open("a", encoding="utf-8") as telemetry:
        telemetry.write(json.dumps(sample, sort_keys=True) + "\n")
        telemetry.flush()
    previous_minimum = _STATE.get(
        "min_mem_available_gib", sample["mem_available_gib"]
    )
    _STATE["min_mem_available_gib"] = min(
        previous_minimum, sample["mem_available_gib"]
    )
    _STATE["peak_container_memory_bytes"] = max(
        _STATE.get("peak_container_memory_bytes", 0), memory_bytes
    )
    return sample


def prepare_credentials() -> int:
    """Create fresh run-scoped credentials without printing or recording secrets."""
    BASE.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(BASE, 0o700)
    for path in (KEY_PATH, TLS_KEY_PATH, CERT_PATH, ENTRYPOINT_PATH):
        if path.exists():
            raise RuntimeError(f"refusing to overwrite existing credential: {path}")

    key = (secrets.token_urlsafe(48) + "\n").encode("ascii")
    descriptor = os.open(KEY_PATH, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(key)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        KEY_PATH.unlink(missing_ok=True)
        raise

    try:
        run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:3072",
                "-nodes",
                "-keyout",
                str(TLS_KEY_PATH),
                "-out",
                str(CERT_PATH),
                "-days",
                "2",
                "-subj",
                f"/CN={HOST}",
                "-addext",
                f"subjectAltName=IP:{HOST}",
            ],
            timeout=60,
        )
        os.chmod(TLS_KEY_PATH, 0o600)
        os.chmod(CERT_PATH, 0o600)
        ENTRYPOINT_PATH.write_text(
            "#!/bin/sh\n"
            "set -eu\n"
            'export VLLM_API_KEY="$(cat /run/s8a4-secrets/api_key)"\n'
            'exec vllm serve "$@"\n',
            encoding="utf-8",
        )
        os.chmod(ENTRYPOINT_PATH, 0o700)
    except Exception:
        for path in (KEY_PATH, TLS_KEY_PATH, CERT_PATH, ENTRYPOINT_PATH):
            path.unlink(missing_ok=True)
        raise

    print(
        json.dumps(
            {
                "status": "CREDENTIALS_CREATED",
                "api_key_mode": oct(KEY_PATH.stat().st_mode & 0o777),
                "tls_private_key_mode": oct(TLS_KEY_PATH.stat().st_mode & 0o777),
                "tls_certificate_mode": oct(CERT_PATH.stat().st_mode & 0o777),
                "tls_certificate_sha256": __import__("hashlib").sha256(
                    CERT_PATH.read_bytes()
                ).hexdigest(),
                "secret_values_recorded": False,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


def resource_check() -> int:
    sample = resource_sample()
    passed = bool(sample["memory_gate_pass"] and sample["gpu_ratio_gate_pass"])
    print(
        json.dumps(
            {
                "status": "RESOURCE_GUARD_PASSED" if passed else "RESOURCE_GUARD_BLOCKED",
                **sample,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


def wait_ready(started: float) -> float:
    context = __import__("ssl").create_default_context(cafile=str(CERT_PATH))
    endpoint = f"https://{HOST}:{PORT}/health"
    save_status(state="LOADING", health_url=endpoint)
    last_note = 0.0
    while time.monotonic() - started < READY_TIMEOUT_SECONDS:
        if _STOP.is_set() or STOP_PATH.exists():
            raise RuntimeError("stop requested before service became ready")
        try:
            request = Request(endpoint, headers={"Accept": "text/plain"})
            with urlopen(request, timeout=8, context=context) as response:
                if response.status == 200:
                    elapsed = time.monotonic() - started
                    save_status(state="HEALTHY", health_status=response.status, load_to_health_seconds=round(elapsed, 3))
                    return elapsed
        except URLError:
            pass
        if time.monotonic() - last_note > 30:
            log("waiting for local HTTPS /health; no model request has been sent")
            last_note = time.monotonic()
        time.sleep(2)
    raise TimeoutError("HTTPS /health did not become ready before the startup deadline")


def stop_owned_container(container_id: str) -> dict:
    info = verify_ownership(container_id)
    if info is None:
        return {"container_found": False, "container_stopped": True}
    if info.get("State", {}).get("Running"):
        result = subprocess.run(
            ["docker", "stop", "--time", "20", container_id],
            capture_output=True,
            text=True,
            timeout=35,
        )
        if result.returncode:
            # Escalation is limited to the labeled container created by this run.
            info = verify_ownership(container_id)
            if info and info.get("State", {}).get("Running"):
                run(["docker", "kill", container_id], timeout=20)
    info = verify_ownership(container_id)
    if info and info.get("State", {}).get("Running"):
        raise RuntimeError("owned vLLM container remains running after stop")
    if info:
        run(["docker", "rm", container_id], timeout=30)
    return {"container_found": info is not None, "container_stopped": True, "container_removed": True}


def shutdown(container_id: str | None, *, reason: str, log_proc=None, log_handle=None) -> dict:
    save_status(state="STOPPING", stop_reason=reason)
    cleanup = {"container_found": False, "container_stopped": True}
    if container_id:
        cleanup = stop_owned_container(container_id)
    if log_proc and log_proc.poll() is None:
        log_proc.terminate()
        try:
            log_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            log_proc.kill()
    if log_handle:
        log_handle.close()
    after = read_meminfo()
    available_after = after["MemAvailable"] / (1024**3)
    baseline = _STATE.get("resource_gate_before_start", {}).get("mem_available_gib")
    reclaimed = baseline is None or available_after >= baseline - 2.0
    port_closed = not socket_is_listening()
    gpu_apps_after = dict(gpu_process_rows())
    gpu_reclaimed = not (set(_STATE.get("container_gpu_host_pids", [])) & gpu_apps_after.keys())
    result = {
        **cleanup,
        "stopped_at_local": now(),
        "mem_available_after_stop_gib": round(available_after, 3),
        "mem_available_before_start_gib": baseline,
        "memory_reclaimed_relative_to_prestart": reclaimed,
        "port_closed": port_closed,
        "service_gpu_processes_gone": gpu_reclaimed,
        "port": PORT,
        "host_bind": f"{HOST}:{PORT}",
    }
    if not port_closed:
        raise RuntimeError(f"listener remains on {HOST}:{PORT} after own container stop")
    if not reclaimed:
        result["memory_reclaim_warning"] = "MemAvailable did not return within 2 GiB of pre-start baseline"
    return result


def start_and_supervise() -> int:
    BASE.mkdir(parents=True, exist_ok=True)
    os.chmod(BASE, 0o700)
    if STOP_PATH.exists():
        raise RuntimeError(f"stale stop marker exists: {STOP_PATH}")
    image, snapshot, files, resources = preflight()
    receipt = build_startup_receipt(image, snapshot, files, resources)
    atomic_json(RECEIPT_PATH, receipt)
    _STATE.clear()
    _STATE.update(
        {
            "schema": "s8-a4-qwen4-service-status-v1",
            "state": "STARTING",
            "started_at_local": now(),
            "pid": os.getpid(),
            "receipt_path": str(RECEIPT_PATH),
            "resource_gate_before_start": resources,
            "load_metrics": None,
            "resource_samples": [],
        }
    )
    save_status()
    log("pre-start resource guard passed; launching owned Qwen4 container")

    container_id = None
    log_proc = None
    log_handle = None
    stop_reason = "requested_stop"
    successful = False
    try:
        result = run(docker_command(), timeout=120)
        container_id = result.stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{12,64}", container_id):
            raise RuntimeError("docker run did not return a valid container ID")
        info = verify_ownership(container_id)
        if not info:
            raise RuntimeError("new Qwen4 container disappeared after launch")
        _STATE["container"] = {
            "id": container_id,
            "name": CONTAINER_NAME,
            "host_pid": info.get("State", {}).get("Pid"),
            "owner_label": OWNER_LABEL,
            "model_revision_label": TASK_LABEL,
            "network_mode": "host",
            "bind": f"{HOST}:{PORT}",
            "gpu_device": 0,
            "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
            "model_mount_read_only": str(MODEL_CACHE.resolve(strict=True)),
        }
        save_status(state="LOADING")
        log_handle = open(SERVER_LOG_PATH, "ab", buffering=0)
        log_proc = subprocess.Popen(
            ["docker", "logs", "--follow", container_id],
            stdout=log_handle,
            stderr=log_handle,
            start_new_session=True,
        )
        launch_mono = time.monotonic()
        load_to_health = wait_ready(launch_mono)
        after_load = resource_sample(container_id)
        _STATE["container_gpu_host_pids"] = sorted(container_host_pids(container_id))
        _STATE["load_metrics"] = {
            "container_start_to_https_health_seconds": round(load_to_health, 3),
            "interpretation": "container start through verified local TLS /health readiness; includes engine initialization and weights",
        }
        _STATE["resource_after_load"] = after_load
        after_load["container_cpu_percent"], after_load["container_memory_bytes"] = container_stats(
            container_id
        )
        _STATE["peak_container_memory_bytes"] = after_load["container_memory_bytes"]
        _STATE["resource_samples"].append(after_load)
        with RESOURCE_TELEMETRY_PATH.open("x", encoding="utf-8") as telemetry:
            telemetry.write(json.dumps(after_load, sort_keys=True) + "\n")
            telemetry.flush()
            os.fsync(telemetry.fileno())
        if not after_load["memory_gate_pass"] or not after_load["gpu_ratio_gate_pass"]:
            stop_reason = "post_load_resource_gate_failed"
            save_status(state="RESOURCE_GUARD_BLOCKED", reason=stop_reason)
            raise RuntimeError(f"post-load resource guard blocked G1-prime: {after_load}")
        receipt["status"] = "READY_BEFORE_FIRST_REQUEST"
        receipt["container"] = _STATE["container"]
        receipt["load_metrics"] = _STATE["load_metrics"]
        receipt["resource_gate_after_load"] = after_load
        atomic_json(RECEIPT_PATH, receipt)
        save_status(state="READY", ready_at_local=now())
        log("Qwen4 API is healthy over local TLS and post-load resource guard passed")
        service_start = time.monotonic()
        next_status_save = 0.0
        while True:
            if _STOP.is_set() or STOP_PATH.exists():
                stop_reason = "owner_stop_request"
                break
            if time.monotonic() - service_start >= SERVICE_TTL_SECONDS:
                stop_reason = "service_ttl_reached"
                save_status(state="AUTO_STOP_TTL", limit_seconds=SERVICE_TTL_SECONDS)
                break
            time.sleep(POLL_SECONDS)
            sample = collect_live_sample(container_id)
            if not sample["memory_gate_pass"] or not sample["gpu_ratio_gate_pass"]:
                stop_reason = "live_resource_guard_failed"
                save_status(state="RESOURCE_GUARD_TRIGGERED", latest_resource_sample=sample)
                log(f"live resource guard failed; stopping only owned container: {sample}")
                break
            if time.monotonic() >= next_status_save:
                save_status(state="READY", latest_resource_sample=sample)
                next_status_save = time.monotonic() + 30
        stopped = shutdown(container_id, reason=stop_reason, log_proc=log_proc, log_handle=log_handle)
        successful = stop_reason == "owner_stop_request" and stopped["container_stopped"] and stopped["port_closed"]
        receipt["status"] = "SERVICE_STOPPED"
        receipt["shutdown"] = stopped
        receipt["stop_reason"] = stop_reason
        atomic_json(RECEIPT_PATH, receipt)
        save_status(
            state="STOPPED" if successful else "STOPPED_WITH_WARNING",
            shutdown=stopped,
            stop_reason=stop_reason,
            finished_at_local=now(),
        )
        log(f"service stopped; reason={stop_reason}; port_closed={stopped['port_closed']}")
        return 0 if successful else 2
    except Exception as exc:
        log(f"service step failed: {type(exc).__name__}: {exc}")
        save_status(state="FAILED", error=f"{type(exc).__name__}: {exc}", failed_at_local=now())
        if container_id:
            try:
                stopped = shutdown(container_id, reason="failure_cleanup", log_proc=log_proc, log_handle=log_handle)
                _STATE["shutdown"] = stopped
            except Exception as cleanup_exc:
                _STATE["cleanup_error"] = f"{type(cleanup_exc).__name__}: {cleanup_exc}"
            save_status(state="FAILED_STOPPED" if _STATE.get("shutdown") else "FAILED_CLEANUP_WARNING")
        receipt["status"] = _STATE.get("state", "FAILED")
        receipt["failure"] = _STATE.get("error")
        receipt["shutdown"] = _STATE.get("shutdown")
        atomic_json(RECEIPT_PATH, receipt)
        return 1


def request_stop() -> int:
    BASE.mkdir(parents=True, exist_ok=True)
    if not STATUS_PATH.exists():
        print("service status file does not exist; no stop signal written", file=sys.stderr)
        return 2
    state = json.loads(STATUS_PATH.read_text()).get("state")
    if state not in {"READY", "LOADING", "HEALTHY"}:
        print(f"service is not in a stoppable state: {state}", file=sys.stderr)
        return 2
    STOP_PATH.write_text(f"stop requested at {now()}\n")
    print("stop request recorded")
    return 0


def show_status() -> int:
    if not STATUS_PATH.exists():
        print("status file missing")
        return 2
    print(STATUS_PATH.read_text(), end="")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("credentials", "resource-check", "preflight", "start", "stop", "status"),
    )
    command = parser.parse_args().command
    if command == "credentials":
        return prepare_credentials()
    if command == "resource-check":
        return resource_check()
    if command == "preflight":
        image, snapshot, files, resources = preflight()
        print(
            json.dumps(
                {
                    "status": "PREFLIGHT_PASSED",
                    "image": image,
                    "model": snapshot,
                    "credentials": files,
                    "resource_gate": resources,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return 0
    if command == "start":
        try:
            return start_and_supervise()
        except Exception as exc:
            if not STATUS_PATH.exists():
                save_status(state="FAILED_BEFORE_START", error=str(exc))
            raise
    if command == "stop":
        return request_stop()
    return show_status()


if __name__ == "__main__":
    raise SystemExit(main())
