#!/usr/bin/env python3
"""Nohup coordinator for the authorized S8-A4 G1-prime rerun."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time


HERE = Path(__file__).resolve().parent
KUO_ALIAS = "kuo"
LAB2_ALIAS = "lab2"
LAB2_TARGET = "p76141495@140.116.82.35"
RUN_NAME = "g1prime_a4_20261212_r2"
REMOTE_BASE = f"~/vlm4ts_stage8/{RUN_NAME}"
REMOTE_CLIENT = f"{REMOTE_BASE}/client"
REMOTE_ANALYSIS = f"{REMOTE_BASE}/analysis"
REMOTE_FROZEN = f"{REMOTE_BASE}/frozen"
SERVICE_SCRIPT_NAME = "qwen4_a4_service_once.py"
CLIENT_SCRIPT_NAME = "g1prime_a4_client_once.py"
ANALYSIS_SCRIPT_NAME = "g1prime_a4_analysis.py"
STATUS_REMOTE = f"{REMOTE_BASE}/g1prime_waiter_status.json"
TAKEOVER_RELEASE = "ENABLE_KUO_WAITER"
LAB2_PYTHON = "~/geo_pilot/s8_vlm_processor_profile_20261211/venv/bin/python"
LAB2_MANIFEST = "~/geo_pilot/s8_vlm_processor_profile_20261211/source/PACKET_MANIFEST_S8_VLM_v2.json"
POLL_SECONDS = 30
MAX_WAIT_SECONDS = 7 * 24 * 60 * 60
MANIFEST_SHA256 = (
    "1dcb6650344f2a027629f75638899b4e2e54373620c10e8c3b8e5b070aebad94"
)
PLAN_SHA256 = "9c0849aedb4ac212377e392e3090459032e6a2400eae23ea99947bf02ef6bf0a"
STATUS = {
    "schema": "S8_G1PRIME_WAITER_STATUS_V1",
    "run": RUN_NAME,
    "status": "INITIALIZING",
    "stage": "initializing",
    "updated_at_utc": None,
    "completed_calls": 0,
    "planned_calls": 216,
    "finished": False,
    "service_closed": False,
}
SERVICE_TERMINAL = {
    "STOPPED", "STOPPED_WITH_WARNING", "FAILED_STOPPED",
    "FAILED_CLEANUP_WARNING", "FAILED_BEFORE_START",
}
_STOP_REQUESTED = False
_RUN_ON_KUO = False


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    print(f"[{utc_now()}] {message}", flush=True)


def _ssh(host: str, remote_command: str, *, timeout=60, input_text=None):
    argv = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
    if _RUN_ON_KUO and host == KUO_ALIAS:
        argv = ["/bin/bash", "-c"]
    elif _RUN_ON_KUO and host == LAB2_ALIAS:
        argv += [
            "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes",
            "-p", "6222", "-i", str(Path.home() / ".ssh/id_ed25519_kuo_to_lab2"),
            LAB2_TARGET,
        ]
    else:
        argv.append(host)
    return subprocess.run(
        [*argv, remote_command],
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _checked_ssh(host: str, command: str, *, timeout=60, input_text=None) -> str:
    result = _ssh(host, command, timeout=timeout, input_text=input_text)
    if result.returncode:
        raise RuntimeError(
            f"SSH {host} command failed (rc={result.returncode}): "
            f"{result.stderr[-1200:]}"
        )
    return result.stdout


def _parse_last_json(text: str) -> dict:
    for line in reversed(text.splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise RuntimeError(f"remote command did not return a JSON object: {text[-1000:]}")


def _remote_python(host: str, source: str, *, timeout=60, input_text=None) -> str:
    return _checked_ssh(
        host, "python3 -c " + shlex.quote(source), timeout=timeout, input_text=input_text
    )


def write_status(**updates) -> None:
    STATUS.update(updates)
    STATUS["updated_at_utc"] = utc_now()
    payload = json.dumps(STATUS, ensure_ascii=False, sort_keys=True)
    # Build the exact ~/vlm4ts_stage8/<run>/... path without shell interpolation.
    source = (
        "import json,os,sys;from pathlib import Path;"
        f"p=Path.home()/'vlm4ts_stage8'/{RUN_NAME!r}/'g1prime_waiter_status.json';"
        "p.parent.mkdir(parents=True,exist_ok=True);"
        "t=p.with_suffix('.json.tmp');"
        "t.write_text(sys.stdin.read(),encoding='utf-8');"
        "os.chmod(t,0o600);os.replace(t,p);"
        "print(json.dumps({'status':'WRITTEN','path':str(p)}))"
    )
    output = _remote_python(KUO_ALIAS, source, input_text=payload)
    _parse_last_json(output)
    log(f"state={STATUS['status']} stage={STATUS['stage']}")


def _scp_to(local_path: Path, host: str, remote_path: str) -> None:
    result = subprocess.run(
        ["scp", "-q", "-o", "BatchMode=yes", str(local_path), f"{host}:{remote_path}"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"scp to {host} failed (rc={result.returncode}): {result.stderr[-1200:]}"
        )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install_attempt_files() -> dict:
    write_status(stage="installing_attempt_files")
    _checked_ssh(
        KUO_ALIAS,
        f"umask 077; mkdir -p {REMOTE_BASE}; chmod 700 {REMOTE_BASE}",
    )
    _checked_ssh(
        LAB2_ALIAS,
        f"umask 077; mkdir -p {REMOTE_CLIENT} {REMOTE_ANALYSIS} {REMOTE_FROZEN}; "
        f"chmod 700 {REMOTE_BASE} {REMOTE_CLIENT} {REMOTE_ANALYSIS} {REMOTE_FROZEN}",
    )
    _scp_to(HERE / SERVICE_SCRIPT_NAME, KUO_ALIAS, f"{REMOTE_BASE}/service_once.py")
    _scp_to(HERE / CLIENT_SCRIPT_NAME, LAB2_ALIAS, f"{REMOTE_CLIENT}/client_once.py")
    _scp_to(HERE / ANALYSIS_SCRIPT_NAME, LAB2_ALIAS, f"{REMOTE_ANALYSIS}/analysis.py")
    _scp_to(
        HERE / "G0P_REPORT.json",
        LAB2_ALIAS,
        f"{REMOTE_FROZEN}/G0P_REPORT.json",
    )
    result = _checked_ssh(
        LAB2_ALIAS,
        f"umask 077; {LAB2_PYTHON} {REMOTE_CLIENT}/client_once.py prepare",
        timeout=60 * 60,
    )
    plan = _parse_last_json(result)
    if (
        plan.get("status") != "PREPARED_NO_MODEL_REQUESTS"
        or plan.get("planned_model_requests") != 216
        or plan.get("global_images_checked") != 64
        or plan.get("local_images_checked") != 832
        or plan.get("plan_sha256") != PLAN_SHA256
    ):
        raise RuntimeError(f"lab2 request-plan preparation failed validation: {plan}")
    return {
        "plan_sha256": plan.get("plan_sha256"),
        "planned_model_requests": plan.get("planned_model_requests"),
        "global_images_checked": plan.get("global_images_checked"),
        "local_images_checked": plan.get("local_images_checked"),
        "source_script_sha256": {
            "service": _sha256(HERE / SERVICE_SCRIPT_NAME),
            "client": _sha256(HERE / CLIENT_SCRIPT_NAME),
            "analysis": _sha256(HERE / ANALYSIS_SCRIPT_NAME),
        },
    }


def read_s7_gate() -> dict:
    source = r"""
import json,os,subprocess
from pathlib import Path
out=Path.home()/"core2612/S7/out/S7_A3_G1_PILOT025_20261210"
statuses=[]
for p in sorted(out.glob("*status*.json"),key=lambda x:x.stat().st_mtime_ns):
    try:
        d=json.loads(p.read_text())
    except Exception:
        statuses.append({"path":str(p),"status":"MALFORMED"})
        continue
    statuses.append({
        "path":str(p),
        "status":str(d.get("status") or d.get("state") or d.get("final_status") or "UNKNOWN").upper(),
        "failed_step":d.get("failed_step"),
        "ended_utc":d.get("ended_utc") or d.get("completed_at_utc") or d.get("finished_at"),
    })
rows=subprocess.check_output(["ps","-eo","pid=,args="],text=True).splitlines()
markers=("/core2612/S7/","S7_A3_G1_PILOT025_20261210","full_pool_encode_retry10e",
         "s7_failfast_watch_retry10e","s7_source_repair_closeout",
         "S7_P1_STREAM","S7_P2_A3_tokens_kuo_20261211")
active=[]
for row in rows:
    try:
        pid=int(row.strip().split(None,1)[0])
    except (ValueError,IndexError):
        continue
    if pid==os.getpid():
        continue
    cmd=row.split(None,1)[1] if len(row.split(None,1))>1 else ""
    executable=cmd.split(None,1)[0].rsplit("/",1)[-1] if cmd else ""
    if not executable.startswith("python") and executable not in ("torchrun","accelerate"):
        continue
    if not any(m in cmd for m in markers):
        continue
    active.append({"pid":pid,"command":cmd[:300]})
latest=statuses[-1] if statuses else None
active_states={"RUNNING","STARTING","QUEUED","PENDING","IN_PROGRESS"}
status_terminal=(latest is None or
                (latest["status"] not in active_states and latest["status"]!="MALFORMED"))
ready=not active and status_terminal
print(json.dumps({
    "ready":ready,
    "active_encode_processes":active,
    "latest_status":latest,
    "status_files":statuses,
    "interpretation":(
        "S7 priority slot is free; latest status is terminal (success or failure)"
        if ready else "wait for S7 encode/repair process and nonterminal status to finish"
    )
}))
"""
    return _parse_last_json(_remote_python(KUO_ALIAS, source))


def read_resource_gate() -> dict:
    command = f"python3 {REMOTE_BASE}/service_once.py resource-check"
    output = _checked_ssh(KUO_ALIAS, command, timeout=90)
    return _parse_last_json(output)


def read_service_status() -> dict | None:
    source = (
        "import json;from pathlib import Path;"
        f"p=Path.home()/'vlm4ts_stage8'/{RUN_NAME!r}/'service_status.json';"
        "print(json.dumps(json.loads(p.read_text()) if p.is_file() else {'state':'MISSING'}))"
    )
    return _parse_last_json(_remote_python(KUO_ALIAS, source))


def start_service() -> int:
    command = (
        f"cd {REMOTE_BASE} || exit 1; umask 077; "
        f"nohup python3 {REMOTE_BASE}/service_once.py start "
        f"> {REMOTE_BASE}/service_supervisor.log 2>&1 </dev/null & echo $!"
    )
    output = _checked_ssh(KUO_ALIAS, command)
    for line in reversed(output.splitlines()):
        if line.strip().isdigit():
            return int(line.strip())
    raise RuntimeError(f"could not obtain service supervisor PID: {output[-500:]}")


def transfer_client_credentials() -> None:
    secret_source = (
        "import base64;from pathlib import Path;"
        f"p=Path.home()/'vlm4ts_stage8'/{RUN_NAME!r}/'api_key';"
        "print('S8G1P_SECRET:'+base64.b64encode(p.read_bytes()).decode('ascii'))"
    )
    secret_output = _remote_python(KUO_ALIAS, secret_source)
    secret_lines = [
        line.removeprefix("S8G1P_SECRET:")
        for line in secret_output.splitlines()
        if line.startswith("S8G1P_SECRET:")
    ]
    if len(secret_lines) != 1:
        raise RuntimeError("could not safely retrieve the fresh API key from Kuo")
    secret_bytes = base64.b64decode(secret_lines[0], validate=True)
    secret = secret_bytes.decode("ascii")
    if len(secret.strip()) < 40 or "\n" in secret.strip():
        raise RuntimeError("Kuo generated API key has an invalid format")
    dest_key = f"{REMOTE_CLIENT}/api_key"
    install = (
        f"umask 077; cat > {dest_key}; chmod 600 {dest_key}; "
        f"test \"$(stat -c %a {dest_key})\" = 600"
    )
    _checked_ssh(LAB2_ALIAS, install, input_text=secret)
    secret = ""
    cert_source = (
        "import base64;from pathlib import Path;"
        f"p=Path.home()/'vlm4ts_stage8'/{RUN_NAME!r}/'server.crt';"
        "print('S8G1P_CERT:'+base64.b64encode(p.read_bytes()).decode('ascii'))"
    )
    cert_output = _remote_python(KUO_ALIAS, cert_source)
    cert_lines = [
        line.removeprefix("S8G1P_CERT:")
        for line in cert_output.splitlines()
        if line.startswith("S8G1P_CERT:")
    ]
    if len(cert_lines) != 1:
        raise RuntimeError("could not safely retrieve the TLS certificate from Kuo")
    cert_bytes = base64.b64decode(cert_lines[0], validate=True)
    cert_install = (
        f"umask 077; base64 -d > {REMOTE_CLIENT}/server.crt; "
        f"chmod 600 {REMOTE_CLIENT}/server.crt"
    )
    _checked_ssh(LAB2_ALIAS, cert_install, input_text=cert_lines[0])
    receipt = _remote_artifact_json(
        KUO_ALIAS,
        f"Path.home()/'vlm4ts_stage8'/'{RUN_NAME}'/'service_receipt.json'",
    )
    receipt_install = (
        f"umask 077; cat > {REMOTE_CLIENT}/service_receipt.json; "
        f"chmod 600 {REMOTE_CLIENT}/service_receipt.json"
    )
    _checked_ssh(
        LAB2_ALIAS,
        receipt_install,
        input_text=json.dumps(receipt, ensure_ascii=False, sort_keys=True) + "\n",
    )
    if not cert_bytes.startswith(b"-----BEGIN CERTIFICATE-----"):
        raise RuntimeError("transferred TLS certificate is not PEM encoded")


def run_client_preflight() -> dict:
    command = (
        f"{LAB2_PYTHON} {REMOTE_CLIENT}/client_once.py preflight"
    )
    output = _checked_ssh(LAB2_ALIAS, command, timeout=15 * 60)
    summary = _parse_last_json(output)
    if summary.get("status") != "PASSED":
        raise RuntimeError("lab2 preflight did not pass")
    return _remote_artifact_json(
        LAB2_ALIAS, f"Path.home()/'vlm4ts_stage8'/{RUN_NAME!r}/'client'/'preflight_receipt.json'"
    )


def start_g1prime() -> int:
    command = (
        f"cd {REMOTE_CLIENT} || exit 1; umask 077; "
        f"nohup {LAB2_PYTHON} {REMOTE_CLIENT}/client_once.py run "
        f"> {REMOTE_CLIENT}/client_run.log 2>&1 </dev/null & echo $!"
    )
    output = _checked_ssh(LAB2_ALIAS, command)
    for line in reversed(output.splitlines()):
        if line.strip().isdigit():
            return int(line.strip())
    raise RuntimeError(f"could not obtain client process PID: {output[-500:]}")


def client_progress(client_pid: int) -> dict:
    source = rf"""
import json,subprocess
from pathlib import Path
base=Path.home()/"vlm4ts_stage8/{RUN_NAME}/client"
calls=base/"calls.jsonl"
receipt=base/"run_receipt.json"
try:
    count=sum(1 for line in calls.open() if line.strip()) if calls.is_file() else 0
except OSError:
    count=0
proc=subprocess.run(["ps","-p","{client_pid}","-o","stat="],capture_output=True,text=True)
state=proc.stdout.strip()
print(json.dumps({{"completed_calls":count,"receipt":json.loads(receipt.read_text()) if receipt.is_file() else None,
                  "process_alive":bool(state) and not state.startswith("Z")}}))
"""
    return _parse_last_json(_remote_python(LAB2_ALIAS, source))


def stop_service() -> dict:
    _checked_ssh(KUO_ALIAS, f"umask 077; touch {REMOTE_BASE}/STOP")
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        state = read_service_status()
        if state and state.get("state") in SERVICE_TERMINAL:
            return state
        time.sleep(3)
    raise TimeoutError("Qwen service did not reach a terminal shutdown state")


def verify_service_closed() -> bool:
    result = _checked_ssh(
        KUO_ALIAS,
        "set -e; listeners=$(ss -H -ltn 'sport = :8000'); "
        "containers=$(docker ps -aq --filter 'name=^/s8a4-qwen4-g1prime-20261212-r2$'); "
        'if [ -z "$listeners" ] && [ -z "$containers" ]; then echo CLOSED; fi',
    )
    return result.strip() == "CLOSED"


def _remote_artifact_json(host: str, expression: str) -> dict:
    source = (
        "import json;from pathlib import Path;"
        f"p=Path({expression});"
        "print(json.dumps(json.loads(p.read_text()) if p.is_file() else {}))"
    )
    return _parse_last_json(_remote_python(host, source))


def analyze_remote() -> dict:
    write_status(stage="analyzing", analysis_status="RUNNING")
    command = (
        f"{LAB2_PYTHON} {REMOTE_ANALYSIS}/analysis.py "
        f"--calls {REMOTE_CLIENT}/calls.jsonl "
        f"--plan {REMOTE_CLIENT}/request_plan.json "
        f"--run-receipt {REMOTE_CLIENT}/run_receipt.json "
        f"--g0p-report {REMOTE_FROZEN}/G0P_REPORT.json "
        f"--manifest {LAB2_MANIFEST} "
        f"--output-json {REMOTE_ANALYSIS}/G1P_ANALYSIS.json "
        f"--output-md {REMOTE_ANALYSIS}/G1P_ANALYSIS.md"
    )
    output = _checked_ssh(LAB2_ALIAS, command, timeout=30 * 60)
    _parse_last_json(output)
    return _remote_artifact_json(
        LAB2_ALIAS, f"Path.home()/'vlm4ts_stage8'/'{RUN_NAME}'/'analysis'/'G1P_ANALYSIS.json'"
    )


def _record_interim_report(plan_receipt: dict) -> None:
    report_md = HERE / "G1P_REPORT.md"
    with report_md.open("a", encoding="utf-8") as stream:
        stream.write(
            "\n## Authorized second attempt\n\n"
            "The first attempt sent zero model requests. The owner authorized a fresh "
            "attempt. The monitor now records the existing `container_stats` memory "
            "sample, with a regression test for live telemetry. The four scripts passed "
            "pyflakes and py_compile. Lab2's isolated loopback HTTPS dry-run exercised "
            "216 frozen requests, the synthetic smoke, B0 fallback and report generation "
            "with zero model inference. Fresh API-key and TLS files are created only "
            "after the S7 and resource gates pass.\n\n"
            f"Run `{RUN_NAME}`; request plan `{plan_receipt['plan_sha256']}`; "
            f"ALIGN status on kuo: `{STATUS_REMOTE}`.\n"
        )


def prepare_takeover(previous_pid: int) -> dict:
    base = Path(REMOTE_BASE).expanduser()
    status = json.loads((base / "g1prime_waiter_status.json").read_text())
    if (
        status.get("waiter_pid") != previous_pid
        or status.get("status") != "RUNNING"
        or status.get("stage") not in {"waiting_for_s7", "waiting_for_resource_guard"}
        or status.get("completed_calls") != 0
        or status.get("request_plan_sha256") != PLAN_SHA256
        or any((base / name).exists() for name in ("service_status.json", "api_key", "STOP", TAKEOVER_RELEASE))
        or not verify_service_closed()
    ):
        raise RuntimeError("takeover requires the previous waiter to be at the untouched prelaunch gate")
    lab2 = _checked_ssh(
        LAB2_ALIAS,
        f"set -e; cd {REMOTE_CLIENT}; "
        "for file in api_key preflight_receipt.json SYNTHETIC_SMOKE_STARTED RUN_STARTED calls.jsonl run_receipt.json STOP; "
        "do test ! -e \"$file\" || exit 1; done; "
        "sha256sum request_plan.json client_once.py "
        f"{REMOTE_ANALYSIS}/analysis.py {REMOTE_FROZEN}/G0P_REPORT.json",
    )
    expected = {
        "request_plan.json": PLAN_SHA256,
        "client_once.py": _sha256(HERE / CLIENT_SCRIPT_NAME),
        "analysis.py": _sha256(HERE / ANALYSIS_SCRIPT_NAME),
        "G0P_REPORT.json": _sha256(HERE / "G0P_REPORT.json"),
    }
    for line in lab2.splitlines():
        fields = line.split(maxsplit=1)
        if len(fields) == 2 and Path(fields[1]).name in expected:
            name = Path(fields[1]).name
            if fields[0] != expected.pop(name):
                raise RuntimeError(f"staged lab2 file hash mismatch: {name}")
    if expected or _sha256(base / "service_once.py") != _sha256(HERE / SERVICE_SCRIPT_NAME):
        raise RuntimeError("staged attempt is missing a verified client, analysis, or service file")
    STATUS.update(status)
    return {
        "plan_sha256": PLAN_SHA256,
        "planned_model_requests": 216,
        "global_images_checked": 64,
        "local_images_checked": 832,
        "source_script_sha256": {
            "service": _sha256(HERE / SERVICE_SCRIPT_NAME),
            "client": _sha256(HERE / CLIENT_SCRIPT_NAME),
            "analysis": _sha256(HERE / ANALYSIS_SCRIPT_NAME),
        },
    }


def _write_final_report(
    plan_receipt: dict,
    service_receipt: dict,
    preflight_receipt: dict,
    run_receipt: dict,
    analysis: dict,
    secret_cleanup: dict,
) -> None:
    old = json.loads((HERE / "G1P_REPORT.json").read_text(encoding="utf-8"))
    original = old.get("first_attempt_record", old)
    final_status = analysis.get("status", "ANALYSIS_FAILED")
    report = {
        "schema": "S8_VLM_G1_PRIME_EXECUTION_REPORT_V2",
        "status": "COMPLETE",
        "classification": final_status,
        "created_at_utc": utc_now(),
        "attempt_1_technical_abort": {
            "status": original.get("status"),
            "classification": original.get("classification"),
            "failure": original.get("service_attempt", {}).get("failure"),
            "g1prime_requests_sent": original.get("model_requests", {}).get(
                "g1prime_requests_sent", 0
            ),
            "synthetic_inference_requests_sent_from_lab2": original.get(
                "model_requests", {}
            ).get("preflight_synthetic_inference_requests_sent_from_lab2", 0),
            "service_receipt_sha256": original.get("service_attempt", {})
            .get("service_receipt", {})
            .get("sha256"),
            "preserved_full_record": original,
        },
        "attempt_2": {
            "run": RUN_NAME,
            "authorized": True,
            "plan": plan_receipt,
            "service_receipt": service_receipt,
            "lab2_preflight_receipt": preflight_receipt,
            "run_receipt": run_receipt,
            "secret_cleanup": secret_cleanup,
            "align_status_path": str(STATUS_REMOTE),
            "host_firewall": "none; disclosed per S8-A4",
        },
        "analysis": analysis,
        "monitoring_fix_and_validation": {
            "bug": "NameError: name 'docker_memory' is not defined",
            "fix": "collect_live_sample uses container_stats' container_memory_bytes output for peak telemetry",
            "regression_test": "test_qwen4_a4_service.py covers resource sampling, telemetry append, minimum RAM, and peak container-memory tracking",
            "static_analysis": "pyflakes and python -m py_compile",
            "dry_run": "workflow dry-run sent zero HTTP/model requests",
        },
        "repository": {
            "preregistration_modified": False,
            "commit_or_push_performed": False,
        },
    }
    (HERE / "G1P_REPORT.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md = [
        "# G1′ execution report — attempt 2",
        "",
        f"**Execution:** `COMPLETED`; **analysis:** `{final_status}`.",
        "",
        "## Attempt 1: technical abort and correction",
        "",
        "The first attempt reached local TLS health and passed its post-load resource "
        "guard, then the Kuo supervisor failed with `NameError: docker_memory` in its "
        "live-monitor loop. Lab2 stopped before network preflight. Attempt 1 sent "
        "**0 synthetic inference requests and 0 G1′ calls**; its receipt remains "
        "embedded in `G1P_REPORT.json`.",
        "",
        "The stale variable was replaced by the memory value returned from "
        "`container_stats` in a single monitor-sample helper. A regression test "
        "covers that exact monitor path; pyflakes, py_compile, unit tests, and a "
        "zero-request workflow dry-run ran before launch.",
        "",
        "## Attempt 2",
        "",
        f"- Fresh API key and self-signed TLS material were generated for `{RUN_NAME}`; "
        "API key and private key were mode 0600 and removed from both hosts after shutdown.",
        f"- Frozen manifest: `{MANIFEST_SHA256}`. Request plan: "
        f"`{plan_receipt.get('plan_sha256')}`; 64 global and 832 local image hashes checked.",
        f"- Model requests completed: {run_receipt.get('completed_model_requests')}/"
        f"{run_receipt.get('planned_model_requests')}; retries: {run_receipt.get('retries')}.",
        f"- Synthetic preflight: `{preflight_receipt.get('status')}`; service shutdown "
        f"state: `{service_receipt.get('status')}`.",
        "- Service bound only to `192.168.65.11:8000`; no host firewall was configured, "
        "as disclosed by S8-A4.",
        f"- ALIGN-visible state file: `{STATUS_REMOTE}`.",
        "",
        "## Statistical result",
        "",
        (HERE / "G1P_ANALYSIS.md").read_text(encoding="utf-8").strip()
        if (HERE / "G1P_ANALYSIS.md").is_file()
        else "See the `analysis` object in `G1P_REPORT.json` and attempt-2 artifacts.",
        "",
        "No preregistration edits, commit, or push were performed.",
    ]
    (HERE / "G1P_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (HERE / "G1P_ANALYSIS.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def cleanup_secrets() -> dict:
    # Cleanup commands only name this attempt's generated files; never print their contents.
    kuo_source = (
        "from pathlib import Path;import json;"
        f"b=Path.home()/'vlm4ts_stage8'/{RUN_NAME!r};"
        "names=('api_key','server.key','server.crt','entrypoint.sh');"
        "[(b/n).unlink(missing_ok=True) for n in names];"
        "print(json.dumps({'remaining':[n for n in names if (b/n).exists()]}))"
    )
    lab2_source = (
        "from pathlib import Path;import json;"
        f"b=Path.home()/'vlm4ts_stage8'/{RUN_NAME!r}/'client';"
        "names=('api_key','server.crt');"
        "[(b/n).unlink(missing_ok=True) for n in names];"
        "print(json.dumps({'remaining':[n for n in names if (b/n).exists()]}))"
    )
    kuo_result = _parse_last_json(_remote_python(KUO_ALIAS, kuo_source))
    lab2_result = _parse_last_json(_remote_python(LAB2_ALIAS, lab2_source))
    return {
        "kuo_remaining_secret_files": kuo_result.get("remaining"),
        "lab2_remaining_secret_files": lab2_result.get("remaining"),
        "removed": not kuo_result.get("remaining") and not lab2_result.get("remaining"),
    }


def _signal_handler(signum, _frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    log(f"received signal {signum}; stop requested")


def run_waiter(max_wait_seconds: int, takeover_pid: int | None = None) -> int:
    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)
    if takeover_pid is None:
        _checked_ssh(KUO_ALIAS, f"umask 077; mkdir {REMOTE_BASE}")
    service_started = False
    service_stopped = False
    credentials_created = False
    client_started = False
    service = {}
    plan_receipt = {}
    preflight_receipt = {}
    run_receipt = {}
    service_receipt = {}
    analysis = {}
    cleanup = {}
    if takeover_pid is not None:
        plan_receipt = prepare_takeover(takeover_pid)
        write_status(stage="waiting_for_takeover_release", waiter_pid=os.getpid(), waiter_host=os.uname().nodename)
        release = Path(REMOTE_BASE).expanduser() / TAKEOVER_RELEASE
        while not release.is_file():
            if _STOP_REQUESTED:
                return 1
            time.sleep(1)
    try:
        if takeover_pid is None:
            write_status(status="RUNNING", stage="initializing", waiter_pid=os.getpid())
            plan_receipt = install_attempt_files()
            _record_interim_report(plan_receipt)
        previous_s7 = STATUS.get("s7_gate") or {}
        write_status(
            stage="waiting_for_s7",
            request_plan_sha256=plan_receipt.get("plan_sha256"),
            s7_gate=None,
        )
        wait_started = time.monotonic()
        observed_s7_pids = {row["pid"] for row in previous_s7.get("active_encode_processes", [])}
        while True:
            if _STOP_REQUESTED:
                raise RuntimeError("waiter interrupted before G1-prime launch")
            s7 = read_s7_gate()
            current_s7_pids = {row["pid"] for row in s7["active_encode_processes"]}
            observed_s7_pids.update(current_s7_pids)
            s7["observed_encode_processes_ended"] = bool(observed_s7_pids and not current_s7_pids)
            s7_ready = s7.get("ready") or s7["observed_encode_processes_ended"]
            write_status(stage="waiting_for_s7", s7_gate=s7)
            gate = read_resource_gate() if s7_ready else {}
            if gate:
                write_status(stage="waiting_for_resource_guard", resource_gate=gate)
            if gate.get("memory_gate_pass") and gate.get("gpu_ratio_gate_pass"):
                break
            if time.monotonic() - wait_started > max_wait_seconds:
                raise TimeoutError("timed out waiting for S7 and the resource guard")
            time.sleep(POLL_SECONDS)

        write_status(stage="creating_fresh_credentials", s7_gate=s7)
        credentials_created = True
        credentials = _parse_last_json(_checked_ssh(
            KUO_ALIAS,
            f"python3 {REMOTE_BASE}/service_once.py credentials",
            timeout=90,
        ))

        preflight_command = (
            f"python3 {REMOTE_BASE}/service_once.py preflight"
        )
        preflight = _parse_last_json(
            _checked_ssh(KUO_ALIAS, preflight_command, timeout=180)
        )
        if preflight.get("status") != "PREFLIGHT_PASSED":
            raise RuntimeError(f"service startup preflight failed: {preflight}")
        final_s7 = read_s7_gate()
        if _STOP_REQUESTED or final_s7["active_encode_processes"] or not (
            final_s7.get("ready") or s7["observed_encode_processes_ended"]
        ):
            raise RuntimeError("S7 became active again or launch was interrupted")
        write_status(stage="starting_qwen_service", resource_gate=gate, credentials=credentials)
        service_started = True
        service_pid = start_service()
        write_status(stage="service_loading", service_supervisor_pid=service_pid)

        deadline = time.monotonic() + 20 * 60
        while time.monotonic() < deadline:
            if _STOP_REQUESTED:
                raise RuntimeError("waiter interrupted while Qwen service was loading")
            service = read_service_status() or {}
            if service.get("state") == "READY":
                break
            if service.get("state") in SERVICE_TERMINAL:
                raise RuntimeError(f"Qwen service failed before ready: {service}")
            time.sleep(5)
        else:
            raise TimeoutError("Qwen service failed to become ready within 20 minutes")

        transfer_client_credentials()
        write_status(stage="lab2_tls_auth_synthetic_preflight")
        preflight_receipt = run_client_preflight()
        if preflight_receipt.get("status") != "PASSED":
            raise RuntimeError(f"lab2 synthetic/API preflight did not pass: {preflight_receipt}")
        write_status(stage="g1prime_calls", completed_calls=0)
        client_started = True
        client_pid = start_g1prime()
        client_deadline = time.monotonic() + 12 * 60 * 60
        while time.monotonic() < client_deadline:
            if _STOP_REQUESTED:
                raise RuntimeError("waiter interrupted during G1-prime; no client retry will occur")
            progress = client_progress(client_pid)
            write_status(
                stage="g1prime_calls",
                completed_calls=progress.get("completed_calls", 0),
                client_pid=client_pid,
            )
            if progress.get("receipt"):
                run_receipt = progress["receipt"]
                break
            if not progress.get("process_alive"):
                raise RuntimeError(
                    "lab2 client exited without a complete run receipt; "
                    f"calls_written={progress.get('completed_calls', 0)}"
                )
            if read_service_status().get("state") != "READY":
                raise RuntimeError("service exited readiness during G1-prime")
            time.sleep(30)
        else:
            raise TimeoutError("G1-prime client exceeded 12-hour deadline")
        if (
            run_receipt.get("status") != "COMPLETE"
            or run_receipt.get("completed_model_requests") != 216
            or run_receipt.get("retries") != 0
        ):
            raise RuntimeError(f"G1-prime run receipt is incomplete: {run_receipt}")

        write_status(stage="stopping_qwen_service", completed_calls=216)
        service = stop_service()
        service_stopped = True
        service_receipt = _remote_artifact_json(
            KUO_ALIAS, f"Path.home()/'vlm4ts_stage8'/'{RUN_NAME}'/'service_receipt.json'"
        )
        if (
            service.get("state") != "STOPPED"
            or not service.get("shutdown", {}).get("port_closed")
            or not service.get("shutdown", {}).get("container_removed")
            or not service.get("shutdown", {}).get("service_gpu_processes_gone")
            or not verify_service_closed()
        ):
            raise RuntimeError(f"service did not shut down cleanly: {service}")

        write_status(stage="removing_credentials")
        cleanup = cleanup_secrets()
        if not cleanup["removed"]:
            raise RuntimeError(f"generated credentials remain on a host: {cleanup}")

        write_status(service_closed=True, service_shutdown=service["shutdown"])
        analysis = analyze_remote()
        # Fetch the analysis markdown after shutdown and include the full result in the report.
        analysis_md = _remote_python(
            LAB2_ALIAS,
            (
                "from pathlib import Path;import sys;"
                f"p=Path.home()/'vlm4ts_stage8'/'{RUN_NAME}'/'analysis'/'G1P_ANALYSIS.md';"
                "sys.stdout.write(p.read_text())"
            ),
        )
        marker = "# G1′ statistical analysis"
        if marker in analysis_md:
            analysis_md = analysis_md[analysis_md.index(marker):]
        (HERE / "G1P_ANALYSIS.md").write_text(analysis_md, encoding="utf-8")
        _write_final_report(
            plan_receipt,
            service_receipt,
            preflight_receipt,
            run_receipt,
            analysis,
            cleanup,
        )
        write_status(
            status="COMPLETE",
            stage="complete",
            finished=True,
            service_closed=True,
            analysis_status=analysis.get("status"),
            completed_calls=216,
            service_shutdown=service.get("shutdown"),
            secret_cleanup=cleanup,
        )
        return 0
    except Exception as error:
        log(f"waiter failed: {type(error).__name__}: {error}")
        if client_started:
            try:
                _checked_ssh(LAB2_ALIAS, f"umask 077; touch {REMOTE_CLIENT}/STOP")
            except Exception as client_error:
                log(f"client stop marker failed: {client_error}")
        if service_started and not service_stopped:
            try:
                service = stop_service()
                service_stopped = True
                service_receipt = _remote_artifact_json(
                    KUO_ALIAS,
                    f"Path.home()/'vlm4ts_stage8'/'{RUN_NAME}'/'service_receipt.json'",
                )
            except Exception as stop_error:
                log(f"service cleanup failed: {type(stop_error).__name__}: {stop_error}")
        closed = False
        try:
            closed = (not service_started or service_stopped) and verify_service_closed()
        except Exception as closure_error:
            log(f"could not confirm service closure: {closure_error}")
        if credentials_created and closed:
            try:
                cleanup = cleanup_secrets()
            except Exception as cleanup_error:
                log(f"credential cleanup failed: {type(cleanup_error).__name__}: {cleanup_error}")
        try:
            write_status(
                status="FAILED_CLOSED" if closed else "FAILED_CLOSURE_UNVERIFIED",
                stage="failed",
                finished=True,
                service_closed=closed,
                error=f"{type(error).__name__}: {error}",
                completed_calls=STATUS.get("completed_calls", 0),
                service_shutdown=service_receipt.get("shutdown"),
                secret_cleanup=cleanup,
            )
        except Exception as status_error:
            log(f"could not write terminal status: {type(status_error).__name__}: {status_error}")
        return 1


def main() -> int:
    global _RUN_ON_KUO
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-wait-hours", type=float, default=MAX_WAIT_SECONDS / 3600)
    parser.add_argument("--take-over-waiting", type=int, metavar="MAC_WAITER_PID")
    args = parser.parse_args()
    if args.max_wait_hours <= 0:
        parser.error("--max-wait-hours must be positive")
    if args.take_over_waiting is None:
        return run_waiter(int(args.max_wait_hours * 3600))
    _RUN_ON_KUO = True
    os.umask(0o077)
    lock = Path(REMOTE_BASE).expanduser() / "kuo_waiter.lock"
    with lock.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_waiter(int(args.max_wait_hours * 3600), args.take_over_waiting)


if __name__ == "__main__":
    raise SystemExit(main())
