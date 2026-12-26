"""Wait for the dedicated local model. Only the read-only health probe is retried."""
from http.client import HTTPConnection, IncompleteRead
import json
from pathlib import Path
import socket
import subprocess
import sys
import time


def validate(body):
    if [item["id"] for item in json.loads(body)["data"]] != ["qwen4-35b-a3b-fp8"]:
        raise ValueError("unexpected model on reserved port")


def probe(port):
    loopback = socket.inet_ntoa(socket.INADDR_LOOPBACK.to_bytes(4, "big"))
    conn = HTTPConnection(loopback, port, timeout=5)
    try:
        conn.request("GET", "/v1/models")
        response = conn.getresponse()
        if response.status in (502, 503, 504):
            return None
        if response.status != 200:
            raise RuntimeError(f"unexpected model endpoint status {response.status}")
        body = response.read()
        validate(body)
        return body
    finally:
        conn.close()


def await_server(request, active, wait, timeout=1800):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        if not active():
            raise RuntimeError("local model container exited before readiness")
        try:
            body = request()
        except (ConnectionError, TimeoutError, IncompleteRead):
            body = None
        if body is not None:
            return body
        wait(5)
    raise TimeoutError("local model startup exceeded deadline")


if __name__ == "__main__":
    container, port = sys.argv[1:]
    def active():
        return subprocess.check_output(
            ["docker","inspect","--format","{{.State.Running}}",container],text=True
        ).strip()=="true"
    Path("dev2/models.json").write_bytes(await_server(lambda:probe(int(port)),active,time.sleep))
    print("READY: verified local model",flush=True)
