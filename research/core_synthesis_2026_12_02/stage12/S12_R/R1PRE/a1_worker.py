"""Single-host job. Only the pinned inputs, scorer and named files are accepted."""
import csv
import fcntl
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import socket
import ssl
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ENDPOINT = ("192.168.65.11", 43681)
ORDER = HERE/"order.csv"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


if digest(ORDER.read_bytes()) != "696056ceb1b60f68ea2d8daa655976fa8cbdbd8669715319b6a10b71f7c67356":
    raise ValueError("wrong order")
with ORDER.open() as f:
    IDS = [r["id"] for r in csv.DictReader(f) if r["batch"]]


def save(path, raw):
    tmp = path.with_suffix(".part")
    tmp.write_bytes(raw)
    tmp.replace(path)


def run(host, sid, sha):
    if sid not in IDS:
        raise ValueError("outside A1")
    job = HERE/"jobs"/sid
    with (job/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if digest((job/"input"/(sid+".npz")).read_bytes()) != sha:
            raise ValueError("input changed")
        if (job/"status").exists():
            return
        save(HERE/"current", (sid+"\n").encode())
        start = time.time()
        with (job/"log").open("x") as log:
            code = subprocess.call(["bash", HERE/"a1_job.sh", host, sid],
                                   stdout=log, stderr=subprocess.STDOUT)
        info = dict(host=host, start=start, end=time.time(), code=code, sha=sha)
        save(job/"status", json.dumps(info).encode())
        save(HERE/"current", b"IDLE\n")


def tls(server):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(HERE.parent/"queue.crt", HERE.parent/"queue.key")
    ctx.load_verify_locations(HERE.parent/"peer.crt")
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


class Handler(BaseHTTPRequestHandler):
    def reply(self, data):
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            return self.reply(b"OK")
        if self.path == "/close":
            self.reply(b"CLOSED")
            self.server.finished = True
            return
        fields = self.path.split("/")
        if len(fields) != 3 or fields[1] not in IDS:
            return self.send_error(404)
        _, sid, kind = fields
        job = HERE/"jobs"/sid
        targets = {"status":job/"status", "manifest":job/"output/manifest.json",
                   "scores":job/"output"/(sid+".npz")}
        if kind not in targets:
            return self.send_error(404)
        return self.reply(targets[kind].read_bytes())

    def do_POST(self):
        sid = self.path.removeprefix("/")
        n = int(self.headers["Content-Length"])
        if sid not in IDS or not 0 < n < 8_000_000:
            return self.send_error(403)
        raw = self.rfile.read(n)
        if len(raw) != n or digest(raw) != self.headers["Input-SHA"]:
            return self.send_error(400)
        job = HERE/"jobs"/sid
        (job/"input").mkdir(parents=True, exist_ok=True)
        path = job/"input"/(sid+".npz")
        if path.exists() and path.read_bytes() != raw:
            return self.send_error(409)
        save(path, raw)
        run("kuo", sid, digest(raw))
        self.reply((job/"status").read_bytes())


def request(path, body=None):
    conn = http.client.HTTPSConnection(*ENDPOINT, context=tls(False), timeout=7200)
    try:
        conn.request("POST" if body else "GET", "/"+path, body=body,
                     headers={"Input-SHA":digest(body)} if body else {})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"worker HTTP {response.status}")
        return response.read()
    finally:
        conn.close()


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "serve":
        class Server(HTTPServer):
            finished = False

            def get_request(self):
                sock, addr = socket.socket.accept(self.socket)
                sock.settimeout(60)
                return context.wrap_socket(sock, server_side=True), addr
        context = tls(True)
        with Server(ENDPOINT, Handler) as server:
            print("READY", flush=True)
            server.timeout = 300
            deadline = time.time()+4*86400
            while not server.finished and time.time() < deadline:
                server.handle_request()
    elif sys.argv[1] == "health":
        print(request("health"))
    else:
        run(*sys.argv[1:])
