"""Exercise the real lab2 client and analysis against loopback HTTPS only."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import ssl
import subprocess
import tempfile
import threading

import g1prime_a4_analysis as analysis


def main():
    key = "mock-only-" * 8
    observed = []
    errors = []

    class Mock(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, value):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {})
            elif self.path == "/v1/models" and self.headers.get("Authorization") == f"Bearer {key}":
                self.reply(200, {"data": [{"id": client.MODEL_ID}]})
            else:
                self.reply(401, {})

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            observed.append(hashlib.sha256(body).hexdigest())
            try:
                assert self.path == "/v1/chat/completions"
                assert self.headers["Authorization"] == f"Bearer {key}"
                allowed, selected, k = client.request_contract_info(body)
                request = json.loads(body)
                schema = request["response_format"]["json_schema"]["schema"]
                assert request["model"] == client.MODEL_ID
                assert request["max_tokens"] == 192 and request["temperature"] == 0
                selection_field = next(iter(schema["properties"]))
                ids = schema["properties"][selection_field]
                assert ids["minItems"] == ids["maxItems"] == k
                assert set(ids["items"]["enum"]) == set(allowed)
                if len(observed) == 2:
                    selected = ["UNKNOWN"] * k
                self.reply(200, {
                    "choices": [{"message": {"content": json.dumps({selection_field: selected})}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
                })
            except Exception as exc:
                errors.append(repr(exc))
                self.reply(500, {})

    with tempfile.TemporaryDirectory(prefix="s8-g1prime-mock-") as directory:
        base = Path(directory)
        os.environ["S8_G1P_CLIENT_DIR"] = directory
        import g1prime_a4_client_once as client

        subprocess.run([
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
            "-keyout", str(base / "mock.key"), "-out", str(client.CERT_PATH),
            "-days", "1", "-subj", "/CN=127.0.0.1",
            "-addext", "subjectAltName=IP:127.0.0.1",
        ], check=True, capture_output=True)
        client.KEY_PATH.write_text(key)
        client.KEY_PATH.chmod(0o600)
        client.atomic_json(client.SERVICE_RECEIPT_PATH, {
            "status": "READY_BEFORE_FIRST_REQUEST",
            "model": {"revision": client.MODEL_REVISION},
            "image": {"id": "sha256:b20a53a612d55298b1c4fe27af64c9e41216928120adce6166129fbd0cfb56a2"},
        })
        server = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(client.CERT_PATH, base / "mock.key")
        server.socket = context.wrap_socket(server.socket, server_side=True)
        client.HOST = client.EXPECTED_SOURCE_IP = "127.0.0.1"
        client.PORT = server.server_port
        client.BASE_URL = f"https://127.0.0.1:{client.PORT}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            profile = client.check_static_inputs()
            _, plan = client.make_unique_requests(profile)
            client.atomic_json(client.PLAN_PATH, plan)
            assert client.run_preflight() == client.run_experiment() == 0, errors
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
        assert not errors, errors
        assert observed[1:] == [row["request_sha256"] for row in plan["worklist"]]
        report = analysis.analyze(
            calls_path=client.CALLS_PATH, plan_path=client.PLAN_PATH,
            run_receipt_path=client.RUN_RECEIPT_PATH, manifest_path=client.MANIFEST_PATH,
            g0p_report_path=Path(__file__).with_name("G0P_REPORT.json"),
            output_json_path=base / "MOCK.json", output_md_path=base / "MOCK.md",
        )
        assert json.loads((base / "MOCK.json").read_text())["inputs"]["completed_model_requests"] == 216
        markdown = (base / "MOCK.md").read_text()
        assert markdown.startswith("# G1′ statistical analysis")
        assert report["support"]["unique_packets"] == 64
        assert report["technical"]["all_call_fallback_count"] == 1
        a5 = report["s8_a5_descriptive"]
        for split in ("D", "C"):
            strata = a5["recall_turnover_vs_B0"][split]
            assert set(strata) == {"ALL", *analysis.STRATA}
            for scope in strata.values():
                assert set(scope["arms"]) == set(analysis.ALL_ARMS)
                for row in scope["arms"].values():
                    assert row["pooled"]["net_hits"] == row["pooled"]["added_hits"] - row["pooled"]["lost_hits"]
                    assert row["r_del_prime_counts"]["numerator"] == row["pooled"]["lost_hits"]
        assert report["metrics"]["D"]["r_del_prime"]["zero_deletion_note"] in markdown
        assert all(statement in markdown for statement in analysis.A5_INTERPRETATION)
        assert "+0.0874" in markdown and "+0.0238" in markdown
        print(json.dumps({"status": "MOCK_PASSED", "packets": 64, "g1prime_mock_calls": 216,
                          "mock_smoke": 1, "verified_fallbacks": 1, "real_model_calls": 0,
                          "s8_a5_verified": True}))


if __name__ == "__main__":
    main()
