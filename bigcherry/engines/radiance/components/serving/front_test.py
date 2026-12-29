"""Card-free bc-serve front integration test with an owner behind --hold."""

import http.client
import http.server
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time


def fake_owner():
    assert "FRONT_TEST_KEY" not in os.environ
    assert "--keep-cache-dir" in sys.argv
    disk = Path(sys.argv[sys.argv.index("--keep-cache-disk-dir") + 1])
    assert disk.parent == Path(sys.argv[sys.argv.index("--work-root") + 1]) / "cache" / "kept"
    assert disk.is_dir() and disk.stat().st_mode & 0o777 == 0o700
    name = sys.argv[4]
    root = Path(sys.argv[sys.argv.index("--run-dir") + 1])
    port = int(os.environ["FRONT_TEST_PORT"])

    started = str(time.time_ns())

    def publish(state):
        doc = dict(owner_pid=os.getpid(), started_at=started, state=state, port=port, errors=[])
        tmp = root / "record.tmp"
        tmp.write_text(json.dumps(doc))
        tmp.replace(root / "session.json")
        with (root / "events").open("a") as f:
            print(name, state, file=f)
        return doc

    if name == "refused":
        print("environment notice", file=sys.stderr)
        print("resource held by test", file=sys.stderr)
        return 1
    record = root / "session.json"
    if record.exists():
        record.replace(root / "session.previous.json")
        # A measured retry archives another record before serving.
        record.write_text(json.dumps(dict(owner_pid=os.getpid(), started_at=started, state="restarting")))
        record.replace(root / "session.previous.json")
    if name == "bad":
        publish("failed")
        return 97
    if name == "retried":
        # The first engine ended and the session starts another one: not the end of the session (RSC55).
        publish("restarting")
        time.sleep(0.5)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            assert "Authorization" not in self.headers
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body.get("reject"):
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"prompt too long")
                return
            if body.get("die"):
                # RUM31: the engine's connection drops; the owner records why at once, late, never, or only in the
                # record of another session.
                how = body["die"]
                if body.get("stream"):
                    self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                                     b"Transfer-Encoding: chunked\r\n\r\n9\r\ndata: a\n\n\r\n")
                    self.wfile.flush()

                def record(identity, events):
                    tmp = root / "record.tmp"
                    tmp.write_text(json.dumps(dict(doc, started_at=identity, events=events)))
                    tmp.replace(root / "session.json")

                cause = [dict(kind="child_gone", cause="helper 1 was killed (signal 9)")]
                record(started, [])
                if how == "late":
                    threading.Timer(1.0, record, (started, cause)).start()
                elif how == "stale":
                    record("another session", cause)
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            if body.get("stall"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"data: started\n\n")
                self.connection.settimeout(10)
                assert self.connection.recv(1) == b""
                return
            self.send_response(200)
            if body.get("stream"):
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"data: hello\n\ndata: [DONE]\n\n")
            else:
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

    with socket.socket(socket.AF_UNIX) as ctl, http.server.HTTPServer(("127.0.0.1", port), Handler) as httpd:
        path = root / "session.sock"
        path.unlink(missing_ok=True)
        ctl.bind(str(path))
        ctl.listen()
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        doc = publish("running")
        drop_status = name == "second"
        while True:
            conn, _ = ctl.accept()
            with conn:
                cmd = conn.makefile("rb").readline().strip()
                if cmd == b"status" and drop_status:
                    drop_status = False
                    continue
                if cmd == b"stop":
                    doc = publish("stopped")
                conn.sendall(json.dumps(doc).encode() + b"\n")
                if cmd == b"stop":
                    return 0


def main(exe, root):
    with socket.socket() as public, socket.socket() as private:
        public.bind(("127.0.0.1", 0))
        private.bind(("127.0.0.1", 0))
        port, child = public.getsockname()[1], private.getsockname()[1]
    (root / "fixture.bin").touch()
    for name in ("first", "second", "bad", "refused", "retried"):
        (root / f"{name}.yaml").write_text(
            f"server: {{host: 127.0.0.1, port: {child}}}\nmodels: {{shared: {{model: fixture.bin}}}}\n"
        )
    (root / "broken.yaml").write_text("models: [\n")
    empty = root / "empty"
    empty.mkdir()
    bare = {k: v for k, v in os.environ.items() if k != "BIGCHERRY_CONFIGS"}
    for extra, why in (([], "no layouts folder"), (["--configs", empty], "no layout to serve")):
        done = subprocess.run([exe, "front", "--run-dir", root, "--work-root", root, "--model-root", root,
                               "--port", str(port), *extra], env=bare, capture_output=True, text=True, timeout=10)
        assert done.returncode and why in done.stderr and "BIGCHERRY_CONFIGS" in done.stderr, done.stderr
    cmd = [exe, "front", "--hold", f"{sys.executable} {__file__} fake", "--run-dir", root,
           "--work-root", root, "--configs", root, "--model-root", root, "--port", str(port),
           "--api-key-env", "FRONT_TEST_KEY", "--swap-wait", "5s", "--keep-cache-overflow", "disk"]
    env = dict(os.environ, FRONT_TEST_PORT=str(child), FRONT_TEST_KEY="secret")
    proc = subprocess.Popen(cmd, env=env, stderr=subprocess.PIPE, text=True)

    def request(model=None, auth=True, stream=False, reject=False, mime="application/json", die=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        headers = {"Authorization": "Bearer secret"} if auth else {}
        try:
            if model:
                headers["Content-Type"] = mime
                body = json.dumps(dict(model=model, stream=stream, reject=reject, die=die))
                conn.request("POST", "/v1/chat/completions", body, headers)
            else:
                conn.request("GET", "/v1/models", headers=headers)
            res = conn.getresponse()
            return res.status, res.read(), res.headers
        finally:
            conn.close()

    try:
        line = proc.stderr.readline()
        assert "not served" in line and "broken.yaml" in line, line
        line = proc.stderr.readline()
        assert "front listening" in line, line
        assert request(auth=False)[0] == 401
        assert request("shared")[0] == 404
        assert request("first", mime="text/plain")[0] == 415
        assert not (root / "events").exists()
        assert len(json.loads(request()[1])["data"]) == 5
        code, body, _ = request("first")
        assert code == 200 and json.loads(body)["model"] == "shared", (code, body)
        rejection = request("first", stream=True, reject=True)[1]
        assert b"event: error" in rejection and b"prompt too long" in rejection and b'"status":400' in rejection, rejection
        assert request("second", auth=False)[0] == 401
        assert (root / "events").read_text() == "first running\n"
        # Keep a real upstream connection open. A swap must expire without
        # interrupting this generation. Disconnecting releases it for a retry.
        running = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        running.request("POST", "/v1/chat/completions",
                        json.dumps(dict(model="first", stream=True, stall=True)),
                        {"Authorization": "Bearer secret", "Content-Type": "application/json"})
        stream = running.getresponse()
        assert stream.readline() == b"data: started\n"
        waiting = request("second", stream=True)
        assert b": waiting" in waiting[1] and b"event: error" in waiting[1], waiting
        assert (root / "events").read_text() == "first running\n"
        stream.close()
        running.close()
        assert request("second", stream=True)[1].endswith(b"data: hello\n\ndata: [DONE]\n\n")
        code, body, headers = request("bad")
        assert code == 503 and headers["Retry-After"], (code, body)
        code, body, _ = request("refused")
        assert code == 503 and b"resource held by test" in body, body
        assert request("retried")[0] == 200
        assert request("first")[0] == 200
        named = b"managed connection closed: helper 1 was killed (signal 9)"
        for stream_it in (False, True):
            code, body, _ = request("first", stream=stream_it, die="late")
            assert named in body and (b"event: error" in body if stream_it else code == 503), (code, body)
        for die, least in (("never", 2.5), ("stale", 2.5)):
            before = time.monotonic()
            code, body, _ = request("first", die=die)
            took = time.monotonic() - before
            assert code == 503 and b"managed connection closed" in body and b"helper" not in body, (die, code, body)
            assert least < took < 6, (die, took)
        silent = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        silent.request("POST", "/v1/chat/completions",
                       json.dumps(dict(model="first", stream=True, stall=True)),
                       {"Authorization": "Bearer secret", "Content-Type": "application/json"})
        active = silent.getresponse()
        assert active.readline() == b"data: started\n"
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(6) == 0
        active.close()
        silent.close()
        assert (root / "events").read_text().splitlines() == [
            "first running", "first stopped", "second running", "second stopped",
            "bad failed", "retried restarting", "retried running", "retried stopped", "first running", "first stopped",
        ]
    finally:
        if proc.returncode is None:
            proc.terminate()
        print(proc.communicate(timeout=10)[1], file=sys.stderr)


if __name__ == "__main__":
    if sys.argv[1] == "fake":
        sys.exit(fake_owner())
    with tempfile.TemporaryDirectory() as directory:
        main(sys.argv[1], Path(directory))
