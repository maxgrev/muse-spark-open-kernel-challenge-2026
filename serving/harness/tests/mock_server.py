"""Mock OpenAI-compatible streaming server (threaded) for tests.

Returns 220 deterministic tokens per request. The tokens depend on a hash of
the request messages plus `salt`. With diverge_frac > 0, that share of
requests changes from position `diverge_at` on, to mimic a candidate that
disagrees with stock. Serves /v1/chat/completions and /generate.
"""
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def tokens_for(key, salt, diverge_frac, diverge_at, n=220):
    h = int(hashlib.sha256((key + salt).encode()).hexdigest(), 16)
    base = int(hashlib.sha256(key.encode()).hexdigest(), 16)
    diverges = (base % 100) < diverge_frac * 100
    ids = []
    for i in range(n):
        v = (base + i * 7919) % 5000
        if diverges and i >= diverge_at:
            v = (h + i * 104729) % 5000
        ids.append(v)
    return ids


class MockServer:
    def __init__(self, salt="", diverge_frac=0.0, diverge_at=100, first_delay=0.02,
                 token_delay=0.001, n_tokens=220):
        self.salt, self.diverge_frac, self.diverge_at = salt, diverge_frac, diverge_at
        self.first_delay, self.token_delay, self.n_tokens = first_delay, token_delay, n_tokens
        self.active = self.max_active = self.count = 0
        self.lock = threading.Lock()
        self.bodies = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with outer.lock:
                    outer.active += 1
                    outer.count += 1
                    outer.max_active = max(outer.max_active, outer.active)
                    outer.bodies.append(body)
                try:
                    outer.respond(self, body)
                finally:
                    with outer.lock:
                        outer.active -= 1

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.url = "http://127.0.0.1:%d" % self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def respond(self, h, body):
        chat = "messages" in body
        key = json.dumps(body["messages"] if chat else body["text"], sort_keys=True)
        ids = tokens_for(key, self.salt, self.diverge_frac, self.diverge_at, self.n_tokens)
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.end_headers()

        def send(obj):
            h.wfile.write(("data: %s\n\n" % (obj if isinstance(obj, str) else json.dumps(obj))).encode())
            h.wfile.flush()

        time.sleep(self.first_delay)
        if chat:
            send({"choices": [{"delta": {"role": "assistant", "content": ""}}]})
            for t in ids:
                send({"choices": [{"delta": {"content": " w%d" % t}}]})
                time.sleep(self.token_delay)
            send({"choices": [{"delta": {}, "finish_reason": "length"}]})
            send({"choices": [], "usage": {"completion_tokens": len(ids)}})
        else:
            for i, t in enumerate(ids):
                send({"text": " w%d" % t, "output_ids": [t],
                      "meta_info": {"completion_tokens": i + 1}})
                time.sleep(self.token_delay)
        send("[DONE]")
