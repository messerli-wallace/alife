"""Serve the replay viewer and the recordings in runs/replay/.

  python tools/replay_server.py            # http://127.0.0.1:8765
  tailscale serve --bg --https 8443 http://127.0.0.1:8765   # tailnet: https://<machine>.<tailnet>.ts.net:8443

  /               tools/replay.html
  /api/list       JSON list of recordings (name, MB, modified, plus <name>.json sidecar if present)
  /rec/<name>     the .alr file (Content-Length set, so the page can show load progress)

Binds to localhost only; tailscale serve is what exposes it, to the tailnet only.
"""
import json, os, re, sys, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "tools" / "replay.html"
RECS = ROOT / "runs" / "replay"
SAFE = re.compile(r"^[\w.\-]+\.alr$")


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/list":
            out = []
            for f in sorted(RECS.glob("*.alr"), key=lambda p: p.stat().st_mtime, reverse=True):
                st = f.stat()
                item = {"name": f.name, "mb": round(st.st_size / 1e6, 1),
                        "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))}
                side = f.with_suffix(".json")
                if side.exists():
                    try:
                        item["meta"] = json.loads(side.read_text(encoding="utf-8-sig"))
                    except ValueError:
                        pass
                out.append(item)
            return self.send(200, json.dumps(out).encode(), "application/json")
        if path.startswith("/rec/"):
            name = path[5:]
            f = RECS / name
            if not SAFE.match(name) or not f.is_file():
                return self.send(404, b"not found", "text/plain")
            size = f.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with f.open("rb") as fh:
                while chunk := fh.read(1 << 20):
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
            return
        self.send(404, b"not found", "text/plain")


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    RECS.mkdir(parents=True, exist_ok=True)
    print(f"replay server on http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
