"""Serve the video gallery, the replay viewer and the recordings.

  python tools/replay_server.py            # http://127.0.0.1:8765
  tailscale serve --bg --https 8443 http://127.0.0.1:8765   # tailnet: https://<machine>.<tailnet>.ts.net:8443

  /               tools/videos.html: the videos in runs/neural/log/, newest first
  /replay         tools/replay.html: the interactive viewer for runs/replay/*.alr
  /api/videos     JSON list of videos (name, MB, modified, plus <name>.json sidecar if present)
  /api/list       JSON list of recordings (same shape)
  /video/<name>   an .mp4 (HTTP Range supported, so players can seek and phones can play)
  /rec/<name>     an .alr file (Content-Length set, so the page can show load progress)

Binds to localhost only; tailscale serve is what exposes it, to the tailnet only.

Public mode (a separate process, for Tailscale Funnel; see tools/public_site.py):

  python tools/replay_server.py 8766 --public
  tailscale funnel --bg --https 10000 http://127.0.0.1:8766

serves only the gallery, /api/videos and /video/<name>, behind a shared passphrase
(runs/public-site/passphrase.txt, created on first start, git-ignored).
"""
import json, re, sys, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GALLERY = ROOT / "tools" / "videos.html"
VIEWER = ROOT / "tools" / "replay.html"
RECS = ROOT / "runs" / "replay"
VIDS = ROOT / "runs" / "neural" / "log"
SAFE_REC = re.compile(r"^[\w.\-]+\.alr$")
SAFE_VID = re.compile(r"^[\w.\-]+\.mp4$")
RANGE = re.compile(r"bytes=(\d*)-(\d*)$")


def listing(folder, pattern):
    out = []
    for f in sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True):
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
    return out


class H(BaseHTTPRequestHandler):
    head = False    # a HEAD request: headers only

    def log_message(self, fmt, *args):
        pass

    def do_HEAD(self):
        self.head = True
        try:
            self.do_GET()
        finally:
            self.head = False

    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if not self.head:
            self.wfile.write(body)

    def stream(self, f, ctype):
        size = f.stat().st_size
        start, end = 0, size - 1
        m = RANGE.match(self.headers.get("Range", "") or "")
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:   # suffix range: the last N bytes
                start = max(0, size - int(m.group(2)))
            if start >= size or start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        if self.head:
            return
        left = end - start + 1
        with f.open("rb") as fh:
            fh.seek(start)
            while left > 0:
                chunk = fh.read(min(1 << 20, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
                left -= len(chunk)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            return self.send(200, GALLERY.read_bytes(), "text/html; charset=utf-8")
        if path in ("/replay", "/replay.html"):
            return self.send(200, VIEWER.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/videos":
            return self.send(200, json.dumps(listing(VIDS, "*.mp4")).encode(), "application/json")
        if path == "/api/list":
            return self.send(200, json.dumps(listing(RECS, "*.alr")).encode(), "application/json")
        if path.startswith("/video/"):
            name = path[7:]
            f = VIDS / name
            if not SAFE_VID.match(name) or not f.is_file():
                return self.send(404, b"not found", "text/plain")
            return self.stream(f, "video/mp4")
        if path.startswith("/rec/"):
            name = path[5:]
            f = RECS / name
            if not SAFE_REC.match(name) or not f.is_file():
                return self.send(404, b"not found", "text/plain")
            return self.stream(f, "application/octet-stream")
        self.send(404, b"not found", "text/plain")


if __name__ == "__main__":
    args = sys.argv[1:]
    public = "--public" in args
    args = [a for a in args if a != "--public"]
    port = int(args[0]) if args else (8766 if public else 8765)
    if public:
        import public_site
        handler = public_site.setup()
    else:
        RECS.mkdir(parents=True, exist_ok=True)
        handler = H
    print(f"{'public' if public else 'replay'} server on http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()
