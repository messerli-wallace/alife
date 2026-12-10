"""Public, read-only mode of the replay server: the video gallery for family and friends.

  python tools/replay_server.py 8766 --public            # or tools/start-public-site.ps1
  tailscale funnel --bg --https 10000 http://127.0.0.1:8766
  tailscale funnel --https 10000 off                     # take it off the internet again

What is served (after login):
  /               tools/videos.html with the "interactive replays" link removed
  /api/videos     name, size, date and label of each runs/neural/log/*.mp4
  /video/<name>   one of those .mp4 files (HTTP Range, so phones can play and seek)
Everything else is 404: no /replay, /api/list, /rec/, no directory listing, no other files.

Access: one shared passphrase, kept in runs/public-site/passphrase.txt (made on first start
from easy words + digits; runs/ is git-ignored). Visitors get a login page; the right
passphrase (case, spaces and hyphens don't matter; compared in constant time) sets a
session cookie (HttpOnly, Secure, SameSite=Lax, 30 days). The cookie is an expiry signed
with HMAC keyed by the passphrase, so editing the file and restarting logs everyone out.
The passphrase never goes in a URL.

Hardening:
  - GET/HEAD only, plus POST to /login (body capped at 1 KB); other methods 501/405.
  - Security headers on every response: nosniff, Referrer-Policy no-referrer,
    X-Frame-Options DENY, and a CSP allowing only this origin (the page's own inline
    script/style are allowed by hash, nothing else).
  - Failed logins: an IP (an IPv6 /64) is locked out for 10 minutes after 10 failures in
    10 minutes; all logins pause if there are 200 failures in an hour (existing sessions
    keep working). Each failure also waits 1 s. The client IP is the last X-Forwarded-For
    entry, which tailscaled appends for Funnel traffic (earlier entries are client-supplied
    and ignored); without the header, the socket address.
  - At most 3 concurrent video streams per IP and 8 overall (503 + Retry-After beyond).
  - 30 s socket timeout, generic error text (tracebacks go to the server's stderr only),
    filenames whitelisted by regex and resolved to stay inside runs/neural/log.
  - Access log: runs/public-site/access.log (time, client IP, method, path, status).
"""
import base64, hashlib, hmac, ipaddress, json, re, secrets, threading, time, traceback
from collections import deque
from http.cookies import CookieError, SimpleCookie
from urllib.parse import parse_qs

import replay_server as rs

SITE = rs.ROOT / "runs" / "public-site"
PASSFILE = SITE / "passphrase.txt"
ACCESS_LOG = SITE / "access.log"
COOKIE = "alife_session"
SESSION_SECS = 30 * 86400
MAX_FAILS, FAIL_WINDOW = 10, 600          # per IP: 10 failures in 10 min -> locked 10 min
GLOBAL_FAILS, GLOBAL_WINDOW = 200, 3600   # everyone: 200 failures in an hour -> logins pause
STREAMS_PER_IP, STREAMS_TOTAL = 3, 8

WORDS = sorted(set("""
apple acorn amber anchor angel ant apron arrow aspen autumn badger bagel bakery bamboo banana
banjo barn basket beach beacon bean bear beaver bell berry bicycle birch biscuit bison blanket
blossom blue boat bonnet book boot bramble branch bread breeze brick bridge brook brush bubble
bucket buffalo bunny butter button cabin cactus cake camel candle canoe canyon carrot castle cedar
cello cherry chestnut chimney cider circle clover cloud coconut comet cookie copper coral cotton
cradle crane crayon creek cricket crown cupcake daisy dandelion dolphin donkey dragon drum duck
eagle earth elbow elephant elm ember falcon feather fern ferry fiddle field finch fireplace
flamingo flute forest fossil fox frog garden garnet gecko giraffe ginger glacier globe goose grape
gravel harbor harvest hazel hedgehog heron hill hippo honey horizon igloo island ivy jacket jaguar
jelly jungle kayak kettle kitten kiwi koala ladder lagoon lantern lemon lettuce lighthouse lily
lion llama lobster maple marble meadow melon mitten moon moose mountain muffin mushroom nectar
nest noodle nutmeg oak oasis ocean octopus olive orange orchard otter owl paddle panda pancake
parrot peach peanut pebble pelican penguin pepper piano pickle pillow pine planet plum pond
poppy potato pumpkin puppy quail quilt rabbit raccoon radish rainbow raven reef ribbon river robin
rocket rose saddle salmon sandal seal shell sheep sloth snail snow sparrow spoon squirrel star
stream sugar summer sunflower swan teapot thistle thunder tiger toast tomato tortoise tractor
trumpet tulip turnip turtle umbrella valley velvet violin volcano waffle walnut walrus willow
window winter wombat yogurt zebra
""".split()))

LOGIN_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>alife videos</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<style>
  html, body { margin: 0; background: #05070b; color: #d8dde6; font: 16px/1.45 system-ui, sans-serif; }
  main { max-width: 360px; margin: 18vh auto 0; padding: 0 20px; }
  h1 { font-size: 20px; font-weight: 600; margin: 0 0 6px; }
  p { color: #8b95a8; margin: 0 0 16px; font-size: 14px; }
  input, button { width: 100%; box-sizing: border-box; font: inherit; border-radius: 8px; padding: 11px 12px; }
  input { background: #0b0f17; color: #d8dde6; border: 1px solid #1f2736; margin-bottom: 10px; }
  button { background: #6aa9ff; color: #05070b; border: 0; font-weight: 600; cursor: pointer; }
  .err { color: #ff8a8a; }
</style>
</head>
<body>
<main>
  <h1>alife videos</h1>
  <p class="{cls}">{msg}</p>
  <form method="post" action="/login">
    <input type="password" name="p" placeholder="passphrase" autocomplete="current-password"
           autocapitalize="none" autocorrect="off" spellcheck="false" required autofocus>
    <button type="submit">Watch</button>
  </form>
</main>
</body>
</html>
"""

SCRIPT_RE = re.compile(r"<script>(.*?)</script>", re.S)
STYLE_RE = re.compile(r"<style>(.*?)</style>", re.S)
REPLAY_LINK_RE = re.compile(r'<a href="replay"[^>]*>.*?</a>', re.S)
CTRL_RE = re.compile(r"[^\x20-\x7e]")


def norm(p):
    """Passphrase as typed on a phone -> canonical form (lowercase, words joined by '-')."""
    return "-".join(p.lower().replace("-", " ").split())


def load_passphrase():
    SITE.mkdir(parents=True, exist_ok=True)
    if not PASSFILE.exists():
        words = [secrets.choice(WORDS) for _ in range(4)]
        PASSFILE.write_text("-".join(words + [str(secrets.randbelow(90) + 10)]) + "\n",
                            encoding="utf-8")
    p = norm(PASSFILE.read_text(encoding="utf-8-sig"))
    if len(p) < 16:
        raise SystemExit(f"passphrase in {PASSFILE} is too short (16+ characters)")
    return p


def csp_for(page):
    """CSP allowing only this origin, plus the page's own inline script/style by hash."""
    def hashes(rx):
        return " ".join("'sha256-%s'" % base64.b64encode(hashlib.sha256(m.encode()).digest()).decode()
                        for m in rx.findall(page))
    return ("default-src 'self'; script-src %s; style-src %s; img-src 'self'; media-src 'self'; "
            "connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; "
            "frame-ancestors 'none'" % (hashes(SCRIPT_RE) or "'none'", hashes(STYLE_RE) or "'none'"))


class Limits:
    """Failed-login lockouts and concurrent-stream counts, shared by all handler threads."""

    def __init__(self):
        self.lock = threading.Lock()
        self.fails = {}            # client key -> deque of failure times
        self.all_fails = deque()   # every failure time, for the global pause
        self.streams = {}          # client key -> open streams
        self.total = 0

    def locked(self, key):
        now = time.time()
        with self.lock:
            while self.all_fails and self.all_fails[0] < now - GLOBAL_WINDOW:
                self.all_fails.popleft()
            if len(self.all_fails) >= GLOBAL_FAILS:
                return True
            q = self.fails.get(key)
            if q:
                while q and q[0] < now - FAIL_WINDOW:
                    q.popleft()
                if not q:
                    del self.fails[key]
            return bool(q) and len(q) >= MAX_FAILS

    def failed(self, key):
        now = time.time()
        with self.lock:
            if len(self.fails) > 10000:   # keep memory bounded
                self.fails = {k: q for k, q in self.fails.items() if q and q[-1] > now - FAIL_WINDOW}
            self.fails.setdefault(key, deque()).append(now)
            self.all_fails.append(now)

    def ok(self, key):
        with self.lock:
            self.fails.pop(key, None)

    def open_stream(self, key):
        with self.lock:
            if self.total >= STREAMS_TOTAL or self.streams.get(key, 0) >= STREAMS_PER_IP:
                return False
            self.total += 1
            self.streams[key] = self.streams.get(key, 0) + 1
            return True

    def close_stream(self, key):
        with self.lock:
            self.total -= 1
            n = self.streams.get(key, 1) - 1
            if n > 0:
                self.streams[key] = n
            else:
                self.streams.pop(key, None)


def setup():
    """Load (or create) the passphrase and return the handler class for public mode."""
    passphrase = load_passphrase()
    key = hashlib.sha256(b"alife-public-session|" + passphrase.encode()).digest()
    limits = Limits()
    log_lock = threading.Lock()
    vids_root = rs.VIDS.resolve()

    def make_token():
        exp = int(time.time()) + SESSION_SECS
        return "%d.%s" % (exp, hmac.new(key, b"v1.%d" % exp, hashlib.sha256).hexdigest())

    def token_ok(tok):
        try:
            exp_s, mac = tok.split(".", 1)
            exp = int(exp_s)
        except ValueError:
            return False
        good = hmac.new(key, b"v1.%d" % exp, hashlib.sha256).hexdigest()
        return hmac.compare_digest(good, mac) and exp > time.time()

    def safe_video(name):
        if not rs.SAFE_VID.match(name):
            return None
        f = (rs.VIDS / name).resolve()
        return f if f.parent == vids_root and f.is_file() else None

    class PublicH(rs.H):
        timeout = 30                 # socket timeout: stalled clients don't hold threads
        server_version = "alife"
        sys_version = ""
        csp = "default-src 'none'; frame-ancestors 'none'"

        # --- plumbing -------------------------------------------------------------
        def version_string(self):
            return self.server_version

        def send_response(self, code, message=None):
            self.code = code
            super().send_response(code, message)

        def end_headers(self):
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", self.csp)
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("X-Robots-Tag", "noindex, nofollow")
            super().end_headers()

        def client_key(self):
            xff = self.headers.get("X-Forwarded-For", "")
            ip = xff.split(",")[-1].strip() if xff else self.client_address[0]
            try:
                a = ipaddress.ip_address(ip)
            except ValueError:
                return "?" + ip[:64]
            if a.version == 6:
                if a.ipv4_mapped:
                    return str(a.ipv4_mapped)
                return str(ipaddress.ip_network(f"{a}/64", strict=False))   # one home = one /64
            return str(a)

        def log_request_line(self, path):
            line = "%s %s %s %s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), self.client_key(),
                                         self.command, CTRL_RE.sub("?", path[:200]),
                                         getattr(self, "code", "-"))
            try:
                with log_lock, ACCESS_LOG.open("a", encoding="utf-8") as fh:
                    fh.write(line)
            except OSError:
                pass

        def handle_safely(self, fn):
            self.csp = PublicH.csp
            self.code = None
            path = self.path.split("?", 1)[0]
            try:
                fn(path)
            except OSError:          # client went away / timed out mid-stream
                self.close_connection = True
            except Exception:
                traceback.print_exc()
                self.close_connection = True
                if self.code is None:
                    try:
                        self.send(500, b"server error", "text/plain; charset=utf-8")
                    except OSError:
                        pass
            finally:
                self.log_request_line(path)

        def page(self, code, html, extra=()):
            self.csp = csp_for(html)
            body = html.encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            if not self.head:
                self.wfile.write(body)

        def login_page(self, code, msg="Enter the passphrase you were given.", err=False):
            self.page(code, LOGIN_PAGE.replace("{cls}", "err" if err else "").replace("{msg}", msg))

        def authed(self):
            raw = self.headers.get("Cookie")
            if not raw:
                return False
            try:
                c = SimpleCookie(raw)
            except CookieError:
                return False
            return COOKIE in c and token_ok(c[COOKIE].value)

        # --- methods --------------------------------------------------------------
        def do_GET(self):
            self.handle_safely(self.route_get)

        def do_HEAD(self):
            self.head = True
            try:
                self.handle_safely(self.route_get)
            finally:
                self.head = False

        def do_POST(self):
            self.handle_safely(self.route_post)

        def route_get(self, path):
            if path == "/login":
                return self.login_page(200)
            if not self.authed():
                if path in ("/", "/index.html"):
                    return self.login_page(401)
                return self.send(401, b"login required", "text/plain; charset=utf-8")
            if path in ("/", "/index.html"):
                return self.page(200, REPLAY_LINK_RE.sub("", rs.GALLERY.read_text(encoding="utf-8")))
            if path == "/api/videos":
                items = [{"name": x["name"], "mb": x["mb"], "modified": x["modified"],
                          **({"meta": {"label": str(x["meta"]["label"])}}
                             if isinstance(x.get("meta"), dict) and "label" in x["meta"] else {})}
                         for x in rs.listing(rs.VIDS, "*.mp4")]
                return self.send(200, json.dumps(items).encode(), "application/json")
            if path.startswith("/video/"):
                f = safe_video(path[7:])
                if not f:
                    return self.send(404, b"not found", "text/plain; charset=utf-8")
                who = self.client_key()
                if not limits.open_stream(who):
                    self.send_response(503)
                    self.send_header("Retry-After", "10")
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", "22")
                    self.end_headers()
                    if not self.head:
                        self.wfile.write(b"too many streams, wait")
                    return
                try:
                    return self.stream(f, "video/mp4")
                finally:
                    limits.close_stream(who)
            self.send(404, b"not found", "text/plain; charset=utf-8")

        def route_post(self, path):
            if path != "/login":
                self.close_connection = True
                self.send_response(405)
                self.send_header("Allow", "GET, HEAD")
                self.send_header("Content-Length", "0")
                return self.end_headers()
            who = self.client_key()
            if limits.locked(who):
                self.close_connection = True
                return self.login_page(429, "Too many wrong tries. Wait 10 minutes and try again.", True)
            try:
                n = int(self.headers.get("Content-Length", ""))
            except ValueError:
                n = -1
            if not 0 <= n <= 1024:
                self.close_connection = True
                return self.send(400, b"bad request", "text/plain; charset=utf-8")
            form = parse_qs(self.rfile.read(n).decode("utf-8", "replace"))
            typed = norm(form.get("p", [""])[0])
            if hmac.compare_digest(typed.encode(), passphrase.encode()):
                limits.ok(who)
                self.send_response(303)
                self.send_header("Location", "/")
                self.send_header("Set-Cookie", "%s=%s; Max-Age=%d; Path=/; HttpOnly; Secure; SameSite=Lax"
                                 % (COOKIE, make_token(), SESSION_SECS))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", "0")
                return self.end_headers()
            limits.failed(who)
            time.sleep(1)
            self.login_page(401, "That passphrase didn't work. Try again.", True)

    return PublicH
