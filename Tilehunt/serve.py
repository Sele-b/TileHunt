"""
python tilehunt.py serve: the map, served on this machine, with a Compute
button in the planners.

The page sends what the planner already knows -- the square or the tiles,
the points, the waypoints, the name -- and the route is computed here, in
native Python, by the very same command line the copy-paste version runs.
Nothing about routing is reimplemented: a computation is `main(argv)`, so
its defaults, its checks and its files in Runs/ are exactly the command's.

Only the standard library is used. The server listens on 127.0.0.1 alone,
refuses requests carrying another site's Origin or Host (so a web page you
happen to visit cannot start computations on your machine), and runs one
computation at a time.
"""
from __future__ import annotations

import http.server
import io
import itertools
import json
import math
import sys
import threading
import time
import traceback
import urllib.parse
import webbrowser
from pathlib import Path

from . import layout
from . import solver as _solver
from .layout import run_name
from .viewer import route_payload

MAX_LINES = 4000            # log lines kept per computation
MAX_POINTS = 600            # progress points kept per computation
MAX_VIA = 50
MAX_WANT = 3000
NTILES = 1 << 14

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".gpx": "application/gpx+xml",
    ".txt": "text/plain; charset=utf-8",
}


# --------------------------------------------------------------------------- #
# Output routing: what a computation prints goes to its page, not the terminal
# --------------------------------------------------------------------------- #

class _Router(io.TextIOBase):
    """
    Stands in for sys.stdout and sys.stderr while serving.

    Text written by a computation's thread is handed to that computation;
    anything else reaches the real stream. The routing code itself is left
    alone: it keeps printing exactly what it prints on the command line, and
    the page shows those same lines.
    """

    def __init__(self, real):
        self.real = real
        self.sinks: dict[int, object] = {}

    def write(self, s: str) -> int:
        sink = self.sinks.get(threading.get_ident())
        if sink is None:
            return self.real.write(s)
        sink(s)
        return len(s)

    def flush(self) -> None:
        self.real.flush()

    def isatty(self) -> bool:
        return False

    @property
    def encoding(self) -> str:
        return getattr(self.real, "encoding", "utf-8")


class Job:
    """One computation: its command line, its output, its progress, its end."""

    def __init__(self, jid: int, kind: str, name: str, argv: list[str]):
        self.id = jid
        self.kind = kind                 # "Square" or "TileSeeker"
        self.name = name
        self.argv = argv
        self.status = "running"          # running, done, stopped, failed
        self.lines: list[str] = []
        self.first_line = 0              # index of lines[0] once trimmed
        self._partial = ""
        self.progress: list[list[float]] = []
        self.best_km: float | None = None
        self.stop_asked = False
        self.error: str | None = None
        self.result: dict | None = None
        self.files: dict[str, str] = {}
        self.started = time.time()
        self.ended: float | None = None
        self.lock = threading.Lock()

    def write(self, s: str) -> None:
        with self.lock:
            # a carriage return rewrites the line in place on a terminal;
            # here the line just keeps its last version
            *done, self._partial = (self._partial + s).split("\n")
            self.lines.extend(d.rsplit("\r", 1)[-1] for d in done)
            extra = len(self.lines) - MAX_LINES
            if extra > 0:
                del self.lines[:extra]
                self.first_line += extra

    def on_progress(self, km: float, seconds: float) -> None:
        with self.lock:
            self.best_km = km
            self.progress.append([round(seconds, 2), round(km, 3)])
            if len(self.progress) > MAX_POINTS:
                # keep the first point and thin the rest evenly
                self.progress = self.progress[:1] + self.progress[2::2]

    def snapshot(self, since: int) -> dict:
        with self.lock:
            start = max(since, self.first_line) - self.first_line
            lines = self.lines[start:]
            return {
                "id": self.id, "kind": self.kind, "name": self.name,
                "status": self.status,
                "elapsed": round((self.ended or time.time()) - self.started, 1),
                "lines": lines,
                "next": self.first_line + len(self.lines),
                "live": self._partial.rsplit("\r", 1)[-1],
                "best_km": self.best_km,
                "progress": self.progress,
                "error": self.error,
                "files": self.files,
                "result": self.result if self.status in ("done", "stopped") else None,
            }


# --------------------------------------------------------------------------- #
# From what the page sends to a command line
# --------------------------------------------------------------------------- #

class BadRequest(ValueError):
    pass


def _latlon(v, what: str) -> str:
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise BadRequest(f"{what} must be [lat, lon]")
    lat, lon = (float(x) for x in v)
    if not (math.isfinite(lat) and math.isfinite(lon)
            and -90 <= lat <= 90 and -180 <= lon <= 180):
        raise BadRequest(f"{what} is not a valid position")
    return f"{lat:.6f},{lon:.6f}"


def _tile(v, what: str) -> str:
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise BadRequest(f"{what} must be [x, y]")
    x, y = (int(n) for n in v)
    if not (0 <= x < NTILES and 0 <= y < NTILES):
        raise BadRequest(f"{what} is not a z14 tile")
    return f"{x},{y}"


def build_argv(req: dict, db: str,
               extra: list[str] = ()) -> tuple[str, str, list[str]]:
    """
    The command line for a request, built from a whitelist: the page never
    supplies a flag or a path of its own, only values, each checked. `extra`
    comes from the terminal that started the server (--route-args), never
    from the page.
    """
    kind = req.get("kind")
    if kind not in ("square", "seeker"):
        raise BadRequest("kind must be square or seeker")
    raw = str(req.get("name") or "").strip()
    if not raw:
        raise BadRequest("the ride needs a name")
    try:
        name = run_name(raw)
    except SystemExit as exc:
        raise BadRequest(str(exc.code))

    argv = ["compSquareRoute" if kind == "square" else "compTileSeekerRoute",
            "--db", db]
    if kind == "square":
        corners = req.get("corners")
        if not isinstance(corners, list) or len(corners) != 2:
            raise BadRequest("a square needs two corners")
        argv += ["--corners", _tile(corners[0], "corner"), _tile(corners[1], "corner")]
    else:
        want = req.get("want")
        if not isinstance(want, list) or not want:
            raise BadRequest("pick at least one tile to collect")
        if len(want) > MAX_WANT:
            raise BadRequest(f"at most {MAX_WANT} tiles at once")
        for t in want:
            argv += ["--want", _tile(t, "wanted tile")]
    argv += ["--start-at", _latlon(req.get("start"), "start"),
             "--end-at", _latlon(req.get("end"), "end")]
    via = req.get("via") or []
    if not isinstance(via, list) or len(via) > MAX_VIA:
        raise BadRequest(f"at most {MAX_VIA} waypoints")
    for v in via:
        argv += ["--via", _latlon(v, "waypoint")]
    argv += list(extra)
    argv += ["--runname", name,
             "--data-dir", str(layout.DATA_DIR),
             "--maps-dir", str(layout.MAPS_DIR),
             "--runs-dir", str(layout.RUNS_DIR)]
    return ("Square" if kind == "square" else "TileSeeker"), name, argv


# --------------------------------------------------------------------------- #
# The server
# --------------------------------------------------------------------------- #

class State:
    def __init__(self, db: str, start_page: str, port: int,
                 extra: list[str] = ()):
        self.db = db
        self.extra = list(extra)
        self.start_page = start_page
        self.port = port
        self.jobs: dict[int, Job] = {}
        self.current: Job | None = None
        self.ids = itertools.count(1)
        self.lock = threading.Lock()
        self.out = _Router(sys.stdout)
        self.err = _Router(sys.stderr)

    def busy(self) -> bool:
        return self.current is not None and self.current.status == "running"

    def start(self, req: dict) -> Job:
        kind, name, argv = build_argv(req, self.db, self.extra)
        with self.lock:
            if self.busy():
                raise RuntimeError("a computation is already running")
            job = Job(next(self.ids), kind, name, argv)
            self.jobs[job.id] = job
            self.current = job
        threading.Thread(target=self._run, args=(job,), daemon=True,
                         name=f"tilehunt-job-{job.id}").start()
        return job

    def _run(self, job: Job) -> None:
        from .cli import main            # the command line, unchanged

        tid = threading.get_ident()
        self.out.sinks[tid] = job.write
        self.err.sinks[tid] = job.write
        _solver.clear_stop()
        _solver.PROGRESS_HOOK = job.on_progress
        try:
            main(job.argv)
            folder = layout.find_run(job.name)
            if folder is None:
                raise RuntimeError("the computation wrote no run folder")
            jpath = folder / f"{job.name}.route.json"
            with open(jpath, encoding="utf-8") as fh:
                rj = json.load(fh)
            rel = folder.relative_to(layout.RUNS_DIR).as_posix()
            job.files = {k: f"/runs/{rel}/{job.name}{s}"
                         for k, s in (("gpx", ".gpx"), ("json", ".route.json"))
                         if (folder / f"{job.name}{s}").exists()}
            job.result = route_payload(rj)
            job.status = "stopped" if job.stop_asked else "done"
        except SystemExit as exc:
            # the command's own refusals (too far to snap, a tile with no
            # road, a bad name) arrive as SystemExit with their message
            code = exc.code
            job.error = code.strip() if isinstance(code, str) else (
                "the command stopped" if code in (None, 0) else
                "the command refused the request; see the log")
            job.status = "failed"
        except Exception:                                   # noqa: BLE001
            job.error = traceback.format_exc(limit=6)
            job.status = "failed"
        finally:
            _solver.PROGRESS_HOOK = None
            self.out.sinks.pop(tid, None)
            self.err.sinks.pop(tid, None)
            job.ended = time.time()

    def stop(self, job: Job) -> None:
        if job.status == "running":
            job.stop_asked = True
            _solver.request_stop()


def _safe_under(base: Path, rel: str) -> Path | None:
    p = (base / urllib.parse.unquote(rel)).resolve()
    base = base.resolve()
    return p if (p == base or base in p.parents) and p.is_file() else None


def make_handler(state: State):
    hosts = {f"127.0.0.1:{state.port}", f"localhost:{state.port}"}
    origins = {f"http://{h}" for h in hosts}

    class Handler(http.server.BaseHTTPRequestHandler):
        server_version = "tilehunt"

        def log_message(self, *args):        # keep the terminal for the user
            pass

        # -- checks --------------------------------------------------------- #
        def _host_ok(self) -> bool:
            # a page from elsewhere cannot reach this server under its own
            # name: DNS rebinding would present a foreign Host header
            return self.headers.get("Host", "") in hosts

        def _origin_ok(self) -> bool:
            o = self.headers.get("Origin")
            return o is None or o in origins

        # -- replies -------------------------------------------------------- #
        def _send(self, code: int, body: bytes, ctype: str,
                  extra: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj, separators=(",", ":")).encode(),
                       "application/json")

        def _file(self, path: Path, download: bool = False) -> None:
            body = path.read_bytes()
            extra = ({"Content-Disposition": f'attachment; filename="{path.name}"'}
                     if download else None)
            self._send(200, body, CONTENT_TYPES.get(path.suffix.lower(),
                                                    "application/octet-stream"),
                       extra)

        # -- routes --------------------------------------------------------- #
        def do_GET(self):
            if not self._host_ok():
                return self._json(403, {"error": "unknown host"})
            url = urllib.parse.urlsplit(self.path)
            path = url.path
            if path == "/":
                self.send_response(302)
                self.send_header("Location", "/" + urllib.parse.quote(state.start_page))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if path == "/api/ping":
                cur = state.current
                return self._json(200, {"tilehunt": True, "busy": state.busy(),
                                        "job": cur.id if cur else None})
            if path.startswith("/api/job/"):
                try:
                    job = state.jobs[int(path.rsplit("/", 1)[1])]
                except (ValueError, KeyError):
                    return self._json(404, {"error": "no such computation"})
                q = urllib.parse.parse_qs(url.query)
                since = int((q.get("since") or ["0"])[0] or 0)
                return self._json(200, job.snapshot(since))
            if path.startswith("/runs/"):
                p = _safe_under(layout.RUNS_DIR, path[len("/runs/"):])
                if p is None:
                    return self._json(404, {"error": "not found"})
                return self._file(p, download=p.suffix == ".gpx")
            p = _safe_under(layout.MAPS_DIR, path.lstrip("/"))
            if p is None:
                return self._json(404, {"error": "not found"})
            return self._file(p)

        def do_POST(self):
            if not (self._host_ok() and self._origin_ok()):
                return self._json(403, {"error": "request from another site refused"})
            path = urllib.parse.urlsplit(self.path).path
            if path == "/api/route":
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    if n > 1_000_000:
                        raise BadRequest("request too large")
                    req = json.loads(self.rfile.read(n) or b"{}")
                    if not isinstance(req, dict):
                        raise BadRequest("expected a JSON object")
                    job = state.start(req)
                except (BadRequest, ValueError, TypeError) as exc:
                    return self._json(400, {"error": str(exc)})
                except RuntimeError as exc:
                    return self._json(409, {"error": str(exc)})
                return self._json(202, {"id": job.id, "name": job.name,
                                        "kind": job.kind})
            if path.startswith("/api/job/") and path.endswith("/stop"):
                try:
                    job = state.jobs[int(path.split("/")[3])]
                except (ValueError, KeyError, IndexError):
                    return self._json(404, {"error": "no such computation"})
                state.stop(job)
                return self._json(200, {"status": job.status, "stopping": True})
            return self._json(404, {"error": "not found"})

    return Handler


def cmd_serve(a) -> None:
    """Serve the map on this machine, with routes computed on request."""
    page = Path(a.map)
    if not page.is_absolute():
        page = layout.MAPS_DIR / page
    if not page.exists():
        raise SystemExit(
            f"{page} does not exist. Build the map first, e.g.\n"
            f"  python tilehunt.py buildmap --tiles france.paved.npz "
            f"--out {page.name}")
    if page.resolve().parent != layout.MAPS_DIR.resolve():
        raise SystemExit("--map must be a page inside Maps/")

    import shlex
    extra = shlex.split(a.route_args or "", posix=True)
    state = State(a.db, page.name, a.port, extra)
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", a.port),
                                                 make_handler(state))
    except OSError as exc:
        raise SystemExit(f"cannot listen on port {a.port}: {exc}. "
                         f"Try another with --port.")
    url = f"http://127.0.0.1:{a.port}/{urllib.parse.quote(page.name)}"
    real_out, real_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = state.out, state.err
    print(f"map         : {page}")
    print(f"database    : {a.db}")
    if extra:
        print(f"route flags : {' '.join(extra)}")
    print(f"serving     : {url}")
    print("              computations run here; Ctrl-C to stop the server")
    if not a.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
        sys.stdout, sys.stderr = real_out, real_err
