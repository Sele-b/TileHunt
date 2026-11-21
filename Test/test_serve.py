"""tilehunt serve: routes computed from the map, by the same command line."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

import http.client
import json
import shutil
import socket
import subprocess
import tempfile
import time

import numpy as np

import Tilehunt as t

fails = []
ROOT = tempfile.mkdtemp()
DATA = os.path.join(ROOT, "Data"); os.makedirs(DATA)
MAPS = os.path.join(ROOT, "Maps"); os.makedirs(MAPS)
RUNS = os.path.join(ROOT, "Runs")
DIRS = ["--data-dir", DATA, "--maps-dir", MAPS, "--runs-dir", RUNS]
FAST = "--seconds 3 --reopt-seconds 2 --prune-seconds 2 --cands 3 --no-dem"

X0, Y0, N = 8124, 5656, 4
lon0, lat1 = t.tilef_to_lonlat(X0 - 3, Y0 + N + 3)
lon1, lat0 = t.tilef_to_lonlat(X0 + N + 3, Y0 - 3)
db = t.DBWriter(os.path.join(DATA, "Database_OSM"))
STEPS = 5
tags = {"highway": "residential", "surface": "asphalt"}
lons = np.linspace(lon0, lon1, (N + 6) * STEPS + 1)
lats = np.linspace(lat1, lat0, (N + 6) * STEPS + 1)
nid = lambda i, j: 1000 + j * (len(lons) + 1) + i
for j, y in enumerate(lats):
    db.add(tags, [(nid(i, j), float(x), float(y)) for i, x in enumerate(lons)])
for i, x in enumerate(lons):
    db.add(tags, [(nid(i, j), float(x), float(y)) for j, y in enumerate(lats)])
db.consolidate({"source": ["synthetic"]}, False)
t.TileGrid.from_tiles([(x, y) for x in range(X0 - 3, X0 + N + 4)
                       for y in range(Y0 - 3, Y0 + N + 4)]
                      ).save(os.path.join(DATA, "france.paved.npz"))


def run(*args):
    r = subprocess.run([sys.executable, os.path.join(REPO, "tilehunt.py"),
                        *args, *DIRS], capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-1500:]); print(r.stderr[-1500:])
        raise SystemExit(f"exit {r.returncode}: {' '.join(args)}")
    return r.stdout + r.stderr


run("buildmap", "--tiles", "france.paved.npz", "--out", "france.html")

S_LAT, S_LON = float(lats[17] + 0.0003), float(lons[17] + 0.0004)
E_LAT, E_LON = float(lats[22] - 0.0002), float(lons[21] + 0.0001)
CORNERS = [[X0, Y0], [X0 + N - 1, Y0 + N - 1]]

# the reference: the command line, exactly as the planner would hand it out
run("compSquareRoute", "--db", "Database_OSM",
    "--corners", f"{X0},{Y0}", f"{X0+N-1},{Y0+N-1}",
    "--start-at", f"{S_LAT},{S_LON}", "--end-at", f"{E_LAT},{E_LON}",
    *FAST.split(), "--runname", "en-ligne")
cli = json.load(open(os.path.join(RUNS, "Square", "en-ligne",
                                  "en-ligne.route.json")))
print(f"command line      : {cli['stats']['km']} km, "
      f"{cli['stats']['covered']}/{cli['stats']['tiles']} tiles")


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]; s.close(); return p


def serve(route_args):
    port = free_port()
    proc = subprocess.Popen(
        [sys.executable, os.path.join(REPO, "tilehunt.py"), "serve",
         "--map", "france.html", "--db", "Database_OSM", "--port", str(port),
         "--no-browser", "--route-args", route_args, *DIRS],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for _ in range(100):
        try:
            if req(port, "GET", "/api/ping")[0] == 200:
                return port, proc
        except OSError:
            time.sleep(0.1)
    proc.kill()
    raise SystemExit("server did not come up:\n" + proc.stdout.read())


def req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    h = {"Host": f"127.0.0.1:{port}"}
    h.update(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode(); h["Content-Type"] = "application/json"
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    raw = r.read()
    ctype = r.getheader("Content-Type") or ""
    out = json.loads(raw) if ctype.startswith("application/json") else raw
    hdrs = dict(r.getheaders())
    c.close()
    return r.status, out, hdrs


def wait(port, jid, limit=120):
    lines, since, j = [], 0, None
    for _ in range(int(limit * 10)):
        _, j, _ = req(port, "GET", f"/api/job/{jid}?since={since}")
        lines += j["lines"]; since = j["next"]
        if j["status"] != "running":
            return j, lines
        time.sleep(0.1)
    raise SystemExit(f"job {jid} never finished")


def check(label, ok, key):
    print(f"   {label:<48}: {'yes' if ok else 'NO'}")
    if not ok:
        fails.append(key)


SQUARE = {"kind": "square", "name": "Côte d'ici", "corners": CORNERS,
          "start": [S_LAT, S_LON], "end": [E_LAT, E_LON], "via": []}

port, proc = serve(FAST)
try:
    print(f"\nserver on {port}")
    code, _, h = req(port, "GET", "/")
    check("/ redirects to the map", code == 302
          and h.get("Location") == "/france.html", "root")
    code, page, _ = req(port, "GET", "/france.html")
    check("the map is served", code == 200 and b"b-compute" in page, "page")

    # ---- what a foreign page must not be able to do --------------------- #
    code, _, _ = req(port, "POST", "/api/route", SQUARE,
                     {"Origin": "http://evil.example"})
    check("POST from another site's page refused", code == 403, "origin")
    code, _, _ = req(port, "GET", "/api/ping", None,
                     {"Host": f"evil.example:{port}"})
    check("a rebinding Host header refused", code == 403, "host")
    for bad in ("/runs/../Data/france.paved.npz",
                "/runs/%2e%2e/Data/france.paved.npz",
                "/../Data/france.paved.npz", "/%2e%2e/Data/france.paved.npz"):
        code, _, _ = req(port, "GET", bad)
        check(f"no way out of Maps/ and Runs/ ({bad[:22]}...)", code == 404,
              "traversal")
    code, b, _ = req(port, "POST", "/api/route", {**SQUARE, "name": ""})
    check("a ride needs a name", code == 400, "noname")
    code, b, _ = req(port, "POST", "/api/route",
                     {**SQUARE, "corners": [[X0, Y0], [99999, 1]]})
    check("a tile outside the world is refused", code == 400, "badtile")
    code, b, _ = req(port, "POST", "/api/route",
                     {**SQUARE, "start": ["48.1; rm -rf", 2]})
    check("a position that is not a number is refused", code == 400, "badll")

    # ---- the square, from the server ------------------------------------ #
    code, b, _ = req(port, "POST", "/api/route", SQUARE)
    check("square accepted", code == 202, "accept")
    code2, _, _ = req(port, "POST", "/api/route", SQUARE)
    check("a second computation waits its turn (409)", code2 == 409, "single")
    _, ping, _ = req(port, "GET", "/api/ping")
    check("the ping names the running job", ping.get("job") == b["id"]
          and ping.get("busy") is True, "ping")
    j, lines = wait(port, b["id"])
    print(f"   status {j['status']}, {j['elapsed']} s, {len(lines)} log lines")
    check("done", j["status"] == "done", "done")
    check("the name was made safe (Cote-d-ici)", j["name"] == "Cote-d-ici",
          "name")
    r = j["result"] or {}
    st = r.get("stats") or {}
    print(f"   server            : {st.get('km')} km, "
          f"{st.get('covered')}/{st.get('tiles')} tiles")
    check("every tile covered", st.get("covered") == st.get("tiles")
          == cli["stats"]["tiles"], "cover")
    check("same distance as the command line (within 2 %)",
          st.get("km") and abs(st["km"] - cli["stats"]["km"])
          <= 0.02 * cli["stats"]["km"], "km")
    check("progress reported", len(j["progress"]) >= 1
          and j["best_km"] is not None, "progress")
    check("the command's own lines reach the page",
          any("best route so far" in l for l in lines)
          and any(l.startswith("graph") for l in lines), "log")
    folder = os.path.join(RUNS, "Square", "Cote-d-ici")
    check("files written to Runs/Square/Cote-d-ici/",
          sorted(os.listdir(folder)) == ["Cote-d-ici.gpx",
                                         "Cote-d-ici.route.json"], "files")
    code, gpx, h = req(port, "GET", j["files"]["gpx"])
    check("gpx downloads as an attachment", code == 200 and b"<trkpt" in gpx
          and "attachment" in h.get("Content-Disposition", ""), "gpx")
    check("payload is what buildmap would embed",
          r == t.route_payload(json.load(open(os.path.join(
              folder, "Cote-d-ici.route.json")))), "payload")

    # ---- the seeker, with a waypoint ------------------------------------ #
    want = [[X0, Y0], [X0 + 2, Y0 + 3], [X0 + 3, Y0 + 1]]
    via = [float(lats[19]), float(lons[20])]
    code, b, _ = req(port, "POST", "/api/route",
                     {"kind": "seeker", "name": "chasse", "want": want,
                      "start": [S_LAT, S_LON], "end": [E_LAT, E_LON],
                      "via": [via]})
    j, _ = wait(port, b["id"]) if code == 202 else ({"status": code}, [])
    r = j.get("result") or {}
    check("seeker done, into Runs/TileSeeker/chasse/",
          j["status"] == "done" and os.path.isdir(
              os.path.join(RUNS, "TileSeeker", "chasse")), "seek")
    check("seeker result carries the wanted tiles and the waypoint",
          sorted(map(list, r.get("wanted") or [])) == sorted(want)
          and len((r.get("pinned") or {}).get("via") or []) == 1, "seek-data")

    # ---- the command's refusals come back as a reason ------------------- #
    code, b, _ = req(port, "POST", "/api/route",
                     {**SQUARE, "name": "trop-loin", "start": [43.3, 5.4]})
    j, _ = wait(port, b["id"])
    print(f"   refusal           : {str(j['error'])[:90]!r}")
    check("a start far from the square fails with the command's message",
          j["status"] == "failed" and j["error"]
          and "km" in j["error"], "refusal")
    code, b, _ = req(port, "POST", "/api/route", {**SQUARE, "name": "apres"})
    j, _ = wait(port, b["id"])
    check("and the server takes the next one", j["status"] == "done", "after")

    # ---- the page itself, against this server --------------------------- #
    node = shutil.which("node") or shutil.which("nodejs")
    if node:
        r = subprocess.run([node, os.path.join(HERE, "test_serve_page.mjs"),
                            os.path.join(MAPS, "france.html"),
                            f"http://127.0.0.1:{port}",
                            str(X0), str(Y0), str(X0 + N - 1), str(Y0 + N - 1)],
                           capture_output=True, text=True, timeout=180)
        print()
        for line in (r.stdout + r.stderr).strip().splitlines():
            print("   " + line)
        if r.returncode:
            fails.append("served-page")
    else:
        print("   (node not found: page test skipped)")
finally:
    proc.terminate()
    out = proc.communicate(timeout=10)[0]
print("\nserver terminal:\n" + "\n".join("   " + l for l in out.splitlines()))
check("computation output stays off the server's terminal",
      "best route so far" not in out, "routing")

# ---- stop early, keep the best ------------------------------------------ #
port, proc = serve("--seconds 600 --reopt-seconds 600 --prune-seconds 600 "
                   "--cands 3 --no-dem")
try:
    code, b, _ = req(port, "POST", "/api/route", {**SQUARE, "name": "stop"})
    t0 = time.time()
    while time.time() - t0 < 60:
        _, j, _ = req(port, "GET", f"/api/job/{b['id']}")
        if j["best_km"] is not None:
            break
        time.sleep(0.1)
    time.sleep(1.0)
    req(port, "POST", f"/api/job/{b['id']}/stop")
    j, _ = wait(port, b["id"], limit=60)
    took = time.time() - t0
    print(f"\n   stopped after {took:.1f} s of a 30-minute budget: "
          f"{j['status']}, {(j['result'] or {}).get('stats', {}).get('km')} km")
    check("stop ends it early with the best route kept",
          j["status"] == "stopped" and took < 60 and j["result"]
          and j["result"]["stats"]["covered"] == j["result"]["stats"]["tiles"],
          "stop")
    check("and its gpx is written",
          os.path.exists(os.path.join(RUNS, "Square", "stop", "stop.gpx")),
          "stop-gpx")
    code, b, _ = req(port, "POST", "/api/route",
                     {**SQUARE, "name": "apres-stop"})
    time.sleep(1.5)
    _, j, _ = req(port, "GET", f"/api/job/{b['id']}")
    check("the stop does not leak into the next computation",
          j["status"] == "running", "stop-leak")
    req(port, "POST", f"/api/job/{b['id']}/stop")
    wait(port, b["id"], limit=60)
finally:
    proc.terminate(); proc.communicate(timeout=10)

shutil.rmtree(ROOT, ignore_errors=True)
print("\nFAILURES: " + ", ".join(fails) if fails else "\nserve OK")
sys.exit(1 if fails else 0)
