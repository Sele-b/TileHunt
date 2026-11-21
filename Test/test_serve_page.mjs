// The page as `tilehunt serve` delivers it, against the real server: the
// planner is driven through its own handlers, the compute button posts to the
// server, and the route that comes back must be drawn in place.
//   node test_serve_page.mjs <page.html> <base url> <x0> <y0> <x1> <y1>
import fs from "node:fs";

const [file, BASE, X0, Y0, X1, Y1] = process.argv.slice(2);
const realFetch = globalThis.fetch;
const realSetInterval = setInterval, realClearInterval = clearInterval;
const realSetTimeout = setTimeout;

const harness = fs.readFileSync(
  new URL("./test_draw.mjs", import.meta.url), "utf8");
const prelude = harness.slice(0, harness.indexOf("const { ROUTE, draw"))
  .replace(/^import fs from "node:fs";$/m, "")
  // served over http, with timers that really fire
  .replace('location: { href: "" }', 'location: { href: "", protocol: "http:" }')
  .replace("globalThis.setInterval = () => 0;", "")
  .replace("globalThis.clearInterval = () => {};", "")
  .replace("globalThis.setTimeout = () => 0;", "")
  // Node's own fetch reports its timings through the real one
  .replace("globalThis.performance = { now: () => 0 };", "");
if (prelude.includes('protocol: "http:"') === false) {
  console.log("harness changed shape"); process.exit(2);
}
globalThis.fetch = (u, o) => realFetch(BASE + u, o);
const run = new Function("fs", "process", prelude + "\nreturn {api, document, nodes};");
const { api, document: doc, nodes } = run(fs, process);
const sleep = ms => new Promise(r => realSetTimeout(r, ms));
const fails = [];
const cv = nodes.get("map");

function click(tx, ty, f = 0.5) {
  const ev = { clientX: api.sx(tx + f), clientY: api.sy(ty + f),
               pointerId: 1, button: 0, ctrlKey: false, metaKey: false,
               preventDefault() {}, stopPropagation() {} };
  cv.fire("pointerdown", ev); cv.fire("pointerup", ev);
}
function drag(x0, y0, x1, y1) {
  const a = { clientX: api.sx(x0 + 0.5), clientY: api.sy(y0 + 0.5),
              pointerId: 1, ctrlKey: true, metaKey: false,
              preventDefault() {}, stopPropagation() {} };
  const b = { ...a, clientX: api.sx(x1 + 0.5), clientY: api.sy(y1 + 0.5) };
  cv.fire("pointerdown", a); cv.fire("pointermove", b); cv.fire("pointerup", b);
}

// the ping is answered before anything is clicked
for (let i = 0; i < 50 && doc.getElementById("b-compute").style.display !== ""; i++)
  await sleep(100);
const shown = doc.getElementById("b-compute").style.display === "";
console.log("compute button shown when served :", shown);
if (!shown) fails.push("button");
console.log("no route at load                  :", !api.getRoute());

const [x0, y0, x1, y1] = [X0, Y0, X1, Y1].map(Number);
api.view.cx = (x0 + x1) / 2; api.view.cy = (y0 + y1) / 2; api.view.scale = 40;
doc.getElementById("b-plan").onclick();
drag(x0, y0, x1, y1);
// on a street of the fixture's lattice, which runs every fifth of a tile
click(x0, y0, 0.4);
click(x1, y1, 0.4);
doc.getElementById("b-via-done").onclick({ stopPropagation() {},
                                           target: { id: "b-via-done" } });
doc.getElementById("run-name").value = "depuis la carte";
doc.getElementById("b-compute").onclick.call(doc.getElementById("b-compute"));

let route = null;
for (let i = 0; i < 600 && !route; i++) { await sleep(100); route = api.getRoute(); }
console.log("route drawn in place              :", !!route);
if (!route) {
  fails.push("route");
  console.log("  plan              :", JSON.stringify(api.plan()).slice(0, 300));
  console.log("  job panel         :", doc.getElementById("job-rows").innerHTML.slice(0, 400));
}
else {
  console.log("  points                          :", route.pts.length);
  console.log("  distance                        :", route.stats.km, "km");
  const rows = doc.getElementById("route-rows").innerHTML;
  const panel = doc.getElementById("routebox").style.display === "block"
             && rows.includes(String(route.stats.km));
  console.log("  route panel filled              :", panel);
  if (!panel) fails.push("panel");
  if (doc.getElementById("b-fit-route").style.display === "none") fails.push("fit");
  const gpx = doc.getElementById("job-gpx");
  console.log("  gpx link                        :", gpx.href);
  if (!/^\/runs\/Square\/depuis-la-carte\/depuis-la-carte\.gpx$/.test(gpx.href))
    fails.push("gpx-link");
  const r = await realFetch(BASE + gpx.href);
  const body = await r.text();
  const ok = r.status === 200 && body.includes("<trkpt")
          && /attachment/.test(r.headers.get("content-disposition") || "");
  console.log("  gpx downloads                   :", ok);
  if (!ok) fails.push("gpx");
  console.log("  log shown                       :",
              JSON.stringify(doc.getElementById("job-log").textContent.split("\n").pop()));
  // and the drawing code takes the new route like one baked in
  try { api.draw(); } catch (e) { fails.push("draw: " + e.message); }
}
console.log(fails.length ? "FAILURES: " + fails.join(", ") : "served page OK");
process.exit(fails.length ? 1 : 0);
