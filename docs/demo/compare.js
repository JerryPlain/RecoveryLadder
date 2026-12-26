// The comparison: two failing episodes, each played on from one step in different ways, side by side and in step.
// Recorded; demo/data/compare.* is written by scripts/report/export_demo.py.
import * as THREE from "three";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { DATA, furnish, json, solids } from "./room.js";
import { bytes, createStage, reduced } from "./stage.js";

const COLOUR = { policy: "#f08394", correct: "#ecba55", agent: "#6fabec", shared: "#dfe7f0" };
// how the clock of a row runs: to this step, in so many seconds. It waits where the ways part, and hurries once nothing new happens.
const CLOCK = [
  [[54, 1.9], [54, 1.5], [104, 3.8], [140, 2], [300, 1.2], [300, 1.8]],
  [[87, 2.4], [87, 2.4], [324, 10.5], [600, 1.6], [600, 5]],
];
const VIEW = [
  { position: [0.5, 0.72, 1.46], target: [-0.03, -0.11, 1.03] },
  { position: [0.44, 0.93, 1.62], target: [-0.13, -0.15, 1.03] },
];
// what happens, from which step on
const SAY = [
  {
    policy: [[0, "π0.5 reaches for the drawer."], [54, "The hand sinks a little too low."], [100, "It takes the bottom handle."], [112, "It opens the wrong drawer."]],
    correct: [[0, "π0.5 reaches for the drawer."], [54, "Five steps are changed, by 2 cm."], [59, "Then π0.5 goes on by itself."], [74, "It opens the middle drawer."], [98, "Done, after one correction."]],
    agent: [[0, "Nothing is left to rescue."]],
  },
  {
    policy: [[0, "π0.5 reaches for the drawer."], [72, "Small corrections begin."], [87, "It waits where the drawer used to be."], [599, "600 steps, and still there."]],
    correct: [[0, "π0.5 reaches for the drawer."], [72, "Small corrections begin."], [87, (n) => `${n} corrections. The hand stays close to the old place.`], [299, "25 corrections, and still at the old place."]],
    agent: [[0, "π0.5 reaches for the drawer."], [72, "Small corrections begin."], [87, "It looks, and measures where the handle is now."], [130, "It goes there."], [196, "It pulls. The handle slips out."], [221, "It looks again, and comes in flatter."], [265, "This time the handle holds."], [324, "Done. It looked, tried, and tried again."]],
  },
];

const root = document.getElementById("compare");
try {
  await start();
} catch (err) {
  console.error(err);
  root.classList.add("is-broken");
}

async function start() {
  const [solid, data, motion] = await Promise.all([solids(), json("compare.json"), bytes(DATA + "compare.bin.gz")]);

  // one hidden stage draws every view, one after the other; each view keeps its own picture
  const host = document.createElement("div");
  host.className = "compare__stage";
  root.querySelector(".way__view").append(host);
  const stage = createStage(host, { ...VIEW[0], fov: 30, shadow: 1.2, light: [0.7, 1.4, 2.4], aspect: 1.5 });
  const { scene, camera, renderer } = stage;
  stage.floor({ square: 0.3, radius: 4.2 });
  const room = furnish(scene, solid);

  const inks = [];
  const ink = (color, linewidth, more = {}) => inks[inks.push(new LineMaterial({ color, linewidth, transparent: true, depthTest: false, ...more })) - 1];
  function segments(points, material) {
    const line = new LineSegments2(new LineSegmentsGeometry().setPositions(points.flatMap((p) => [p.x, p.y, p.z])), material);
    line.computeLineDistances();
    line.renderOrder = 20;
    line.frustumCulled = false;
    line.visible = false;
    scene.add(line);
    return line;
  }
  function path(hand, material) {
    const points = [];
    for (let i = 0; i + 1 < hand.length / 3; i++) for (const j of [i, i + 1]) points.push(new THREE.Vector3(hand[3 * j], hand[3 * j + 1], hand[3 * j + 2]));
    return segments(points, material);
  }

  // ---------------------------------------------------------------- the rows and their ways
  const recording = (r) => ({ n: r.n, poses: new Int16Array(motion, r.poses, r.n * room.moving * 7), hand: new Float32Array(motion, r.hand, r.n * 3) });
  const rows = data.map((row, k) => {
    const el = root.querySelector(`[data-row="${k}"]`);
    const first = recording(row.first);
    const shared = path(first.hand, ink(COLOUR.shared, 2, { opacity: 0.5 }));
    const total = CLOCK[k].at(-1)[0];
    const ways = [...el.querySelectorAll(".way")].map((box) => {
      const name = box.dataset.way;
      const found = row.ways[name];
      const way = { name, el: box, canvas: box.querySelector("canvas"), say: box.querySelector(".way__say"), strip: box.querySelector(".strip"), end: row.part, fixes: [] };
      if (found) Object.assign(way, recording(found), { success: found.success, end: row.part + found.steps, seen: found.seen });
      if (found) way.trail = path(way.hand, ink(COLOUR[name], 3.4));
      way.fixes = row.ways.correct.corrections.filter((s) => s < row.part || name === "correct");
      strip(way, row.part, total);
      return way;
    });
    return { ...row, el, first, shared, ways, total, seconds: CLOCK[k].reduce((sum, c) => sum + c[1], 0) };
  });

  /** The whole episode as a bar: who had the arm at which step, and how it ended. */
  function strip(way, part, total) {
    const piece = (from, to, kind) => `<i class="strip__${kind}" style="left:${(100 * from) / total}%;width:${(100 * (to - from)) / total}%"></i>`;
    way.strip.innerHTML = way.n
      ? piece(0, way.end, "all") + (way.name === "agent" ? piece(part, way.end, "agent") : "") + way.fixes.map((s) => piece(s, s + 5, "fix")).join("") + `<i class="strip__part" style="left:${(100 * part) / total}%"></i><i class="strip__now"></i>`
      : piece(0, part, "all") + `<i class="strip__part" style="left:${(100 * part) / total}%"></i>`;
    way.now = way.strip.querySelector(".strip__now");
  }

  // the cabinet's shadow where it stood in the usual scene, and what the agent measured
  const ghost = new THREE.Group();
  const veil = new THREE.MeshBasicMaterial({ color: 0xa9cbf2, transparent: true, opacity: 0.12, depthWrite: false });
  room.still(rows[0].still);
  room.pose(rows[0].first.poses, 0);
  room.bodies.forEach((body, i) => {
    if (!room.names[i].startsWith("wooden_cabinet")) return;
    const copy = body.clone();
    copy.traverse((m) => m.isMesh && ((m.material = veil), (m.castShadow = m.receiveShadow = false)));
    ghost.add(copy);
  });
  scene.add(ghost);
  ghost.updateMatrixWorld(true);
  const bounds = new THREE.Box3().setFromObject(ghost);
  const box = (centre, size, turn, material) => {
    const [c, s] = [Math.cos(turn), Math.sin(turn)];
    const at = (i, j, k) => new THREE.Vector3(centre.x + (i * size.x * c - j * size.y * s) / 2, centre.y + (i * size.x * s + j * size.y * c) / 2, centre.z + (k * size.z) / 2);
    const out = [];
    for (const u of [-1, 1]) for (const v of [-1, 1]) out.push(at(-1, u, v), at(1, u, v), at(u, -1, v), at(u, 1, v), at(u, v, -1), at(u, v, 1));
    return segments(out, material);
  };
  const outline = box(bounds.getCenter(new THREE.Vector3()), bounds.getSize(new THREE.Vector3()), 0, ink("#a9cbf2", 1.6, { dashed: true, dashSize: 0.014, gapSize: 0.012, opacity: 0.9 }));
  const oldPlace = new THREE.Vector3(bounds.max.x, bounds.max.y + 0.03, bounds.min.z);
  const newPlace = bounds.getCenter(new THREE.Vector3()).setZ(bounds.max.z);
  newPlace.x += rows[1].still[4][0] - rows[0].still[4][0];
  const [bx, by, bz, l, w, h, turn] = rows[1].ways.at(-1).seen;
  const handle = new THREE.Vector3(...rows[1].base).add(new THREE.Vector3(bx, by, bz));
  const seen = box(handle, new THREE.Vector3(l + 0.02, w + 0.02, h + 0.02), (turn * Math.PI) / 180, ink("#ffd27a", 2.4));

  // ---------------------------------------------------------------- one view
  let yaw = 0;
  let fresh = 0; // counts what makes every picture stale: a turn of the camera, a texture that came late
  THREE.DefaultLoadingManager.onLoad = () => (fresh += 1);
  new ResizeObserver(() => (fresh += 1)).observe(host);

  function aim(k) {
    const target = new THREE.Vector3(...VIEW[k].target);
    const away = new THREE.Vector3(...VIEW[k].position).sub(target).applyAxisAngle(camera.up, yaw);
    camera.position.copy(target).add(away);
    camera.lookAt(target);
    camera.updateMatrixWorld();
  }

  function draw(k, way, clock) {
    const row = rows[k];
    const step = Math.min(clock, way.end);
    const stamp = `${step.toFixed(2)}|${fresh}`;
    if (way.stamp === stamp || !host.clientWidth) return;
    way.stamp = stamp;
    room.still(row.still);
    const parted = step >= row.part && way.n;
    room.pose(parted ? way.poses : row.first.poses, parted ? step - row.part : step);
    ghost.visible = outline.visible = k === 1;
    seen.visible = k === 1 && way.name === "agent" && step >= row.part && step < 285;
    for (const r of rows) for (const line of [r.shared, ...r.ways.map((x) => x.trail)]) if (line) line.visible = false;
    row.shared.visible = true;
    row.shared.geometry.instanceCount = Math.max(0, Math.floor(Math.min(step, row.part)));
    if (parted) {
      way.trail.visible = true;
      way.trail.geometry.instanceCount = Math.max(0, Math.floor(step - row.part));
      if (k === 0 && way.name === "correct") {
        const { trail } = row.ways[0]; // and where the hand would have gone, until it had the wrong handle
        trail.visible = true;
        trail.geometry.instanceCount = Math.min(46, Math.floor(step - row.part));
      }
    }
    const { clientWidth: wide, clientHeight: high } = host;
    for (const m of inks) m.resolution.set(wide, high);
    aim(k);
    renderer.render(scene, camera);

    const { canvas } = way;
    const source = renderer.domElement;
    if (canvas.width !== source.width || canvas.height !== source.height) [canvas.width, canvas.height] = [source.width, source.height];
    const ctx = canvas.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(source, 0, 0);
    ctx.scale(canvas.width / wide, canvas.height / high);
    if (k === 1) {
      label(ctx, oldPlace, "the drawers used to be here", "#bcd6f5", wide, high, -18);
      if (seen.visible) label(ctx, handle, "measured: the handle is here", "#ffd27a", wide, high, 18);
      else label(ctx, newPlace, "now they are here", "#fff", wide, high, 10);
    }
  }
  const spot = new THREE.Vector3();
  function label(ctx, at, text, colour, wide, high, up = 8) {
    spot.copy(at).project(camera);
    ctx.font = '400 13.5px "Source Serif 4", serif';
    const half = ctx.measureText(text).width / 2 + 8;
    const x = Math.min(wide - half, Math.max(half, ((spot.x + 1) / 2) * wide));
    const y = ((1 - spot.y) / 2) * high - up;
    ctx.textAlign = "center";
    ctx.lineJoin = "round";
    ctx.lineWidth = 3;
    ctx.strokeStyle = "rgb(14 20 28 / 0.75)";
    ctx.strokeText(text, x, y);
    ctx.fillStyle = colour;
    ctx.fillText(text, x, y);
  }

  function tell(k, way, clock) {
    const step = Math.min(clock, way.end);
    const lines = SAY[k][way.name];
    const line = lines.findLast(([from]) => step >= from)[1];
    const made = way.fixes.filter((s) => step >= s).length;
    const text = typeof line === "string" ? line : line(made);
    if (way.say.textContent !== text) way.say.textContent = text;
    const over = clock >= way.end && way.n;
    way.el.classList.toggle("is-good", !!over && way.success);
    way.el.classList.toggle("is-bad", !!over && !way.success);
    if (way.now) way.now.style.left = `${(100 * step) / rows[k].total}%`;
  }

  // ---------------------------------------------------------------- playing: one row after the other
  const times = rows.map((r) => (reduced ? r.seconds : 0));
  let active = 0;
  function stepAt(k, time) {
    let [from, left] = [0, time];
    for (const [to, seconds] of CLOCK[k]) {
      if (left < seconds) return from + ((to - from) * left) / seconds;
      [from, left] = [to, left - seconds];
    }
    return from;
  }
  function timeAt(k, step) {
    let [from, time] = [0, 0];
    for (const [to, seconds] of CLOCK[k]) {
      if (step <= to && to > from) return time + (seconds * (step - from)) / (to - from);
      [from, time] = [to, time + seconds];
    }
    return time;
  }

  const ICON = { pause: '<svg viewBox="0 0 16 16"><path d="M4 2.5h3v11H4zM9 2.5h3v11H9z"/></svg>', play: '<svg viewBox="0 0 16 16"><path d="M4.5 2.2 13.2 8l-8.7 5.8z"/></svg>' };
  const button = document.getElementById("comparePlay");
  let playing = !reduced;
  function toggle(on) {
    playing = on;
    button.innerHTML = on ? ICON.pause : ICON.play;
    button.setAttribute("aria-label", on ? "Pause" : "Play");
  }
  button.addEventListener("click", () => toggle(!playing));
  toggle(playing);

  rows.forEach((row, k) => {
    for (const way of row.ways) {
      way.strip.addEventListener("click", (e) => {
        const r = way.strip.getBoundingClientRect();
        active = k;
        times[k] = timeAt(k, (row.total * (e.clientX - r.left)) / r.width);
      });
      let from = null;
      way.canvas.addEventListener("pointerdown", (e) => {
        from = e.clientX;
        way.canvas.setPointerCapture(e.pointerId);
      });
      way.canvas.addEventListener("pointermove", (e) => {
        if (from === null) return;
        yaw = Math.max(-1.3, Math.min(1.3, yaw - (e.clientX - from) * 0.006));
        from = e.clientX;
        fresh += 1;
      });
      for (const end of ["pointerup", "pointercancel"]) way.canvas.addEventListener(end, () => (from = null));
    }
  });

  // only rows on screen play; where both are, the first goes first
  const seenRows = new Set();
  const watch = new IntersectionObserver((es) => es.forEach((e) => seenRows[e.isIntersecting ? "add" : "delete"](rows.findIndex((r) => r.el === e.target))), { threshold: 0.45 });
  rows.forEach((r) => watch.observe(r.el));
  function advance(dt) {
    if (!seenRows.has(active)) {
      const other = 1 - active;
      if (!seenRows.has(other)) return;
      active = other;
      if (times[other] >= rows[other].seconds) times[other] = 0;
    }
    times[active] += dt;
    if (times[active] < rows[active].seconds) return;
    const next = seenRows.has(1 - active) ? 1 - active : active;
    if (next <= active) for (const k of seenRows) times[k] = 0;
    active = next;
    times[active] = 0;
  }

  const query = new URLSearchParams(location.search); // ?compare=1&step=200 opens the second row at that step
  if (query.has("compare")) {
    toggle(false);
    active = +query.get("compare");
    times[active] = timeAt(active, +query.get("step"));
    if (active === 1) times[0] = rows[0].seconds;
  }
  root.classList.add("is-ready");
  let last = performance.now();
  function loop(now) {
    requestAnimationFrame(loop);
    const dt = Math.min(0.1, Math.max(0, (now - last) / 1000));
    last = now;
    if (document.hidden || (!seenRows.size && rows[0].ways[0].stamp)) return;
    if (playing) advance(dt);
    rows.forEach((row, k) => {
      const clock = stepAt(k, times[k]);
      row.el.classList.toggle("is-on", k === active);
      for (const way of row.ways) {
        draw(k, way, clock);
        tell(k, way, clock);
      }
    });
  }
  requestAnimationFrame(loop);
}
