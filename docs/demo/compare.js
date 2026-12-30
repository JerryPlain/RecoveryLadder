// The comparison: for one task two failing episodes, each played on from one step in different ways, side by side and in step.
// Recorded; demo/data/compare* is written by scripts/report/export_demo.py, the words are in stories.js.
import * as THREE from "three";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { DATA, furnish, json, solids } from "./room.js";
import { bytes, createStage, reduced } from "./stage.js";
import { STORIES } from "./stories.js";

const COLOUR = { policy: "#f08394", correct: "#ecba55", agent: "#6fabec", shared: "#dfe7f0" };
const root = document.getElementById("compare");
try {
  await start();
} catch (err) {
  console.error(err);
  root.classList.add("is-broken");
}

async function start() {
  const [solid, tasks] = await Promise.all([solids(), json("compare.json")]);

  // one hidden stage draws every view, one after the other; each view keeps its own picture
  const host = document.createElement("div");
  host.className = "compare__stage";
  root.querySelector(".way__view").append(host);
  const stage = createStage(host, { ...STORIES.t0.rows[0].view, fov: 30, shadow: 1.2, light: [0.7, 1.4, 2.4], aspect: 1.5 });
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

  // ---------------------------------------------------------------- the rows and their ways, for one task at a time
  const boxes = [...root.querySelectorAll(".row")].map((el) => ({ el, ways: [...el.querySelectorAll(".way")] }));
  /** Everything of one task, its lines and shadows hidden until it is drawn. */
  async function build(name) {
    const motion = await bytes(`${DATA}compare_${name}.bin.gz`);
    const recording = (r) => ({ n: r.n, poses: new Int16Array(motion, r.poses, r.n * room.moving * 7), hand: new Float32Array(motion, r.hand, r.n * 3) });
    const data = tasks.find((t) => t.task === name).rows;
    const rows = data.map((row, k) => {
      const story = STORIES[name].rows[k];
      const first = recording(row.first);
      const shared = path(first.hand, ink(COLOUR.shared, 2, { opacity: 0.5 }));
      const total = story.clock.at(-1)[0];
      const ways = boxes[k].ways.map((box) => {
        const { way: kind } = box.dataset;
        const found = row.ways[kind];
        const way = { name: kind, el: box, canvas: box.querySelector("canvas"), say: box.querySelector(".way__say"), strip: box.querySelector(".strip"), end: row.part, fixes: [] };
        if (found) Object.assign(way, recording(found), { success: found.success, end: row.part + found.steps });
        if (found) way.trail = path(way.hand, ink(COLOUR[kind], 3.4));
        way.fixes = row.ways.correct.corrections.filter((s) => s < row.part || kind === "correct");
        return way;
      });
      return { ...row, measured: row.ways.agent?.seen, story, el: boxes[k].el, first, shared, ways, total, moved: [], seconds: story.clock.reduce((sum, c) => sum + c[1], 0) };
    });
    const { moved, seen } = STORIES[name].rows[1];
    if (rows[1]) rows[1].moved = moved.map((m) => leave(m, rows));
    if (rows[1]) rows[1].seen = outline(rows[1], seen);
    return { name, rows, times: rows.map((r) => (reduced ? r.seconds : 0)) };
  }

  /** The whole episode as a bar: who had the arm at which step, and how it ended. */
  function strip(way, part, total) {
    const piece = (from, to, kind) => `<i class="strip__${kind}" style="left:${(100 * from) / total}%;width:${(100 * (to - from)) / total}%"></i>`;
    way.strip.innerHTML = way.n
      ? piece(0, way.end, "all") + (way.name === "agent" ? piece(part, way.end, "agent") : "") + way.fixes.map((s) => piece(s, s + 5, "fix")).join("") + `<i class="strip__part" style="left:${(100 * part) / total}%"></i><i class="strip__now"></i>`
      : piece(0, part, "all") + `<i class="strip__part" style="left:${(100 * part) / total}%"></i>`;
    way.now = way.strip.querySelector(".strip__now");
  }

  // the shadow of a thing where it stands in the usual scene, that of the first row
  const veil = new THREE.MeshBasicMaterial({ color: 0xa9cbf2, transparent: true, opacity: 0.12, depthWrite: false });
  const dashes = ink("#a9cbf2", 1.6, { dashed: true, dashSize: 0.014, gapSize: 0.012, opacity: 0.9 });
  function leave({ body, was, is }, rows) {
    const parts = room.bodies.filter((_, i) => room.names[i].startsWith(body));
    const top = () => {
      const bounds = parts.reduce((all, p) => all.expandByObject(p), new THREE.Box3());
      return bounds.getCenter(new THREE.Vector3()).setZ(bounds.max.z);
    };
    room.still(rows[1].still);
    room.pose(rows[1].first.poses, 0);
    scene.updateMatrixWorld(true);
    const now = top();
    room.still(rows[0].still);
    room.pose(rows[0].first.poses, 0);
    scene.updateMatrixWorld(true);
    const shadow = new THREE.Group();
    for (const part of parts) {
      const copy = part.clone();
      copy.traverse((m) => m.isMesh && ((m.material = veil), (m.castShadow = m.receiveShadow = false)));
      shadow.add(copy);
    }
    shadow.visible = false;
    scene.add(shadow);
    shadow.updateMatrixWorld(true);
    const bounds = new THREE.Box3().setFromObject(shadow);
    const edge = cuboid(bounds.getCenter(new THREE.Vector3()), bounds.getSize(new THREE.Vector3()), 0, dashes);
    const large = bounds.max.z - bounds.min.z > 0.2 && bounds.max.x - bounds.min.x > 0.15; // of a cabinet the label stands at its foot
    const old = large ? new THREE.Vector3(bounds.max.x, bounds.max.y + 0.03, bounds.min.z) : top();
    return { was, is, shadow, edge, old, now, large, there: () => top().distanceTo(now) < 0.02 };
  }
  function cuboid(centre, size, turn, material) {
    const [c, s] = [Math.cos(turn), Math.sin(turn)];
    const at = (i, j, k) => new THREE.Vector3(centre.x + (i * size.x * c - j * size.y * s) / 2, centre.y + (i * size.x * s + j * size.y * c) / 2, centre.z + (k * size.z) / 2);
    const out = [];
    for (const u of [-1, 1]) for (const v of [-1, 1]) out.push(at(-1, u, v), at(1, u, v), at(u, -1, v), at(u, 1, v), at(u, v, -1), at(u, v, 1));
    return segments(out, material);
  }
  /** What the agent measured before it took hold: a box around it. */
  const gold = ink("#ffd27a", 2.4);
  function outline(row, { until, says }) {
    const { box, from } = row.measured;
    const [x, y, z, l, w, h, turn] = box;
    const at = new THREE.Vector3(...row.base).add(new THREE.Vector3(x, y, z));
    return { at, from, until, says, box: cuboid(at, new THREE.Vector3(l + 0.02, w + 0.02, h + 0.02), (turn * Math.PI) / 180, gold) };
  }

  // ---------------------------------------------------------------- one view
  let yaw = 0;
  let fresh = 0; // counts what makes every picture stale: a turn of the camera, a texture that came late
  THREE.DefaultLoadingManager.onLoad = () => (fresh += 1);
  new ResizeObserver(() => (fresh += 1)).observe(host);

  function aim({ position, target: at }) {
    const target = new THREE.Vector3(...at);
    const away = new THREE.Vector3(...position).sub(target).applyAxisAngle(camera.up, yaw);
    camera.position.copy(target).add(away);
    camera.lookAt(target);
    camera.updateMatrixWorld();
  }

  /** The lines, shadows and boxes of a row, one of which every picture needs in its own way. */
  const drawn = (row) => [row.shared, ...row.ways.map((w) => w.trail), ...row.moved.flatMap((m) => [m.shadow, m.edge]), row.seen?.box].filter(Boolean);
  function draw(k, way, clock) {
    const row = now.rows[k];
    const step = Math.min(clock, way.end);
    const stamp = `${step.toFixed(2)}|${fresh}`;
    if (way.stamp === stamp || !host.clientWidth) return;
    way.stamp = stamp;
    room.still(row.still);
    const parted = step >= row.part && way.n;
    room.pose(parted ? way.poses : row.first.poses, parted ? step - row.part : step);
    for (const r of now.rows) for (const x of drawn(r)) x.visible = false;
    for (const m of row.moved) m.shadow.visible = m.edge.visible = true;
    const boxed = row.seen && way.name === "agent" && step >= row.seen.from && step < row.seen.until;
    if (boxed) row.seen.box.visible = true;
    row.shared.visible = true;
    row.shared.geometry.instanceCount = Math.max(0, Math.floor(Math.min(step, row.part)));
    if (parted) {
      way.trail.visible = true;
      way.trail.geometry.instanceCount = Math.max(0, Math.floor(step - row.part));
      if (row.story.astray && way.name === "correct") {
        const { trail } = row.ways[0]; // and where the hand would have gone
        trail.visible = true;
        trail.geometry.instanceCount = Math.min(row.story.astray, Math.floor(step - row.part));
      }
    }
    const { clientWidth: wide, clientHeight: high } = host;
    for (const m of inks) m.resolution.set(wide, high);
    aim(row.story.view);
    renderer.render(scene, camera);

    const { canvas } = way;
    const source = renderer.domElement;
    if (canvas.width !== source.width || canvas.height !== source.height) [canvas.width, canvas.height] = [source.width, source.height];
    const ctx = canvas.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(source, 0, 0);
    ctx.scale(canvas.width / wide, canvas.height / high);
    for (const m of row.moved) {
      label(ctx, m.old, m.was, "#bcd6f5", wide, high, m.large ? -18 : 8);
      if (m.is && !boxed && m.there()) label(ctx, m.now, m.is, "#fff", wide, high, 10);
    }
    if (boxed) label(ctx, row.seen.at, row.seen.says, "#ffd27a", wide, high, 18);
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
    const lines = way.n ? now.rows[k].story.say[way.name] : [[0, "The correction was enough, so no agent is called."]];
    const line = lines.findLast(([from]) => step >= from)[1];
    const made = way.fixes.filter((s) => step >= s).length;
    const text = typeof line === "string" ? line : line(made);
    if (way.say.textContent !== text) way.say.textContent = text;
    const over = clock >= way.end && way.n;
    way.el.classList.toggle("is-good", !!over && way.success);
    way.el.classList.toggle("is-bad", !!over && !way.success);
    if (way.now) way.now.style.left = `${(100 * step) / now.rows[k].total}%`;
  }

  // ---------------------------------------------------------------- the task: what is said about it, and how often each help worked
  const built = {};
  let now = null; // the task shown: its rows, and where the clock of each stands
  let active = 0;
  async function choose(name) {
    root.querySelectorAll("[data-task]").forEach((b) => b.classList.toggle("is-on", b.dataset.task === name));
    const next = await (built[name] ??= build(name));
    if (!root.querySelector(`[data-task="${name}"].is-on`)) return; // another one was asked for meanwhile
    for (const r of now?.rows ?? []) for (const x of drawn(r)) x.visible = false;
    now = next;
    active = 0;
    if (!reduced) now.times.fill(0);
    const { asked, line, rows } = STORIES[name];
    document.getElementById("compareTask").innerHTML = `&ldquo;${asked}&rdquo; <span>π0.5 ${line}</span>`;
    rows.forEach(({ title, about, rescued }, k) => {
      const { el, ways } = boxes[k];
      if (title) el.querySelector("h3").textContent = title;
      el.querySelector(".row__head p").innerHTML = about;
      el.classList.toggle("row--none", !rescued);
      for (const box of ways) {
        const counts = rescued?.[box.dataset.way];
        if (counts) box.querySelector(".rate").innerHTML = `<b>${counts[0]}</b> of ${counts[1]} such failures rescued<i style="--v: ${(100 * counts[0]) / counts[1]}"></i>`;
      }
    });
    for (const r of now.rows)
      for (const way of r.ways) {
        strip(way, r.part, r.total);
        way.stamp = null;
      }
  }
  root.querySelectorAll("[data-task]").forEach((b) =>
    b.addEventListener("click", async () => {
      await choose(b.dataset.task);
      toggle(true);
    }),
  );

  // ---------------------------------------------------------------- playing: one row after the other
  function stepAt({ story }, time) {
    let [from, left] = [0, time];
    for (const [to, seconds] of story.clock) {
      if (left < seconds) return from + ((to - from) * left) / seconds;
      [from, left] = [to, left - seconds];
    }
    return from;
  }
  function timeAt({ story }, step) {
    let [from, time] = [0, 0];
    for (const [to, seconds] of story.clock) {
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

  const SPEEDS = [0.5, 1, 2, 4];
  let speed = 1;
  document.getElementById("compareSpeeds").addEventListener("click", (e) => {
    const b = e.target.closest("[data-speed]");
    if (!b) return;
    speed = SPEEDS[+b.dataset.speed];
    b.parentElement.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b));
  });

  // a view is turned by dragging it, and stopped by a click; a bar is dragged like a film, and stays where it is left
  boxes.forEach(({ ways }, k) => {
    for (const box of ways) {
      const bar = box.querySelector(".strip");
      const seek = (e) => {
        if (!now.rows[k]) return;
        const r = bar.getBoundingClientRect();
        active = k;
        now.times[k] = timeAt(now.rows[k], now.rows[k].total * Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)));
      };
      let held = false;
      bar.addEventListener("pointerdown", (e) => {
        held = true;
        toggle(false);
        bar.setPointerCapture(e.pointerId);
        seek(e);
      });
      bar.addEventListener("pointermove", (e) => held && seek(e));
      for (const end of ["pointerup", "pointercancel"]) bar.addEventListener(end, () => (held = false));

      const canvas = box.querySelector("canvas");
      let from = null;
      let turned = 0;
      canvas.addEventListener("pointerdown", (e) => {
        from = e.clientX;
        turned = 0;
        canvas.setPointerCapture(e.pointerId);
      });
      canvas.addEventListener("pointermove", (e) => {
        if (from === null) return;
        turned += Math.abs(e.clientX - from);
        yaw = Math.max(-1.3, Math.min(1.3, yaw - (e.clientX - from) * 0.006));
        from = e.clientX;
        fresh += 1;
      });
      for (const end of ["pointerup", "pointercancel"]) canvas.addEventListener(end, () => (from = null));
      canvas.addEventListener("click", () => turned < 5 && toggle(!playing));
    }
  });

  // only rows on screen play; where both are, the first goes first
  const onScreen = new Set();
  const watch = new IntersectionObserver((es) => es.forEach((e) => onScreen[e.isIntersecting ? "add" : "delete"](boxes.findIndex((r) => r.el === e.target))), { threshold: 0.45 });
  boxes.forEach((r) => watch.observe(r.el));
  function advance(dt) {
    const { rows, times } = now;
    const there = (k) => onScreen.has(k) && !!rows[k];
    if (!there(active)) {
      const other = 1 - active;
      if (!there(other)) return;
      active = other;
      if (times[other] >= rows[other].seconds) times[other] = 0;
    }
    times[active] += dt;
    if (times[active] < rows[active].seconds) return;
    const next = there(1 - active) ? 1 - active : active;
    if (next <= active) for (const k of rows.keys()) if (there(k)) times[k] = 0;
    active = next;
    times[active] = 0;
  }

  const query = new URLSearchParams(location.search); // ?task=t9&compare=1&step=200 opens that task's second row at that step
  await choose(STORIES[query.get("task")] ? query.get("task") : "t0");
  if (query.has("compare")) {
    toggle(false);
    active = +query.get("compare");
    now.times[active] = timeAt(now.rows[active], +query.get("step"));
    if (active === 1) now.times[0] = now.rows[0].seconds;
  }
  root.classList.add("is-ready");
  let last = performance.now();
  function loop(time) {
    requestAnimationFrame(loop);
    const dt = Math.min(0.1, Math.max(0, (time - last) / 1000));
    last = time;
    if (document.hidden || (!onScreen.size && now.rows[0].ways[0].stamp)) return;
    if (playing) advance(speed * dt);
    now.rows.forEach((row, k) => {
      const clock = stepAt(row, now.times[k]);
      row.el.classList.toggle("is-on", k === active);
      for (const way of row.ways) {
        draw(k, way, clock);
        tell(k, way, clock);
      }
    });
  }
  requestAnimationFrame(loop);
}
