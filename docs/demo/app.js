// RecoveryLadder: one failing episode, stopped, and three ways on from that moment.
// Every pose, value and line of code is recorded; demo/data is written by
// scripts/report/export_demo.py from the episodes in results/moments.
import * as THREE from "three";
import { bytes, createStage, fail, fit, reduced } from "./stage.js";

const $ = (id) => document.getElementById(id);
const CSS = { value: "#6fabec", agent: "#6fabec", restart: "#c9b48a", policy: "#f08394", gold: "#ecba55" };
const WAYS = ["policy", "restart", "agent"];
const NAMES = { policy: "π0.5 goes on", restart: "Back to start", agent: "Agent" };
const RATE = { calm: 22, close: 8, after: 45, agent: 34 }; // steps per second
const REST = { stop: 1.6, turn: 0.85, end: 3 }; // seconds: on the stop, while the agent writes, on the last step
const SHARE = 0.34; // of the timeline, for the steps before the stop

const box = $("stage");
try {
  await start();
} catch (err) {
  fail(box, err);
}

async function start() {
  const json = (url) => fetch(url).then((r) => r.json());
  const [scene3, solid, all, motion] = await Promise.all([json("demo/data/scene.json"), bytes("demo/data/scene.bin.gz"), json("demo/data/episodes.json"), bytes("demo/data/motion.bin.gz")]);

  // ---------------------------------------------------------------- the room
  const look = [-0.24, -0.02, 1.13];
  const stage = createStage(box, { position: [1.5, 0.62, 1.66], target: look, fov: 30, shadow: 1.5, distance: [0.7, 4], light: [0.9, 1.3, 2.4], aspect: 1.35 });
  const { scene, camera, controls } = stage;
  stage.floor({ square: 0.3, radius: 4.2, centre: [0, 0] });

  const loader = new THREE.TextureLoader();
  const maps = {};
  const texture = (name) => {
    if (!maps[name]) {
      const t = (maps[name] = loader.load(`demo/data/${name}.jpg`));
      t.colorSpace = THREE.SRGBColorSpace;
      t.flipY = false; // written the way the simulator keeps them
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.anisotropy = 8;
    }
    return maps[name];
  };
  const bodies = scene3.bodies.map(() => {
    const g = new THREE.Group();
    scene.add(g);
    return g;
  });
  for (const m of scene3.parts) {
    const g = new THREE.BufferGeometry();
    const q = new Int16Array(solid, m.p, m.n * 3);
    const pos = new Float32Array(m.n * 3);
    for (let i = 0; i < pos.length; i++) pos[i] = m.o[i % 3] + (q[i] / 32767) * m.s;
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("normal", new THREE.BufferAttribute(new Int8Array(solid, m.k, m.n * 3), 3, true));
    if (m.map) g.setAttribute("uv", new THREE.BufferAttribute(new Uint16Array(solid, m.t, m.n * 2), 2, true));
    g.setIndex(new THREE.BufferAttribute(m.w === 2 ? new Uint16Array(solid, m.i, m.f * 3) : new Uint32Array(solid, m.i, m.f * 3), 1));
    const mesh = new THREE.Mesh(g, material(m, scene3.bodies[m.body]));
    mesh.castShadow = mesh.receiveShadow = !m.alpha;
    bodies[m.body].add(mesh);
  }
  function material(m, body) {
    const color = new THREE.Color().setRGB(...m.rgb, THREE.SRGBColorSpace);
    if (body === "table") return new THREE.MeshStandardMaterial({ color: 0xb0946f, roughness: 0.75 });
    if (m.map) return new THREE.MeshStandardMaterial({ map: texture(m.map), roughness: 0.55, metalness: 0, side: THREE.DoubleSide });
    if (m.alpha) return new THREE.MeshStandardMaterial({ color, roughness: 0.2, transparent: true, opacity: 2 * m.alpha, depthWrite: false });
    if (/^(robot0|gripper0)/.test(body)) {
      const bright = Math.min(...m.rgb) > 0.7;
      return new THREE.MeshStandardMaterial({ color: bright ? 0xf4f6f8 : color.multiplyScalar(0.55), roughness: bright ? 0.36 : 0.44 });
    }
    return new THREE.MeshStandardMaterial({ color, roughness: 0.6 - 0.35 * m.shine, side: THREE.DoubleSide });
  }

  // ---------------------------------------------------------------- the recordings
  const moving = scene3.moving;
  const episodes = all.episodes.map((e) => ({
    ...e,
    value: new Float32Array(motion, e.value, e.stop + 1),
    threshold: new Float32Array(motion, e.threshold, e.stop + 1),
    parts: Object.fromEntries(
      Object.entries(e.parts).map(([k, p]) => [k, { n: p.n, poses: new Int16Array(motion, p.poses, p.n * moving * 7), left: new Float32Array(motion, p.left, p.n) }]),
    ),
  }));
  let E = episodes[0];
  let way = "agent";
  let after = false; // past the stop?
  let step = 0; // the step within the part shown
  let turn = 0;
  let rest = 0;

  const a = { p: new THREE.Vector3(), q: new THREE.Quaternion() };
  const b = { p: new THREE.Vector3(), q: new THREE.Quaternion() };
  function read(array, i, k, out) {
    const o = (i * moving + k) * 7;
    out.p.set(array[o], array[o + 1], array[o + 2]).multiplyScalar(all.metres / 32767);
    out.q.set(array[o + 4], array[o + 5], array[o + 6], array[o + 3]).normalize(); // the simulator writes w first
  }
  function pose() {
    const part = E.parts[after ? way : "first"];
    const i = Math.min(part.n - 1, Math.floor(step));
    const j = Math.min(part.n - 1, i + 1);
    for (let k = 0; k < moving; k++) {
      read(part.poses, i, k, a);
      read(part.poses, j, k, b);
      bodies[k].position.copy(a.p.lerp(b.p, step - i));
      bodies[k].quaternion.copy(a.q.slerp(b.q, step - i));
    }
  }

  // ---------------------------------------------------------------- the rungs
  const minus = (x) => `${x < 0 ? "−" : "+"}${Math.abs(x).toFixed(3)}`;
  const turnAt = (s) => E.turns.reduce((found, t, i) => (t.from <= s && (s > 0 || i === 0) ? i : found), 0);
  const last = () => E.parts[after ? way : "first"].n - 1;
  function rungs() {
    const now = after ? E.stop : step;
    const fixing = E.corrections.some((c) => now >= c.step && now < c.step + 5);
    $("r1").classList.toggle("is-on", !after && !fixing && now < E.stop);
    $("r2").classList.toggle("is-on", !after && fixing);
    $("r3").classList.toggle("is-on", !after && now >= E.stop);
    $("r4").classList.toggle("is-on", after);
    E.corrections.forEach((c, i) => {
      const row = $("fixes").rows[i + 1];
      row.hidden = now < c.step;
      const known = now >= c.step + 5;
      row.cells[2].textContent = known ? minus(c.delivered) : "…";
      row.cells[2].className = known ? (c.short ? "bad" : "good") : "";
    });
    const end = E.endings[way];
    const done = after && step >= last();
    $("end").className = `end${done ? " is-on" : ""}${end.success ? " is-good" : ""}`;
    $("end").textContent = end.success ? "Done" : "Out of steps";
    const t = E.turns[turn];
    const isAgent = way === "agent";
    $("code").hidden = !isAgent;
    if (isAgent && $("code").textContent !== t.code) $("code").textContent = t.code;
    $("said").textContent = isAgent ? `Turn ${turn + 1} of ${E.turns.length}: the code it wrote` : way === "policy" ? "The same policy, left alone from here." : after && step < E.home ? "Lets go and returns to the start pose." : "Starts over from its start pose, with a second chance.";
    $("line").setAttribute("aria-valuenow", Math.round(after ? E.stop + step : step));
  }

  function choose(next) {
    way = next;
    document.querySelectorAll("[data-to]").forEach((x) => x.classList.toggle("is-on", x.dataset.to === way));
    step = after ? Math.min(step, last()) : step;
    turn = after ? turnAt(step) : 0;
    rest = 0;
  }
  document.querySelectorAll("[data-to]").forEach((x) =>
    x.addEventListener("click", () => {
      if (!after || step >= last()) step = 0;
      after = true;
      choose(x.dataset.to);
      toggle(true);
    }),
  );

  function show(k) {
    E = episodes[k];
    after = false;
    step = turn = rest = 0;
    document.querySelectorAll("[data-scene]").forEach((x) => x.classList.toggle("is-on", +x.dataset.scene === k));
    $("task").textContent = `“${E.task[0].toUpperCase()}${E.task.slice(1)}.” Two things have traded places.`;
    const table = $("fixes");
    while (table.rows.length > 1) table.deleteRow(1);
    for (const c of E.corrections) {
      const row = table.insertRow();
      [`step ${c.step}`, c.promised.toFixed(3), ""].forEach((x) => (row.insertCell().textContent = x));
    }
    bodies.slice(moving).forEach((g, i) => {
      const [x, y, z, w, i1, j1, k1] = E.still[i];
      g.position.set(x, y, z);
      g.quaternion.set(i1, j1, k1, w);
    });
    choose("agent");
  }
  document.querySelectorAll("[data-scene]").forEach((x) =>
    x.addEventListener("click", () => {
      show(+x.dataset.scene);
      toggle(true);
    }),
  );

  // ---------------------------------------------------------------- the timeline
  const line = $("line");
  const pad = { l: 4, r: 8, t: 30, b: 8, gap: 26 };
  const longest = () => Math.max(...WAYS.map((w) => E.parts[w].n - 1));
  const splits = (w) => {
    const inner = w - pad.l - pad.r - pad.gap;
    return { a0: pad.l, a1: pad.l + inner * SHARE, b0: pad.l + inner * SHARE + pad.gap, b1: w - pad.r };
  };
  function drawLine() {
    const { ctx, w, h } = fit(line);
    const { a0, a1, b0, b1 } = splits(w);
    const font = getComputedStyle(document.body).fontFamily;
    const X1 = (s) => a0 + ((a1 - a0) * s) / E.stop;
    const X2 = (s) => b0 + ((b1 - b0) * s) / longest();
    const Y1 = (v) => pad.t + ((1.05 - v) / 1.45) * (h - pad.t - pad.b);
    const top = 1.08 * Math.max(...WAYS.map((k) => E.parts[k].left.reduce((m, v) => Math.max(m, v), 0)));
    const Y2 = (v) => h - pad.b - (v / top) * (h - pad.t - pad.b);
    ctx.lineJoin = ctx.lineCap = "round";
    ctx.textBaseline = "alphabetic";
    ctx.font = `14.5px ${font}`;
    ctx.fillStyle = CSS.value;
    ctx.fillText(w < 760 ? "value" : "value: how far from success", a0, 15);
    ctx.fillStyle = "rgba(255,255,255,0.5)";
    ctx.fillText(w < 760 ? `${E.measure[0]} (cm)` : `after the stop: ${E.measure[0]} (cm)`, b0, 15);

    const x = after ? a1 : X1(step);
    ctx.fillStyle = "rgba(236,186,85,0.2)";
    for (const c of E.corrections) if (after || step >= c.step) ctx.fillRect(X1(c.step), pad.t, Math.max(2, Math.min(X1(Math.min(c.step + 5, E.stop)), x) - X1(c.step)), h - pad.t - pad.b);
    path(ctx, E.threshold, X1, Y1, E.stop, "rgba(255,255,255,0.34)", 1.4, 1, [3, 5]);
    path(ctx, E.value, X1, Y1, E.stop, CSS.value, 1.6, 0.26);
    path(ctx, E.value, X1, Y1, after ? E.stop : step, CSS.value, 2.6, 1);
    if (!after) dot(ctx, X1(step), Y1(at(E.value, step)), CSS.value);

    ctx.strokeStyle = CSS.policy;
    ctx.globalAlpha = after || step >= E.stop ? 0.9 : 0.35;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo((a1 + b0) / 2, pad.t - 6);
    ctx.lineTo((a1 + b0) / 2, h - pad.b);
    ctx.stroke();
    ctx.globalAlpha = 1;

    ctx.fillStyle = "rgba(255,255,255,0.16)";
    ctx.fillRect(b0, Y2(0), b1 - b0, 1);
    for (const k of [...WAYS.filter((k) => k !== way), way]) {
      const left = E.parts[k].left;
      const mine = k === way;
      path(ctx, left, X2, Y2, left.length - 1, CSS[k], 1.6, mine ? 0.34 : 0.24);
      if (mine && after) {
        path(ctx, left, X2, Y2, step, CSS[k], 2.8, 1);
        dot(ctx, X2(step), Y2(at(left, step)), CSS[k]);
      }
    }
    if (w >= 760) {
      ctx.textAlign = "right";
      let end = b1;
      for (const k of [...WAYS].reverse()) {
        ctx.fillStyle = CSS[k];
        ctx.globalAlpha = k === way ? 1 : 0.6;
        ctx.fillText(NAMES[k], end, 15);
        end -= ctx.measureText(NAMES[k]).width + 20;
      }
      ctx.textAlign = "left";
      ctx.globalAlpha = 1;
    }
  }
  const at = (array, s) => {
    const i = Math.min(array.length - 1, Math.floor(s));
    return array[i] + (s - i) * (array[Math.min(array.length - 1, i + 1)] - array[i]);
  };
  function path(ctx, array, X, Y, until, colour, width, alpha, dash = []) {
    ctx.strokeStyle = colour;
    ctx.globalAlpha = alpha;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (let i = 0; i <= Math.floor(until); i++) i ? ctx.lineTo(X(i), Y(array[i])) : ctx.moveTo(X(i), Y(array[i]));
    ctx.lineTo(X(until), Y(at(array, until)));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
  }
  function dot(ctx, x, y, colour) {
    ctx.fillStyle = colour;
    ctx.beginPath();
    ctx.arc(x, y, 5, 0, 7);
    ctx.fill();
  }
  function seek(e) {
    const r = line.getBoundingClientRect();
    const x = e.clientX - r.left;
    const { a0, a1, b0, b1 } = splits(r.width);
    after = x > (a1 + b0) / 2;
    const s = after ? ((x - b0) / (b1 - b0)) * longest() : ((x - a0) / (a1 - a0)) * E.stop;
    step = Math.max(0, Math.min(last(), s));
    turn = after ? turnAt(step) : 0;
    rest = 0;
  }
  let scrubbing = false;
  let resume = false;
  line.addEventListener("pointerdown", (e) => {
    scrubbing = true;
    resume = playing;
    playing = false;
    line.setPointerCapture(e.pointerId);
    seek(e);
  });
  line.addEventListener("pointermove", (e) => scrubbing && seek(e));
  for (const t of ["pointerup", "pointercancel"]) line.addEventListener(t, () => scrubbing && ((scrubbing = false), (playing = resume)));
  line.addEventListener("keydown", (e) => {
    const d = { ArrowRight: 5, ArrowLeft: -5 }[e.key];
    if (!d) return;
    e.preventDefault();
    toggle(false);
    if (after && step + d < 0) [after, step] = [false, E.stop];
    else if (!after && step + d > E.stop) [after, step] = [true, 0];
    else step = Math.max(0, Math.min(last(), step + d));
    turn = after ? turnAt(step) : 0;
  });

  // ---------------------------------------------------------------- playing
  const ICON = { pause: '<svg viewBox="0 0 16 16"><path d="M4 2.5h3v11H4zM9 2.5h3v11H9z"/></svg>', play: '<svg viewBox="0 0 16 16"><path d="M4.5 2.2 13.2 8l-8.7 5.8z"/></svg>' };
  let playing = !reduced;
  function toggle(on) {
    playing = on;
    $("play").innerHTML = on ? ICON.pause : ICON.play;
    $("play").setAttribute("aria-label", on ? "Pause" : "Play");
  }
  $("play").addEventListener("click", () => {
    if (!playing && after && step >= last()) [after, step, turn, rest] = [false, 0, 0, 0];
    toggle(!playing);
  });

  function advance(dt) {
    if (!after) {
      const near = step > E.corrections[0].step - 4;
      if (step < E.stop) step = Math.min(E.stop, step + dt * (near ? RATE.close : RATE.calm));
      else if ((rest += dt) > REST.stop) [after, step, turn, rest] = [true, 0, 0, 0];
      return;
    }
    if (step >= last()) {
      if ((rest += dt) > REST.end) [after, step, turn, rest] = [false, 0, 0, 0];
    } else if (way === "agent") {
      // it writes while the arm stands still, then its code runs
      const t = E.turns[turn];
      if ((rest += dt) < REST.turn) return;
      step = Math.min(t.to, step + dt * RATE.agent);
      if (step >= t.to && turn < E.turns.length - 1) [turn, rest] = [turn + 1, 0];
      if (step >= last()) rest = 0;
    } else step = Math.min(last(), step + dt * RATE.after);
  }

  let idle = !reduced;
  controls.addEventListener("start", () => {
    idle = false;
    $("hint").classList.add("is-done");
  });
  const rel = new THREE.Vector3();
  const base = Math.atan2(camera.position.y - controls.target.y, camera.position.x - controls.target.x);
  let clock = 0;

  show(0);
  toggle(playing);
  const query = new URLSearchParams(location.search); // ?scene=1&to=agent&step=120 opens on one moment
  if (query.has("scene")) show(+query.get("scene"));
  if (query.has("step")) {
    after = query.has("to");
    if (after) choose(query.get("to"));
    step = Math.min(last(), +query.get("step"));
    turn = after ? turnAt(step) : 0;
    toggle(false);
  }
  stage.run((dt) => {
    if (playing) advance(dt);
    pose();
    rungs();
    drawLine();
    if (idle) {
      // a slow look from side to side until the visitor takes over
      clock += dt;
      rel.copy(camera.position).sub(controls.target);
      const r = Math.hypot(rel.x, rel.y);
      const angle = base + 0.16 * Math.sin(clock * 0.16);
      camera.position.set(controls.target.x + r * Math.cos(angle), controls.target.y + r * Math.sin(angle), camera.position.z);
    }
  });
}
