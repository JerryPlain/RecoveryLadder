// RecoveryLadder: one failing episode, turn by turn. Whoever has the arm (the policy, a small correction, the agent)
// sees, works out what to do, and acts: the policy in one network, a correction by a search with the value and the world model, the
// agent by reasoning and tools.
// Everything is recorded; demo/data is written by scripts/report/export_demo.py.
import * as THREE from "three";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { DATA, furnish, ghost, json, solids } from "./room.js";
import { bytes, createStage, fail, fit, reduced } from "./stage.js";
import { sub, sup, wiring } from "./wiring.js";

const $ = (id) => document.getElementById(id);
const RATE = { policy: 26, correction: 5, agent: 34 }; // steps per second
const REST = { see: 1.6, think: 2.2, free: 0.5, stop: 5, turn: 0.7, end: 4 }; // seconds
// the four steps of a correction, one open at a time: the first correction of an episode leaves time to read them, the others less
const READ = [{ see: 9, think: 10, try: 10, rest: 10 }, { see: 4, think: 3, try: 5, rest: 6 }];
const BEATS = ["see", "think", "try", "act"]; // "try" is the world model's, in a correction only
const NUMBERS = ["fwd", "left", "up", "roll", "pitch", "yaw", "close"]; // what a plus means, seen from the robot
const WAYS = [["back", "forward"], ["right", "left"], ["down", "up"]];
const HAND = ["gripper0_right_gripper", "gripper0_leftfinger", "gripper0_rightfinger"]; // the bodies of the hand, as export_demo.py writes them
const AHEAD = 5; // steps of a correction that are executed, and that the imagined hand is shown for
const COLOUR = { seen: 0xecba55, asked: 0x6fabec, bad: 0xf08394 };

const box = $("stage");
try {
  await start();
} catch (err) {
  fail(box, err);
}

async function start() {
  const [solid, all, motion] = await Promise.all([solids(), json("episodes.json"), bytes(DATA + "motion.bin.gz")]);

  // ---------------------------------------------------------------- the room
  const WIDE = { position: [1.42, 0.62, 1.74], target: [-0.27, -0.03, 1.07] };
  const CLOSE = [0.76, 0.36, 0.3]; // from the hand, while a correction moves it
  const NEAR = { position: [1.17, 0.53, 1.77], target: [-0.16, -0.05, 1.13] };
  const stage = createStage(box, { ...WIDE, fov: 30, shadow: 1.5, distance: [0.5, 4], light: [0.9, 1.3, 2.4], aspect: 1.12 });
  const { scene, camera, controls } = stage;
  stage.floor({ square: 0.3, radius: 4.2, centre: [0, 0] });

  const room = furnish(scene, solid);
  const imagined = ghost(scene, solid, HAND, COLOUR.seen);

  // ---------------------------------------------------------------- the recordings
  const floats = (at, n) => new Float32Array(motion, at, n);
  const episodes = all.map((e) => {
    const fixes = e.turns.filter((t) => t.who === "correction");
    const points = (AHEAD + 1) * 3; // of the imagined hand: where it is, and after each step
    fixes.forEach((t, i) => {
      t.read = READ[Math.min(i, 1)];
      t.proposed = floats(e.proposed + i * 35 * 4, 35);
      t.imagined = { hand: floats(e.imagined.hand + i * points * 4, points), poses: new Int16Array(motion, e.imagined.poses + i * points * 14, points * 7) };
    });
    const first = e.turns.filter((t) => t.who !== "agent");
    first.forEach((t, i) => (t.row = i));
    const agent = e.turns.filter((t) => t.who === "agent");
    const turns = [...first, { who: "stop", from: e.stop, to: e.stop }, ...agent];
    turns.forEach((t) => (t.beats = beats(t)));
    return {
      ...e,
      turns,
      fixes,
      agent,
      rows: first.length,
      value: floats(e.value, e.stop + 1),
      threshold: floats(e.threshold, e.stop + 1),
      parts: Object.fromEntries(
        Object.entries(e.parts).map(([k, p]) => [k, { n: p.n, poses: new Int16Array(motion, p.poses, p.n * room.moving * 7), actions: floats(p.actions, (p.n - 1) * 7), hand: floats(p.hand, p.n * 3) }]),
      ),
    };
  });

  /** A turn as stretches of time: [what happens, seconds, the call it belongs to]. */
  function beats(t) {
    if (t.who === "policy") return [["act", (t.to - t.from) / RATE.policy]];
    if (t.who === "stop") return [["act", REST.stop]];
    if (t.who === "correction") return [...["see", "think", "try"].map((k) => [k, t.read[k]]), ["act", (t.to - t.from) / RATE.correction], ["rest", t.read.rest]];
    let at = t.from;
    const lines = t.code.split("\n").length;
    const calls = t.calls.map((c, k) => {
      c.from = at;
      c.to = at += c.steps;
      return ["act", c.steps ? Math.max(0.5, c.steps / RATE.agent) + 0.3 : REST.free, k];
    });
    return [["see", REST.see], ["think", REST.think], ["write", 0.5 + 0.13 * lines], ...calls, ["rest", REST.turn]];
  }
  const length = (t) => t.beats.reduce((sum, b) => sum + b[1], 0);

  let E = episodes[0];
  let index = 0; // the turn shown
  let time = 0; // seconds into it
  const T = () => E.turns[index];

  /** Where in its beats the turn is: the beat, how far into it (0 to 1), the call, and the arm's step. */
  function now() {
    const t = T();
    let left = time;
    let k = 0;
    while (k < t.beats.length - 1 && left >= t.beats[k][1]) left -= t.beats[k++][1];
    const [beat, seconds, call] = t.beats[k];
    const share = Math.min(1, left / seconds);
    let step = t.from;
    if (t.who === "agent") {
      if (beat === "rest") step = t.to;
      else if (call !== undefined) {
        const c = t.calls[call];
        step = c.from + (c.to - c.from) * Math.min(1, left / Math.max(0.01, seconds - 0.3));
      }
    } else if (beat === "act") step = t.from + (t.to - t.from) * share;
    else if (beat === "rest") step = t.to;
    return { beat, share, call: beat === "rest" ? Infinity : (call ?? -1), step };
  }

  const part = () => E.parts[T().who === "agent" ? "agent" : "first"];
  // ---------------------------------------------------------------- what the numbers mean, drawn into the scene
  const marks = new THREE.Group();
  scene.add(marks);
  let shown = []; // per call: its drawing, and when to show it
  const world = (p) => new THREE.Vector3(E.base[0] + p[0], E.base[1] + p[1], E.base[2] + p[2]);
  const inks = [];
  function ink(colour, width, dashed = false) {
    const m = new LineMaterial({ color: colour, linewidth: width, transparent: true, depthTest: false, dashed, dashSize: 0.012, gapSize: 0.01 });
    inks.push(m);
    return m;
  }
  const INK = { seen: ink(COLOUR.seen, 2), asked: ink(COLOUR.asked, 2, true), path: ink(0xa2ccf4, 3.2), imagined: ink(COLOUR.seen, 3.2), gap: ink(0xffffff, 1.6) };
  function segments(points, m) {
    const g = new LineSegmentsGeometry();
    g.setPositions(points.flatMap((p) => [p.x, p.y, p.z]));
    const line = new LineSegments2(g, m);
    line.computeLineDistances();
    line.renderOrder = 20;
    line.frustumCulled = false;
    return line;
  }
  const dotShape = new THREE.SphereGeometry(0.0048, 14, 10);
  const dotInk = new THREE.MeshBasicMaterial({ color: COLOUR.seen, transparent: true, depthTest: false });
  const ringShape = new THREE.RingGeometry(0.017, 0.021, 40);
  const ringInk = new THREE.MeshBasicMaterial({ color: COLOUR.asked, transparent: true, depthTest: false, side: THREE.DoubleSide });
  const coreShape = new THREE.CircleGeometry(0.0055, 20);
  function boxLines([x, y, z, l, w, h, turn]) {
    const c = Math.cos((turn * Math.PI) / 180);
    const s = Math.sin((turn * Math.PI) / 180);
    const at = (i, j, k) => world([x + (i * l * c - j * w * s) / 2, y + (i * l * s + j * w * c) / 2, z + (k * h) / 2]);
    const out = [];
    for (const u of [-1, 1]) for (const v of [-1, 1]) out.push(at(-1, u, v), at(1, u, v), at(u, -1, v), at(u, 1, v), at(u, v, -1), at(u, v, 1));
    return out;
  }
  const point = (path, i) => new THREE.Vector3(path[i * 3], path[i * 3 + 1], path[i * 3 + 2]);
  /** The path from one step to another as pairs of points. */
  const trail = (path, from, to) => Array.from({ length: to - from }, (_, i) => [point(path, from + i), point(path, from + i + 1)]).flat();
  function tag(at, text, kind) {
    const el = document.createElement("span");
    el.className = `tag tag--${kind}`;
    el.innerHTML = text;
    $("tags").append(el);
    return { el, at };
  }
  /** Of a correction: the hand's way in the world model, its way in truth, and what lies between the two ends. */
  function foreseen(t) {
    const { hand } = E.parts.first;
    const [there, here] = [point(t.imagined.hand, AHEAD), point(hand, t.to)];
    const mark = {
      fix: t,
      ahead: segments(trail(t.imagined.hand, 0, AHEAD), INK.imagined),
      path: segments(trail(hand, t.from, t.to), INK.path),
      gap: segments([there, here], INK.gap),
      tags: [tag(there, "predicted<small>hand after five steps</small>", "seen"), tag(there.clone().lerp(here, 0.5), `${apart(t)} apart<small>predicted and measured</small>`, "gap")],
    };
    marks.add(mark.ahead, mark.path, mark.gap);
    return mark;
  }
  function draw() {
    marks.clear();
    $("tags").replaceChildren();
    shown = [];
    const t = T();
    if (t.who === "correction") shown = [foreseen(t)];
    if (t.who !== "agent") return;
    const hand = E.parts.agent.hand;
    t.calls.forEach((c, k) => {
      const g = new THREE.Group();
      const mark = { call: k, group: g, tags: [], spots: [] };
      if (c.box) {
        g.add(segments(boxLines(c.box), INK.seen));
        const [x, y, z, , , h] = c.box;
        mark.tags.push(tag(world([x, y, z + h / 2]), `${c.asked[0]}<small>${coords(c.box.slice(0, 3))}</small>`, "seen"));
      }
      for (const p of c.points ?? []) {
        if (p[0] < 0 || p[2] < -0.1) continue; // a pixel beyond the table
        const s = new THREE.Mesh(dotShape, dotInk);
        s.position.copy(world(p));
        s.renderOrder = 21;
        g.add(s);
        mark.spots.push(s);
      }
      if (c.target && c.steps) {
        const to = world(c.target);
        g.add(segments([point(hand, c.from), to], INK.asked));
        for (const shape of [ringShape, coreShape]) {
          const ring = new THREE.Mesh(shape, ringInk);
          ring.position.copy(to);
          ring.renderOrder = 22;
          ring.onBeforeRender = () => ring.quaternion.copy(camera.quaternion);
          g.add(ring);
        }
        mark.tags.push(tag(to, `goto<small>${coords(c.target)}</small>`, "asked"));
      }
      if (c.name === "goto" && c.steps) {
        mark.path = segments(trail(hand, c.from, c.to), INK.path);
        g.add(mark.path);
      }
      marks.add(g);
      shown.push(mark);
    });
  }
  const spot = new THREE.Vector3();
  /** A tag stands above its point, or below it, inside the stage. */
  function pin({ el, at }, on, w, h, below = false) {
    spot.copy(at).project(camera);
    const x = Math.min(w - 96, Math.max(96, ((spot.x + 1) / 2) * w));
    const y = Math.max(118, ((1 - spot.y) / 2) * h);
    el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, ${below ? "38px" : "calc(-100% - 16px)"})`;
    el.classList.toggle("is-on", on);
  }
  /** First the world model's hand goes and the robot waits; then the robot goes, and what lies between them shows. */
  function foresee({ fix, ahead, path, gap, tags }, n, w, h) {
    const { beat, share } = n;
    const gone = { see: 0, think: 0, try: Math.min(1, share / 0.35) }[beat] ?? 1;
    imagined(fix.imagined.poses, gone * AHEAD, Math.min(1, 3 * gone) * 0.62);
    ahead.visible = gone > 0;
    ahead.geometry.instanceCount = Math.ceil(gone * AHEAD);
    path.geometry.instanceCount = Math.max(0, Math.ceil(n.step - fix.from));
    path.visible = n.step > fix.from;
    gap.visible = beat === "rest";
    pin(tags[0], gone > 0 && beat !== "rest", w, h, true);
    pin(tags[1], beat === "rest", w, h, true);
  }
  function place(n) {
    const w = box.clientWidth;
    const h = box.clientHeight;
    for (const m of inks) m.resolution.set(w, h);
    if (T().who === "correction") return foresee(shown[0], n, w, h);
    imagined(null, 0, 0);
    const lastMeasure = shown.reduce((found, m) => (m.tags.length && m.call <= n.call ? m.call : found), -1);
    for (const m of shown) {
      const c = T().calls[m.call];
      const on = c.target && c.steps ? n.call >= m.call : n.call > m.call || (n.call === m.call && n.share > 0.35);
      m.group.visible = on;
      if (m.path) m.path.geometry.instanceCount = n.call > m.call ? c.steps : Math.max(0, Math.floor(n.step - c.from));
      m.spots.forEach((s, i) => (s.visible = n.call > m.call || n.share > 0.3 + (0.6 * i) / m.spots.length));
      for (const x of m.tags) pin(x, on && (n.call === Infinity ? m.call === lastMeasure : n.call === m.call || m.call === lastMeasure), w, h);
    }
  }

  // ---------------------------------------------------------------- the panel: observation, reasoning, action
  const el = Object.fromEntries(
    BEATS.map((k) => {
      const root = document.querySelector(`[data-beat="${k}"]`);
      return [k, { root, title: root.querySelector("h3 span"), note: root.querySelector("h3 em"), in: root.querySelector(".beat__in") }];
    }),
  );
  const escape = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const minus = (s) => String(s).replace(/-(?=\d)/g, "−");
  const coords = (p) => minus(p.map((v) => v.toFixed(3)).join(", ")).replace("−0.000", "0.000");
  const many = (n, word) => `${n.toLocaleString("en")} ${word}${n === 1 ? "" : "s"}`;
  const paint = (code) =>
    escape(code).replace(/('[^']*')|(robot\.\w+)|\b(for|in|if|print)\b/g, (m, text, robot, word) => (text ? `<q>${m}</q>` : robot ? `<b>${m}</b>` : word ? `<i>${m}</i>` : m)).replace(/,(?=\S)/g, ",<wbr>");
  const picture = (n, about, name = "") =>
    `<button type="button" class="pic" data-picture="${n}" data-about="${escape(about)}"><img src="${DATA}${E.episode}/${n}.webp" alt="${escape(about)}" />${name && `<span>${name}</span>`}</button>`;
  const views = (row) => {
    const at = `background-image:url(${DATA}${E.episode}_policy.webp);background-size:200% ${E.rows * 100}%;background-position-y:${E.rows > 1 ? (100 * row) / (E.rows - 1) : 0}%`;
    return `<div class="pics"><i class="view" role="img" aria-label="Image of the room camera" style="${at};background-position-x:0"><span>room camera</span></i><i class="view" role="img" aria-label="Image of the wrist camera" style="${at};background-position-x:100%"><span>wrist camera</span></i></div>`;
  };
  /** A move in words, from how far it goes forward, left and up: the directions that matter, the main one first. */
  function towards(by) {
    const most = Math.max(...by.map(Math.abs));
    const ways = by
      .map((v, i) => ({ way: WAYS[i][+(v > 0)], share: Math.abs(v) / most }))
      .filter((w) => w.share > 0.3)
      .sort((x, y) => y.share - x.share)
      .map((w) => (w.share < 0.6 ? `a little ${w.way}` : w.way));
    return [ways.slice(0, -1).join(", "), ways.at(-1)].filter(Boolean).join(" and ");
  }
  const cm = (metres) => `${Math.round(100 * metres)} cm`;
  /** How far the hand is in truth from where the world model saw it, after the five steps. */
  const apart = (t) => cm(point(t.imagined.hand, AHEAD).distanceTo(point(E.parts.first.hand, t.to)));
  /** Where a path leads, in words. */
  function leads(path, from, to) {
    const by = point(path, to).sub(point(path, from));
    return by.length() < 0.005 ? "stays where it is" : `${cm(by.length())} ${towards(by.toArray())}`;
  }
  /** Several steps' actions as one move: how far back or forward, right or left, down or up, and what the hand does. */
  function move(actions) {
    const steps = actions.length / 7;
    const mean = (i) => actions.reduce((sum, v, k) => sum + (k % 7 === i ? v : 0), 0) / steps;
    const by = [mean(0), mean(1), mean(2)];
    const shut = Array.from({ length: steps }, (_, k) => actions[k * 7 + 6] > 0);
    const hand = shut.every((x) => x === shut[0]) ? (shut[0] ? "closed" : "open") : shut.at(-1) ? "closing" : "opening";
    return { by, words: `${Math.max(...by.map(Math.abs)) < 0.08 ? "almost none" : towards(by)}, gripper ${hand}` };
  }
  /** One line in words for each move, and below them how far each goes in every direction. */
  function moves(list) {
    const found = list.map(([kind, title, actions]) => ({ kind, title, ...move(actions) }));
    const most = Math.max(0.4, ...found.flatMap((m) => m.by.map(Math.abs)));
    const bar = (m, i) => `<i class="is-${m.kind}" style="${m.by[i] < 0 ? "right" : "left"}:50%;width:${((50 * Math.abs(m.by[i])) / most).toFixed(1)}%"></i>`;
    return `${found.map((m) => `<p class="wish"><i class="is-${m.kind}"></i>${m.title} <b>${m.words}</b></p>`).join("")}<div class="moves">${WAYS.map(([minus, plus], i) => `<span>${minus}</span><div>${found.map((m) => bar(m, i)).join("")}</div><span>${plus}</span>`).join("")}</div>`;
  }

  function set(beat, title, note, inside) {
    el[beat].title.textContent = title;
    el[beat].note.textContent = note;
    el[beat].in.innerHTML = inside;
    for (const pre of el[beat].in.querySelectorAll("pre")) pre.classList.toggle("is-long", pre.scrollHeight > pre.clientHeight + 2);
  }
  const actionsOf = (t) => E.parts.first.actions.subarray(t.from * 7, t.to * 7);
  const two = (x) => minus(x.toFixed(2));
  /** What every correction promised of the value, and what came of it. */
  const promises = () =>
    `<table class="fixes"><tr><th></th><th>V before</th><th>predicted</th><th>measured</th><th>reached</th></tr>${E.fixes
      .map((c) => `<tr><td>step ${c.from}</td>${c.v.map((x) => `<td>${two(x)}</td>`).join("")}<td class="${c.kept ? "good" : "bad"}">${c.share < 0 ? "V rose" : c.share > 1 ? "over 100 %" : `${Math.round(100 * c.share)} %`}</td></tr>`)
      .join("")}</table>`;
  /** What a correction delivered, as a calculation, and what follows from it. */
  function verdict(t) {
    const [before, expected, real] = t.v.map((x) => minus(x.toFixed(3)));
    const below = expected.startsWith("−") ? `(${expected})` : expected;
    const share = t.share > 1 ? "more than 100\u00a0%" : `${minus(Math.round(100 * t.share))}\u00a0%`;
    const next = E.turns[E.turns.indexOf(t) + 1].who;
    const mark = `<b class="${t.kept ? "good" : "bad"}">`;
    return [
      ["ratio", `<span class="fraction"><span>${before} − ${real}</span><span>${before} − ${below}</span></span> = ${mark}${share}</b>`, "of the predicted decrease"],
      ["result", t.kept ? `${mark}≥ 25 %</b> → it helped` : `${mark}&lt; 25 %</b> → it failed`, t.kept ? (next === "policy" ? "π0.5 goes on" : "V is above the threshold, so another one follows") : next === "stop" ? "second failure in a row, so no more corrections" : "another failure in a row ends the corrections"],
    ];
  }
  /** Lines of (what it is, the formula, what its letters mean). */
  const formulas = (rows, kind = "") => `<dl class="formulas ${kind}">${rows.map(([name, formula, note]) => `<div><dt>${name}</dt><dd>${formula}</dd><dd>${note}</dd></div>`).join("")}</dl>`;
  const CAMERA = { agentview: "the room camera", wrist: "the wrist camera", "both cameras": "both cameras" };
  const VIEW = { agentview: "room camera", wrist: "wrist camera", "both cameras": "room camera and wrist camera" };
  const curve = '<canvas class="curve" aria-label="The value over the steps, and the alarm\'s threshold"></canvas>';

  const PANEL = {
    policy(t) {
      const asked = E.turns.filter((x) => x.who === "policy");
      $("who").textContent = "π0.5, the policy";
      $("count").textContent = `${asked.indexOf(t) + 1} of ${asked.length}`;
      $("line").textContent = "A published vision-language-action model (VLA), used unchanged.";
      set("see", "Observation", "two images, the pose of the arm and the task", views(t.row));
      set("think", "Network", "one network, without written reasoning", '<p class="say">It returns the next ten actions. Five of them are executed, and then it is asked again.</p>');
      set("act", "Action", many(t.to - t.from, "step"), `${moves([["policy", "Movement:", actionsOf(t)]])}${curve}<p class="small">The blue curve is the value <b>V</b>. The lower it is, the closer the robot is to success. A correction starts when it rises above the dotted threshold.</p>`);
    },
    correction(t) {
      const [is, allowed] = [E.value[t.from], E.threshold[t.from]];
      const digits = is - allowed < 0.01 ? 3 : 2;
      const [at, limit] = [minus(is.toFixed(digits)), allowed.toFixed(digits)];
      const [before, expected, real] = t.v.map(two);
      const [ahead, after] = [leads(t.imagined.hand, 0, AHEAD), leads(E.parts.first.hand, t.from, t.to)];
      const next = (i) => `ŝ${sub(`t+${i}`)}`;
      $("who").textContent = "Small correction";
      $("count").textContent = `${E.fixes.indexOf(t) + 1} of ${E.fixes.length}`;
      $("line").textContent = "Two trained networks and a search compute the correction.";
      const { clientWidth } = $("wiring").parentElement;
      $("wiring").innerHTML = wiring(clientWidth, { picture: `${DATA}${E.episode}_policy.webp`, row: t.row, rows: E.rows, at, limit, real, expected, share: t.share, kept: t.kept });
      set("see", "Value function V", "state s → one number", formulas([
        ["output", `V(s) = 1 − 2 · 0.993${sup("k")}`, "k: steps until success"],
        ["meaning", "−1: success · 0: about 100 steps left · 1: never", ""],
        ["alarm", `<b>${at}</b> &gt; <b>${limit}</b> = 1 / (1 + e${sup(`(${t.from} − 60) / 10`)})`, `mean V &gt; threshold at t = ${t.from}`],
      ]) + curve);
      set("think", "Planner", "a search with the cross-entropy method (CEM)", formulas([
        ["sample", `a = a${sub("π")} + D c, &ensp;c ~ N(μ, σ²)`, "256 candidates, D: 13 directions"],
        ["score", `J(a) = V(${next(1)}) + … + V(${next(10)})`, "with the states from part 3"],
        ["refit", "μ, σ ← the 26 lowest J", "then sample again, 5 rounds"],
        ["output", "a* = the lowest J of all 1,280", "5 of its 10 actions are executed"],
      ]) + moves([["policy", `input a${sub("π")}:`, t.proposed], ["correction", "output a*:", actionsOf(t)]]));
      set("try", "World model", "state s and action a → next state", formulas([
        ["one step", `${next(1)} = φ(s${sub("t")}, a${sub("t")})`, "s: 1,544 numbers (images, arm pose)"],
        ["ten steps", `${next(2)} = φ(${next(1)}, a${sub("t+1")}) → … → ${next(10)}`, "the output is the next input"],
        ["for a*", `the hand: <b class="gold">${ahead}</b>`, "after 5 steps, gold in the scene"],
        ["", `V(${next(5)}) = <b class="gold">${expected}</b>`, `V is now ${before}`],
      ]));
      set("act", "Action", "predicted and measured result", `<table class="versus"><tr><th></th><th class="is-ahead">predicted</th><th class="is-real">measured</th></tr>
        <tr><td>hand, 5 steps</td><td>${ahead}</td><td class="then">${after}</td></tr>
        <tr><td>V (before: ${before})</td><td>${expected}</td><td class="then">${real}</td></tr></table>${formulas(verdict(t), "then")}`);
    },
    stop(t) {
      $("who").textContent = "Stop";
      $("count").textContent = `step ${E.stop}`;
      $("line").textContent = "Two corrections in a row reached less than a quarter of their predicted effect, so no more corrections are made. The agent takes over the arm in exactly this state.";
      set("think", "Effect of the corrections", "value V, predicted and measured", promises());
      set("act", "Stop rule", "", formulas([["failed", "reached &lt; 25 %", "of the predicted decrease of V"], ["stop", "two failed corrections in a row", "the agent takes over"]]));
    },
    agent(t) {
      const k = E.agent.indexOf(t);
      const before = E.agent[k - 1];
      $("who").textContent = "The agent";
      $("count").textContent = `round ${k + 1} of ${E.agent.length}`;
      $("line").textContent = "";
      const pictures = t.read.pictures.map((n, i) => {
        const [camera, how] = before ? before.calls.find((c) => c.picture === n).asked : [["agentview", "wrist"][i], "at the stop"];
        return picture(n, `Image of ${CAMERA[camera]}${how && `, ${how}`}`, VIEW[camera]);
      });
      const told = (before ? found(before.calls) : card(t.read.text)).map(([what, back, more, good]) => `<li>${what} <b class="${good ?? ""}">${minus(back)}</b>${more ? ` ${minus(more)}` : ""}</li>`);
      set("see", "Observation", before ? `results of round ${k}` : "the task and two images", `<div class="seen">${pictures.length ? `<div class="pics">${pictures.join("")}</div>` : ""}<ul>${told.join("")}<li><button type="button" class="raw">the exact text</button></li></ul></div>`);
      set("think", "Reasoning", "in our words, because the agent does not write it down", `<p class="thought">${t.reasoning}</p>`);
      const moved = t.to - t.from;
      set("act", "Action", moved ? `a Python program, ${many(moved, "step")}` : "a Python program", `<pre class="code" tabindex="0">${paint(t.code).split("\n").map((line) => `<span>${line || " "}</span>`).join("")}</pre><table class="calls"><tr><th>function</th><th>what it does</th><th>result</th><th>steps</th></tr>${t.calls.map(row).join("")}</table>`);
    },
  };

  // ---------------------------------------------------------------- the agent's calls in plain words
  const mood = (c) => (c.answer?.[2] < 0 ? "bad" : c.answer?.[2] > 0 && ["goto", "gripper", "home"].includes(c.name) ? "good" : "");
  const unprinted = (c) => c.answer?.[1] === "not printed";
  const dry = (c) => c.asked[1].includes("dry run");
  const thing = (c) => (/^(pixel|outline)/.test(c.asked[0]) ? c.asked[0] : `the ${c.asked[0]}`);
  /** The hand's pose as said in a call, "0.406, -0.070, 0.140" and "pitch 30°, yaw -90°, …, hand open": where to, and how it is held. */
  function pose([where, how]) {
    const by = where.match(/^by ([xyz]) ([+-][\d.]+)$/);
    if (by) return `${+(100 * Math.abs(by[2])).toFixed(1)} cm ${WAYS["xyz".indexOf(by[1])][+(by[2] > 0)]}`;
    const pitch = how.match(/pitch (\d+)°/)?.[1];
    return `to ${where}${pitch ? `, ${{ 0: "level", 90: "pointing down" }[pitch] ?? `tilted ${pitch}°`}` : ""}`;
  }
  /** What a call does, and the detail below it. */
  const DOES = {
    task: () => ["reads the task", ""],
    state: () => ["reads the state of the arm", ""],
    look: (c) => ["takes an image", [c.asked[0] === "both cameras" ? "both cameras" : VIEW[c.asked[0]], c.asked[1]].filter(Boolean).join(", ")],
    find: (c) => (c.asked[0].startsWith("pixel") ? ["outlines the object there", `${c.asked[0]}, ${VIEW[c.asked[1]]}`] : [`searches for “${c.asked[0]}”`, `in the image of ${CAMERA[c.asked[1]]}`]),
    measure: (c) => [`measures ${thing(c)}`, c.asked[1]],
    to_world: (c) => [c.times ? `converts ${c.times} pixels to positions` : "converts a pixel to a position", `in the image of ${CAMERA[c.asked[1]]}`],
    goto: (c) => (dry(c) ? [`checks ${c.times ? `${c.times} poses` : "a pose"} without moving`, c.times ? "" : pose(c.asked)] : [`moves the ${c.asked[1].includes("hand open") ? "open " : ""}hand`, pose(c.asked)]),
    gripper: (c) => [`${c.asked[0]}s the gripper`, ""],
    home: () => ["returns to the home pose", ""],
  };
  /** What comes back from a call, and the detail below it. */
  function back(c) {
    if (unprinted(c)) return ["used by the next lines", ""];
    const [answer, detail] = c.answer;
    if (c.name === "find") return [answer, ""];
    if (c.times) return [dry(c) ? "can all be reached" : `${c.times} positions`, ""];
    return [answer, dry(c) ? "" : detail];
  }
  function row(c) {
    const [does, how] = DOES[c.name](c);
    const [answer, detail] = c.picture ? [picture(c.picture, `Image: ${DOES.look(c)[1]}`), ""] : back(c).map(minus);
    const below = (text) => (text ? `<small>${text}</small>` : "");
    return `<tr><td><code>${c.name}</code></td><td>${does}${below(minus(how))}</td><td class="back ${mood(c)}">${answer}${below(detail)}</td><td>${c.steps || ""}</td></tr>`;
  }
  /** The results of a round as the next one finds them: [about what, what came back, the detail, good or bad]. */
  function found(calls) {
    const about = { task: "the task", state: "now", goto: "the hand", gripper: "the gripper", home: "the arm" };
    const lines = calls
      .filter((c) => !c.picture && !unprinted(c))
      .map((c) => {
        const [answer, detail] = c.name === "to_world" && c.times ? [many(c.times, "pixel"), ""] : back(c);
        const what = c.name === "goto" && dry(c) ? "the poses" : c.name === "to_world" ? (c.times ? "the positions of" : c.asked[0]) : (about[c.name] ?? (c.name === "find" && !c.asked[0].startsWith("pixel") ? `“${c.asked[0]}”` : thing(c)));
        return [what, answer, c.name === "state" ? "" : detail, mood(c)];
      });
    return lines.filter((line, i) => !i || line.join() !== lines[i - 1].join());
  }
  /** The first round has no results yet: what the task card says. */
  function card(text) {
    const [, task] = text.match(/Instruction[^']*'([^']+)'/);
    const [, steps] = text.match(/Step budget: (\d+)/);
    const [, hand] = text.match(/grasp point \(([^)]+)\)/);
    return [["the task", `“${task}”`], ["the step budget", `${steps} steps`], ["the hand", `at ${hand}`]];
  }

  // the seven numbers that reach the arm, whoever sent them
  $("sent").querySelector("dl").innerHTML = NUMBERS.map((n) => `<div><dt>${n}</dt><dd><i></i></dd></div>`).join("");
  const bars = [...$("sent").querySelectorAll("i")];
  function sent(n) {
    const t = T();
    const p = part();
    const c = t.who === "agent" ? t.calls[n.call] : null;
    const live = t.who === "agent" ? !!c?.steps && n.step < c.to : n.beat === "act" && t.who !== "stop" && n.step < t.to;
    const i = Math.min(p.n - 2, Math.floor(n.step)) * 7;
    bars.forEach((bar, k) => {
      const v = live ? Math.max(-1, Math.min(1, p.actions[i + k])) : 0;
      bar.style.setProperty("--v", v.toFixed(3));
    });
    $("sent").classList.toggle("is-live", live);
    $("sentTo").textContent = live && c ? `${c.name} moves the arm` : live ? { policy: "π0.5 moves the arm", correction: "The correction moves the arm" }[t.who] : "The arm does not move";
    $("sentStep").textContent = `step ${Math.floor(n.step) + (t.who === "agent" ? E.stop : 0)}`;
  }

  /** Of a correction's four steps one is open below the diagram, and lit in it. */
  function unfold(open, told) {
    BEATS.forEach((k, i) => el[k].root.classList.toggle("is-open", i === open));
    $("wiring").classList.toggle("is-told", told);
    for (const g of $("wiring").querySelectorAll("[data-step]")) {
      const step = +g.dataset.step;
      g.classList.toggle("is-on", step === open);
      g.classList.toggle("is-to-come", step > open);
    }
  }
  /** To a step of a correction, which then waits there to be read. */
  function open(step) {
    const spans = T().beats.map((b) => b[1]);
    const upTo = (n) => spans.slice(0, n).reduce((sum, x) => sum + x, 0);
    time = step === BEATS.length - 1 ? length(T()) : upTo(step) + 0.9 * spans[step];
    toggle(false);
    panel(now()); // on a phone the stage, which draws the rest, can be out of view
  }
  let built = null;
  function panel(n) {
    const t = T();
    if (built !== t) {
      built = t;
      $("talk").dataset.who = t.who;
      el.see.root.hidden = t.who === "stop";
      el.try.root.hidden = t.who !== "correction";
      PANEL[t.who](t);
      $("wiring").hidden = t.who !== "correction";
      draw();
      document.querySelectorAll("[data-turn]").forEach((x) => {
        x.classList.toggle("is-on", +x.dataset.turn === index);
        x.classList.toggle("is-past", +x.dataset.turn < index);
      });
    }
    const order = { see: 0, think: 1, try: 2, write: 3, act: 3, rest: 4 }[n.beat];
    BEATS.forEach((k, i) => {
      el[k].root.classList.toggle("is-on", i === order || t.who === "policy");
      el[k].root.classList.toggle("is-to-come", i > order);
    });
    if (t.who === "agent") {
      const code = el.act.in.querySelectorAll("pre span");
      const c = t.calls[n.call];
      code.forEach((line, i) => {
        line.classList.toggle("is-in", c || order === 4 || (n.beat === "write" && n.share * 1.25 > (i + 1) / (code.length + 1)));
        line.classList.toggle("is-on", c?.line === i);
      });
      el.act.in.querySelectorAll("tr").forEach((tr, i) => {
        if (!i) return;
        tr.classList.toggle("is-on", n.call === i - 1);
        tr.classList.toggle("is-in", n.call >= i - 1);
        tr.classList.toggle("is-back", n.call > i - 1 || (n.call === i - 1 && (t.calls[i - 1].steps ? n.step >= t.calls[i - 1].to : n.share > 0.45)));
      });
    } else if (t.who === "correction") {
      el.act.root.classList.toggle("is-told", n.beat === "rest");
      unfold(Math.min(order, BEATS.length - 1), n.beat === "rest");
    }
    const canvas = $("talk").querySelector(".curve");
    if (canvas?.clientWidth) value(canvas, t.who === "correction" ? t.from : n.step);
    $("end").classList.toggle("is-on", index === E.turns.length - 1 && n.beat === "rest");
    turnsEl.querySelector(".is-on")?.style.setProperty("--p", `${(100 * Math.min(1, time / length(t))).toFixed(1)}%`);
    playhead();
  }

  function value(canvas, step) {
    const { ctx, w, h } = fit(canvas);
    const X = (s) => 2 + ((w - 8) * s) / E.stop;
    const Y = (v) => 6 + ((1.4 - v) / 1.7) * (h - 12);
    const path = (array, until, colour, width, alpha, dash = []) => {
      ctx.strokeStyle = colour;
      ctx.globalAlpha = alpha;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      for (let i = 0; i <= Math.floor(until); i++) i ? ctx.lineTo(X(i), Y(array[i])) : ctx.moveTo(X(i), Y(array[i]));
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    };
    ctx.lineJoin = ctx.lineCap = "round";
    ctx.font = `12.5px ${getComputedStyle(canvas).fontFamily}`;
    ctx.fillStyle = ctx.strokeStyle = "rgba(255,255,255,0.13)";
    ctx.fillRect(0, Y(0), w, 1);
    ctx.fillStyle = "rgba(255,255,255,0.5)";
    ctx.fillText("0: about 100 steps from success", 2, Y(0) + 14);
    ctx.fillText("threshold", 2, Y(E.threshold[0]) - 4);
    ctx.fillStyle = "rgba(236,186,85,0.22)";
    for (const c of E.fixes) if (step >= c.from) ctx.fillRect(X(c.from), 0, X(Math.min(c.to, step)) - X(c.from) + 1, h);
    path(E.threshold, E.stop, "#fff", 1.3, 0.4, [2, 5]);
    path(E.value, step, "#6fabec", 2.4, 1);
    const i = Math.floor(step);
    ctx.fillStyle = "#6fabec";
    ctx.beginPath();
    ctx.arc(X(i), Y(E.value[i]), 4.5, 0, 7);
    ctx.fill();
  }

  // ---------------------------------------------------------------- the rail: who has the arm, turn by turn
  const turnsEl = $("turns");
  function rail() {
    const button = (t, i) => {
      const n = { correction: E.fixes, agent: E.agent }[t.who]?.indexOf(t) + 1;
      const about = { policy: `π0.5, steps ${t.from} to ${t.to}`, correction: `Small correction ${n}`, stop: "Stop", agent: `Round ${n}: ${t.outcome}` }[t.who];
      const inside = { policy: "", correction: `<span>${n}</span>`, stop: "<i></i>", agent: `<b>${n}</b>${t.to > t.from ? "moves" : "looks"}` }[t.who];
      return `<button type="button" data-turn="${i}" class="turn turn--${t.who}" style="--n:${t.who === "correction" ? 24 : t.to - t.from}" title="${escape(about)}" aria-label="${escape(about)}">${inside}</button>`;
    };
    const cut = E.turns.findIndex((t) => t.who === "stop");
    const group = (name, from, to, about) => `<div class="group group--${name}"><p>${about}</p><div class="group__turns">${E.turns.slice(from, to).map((t, i) => button(t, from + i)).join("")}</div></div>`;
    turnsEl.innerHTML =
      '<i class="playhead" id="playhead" aria-hidden="true"></i>' +
      group("before", 0, cut, `π0.5 moves the arm <span class="gold">${many(E.fixes.length, "small correction")}</span>`) +
      group("stop", cut, cut + 1, "Stop") +
      group("agent", cut + 1, E.turns.length, `The agent takes over <span>${many(E.agent.length, "round")} of observation, reasoning and action</span>`);
  }
  // it can be dragged like a film: the turn below the pointer, and how far into it
  let drag = null;
  function seek(e) {
    let nearest = null;
    for (const b of turnsEl.querySelectorAll("[data-turn]")) {
      const r = b.getBoundingClientRect();
      const off = Math.hypot(Math.max(r.left - e.clientX, 0, e.clientX - r.right), 4 * Math.max(r.top - e.clientY, 0, e.clientY - r.bottom));
      if (!nearest || off < nearest.off) nearest = { off, r, turn: +b.dataset.turn };
    }
    index = nearest.turn;
    time = length(T()) * Math.min(1, Math.max(0, (e.clientX - nearest.r.left) / nearest.r.width));
    panel(now());
  }
  turnsEl.addEventListener("pointerdown", (e) => e.button === 0 && (drag = { x: e.clientX, moved: false }));
  turnsEl.addEventListener("pointermove", (e) => {
    if (!drag || (!drag.moved && Math.abs(e.clientX - drag.x) < 4)) return;
    if (!drag.moved) {
      drag.moved = true;
      toggle(false);
      turnsEl.setPointerCapture(e.pointerId);
      turnsEl.classList.add("is-dragged");
    }
    seek(e);
  });
  for (const end of ["pointerup", "pointercancel"])
    turnsEl.addEventListener(end, () => {
      turnsEl.classList.remove("is-dragged");
      if (drag?.moved) setTimeout(() => (drag = null)); // after the click that follows
      else drag = null;
    });
  turnsEl.addEventListener("click", (e) => {
    if (drag?.moved) return;
    const to = e.target.closest("[data-turn]");
    if (to) go(+to.dataset.turn);
  });
  /** The white line on the rail: where the recording is. */
  function playhead() {
    const on = turnsEl.querySelector(".is-on");
    if (!on) return;
    const [a, r] = [turnsEl.getBoundingClientRect(), on.getBoundingClientRect()];
    const line = $("playhead");
    line.style.height = `${r.height + 10}px`;
    line.style.transform = `translate(${(r.left - a.left + r.width * Math.min(1, time / length(T()))).toFixed(1)}px, ${(r.top - a.top - 5).toFixed(1)}px)`;
  }

  /** To the start of a turn; while paused, to its end, with everything in view. */
  function go(i) {
    index = Math.max(0, Math.min(E.turns.length - 1, i));
    time = playing ? 0 : length(T());
    panel(now());
  }
  $("prev").addEventListener("click", () => go(index - (playing && time > 1.2 ? 0 : 1)));
  $("next").addEventListener("click", () => go(index + 1));

  function show(k) {
    E = episodes[k];
    index = time = 0;
    built = null;
    document.querySelectorAll("[data-episode]").forEach((x) => x.classList.toggle("is-on", +x.dataset.episode === k));
    $("task").innerHTML = `“${E.task[0].toUpperCase()}${E.task.slice(1)}.” <span>Some objects have swapped places.</span>`;
    room.still(E.still);
    rail();
    for (const t of E.agent) for (const n of t.read.pictures) new Image().src = `${DATA}${E.episode}/${n}.webp`;
  }
  document.querySelectorAll("[data-episode]").forEach((x) =>
    x.addEventListener("click", () => {
      show(+x.dataset.episode);
      toggle(true);
    }),
  );

  // a picture at its full size, or the text as the agent gets it
  const big = $("big");
  $("talk").addEventListener("keydown", (e) => {
    const step = e.target.closest?.("[data-step]");
    if (!["Enter", " "].includes(e.key) || !step) return;
    e.preventDefault();
    open(+step.dataset.step);
  });
  $("talk").addEventListener("click", (e) => {
    const step = e.target.closest("[data-step]");
    if (step) return open(+step.dataset.step);
    const pic = e.target.closest("[data-picture]");
    if (!pic && !e.target.closest(".raw")) return;
    big.querySelector("img").hidden = !pic;
    big.querySelector("pre").hidden = !!pic;
    if (pic) big.querySelector("img").src = pic.querySelector("img").src;
    else big.querySelector("pre").textContent = T().read.text;
    big.querySelector("p").textContent = pic ? pic.dataset.about : "The exact text that the agent receives";
    toggle(false);
    big.showModal();
  });
  big.addEventListener("click", (e) => e.target.closest("pre") || big.close());

  // ---------------------------------------------------------------- playing
  const ICON = { pause: '<svg viewBox="0 0 16 16"><path d="M4 2.5h3v11H4zM9 2.5h3v11H9z"/></svg>', play: '<svg viewBox="0 0 16 16"><path d="M4.5 2.2 13.2 8l-8.7 5.8z"/></svg>' };
  let playing = !reduced;
  function toggle(on) {
    playing = on;
    if (on) $("paused").classList.remove("is-on");
    $("play").innerHTML = on ? ICON.pause : ICON.play;
    $("play").setAttribute("aria-label", on ? "Pause" : "Play");
  }
  $("play").addEventListener("click", () => {
    if (!playing && time >= length(T())) index < E.turns.length - 1 ? ((index += 1), (time = 0)) : (index = time = 0);
    toggle(!playing);
  });
  const SPEEDS = [0.5, 1, 2, 4];
  let speed = 1;
  $("speeds").addEventListener("click", (e) => {
    const b = e.target.closest("[data-speed]");
    if (!b) return;
    speed = SPEEDS[+b.dataset.speed];
    $("speeds").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b));
  });
  // a click on the scene stops it and lets it go on; a drag still turns it
  let down = null;
  box.addEventListener("pointerdown", (e) => (down = [e.clientX, e.clientY]));
  box.addEventListener("click", (e) => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
    $("play").click();
    $("paused").classList.toggle("is-on", !playing);
    $("hint").classList.add("is-done");
  });
  $("playground").addEventListener("keydown", (e) => {
    if (e.target.closest("pre, dialog")) return;
    if (e.key === " " && !e.target.closest("button, [role=button]")) {
      e.preventDefault();
      $("play").click();
    }
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      go(index + (e.key === "ArrowRight" ? 1 : -1));
    }
  });
  function advance(dt) {
    time += dt;
    const over = time - length(T());
    if (over < 0) return;
    if (index < E.turns.length - 1) [index, time] = [index + 1, over];
    else if (over > REST.end) index = time = 0;
  }

  // the camera comes closer for the agent, and leaves itself to the visitor once touched
  let idle = !reduced;
  controls.addEventListener("start", () => {
    idle = false;
    $("hint").classList.add("is-done");
  });
  const V = (v) => new THREE.Vector3(...v);
  const view = { position: V(WIDE.position), target: V(WIDE.target) };
  /** Where the camera should be: at the whole table, at the hand while it is being corrected, or in between for the agent. */
  function goal() {
    const t = T();
    const fix = E.fixes.findLast((c) => c.from <= t.from);
    if (t.who === "agent") return { position: V(NEAR.position), target: V(NEAR.target) };
    if (!fix || t.who === "stop") return { position: V(WIDE.position), target: V(WIDE.target) };
    const target = point(E.parts.first.hand, fix.from).lerp(point(fix.imagined.hand, AHEAD), 0.5).add(V([0, 0, 0.05]));
    return { position: target.clone().add(V(CLOSE)), target };
  }
  let clock = 0;
  function look(dt, share = 1 - Math.exp(-1.6 * dt)) {
    clock += dt;
    const to = goal();
    view.position.lerp(to.position, share);
    view.target.lerp(to.target, share);
    const rel = view.position.clone().sub(view.target).applyAxisAngle(camera.up, 0.13 * Math.sin(clock * 0.16));
    controls.target.copy(view.target);
    camera.position.copy(view.target).add(rel);
  }

  show(0);
  toggle(playing);
  const query = new URLSearchParams(location.search); // ?episode=1&turn=20&at=2.5 opens on one moment, at so many seconds into the turn
  if (query.has("episode")) show(+query.get("episode"));
  if (query.has("turn")) {
    toggle(false);
    go(+query.get("turn"));
    if (query.has("at")) time = +query.get("at");
    look(0, 1);
  }
  stage.run((dt) => {
    if (playing) advance(dt * speed);
    const n = now();
    room.pose(part().poses, n.step);
    panel(n);
    sent(n);
    if (idle) look(dt);
    place(n);
  });
}
