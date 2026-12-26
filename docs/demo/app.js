// RecoveryLadder: one failing episode, turn by turn. Whoever has the arm (the policy, a small correction,
// the agent) reads what the environment gives it, answers, and the environment acts and reports back.
// Everything is recorded; demo/data is written by scripts/report/export_demo.py.
import * as THREE from "three";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { DATA, furnish, json, solids } from "./room.js";
import { bytes, createStage, fail, fit, reduced } from "./stage.js";

const $ = (id) => document.getElementById(id);
const RATE = { policy: 26, correction: 7, agent: 34 }; // steps per second
const REST = { read: 1.1, search: 1.1, free: 0.5, verdict: 1.1, stop: 2.6, turn: 0.7, end: 4 }; // seconds
const NUMBERS = ["fwd", "left", "up", "roll", "pitch", "yaw", "close"]; // what a plus means, seen from the robot
const WAYS = [["back", "forward"], ["right", "left"], ["down", "up"]];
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
  const NEAR = { position: [1.17, 0.53, 1.77], target: [-0.16, -0.05, 1.13] };
  const stage = createStage(box, { ...WIDE, fov: 30, shadow: 1.5, distance: [0.5, 4], light: [0.9, 1.3, 2.4], aspect: 1.12 });
  const { scene, camera, controls } = stage;
  stage.floor({ square: 0.3, radius: 4.2, centre: [0, 0] });

  const room = furnish(scene, solid);

  // ---------------------------------------------------------------- the recordings
  const floats = (at, n) => new Float32Array(motion, at, n);
  const episodes = all.map((e) => {
    const fixes = e.turns.filter((t) => t.who === "correction");
    fixes.forEach((t, i) => (t.proposed = floats(e.proposed + i * 35 * 4, 35)));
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
    if (t.who === "correction") return [["read", 0.5], ["write", REST.search], ["act", (t.to - t.from) / RATE.correction], ["rest", REST.verdict]];
    let at = t.from;
    const lines = t.code.split("\n").length;
    const calls = t.calls.map((c, k) => {
      c.from = at;
      c.to = at += c.steps;
      return ["act", c.steps ? Math.max(0.5, c.steps / RATE.agent) + 0.3 : REST.free, k];
    });
    return [["read", REST.read], ["write", 0.5 + 0.13 * lines], ...calls, ["rest", REST.turn]];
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
  const INK = { seen: ink(COLOUR.seen, 2), asked: ink(COLOUR.asked, 2, true), path: ink(0xa2ccf4, 3.2) };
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
  function draw() {
    marks.clear();
    $("tags").replaceChildren();
    shown = [];
    const t = T();
    if (t.who !== "agent") return;
    const hand = E.parts.agent.hand;
    t.calls.forEach((c, k) => {
      const g = new THREE.Group();
      const tag = (at, text, kind) => {
        const el = document.createElement("span");
        el.className = `tag tag--${kind}`;
        el.innerHTML = text;
        $("tags").append(el);
        return { el, at };
      };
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
        const from = new THREE.Vector3(hand[c.from * 3], hand[c.from * 3 + 1], hand[c.from * 3 + 2]);
        const to = world(c.target);
        g.add(segments([from, to], INK.asked));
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
        const way = [];
        for (let i = c.from; i < c.to; i++) for (const j of [i, i + 1]) way.push(new THREE.Vector3(hand[j * 3], hand[j * 3 + 1], hand[j * 3 + 2]));
        mark.path = segments(way, INK.path);
        g.add(mark.path);
      }
      marks.add(g);
      shown.push(mark);
    });
  }
  const spot = new THREE.Vector3();
  function place(n) {
    const w = box.clientWidth;
    const h = box.clientHeight;
    for (const m of inks) m.resolution.set(w, h);
    const lastMeasure = shown.reduce((found, m) => (m.tags.length && m.call <= n.call ? m.call : found), -1);
    for (const m of shown) {
      const c = T().calls[m.call];
      const on = c.target && c.steps ? n.call >= m.call : n.call > m.call || (n.call === m.call && n.share > 0.35);
      m.group.visible = on;
      if (m.path) m.path.geometry.instanceCount = n.call > m.call ? c.steps : Math.max(0, Math.floor(n.step - c.from));
      m.spots.forEach((s, i) => (s.visible = n.call > m.call || n.share > 0.3 + (0.6 * i) / m.spots.length));
      for (const { el, at } of m.tags) {
        spot.copy(at).project(camera);
        const x = Math.min(w - 96, Math.max(96, ((spot.x + 1) / 2) * w));
        const y = Math.max(118, ((1 - spot.y) / 2) * h);
        el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, calc(-100% - 16px))`;
        el.classList.toggle("is-on", on && (n.call === Infinity ? m.call === lastMeasure : n.call === m.call || m.call === lastMeasure));
      }
    }
  }

  // ---------------------------------------------------------------- the panel: reads, writes, acts
  const el = Object.fromEntries(
    ["read", "write", "act"].map((k) => {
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
  const picture = (n, about) => `<button type="button" class="pic" data-picture="${n}" data-about="${escape(about)}"><img src="${DATA}${E.episode}/${n}.webp" alt="${escape(about)}" /></button>`;
  const views = (row) => {
    const at = `background-image:url(${DATA}${E.episode}_policy.webp);background-size:200% ${E.rows * 100}%;background-position-y:${E.rows > 1 ? (100 * row) / (E.rows - 1) : 0}%`;
    return `<div class="pics"><i class="view" role="img" aria-label="The camera across the table" style="${at};background-position-x:0"></i><i class="view" role="img" aria-label="The camera on the wrist" style="${at};background-position-x:100%"></i></div>`;
  };
  /** Several steps' actions as one move: how far back or forward, right or left, down or up, and what the hand does. */
  function move(actions) {
    const steps = actions.length / 7;
    const mean = (i) => actions.reduce((sum, v, k) => sum + (k % 7 === i ? v : 0), 0) / steps;
    const by = [mean(0), mean(1), mean(2)];
    const most = Math.max(...by.map(Math.abs));
    const words = by
      .map((v, i) => ({ way: WAYS[i][+(v > 0)], share: Math.abs(v) / most }))
      .filter((w) => w.share > 0.3)
      .sort((x, y) => y.share - x.share)
      .map((w) => (w.share < 0.6 ? `a little ${w.way}` : w.way));
    const shut = Array.from({ length: steps }, (_, k) => actions[k * 7 + 6] > 0);
    const hand = shut.every((x) => x === shut[0]) ? (shut[0] ? "closed" : "open") : shut.at(-1) ? "closing" : "opening";
    return { by, words: `${most < 0.08 ? "almost still" : words.join(" and ")}, hand ${hand}` };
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
  const promises = (until) =>
    `<table class="fixes"><tr><th></th><th>promised</th><th>delivered</th><th></th></tr>${E.fixes
      .map((c) => {
        const over = c.from < until.from || until.who === "stop";
        const mine = c === until;
        if (!over && !mine) return "";
        return `<tr class="${mine ? "is-mine" : ""}"><td>step ${c.from}</td><td>${c.promised.toFixed(2)}</td><td class="then ${c.kept ? "good" : "bad"}">${minus(c.delivered.toFixed(2))}</td><td class="then ${c.kept ? "good" : "bad"}">${c.kept ? "kept" : "broken"}</td></tr>`;
      })
      .join("")}</table>`;
  const curve = '<canvas class="curve" aria-label="The value over the steps, and the alarm\'s threshold"></canvas>';

  const PANEL = {
    policy(t) {
      const asked = E.turns.filter((x) => x.who === "policy");
      $("who").textContent = "π0.5, the frozen policy";
      $("count").textContent = `turn ${asked.indexOf(t) + 1} of ${asked.length}`;
      $("line").textContent = "Two pictures in, the next five moves out, four times a second.";
      set("read", "Reads", "two pictures, the arm’s pose, the task", views(t.row));
      set("write", "Answers", "where the hand goes in the next five steps", moves([["policy", "It wants to go", actionsOf(t)]]));
      set("act", "Acts", `${many(t.to - t.from, "step")}, while a small network watches`, `${curve}<p class="small">Blue: how far from success the robot seems. Above the dotted line, a correction starts.</p>`);
    },
    correction(t) {
      const k = E.fixes.indexOf(t);
      $("who").textContent = "A small correction";
      $("count").textContent = `${k + 1} of ${E.fixes.length}`;
      $("line").textContent = t.kept ? "The alarm rang. Five changed steps, and it got better, as promised." : k && !E.fixes[k - 1].kept ? "Again it promised to get better, and did not deliver." : "It promised to get better, and did not deliver.";
      set("read", "Reads", "the same pictures, and π0.5’s next moves", views(t.row));
      set("write", "Changes the move", "the best of 1,280, tried out in a learned model first", moves([["policy", "π0.5 wanted to go", t.proposed], ["correction", "Changed to", actionsOf(t)]]));
      set("act", "Acts", "five steps, then it checks the promise", `${promises(t)}<p class="small">How much closer to success a correction should bring the robot, and how much it did.</p>`);
    },
    stop(t) {
      $("who").textContent = "Stop";
      $("count").textContent = `step ${E.stop}`;
      $("line").textContent = "Two broken promises in a row: small corrections are over. The agent gets the arm exactly as it stands.";
      set("write", "The record", "", promises(t));
      set("act", "The rule", "", '<p class="rule">A promise is broken when less than a quarter of it was delivered.</p>');
    },
    agent(t) {
      const k = E.agent.indexOf(t);
      $("who").textContent = "The agent";
      $("count").textContent = `turn ${k + 1} of ${E.agent.length}`;
      $("line").textContent = t.caption;
      const pictures = t.read.pictures.map((n, i) => picture(n, k ? `What it asked to see: picture ${n}` : ["The camera across the table, at the stop", "The camera on the wrist, at the stop"][i]));
      set("read", "Reads", k ? "what its last code brought back" : "the rules, the task, two pictures", `${pictures.length ? `<div class="pics">${pictures.join("")}</div>` : ""}<pre class="told${pictures.length ? "" : " is-alone"}" tabindex="0">${escape(t.read.text)}</pre>`);
      set("write", "Writes", `${many(t.tokens[1], "token")}, ${t.thought} seconds`, `<pre class="code" tabindex="0">${paint(t.code).split("\n").map((line) => `<span>${line || " "}</span>`).join("")}</pre>`);
      const moved = t.to - t.from;
      set("act", "Acts", moved ? many(moved, "step") : "nothing moves", `<table class="calls"><tr><th>it calls</th><th></th><th>and gets back</th><th>steps</th></tr>${t.calls.map(row).join("")}</table>`);
    },
  };
  function row(c) {
    const [what, small] = c.times ? [`${c.times} ${c.name === "goto" ? "poses" : "pixels"}`, c.name === "goto" ? "dry run" : c.asked[1]] : c.asked;
    const [answer, detail, good] = c.answer ?? ["", "", 0];
    const back = c.picture
      ? picture(c.picture, `robot.look: ${c.asked.filter(Boolean).join(", ")}`)
      : `${minus(c.times ? (c.name === "goto" ? "all can be reached" : `${c.times} places, in metres`) : answer)}${detail ? `<small>${minus(detail)}</small>` : ""}`;
    return `<tr><td><code>${c.name}</code></td><td>${minus(what)}${small ? `<small>${minus(small)}</small>` : ""}</td><td class="back ${good > 0 ? "good" : good < 0 ? "bad" : ""}">${back}</td><td>${c.steps || ""}</td></tr>`;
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
    $("sentTo").textContent = live && c ? `${c.name} moves the arm` : live ? { policy: "π0.5 moves the arm", correction: "The corrected move" }[t.who] : "The arm stands still";
    $("sentStep").textContent = `step ${Math.floor(n.step) + (t.who === "agent" ? E.stop : 0)}`;
  }

  let built = null;
  function panel(n) {
    const t = T();
    if (built !== t) {
      built = t;
      $("talk").dataset.who = t.who;
      el.read.root.hidden = t.who === "stop";
      PANEL[t.who](t);
      draw();
      document.querySelectorAll("[data-turn]").forEach((x) => {
        x.classList.toggle("is-on", +x.dataset.turn === index);
        x.classList.toggle("is-past", +x.dataset.turn < index);
      });
    }
    const order = { read: 0, write: 1, act: 2, rest: 3 }[n.beat];
    ["read", "write", "act"].forEach((k, i) => {
      el[k].root.classList.toggle("is-on", n.beat === k || t.who === "policy");
      el[k].root.classList.toggle("is-to-come", i > order);
    });
    if (t.who === "agent") {
      const code = el.write.in.querySelectorAll("span");
      const c = t.calls[n.call];
      code.forEach((line, i) => {
        line.classList.toggle("is-in", order > 1 || (order === 1 && n.share * 1.25 > (i + 1) / (code.length + 1)));
        line.classList.toggle("is-on", c?.line === i);
      });
      el.act.in.querySelectorAll("tr").forEach((tr, i) => {
        if (!i) return;
        tr.classList.toggle("is-on", n.call === i - 1);
        tr.classList.toggle("is-in", n.call >= i - 1);
        tr.classList.toggle("is-back", n.call > i - 1 || (n.call === i - 1 && (t.calls[i - 1].steps ? n.step >= t.calls[i - 1].to : n.share > 0.45)));
      });
    } else if (t.who === "correction") el.act.root.classList.toggle("is-told", n.beat === "rest");
    const canvas = el.act.in.querySelector(".curve");
    if (canvas) value(canvas, n.step);
    $("end").classList.toggle("is-on", index === E.turns.length - 1 && n.beat === "rest");
    const cellNow = turnsEl.querySelector(".is-on");
    cellNow?.style.setProperty("--p", `${(100 * Math.min(1, time / length(t))).toFixed(1)}%`);
  }

  function value(canvas, step) {
    const { ctx, w, h } = fit(canvas);
    const X = (s) => 2 + ((w - 8) * s) / E.stop;
    const Y = (v) => 6 + ((1.05 - v) / 1.35) * (h - 12);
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
  const EYE = '<svg viewBox="0 0 16 16"><path d="M1.4 8S4 3.9 8 3.9 14.6 8 14.6 8 12 12.1 8 12.1 1.4 8 1.4 8Z"/><circle cx="8" cy="8" r="1.9"/></svg>';
  const ARROW = '<svg viewBox="0 0 16 16"><path d="M2.4 8h11M9.2 3.8 13.4 8l-4.2 4.2"/></svg>';
  function rail() {
    const button = (t, i) => {
      const n = { correction: E.fixes, agent: E.agent }[t.who]?.indexOf(t) + 1;
      const about = { policy: `π0.5, steps ${t.from} to ${t.to}`, correction: `Small correction ${n}`, stop: "Stop", agent: `The agent, turn ${n}: ${t.caption}` }[t.who];
      const inside = { policy: "", correction: n, stop: "<i></i>", agent: `<b>${n}</b>${t.to > t.from ? ARROW : EYE}` }[t.who];
      return `<button type="button" data-turn="${i}" class="turn turn--${t.who}" style="--n:${t.to - t.from}" title="${escape(about)}" aria-label="${escape(about)}">${inside}</button>`;
    };
    const cut = E.turns.findIndex((t) => t.who === "stop");
    const group = (name, from, to, about) => `<div class="group group--${name}"><p>${about}</p><div class="group__turns">${E.turns.slice(from, to).map((t, i) => button(t, from + i)).join("")}</div></div>`;
    turnsEl.innerHTML =
      group("before", 0, cut, `π0.5 moves the arm <span class="gold">${many(E.fixes.length, "small correction")}</span>`) +
      group("stop", cut, cut + 1, "Stop") +
      group("agent", cut + 1, E.turns.length, `The agent takes over <span>${EYE}only looks</span><span>${ARROW}moves the arm</span>`);
  }
  turnsEl.addEventListener("click", (e) => {
    const to = e.target.closest("[data-turn]");
    if (to) go(+to.dataset.turn);
  });

  /** To the start of a turn; while paused, to its end, with everything in view. */
  function go(i) {
    index = Math.max(0, Math.min(E.turns.length - 1, i));
    time = playing ? 0 : length(T());
  }
  $("prev").addEventListener("click", () => go(index - (playing && time > 1.2 ? 0 : 1)));
  $("next").addEventListener("click", () => go(index + 1));

  function show(k) {
    E = episodes[k];
    index = time = 0;
    built = null;
    document.querySelectorAll("[data-episode]").forEach((x) => x.classList.toggle("is-on", +x.dataset.episode === k));
    $("task").innerHTML = `“${E.task[0].toUpperCase()}${E.task.slice(1)}.” <span>Two things have traded places.</span>`;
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

  // a picture at its full size
  const big = $("big");
  $("talk").addEventListener("click", (e) => {
    const pic = e.target.closest("[data-picture]");
    if (!pic) return;
    big.querySelector("img").src = pic.querySelector("img").src;
    big.querySelector("p").textContent = pic.dataset.about;
    toggle(false);
    big.showModal();
  });
  big.addEventListener("click", () => big.close());

  // ---------------------------------------------------------------- playing
  const ICON = { pause: '<svg viewBox="0 0 16 16"><path d="M4 2.5h3v11H4zM9 2.5h3v11H9z"/></svg>', play: '<svg viewBox="0 0 16 16"><path d="M4.5 2.2 13.2 8l-8.7 5.8z"/></svg>' };
  let playing = !reduced;
  function toggle(on) {
    playing = on;
    $("play").innerHTML = on ? ICON.pause : ICON.play;
    $("play").setAttribute("aria-label", on ? "Pause" : "Play");
  }
  $("play").addEventListener("click", () => {
    if (!playing && time >= length(T())) index < E.turns.length - 1 ? ((index += 1), (time = 0)) : (index = time = 0);
    toggle(!playing);
  });
  $("playground").addEventListener("keydown", (e) => {
    if (e.target.closest("pre")) return;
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
  let near = 0;
  let clock = 0;
  const V = (v) => new THREE.Vector3(...v);
  const views3 = { wide: [V(WIDE.position), V(WIDE.target)], near: [V(NEAR.position), V(NEAR.target)] };
  function look(dt) {
    clock += dt;
    near += ((T().who === "agent" ? 1 : 0) - near) * (1 - Math.exp(-1.6 * dt));
    controls.target.lerpVectors(views3.wide[1], views3.near[1], near);
    camera.position.lerpVectors(views3.wide[0], views3.near[0], near);
    const rel = camera.position.clone().sub(controls.target);
    rel.applyAxisAngle(camera.up, 0.13 * Math.sin(clock * 0.16));
    camera.position.copy(controls.target).add(rel);
  }

  show(0);
  toggle(playing);
  const query = new URLSearchParams(location.search); // ?episode=1&turn=20&at=2.5 opens on one moment, at so many seconds into the turn
  if (query.has("episode")) show(+query.get("episode"));
  if (query.has("turn")) {
    toggle(false);
    go(+query.get("turn"));
    if (query.has("at")) time = +query.get("at");
    near = T().who === "agent" ? 1 : 0;
  }
  stage.run((dt) => {
    if (playing) advance(dt);
    const n = now();
    room.pose(part().poses, n.step);
    panel(n);
    sent(n);
    if (idle) look(dt);
    place(n);
  });
}
