// How the parts of a small correction feed each other, drawn as boxes and arrows with this correction's own numbers on them:
//   1  s → V → above the limit?          2  the policy's moves a → planner (CEM) → 256 versions → … → a*
//   3  s, a → world model → ŝ → V → J, back to the planner          4  a* → robot → the next s → V, against the predicted one
// Every step is a group that lights up when its turn comes, and that can be clicked. Two layouts: beside the scene, and on a phone.
export const sub = (x) => `<sub>${x}</sub>`;
export const sup = (x) => `<sup>${x}</sup>`;

const WIDE = {
  size: [580, 278],
  picture: { at: [[0, 6], [58, 6]], side: 54, label: [0, 77] },
  text: 21,
  v: [188, 13, 46, 40],
  row: { seen: 116, said: [270, 330, 348], under: 57, out: [408, 436], pill: [440, 17, 78, 32], about: 62, line: 33 },
  policy: [0, 112, 60, 40],
  planner: [150, 108, 108, 48],
  model: [340, 108, 104, 48],
  rates: [522, 112, 46, 40],
  toPolicy: [[27, 84], [27, 108]],
  toModel: [[85, 84], [85, 94], [392, 94], [392, 104]],
  versions: [299, 124],
  ahead: { wire: [[444, 132], [518, 132]], label: [481, 124, "middle"] },
  loop: { wire: [[545, 156], [545, 184], [214, 184], [214, 160]], labels: [[380, 201, "J = sum of V → best 26 → next 256, 5 rounds"]] },
  best: { wire: [[176, 156], [176, 208], [46, 208], [46, 222]], label: [111, 201] },
  robot: [0, 226, 92, 40],
  last: 213, // how far the first row's V and numbers lie above the last row's
};
const NARROW = {
  size: [350, 296],
  picture: { at: [[0, 4], [46, 4]], side: 42, label: [0, 61] },
  text: 17,
  v: [116, 8, 36, 34],
  row: { seen: 92, said: [172, 229, 243], under: 51, out: null, pill: [290, 10, 60, 30], about: 5, line: 25 },
  policy: [0, 92, 46, 36],
  planner: [96, 88, 84, 44],
  model: [238, 88, 104, 44],
  rates: [272, 170, 36, 34],
  toPolicy: [[23, 67], [23, 88]],
  toModel: [[70, 67], [70, 77], [290, 77], [290, 84]],
  versions: [209, 103],
  ahead: { wire: [[290, 132], [290, 166]], label: [283, 153, "end"] },
  loop: { wire: [[272, 187], [138, 187], [138, 136]], labels: [[206, 181, "J = sum of V"], [206, 203, "best 26 → next 256"], [206, 218, "5 rounds"]] },
  best: { wire: [[112, 132], [112, 234], [38, 234], [38, 245]], label: [75, 228] },
  robot: [0, 249, 76, 34],
  last: 241,
};

const low = (x) => `<tspan class="low" dy="4">${x}</tspan><tspan dy="-4">&#8203;</tspan>`;
const text = (x, y, inside, kind = "", anchor = "middle") => `<text x="${x}" y="${y}" text-anchor="${anchor}" class="${kind}">${inside}</text>`;
/** An arrow through these points. */
function wire(points) {
  const [[a, b], [x, y]] = points.slice(-2);
  const long = Math.hypot(x - a, y - b);
  const [u, v] = [(x - a) / long, (y - b) / long];
  const tip = [-1, 1].map((side) => `${x - 6 * u - side * 4 * v} ${y - 6 * v + side * 4 * u}`);
  return `<path class="wire" d="M${points.map((p) => p.join(" ")).join("L")}"/><path class="tip" d="M${tip[0]}L${x} ${y}L${tip[1]}"/>`;
}
function box([x, y, w, h], title, small = "", number = 0) {
  const middle = x + w / 2;
  const badge = number ? `<circle cx="${x}" cy="${y}" r="9"/>${text(x, y + 4.5, number, "number")}` : "";
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8"/>${text(middle, y + h / 2 + (small ? -1 : 5.5), title, "title")}${small ? text(middle, y + h / 2 + 14, small, "small") : ""}${badge}`;
}

/** The diagram of one correction, for a panel that is `width` pixels wide. */
export function wiring(width, { picture, row, rows, at, limit, real, expected, share, kept }) {
  const L = width < 480 ? NARROW : WIDE;
  const { side } = L.picture;
  const shot = ([x, y], column) =>
    `<svg x="${x}" y="${y}" width="${side}" height="${side}" viewBox="${224 * column} ${224 * row} 224 224"><image href="${picture}" width="448" height="${224 * rows}"/></svg>`;
  const [vx, vy, vw, vh] = L.v;
  const { seen, said, under, out, pill, line } = L.row;
  const middle = ([x, y, w, h]) => [x + w / 2, y + h / 2];
  /** From a state to V, what V says, and what that is compared with. */
  const rated = (down, from, words, verdict, kind, about = "") =>
    wire([[from, line + down], [vx - 4, line + down]]) +
    wire([[vx + vw, line + down], [said[0] - 5, line + down]]) +
    text(said[0], line + down + 7, words[0][0], `big ${words[0][2]}`, "start") +
    text(said[0], under + down, words[0][1], `small ${words[0][2]}`, "start") +
    text(said[1], line + down + 6, words[1], "small") +
    text(said[2], line + down + 7, words[2][0], `big ${words[2][2]}`, "start") +
    text(said[2], under + down, words[2][1], "small", "start") +
    `<g class="${kind}">${out ? wire(out.map((x) => [x, line + down])) : ""}<rect class="pill" x="${pill[0]}" y="${pill[1] + down}" width="${pill[2]}" height="${pill[3]}" rx="${pill[3] / 2}"/>${text(pill[0] + pill[2] / 2, line + down + 5.5, verdict, "title")}${text(pill[0] + pill[2] / 2, L.row.about + down, about, "small")}</g>`;
  const [px, py] = middle(L.policy);
  const [, my] = middle(L.model);
  const steps = [
    ["Value function V, which estimates how far the robot is from success", L.picture.at.map(shot).join("") + text(...L.picture.label, `s${low("t")}: 2 images, arm pose`, "small", "start") + rated(0, seen, [[at, "mean of 3", ""], "&gt;", [limit, "threshold", ""]], "alarm", "alarm") + box([vx, vy, vw, vh], "V", "", 1)],
    [
      "Planner, which searches for better actions",
      wire(L.toPolicy) + box(L.policy, "π0.5") + wire([[L.policy[0] + L.policy[2], py], [L.planner[0] - 4, py]]) + text((px + L.policy[2] / 2 + L.planner[0]) / 2, py - 8, `a${low("π")}`, "letter") + wire(L.loop.wire) + L.loop.labels.map(([x, y, words]) => text(x, y, words, "small")).join("") + box(L.planner, "Planner", "CEM search", 2),
    ],
    [
      "World model, which predicts the result of each candidate",
      wire(L.toModel) + wire([[L.planner[0] + L.planner[2], my], [L.model[0] - 4, my]]) + text(...L.versions, "256 × a", "letter") + wire(L.ahead.wire) + text(L.ahead.label[0], L.ahead.label[1], `ŝ${low("t+1")}…ŝ${low("t+10")}`, "letter", L.ahead.label[2]) + box(L.rates, "V") + box(L.model, "World model", "φ", 3),
    ],
    [
      "Action, with the measured result next to the predicted one",
      wire(L.best.wire) + text(...L.best.label, "a*, 5 steps", "letter") + text((L.robot[2] + vx) / 2, line + L.last - 8, `s${low("t+5")}`, "letter") + rated(L.last, L.robot[2], [[real, "measured", "told"], "vs", [expected, "predicted", "ahead"]], share > 1 ? "&gt;100 %" : `${Math.max(-999, Math.round(100 * share))} %`.replace("-", "−"), `told ${kept ? "kept" : "broken"}`, "reached") + box([vx, vy + L.last, vw, vh], "V") + box(L.robot, "Robot", "", 4),
    ],
  ];
  return `<svg viewBox="0 0 ${L.size.join(" ")}" style="--text:${L.text}px">${steps.map(([about, inside], i) => `<g data-step="${i}" role="button" tabindex="0" aria-label="${about}">${inside}</g>`).join("")}</svg>`;
}
