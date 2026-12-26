// The robot, its table and what stands on it, as the simulator has them. Shared by the comparison (compare.js) and by
// the agent's turns (app.js); demo/data is written by scripts/report/export_demo.py.
import * as THREE from "three";
import { bytes } from "./stage.js";

export const DATA = "demo/data/";
export const json = (url) => fetch(DATA + url).then((r) => r.json());

let loaded = null;
/** The meshes, fetched once: their list, and one geometry each. */
export function solids() {
  loaded ??= Promise.all([json("scene.json"), bytes(DATA + "scene.bin.gz")]).then(([about, solid]) => ({ about, shapes: about.parts.map((m) => shape(solid, m)) }));
  return loaded;
}

function shape(solid, m) {
  const g = new THREE.BufferGeometry();
  const q = new Int16Array(solid, m.p, m.n * 3);
  const pos = new Float32Array(m.n * 3);
  for (let i = 0; i < pos.length; i++) pos[i] = m.o[i % 3] + (q[i] / 32767) * m.s;
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.BufferAttribute(new Int8Array(solid, m.k, m.n * 3), 3, true));
  if (m.map) g.setAttribute("uv", new THREE.BufferAttribute(new Uint16Array(solid, m.t, m.n * 2), 2, true));
  g.setIndex(new THREE.BufferAttribute(m.w === 2 ? new Uint16Array(solid, m.i, m.f * 3) : new Uint32Array(solid, m.i, m.f * 3), 1));
  return g;
}

const loader = new THREE.TextureLoader();
const maps = {};
function texture(name) {
  if (!maps[name]) {
    const t = (maps[name] = loader.load(`${DATA}${name}.jpg`));
    t.colorSpace = THREE.SRGBColorSpace;
    t.flipY = false; // written the way the simulator keeps them
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.anisotropy = 8;
  }
  return maps[name];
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

const a = { p: new THREE.Vector3(), q: new THREE.Quaternion() };
const b = { p: new THREE.Vector3(), q: new THREE.Quaternion() };

function read(poses, o, metres, out) {
  out.p.set(poses[o], poses[o + 1], poses[o + 2]).multiplyScalar(metres / 32767);
  out.q.set(poses[o + 4], poses[o + 5], poses[o + 6], poses[o + 3]).normalize(); // the simulator writes w first
}
/** Move `groups` to where a recording of so many bodies has them at `step`. */
function place(groups, poses, step, metres) {
  const n = groups.length;
  const last = poses.length / (7 * n) - 1;
  const i = Math.min(last, Math.floor(step));
  const j = Math.min(last, i + 1);
  groups.forEach((g, k) => {
    read(poses, (i * n + k) * 7, metres, a);
    read(poses, (j * n + k) * 7, metres, b);
    g.position.copy(a.p.lerp(b.p, step - Math.floor(step)));
    g.quaternion.copy(a.q.slerp(b.q, step - Math.floor(step)));
  });
}

/** Put everything into `scene`; the moving bodies come first. */
export function furnish(scene, { about, shapes }) {
  const moving = about.moving;
  const bodies = about.bodies.map(() => {
    const g = new THREE.Group();
    scene.add(g);
    return g;
  });
  about.parts.forEach((m, i) => {
    const mesh = new THREE.Mesh(shapes[i], material(m, about.bodies[m.body]));
    mesh.castShadow = mesh.receiveShadow = !m.alpha;
    bodies[m.body].add(mesh);
  });
  const movers = bodies.slice(0, moving);
  /** Where the moving bodies are at `step` of a recording, between two steps as well. */
  const pose = (poses, step) => place(movers, poses, step, about.metres);
  /** Where the others stand in this episode. */
  function still(places) {
    places.forEach(([x, y, z, w, i, j, k], n) => {
      bodies[moving + n].position.set(x, y, z);
      bodies[moving + n].quaternion.set(i, j, k, w);
    });
  }
  return { bodies, names: about.bodies, moving, pose, still };
}

/** A second hand, see-through and in one colour: where the world model saw the real one go. `names` are its bodies, as they are recorded. */
export function ghost(scene, { about, shapes }, names, colour) {
  const whole = new THREE.Group();
  scene.add(whole);
  const depth = new THREE.MeshBasicMaterial({ colorWrite: false }); // drawn first, so that no inner face shows through
  const skin = new THREE.MeshStandardMaterial({ color: colour, emissive: colour, emissiveIntensity: 0.35, roughness: 0.6, transparent: true });
  const hidden = new THREE.MeshBasicMaterial({ color: colour, transparent: true, depthWrite: false, depthFunc: THREE.GreaterDepth }); // what the real arm covers
  const bodies = names.map((name) => {
    const g = new THREE.Group();
    about.parts.forEach((m, i) => {
      if (about.bodies[m.body] !== name) return;
      [hidden, depth, skin].forEach((material, order) => {
        const mesh = new THREE.Mesh(shapes[i], material);
        mesh.renderOrder = 10 + order;
        g.add(mesh);
      });
    });
    whole.add(g);
    return g;
  });
  /** At `step` of what was imagined, as solid as `opacity`; hidden at 0. */
  return (poses, step, opacity) => {
    whole.visible = opacity > 0;
    if (!whole.visible) return;
    skin.opacity = opacity;
    hidden.opacity = 0.25 * opacity;
    place(bodies, poses, step, about.metres);
  };
}
