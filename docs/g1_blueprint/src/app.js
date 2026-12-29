"use strict";
const $ = id => document.getElementById(id);
const deg = r => r * 180 / Math.PI;
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/* ---------------- joint descriptions ---------------- */
const G = window.G1;
const partNo = i => "J" + String(i + 1).padStart(2, "0");   // order of the joints in the XML
const nice = n => n.replace(/_joint$/, "").replace(/_/g, " ").replace(/^left/, "left").replace(/hand /, "");
function what(n) {
  const rules = [[/hip_pitch/, "Swings the whole leg forward and back."], [/hip_roll/, "Moves the leg out to the side and back."], [/hip_yaw/, "Twists the leg, turning knee and foot."],
    [/knee/, "Bends the knee. One of the strongest motors."], [/ankle_pitch/, "Tips the foot up and down; main fore-aft balance."], [/ankle_roll/, "Tilts the foot side to side; sideways balance."],
    [/waist_yaw/, "Turns the upper body left and right."], [/waist_roll/, "Leans the upper body sideways."], [/waist_pitch/, "Bends the upper body forward and back."],
    [/shoulder_pitch/, "Swings the arm forward and up."], [/shoulder_roll/, "Lifts the arm out from the side."], [/shoulder_yaw/, "Twists the upper arm."], [/elbow/, "Bends the elbow."],
    [/wrist_roll/, "Rotates the forearm end, like turning a key."], [/wrist_pitch/, "Nods the hand up and down."], [/wrist_yaw/, "Waves the hand side to side."],
    [/thumb_0/, "Swivels the thumb to face the fingers."], [/thumb_[12]/, "Curls the thumb."], [/index|middle/, "Curls a finger."]];
  return rules.find(r => r[0].test(n))[1];
}
const groupOf = n => /hand_/.test(n) ? (n.startsWith("left") ? "Left hand (7)" : "Right hand (7)") :
  /hip|knee|ankle/.test(n) ? (n.startsWith("left") ? "Left leg (6)" : "Right leg (6)") : /waist/.test(n) ? "Waist (3)" : (n.startsWith("left") ? "Left arm (7)" : "Right arm (7)");

/* joint tables */
(function () {
  const order = ["Left leg (6)", "Right leg (6)", "Waist (3)", "Left arm (7)", "Right arm (7)", "Left hand (7)", "Right hand (7)"];
  const by = {}; G.joints.forEach((j, i) => (by[groupOf(j.name)] = by[groupOf(j.name)] || []).push(i));
  $("groups").innerHTML = order.map(g => `<div class="box jg"><h3>${g}</h3>${by[g].map(i => {
    const j = G.joints[i];
    return `<button data-j="${i}"><span><span class="pn">${partNo(i)}</span> ${esc(nice(j.name).replace(/^(left|right) /, ""))}</span><span>${Math.round(deg(j.range[0]))}…${Math.round(deg(j.range[1]))}° · ${+j.force[1].toFixed(2)}</span></button>`;
  }).join("")}</div>`).join("");
  $("jsel").innerHTML = order.map(g => `<optgroup label="${g}">${by[g].map(i => `<option value="${i}">${esc(nice(G.joints[i].name))}</option>`).join("")}</optgroup>`).join("");
  $("mass").textContent = G.mass.toFixed(1) + " kg";
})();

/* ---------------- 3D viewer ---------------- */
(function () {
  const canvas = $("c"), viewer = $("viewer");
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); }
  catch (e) { viewer.innerHTML = "<p style='padding:20px'>This browser could not start 3D graphics (WebGL). The joint tables below still hold every value.</p>"; return; }
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  const scene = new THREE.Scene();
  const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 30);
  cam.up.set(0, 0, 1);
  const HOME = { az: Math.PI / 4, el: Math.atan(Math.SQRT1_2), zoom: 1 };
  const view = Object.assign({}, HOME), target = new THREE.Vector3(0, 0, 0.68);
  scene.add(new THREE.HemisphereLight(0x9fdcff, 0x04101f, 0.95));
  const sun = new THREE.DirectionalLight(0xffffff, 0.45); sun.position.set(2, -1, 3); scene.add(sun);

  const b64 = s => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u.buffer; };
  const geoCache = {};
  function geometry(name) {
    if (geoCache[name]) return geoCache[name];
    const m = G.meshes[name], q = new Uint16Array(b64(m.v)), f = new Uint16Array(b64(m.f));
    const pos = new Float32Array(q.length);
    for (let i = 0; i < q.length; i++) pos[i] = m.lo[i % 3] + q[i] / 65535 * m.span[i % 3];
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setIndex(new THREE.BufferAttribute(f, 1)); g.computeVertexNormals();
    return (geoCache[name] = { g, e: new THREE.EdgesGeometry(g, 28) });
  }
  const Q = a => new THREE.Quaternion(a[1], a[2], a[3], a[0]);
  const matDark = new THREE.MeshLambertMaterial({ color: 0x0b2b4d, flatShading: true, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
  const matLight = new THREE.MeshLambertMaterial({ color: 0x1b5480, flatShading: true, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
  const matSel = new THREE.MeshLambertMaterial({ color: 0x9a6420, flatShading: true, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
  const edge = new THREE.LineBasicMaterial({ color: 0x8adcf7, transparent: true, opacity: 0.55 });

  // body tree: node (pose in parent) -> turn (joint rotation) -> contents and children
  const nodes = [], turns = [], meshes = [], root = new THREE.Group(); scene.add(root);
  G.bodies.forEach((b, i) => {
    const n = new THREE.Group(), t = new THREE.Group();
    n.position.fromArray(b.pos); n.quaternion.copy(Q(b.quat)); n.add(t);
    if (b.parent < 0) { n.position.set(0, 0, G.rootZ); root.add(n); } else turns[b.parent].add(n);
    nodes.push(n); turns.push(t);
  });
  G.geoms.forEach(g => {
    const { g: geo, e } = geometry(g.mesh);
    const m = new THREE.Mesh(geo, g.dark ? matDark : matLight), l = new THREE.LineSegments(e, edge);
    for (const o of [m, l]) { o.position.fromArray(g.pos); o.quaternion.copy(Q(g.quat)); turns[g.body].add(o); }
    m.userData = { body: g.body, base: m.material }; meshes.push({ m, l });
  });
  const angles = G.joints.map(() => 0);
  const jointOfBody = {}; G.joints.forEach((j, i) => jointOfBody[j.body] = i);
  function setAngle(i, a) {
    const j = G.joints[i]; angles[i] = a;
    const t = turns[j.body], ax = new THREE.Vector3().fromArray(j.axis), p = new THREE.Vector3().fromArray(j.pos);
    t.quaternion.setFromAxisAngle(ax, a); t.position.copy(p).sub(p.clone().applyQuaternion(t.quaternion));
  }

  // check this page's joint math against MuJoCo's own answer for one random pose
  (function () {
    const c = G.check; G.joints.forEach((j, i) => setAngle(i, c.q[j.name])); root.updateMatrixWorld(true);
    let worst = 0; const v = new THREE.Vector3();
    turns.forEach((t, b) => { nodes[b].getWorldPosition(v); worst = Math.max(worst, v.distanceTo(new THREE.Vector3().fromArray(c.xpos[b]))); });
    const msg = `3D joint math checked against MuJoCo on a random pose: largest difference ${(worst * 1000).toFixed(3)} mm.`;
    (worst < 0.001 ? console.log : console.error)(msg); $("fkcheck").textContent = msg;
  })();

  // joint rings (ring plane is perpendicular to the real axis) + bones
  const overlay = o => { o.renderOrder = 5; o.material.depthTest = false; o.material.transparent = true; return o; };
  const jointGroup = [], rings = [], hit = [];
  G.joints.forEach((j, i) => {
    const hand = /hand_/.test(j.name), r = hand ? 0.0075 : 0.026;
    const holder = new THREE.Group(); holder.position.fromArray(j.pos);
    const ring = overlay(new THREE.Mesh(new THREE.TorusGeometry(r, r * 0.16, 6, 28), new THREE.MeshBasicMaterial({ color: 0x8adcf7 })));
    ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), new THREE.Vector3().fromArray(j.axis));
    const ax = overlay(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3().fromArray(j.axis).multiplyScalar(r * 2.1)]), new THREE.LineBasicMaterial({ color: 0xffb454 })));
    const h = new THREE.Mesh(new THREE.SphereGeometry(hand ? 0.009 : 0.036, 8, 6), new THREE.MeshBasicMaterial({ visible: false })); h.userData.joint = i;
    holder.add(ring, ax, h); turns[j.body].add(holder); jointGroup.push(holder); rings.push(ring); hit.push(h);
  });
  const bones = [];
  G.bodies.forEach((b, i) => {
    if (b.parent < 0) return;
    const line = overlay(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]), new THREE.LineBasicMaterial({ color: 0x4a9fc4 })));
    turns[b.parent].add(line); bones.push({ line, child: i });
  });

  // exploded view: push each body away from its parent along the direction between them
  const rest = G.bodies.map((b, i) => new THREE.Vector3().fromArray(i ? b.pos : [0, 0, G.rootZ]));
  function explode(k) {
    G.bodies.forEach((b, i) => {
      if (b.parent < 0) return;
      const d = rest[i].clone(), hand = /hand_/.test(b.name);
      if (/hip_pitch/.test(b.name)) d.set(0, Math.sign(b.pos[1]), -0.4);
      if (/shoulder_pitch/.test(b.name)) d.set(0, Math.sign(b.pos[1]), 0.1);
      if (/waist_yaw/.test(b.name)) d.set(0, 0, 1);
      if (d.lengthSq() < 1e-6) d.set(0, 0, /waist|torso|ankle/.test(b.name) ? (/ankle/.test(b.name) ? -1 : 1) : -1);
      nodes[i].position.copy(rest[i]).addScaledVector(d.normalize(), k * (hand ? 0.028 : 0.085));
    });
  }
  function updateBones() { bones.forEach(({ line, child }) => { const p = line.geometry.attributes.position; const c = nodes[child].position; p.setXYZ(1, c.x, c.y, c.z); p.needsUpdate = true; line.geometry.computeBoundingSphere(); }); }

  // sensors (positions from the robot's URDF / XML)
  const bodyIdx = n => G.bodies.findIndex(b => b.name === n);
  const sensors = new THREE.Group(), sensorParts = [], labels = [];
  function sprite(text, color) {
    const c = document.createElement("canvas"), x = c.getContext("2d"); x.font = "600 34px 'Avenir Next',sans-serif";
    c.width = Math.ceil(x.measureText(text).width) + 24; c.height = 50; x.font = "600 34px 'Avenir Next',sans-serif";
    x.fillStyle = "#04101f"; x.fillRect(0, 0, c.width, c.height); x.strokeStyle = color; x.lineWidth = 2; x.strokeRect(1, 1, c.width - 2, c.height - 2);
    x.fillStyle = "#e2f1fc"; x.textBaseline = "middle"; x.fillText(text, 12, 27);
    const s = overlay(new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c) }))); s.renderOrder = 8; s.userData.aspect = c.width / c.height; labels.push(s); return s;
  }
  function marker(bodyName, pos, text, off, color, group) {
    const b = turns[bodyIdx(bodyName)], g = new THREE.Group(); g.position.fromArray(pos);
    const s = overlay(new THREE.Mesh(new THREE.OctahedronGeometry(0.022), new THREE.MeshBasicMaterial({ color }))); g.add(s);
    const tag = sprite(text, color); tag.position.fromArray(off);
    const ln = overlay(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3().fromArray(off)]), new THREE.LineBasicMaterial({ color })));
    g.add(tag, ln); b.add(g); group.push(g); return g;
  }
  const cyan = "#8adcf7", amber = "#ffb454";
  const d435 = marker("torso_link", [0.0576235, 0.01753, 0.42987], "depth camera", [0.14, -0.2, 0.14], amber, sensorParts);
  marker("torso_link", [0.0002835, 0.00003, 0.41618], "lidar", [-0.1, 0.22, 0.2], cyan, sensorParts);
  marker("torso_link", [-0.03959, -0.00224, 0.14792], "torso IMU", [0, 0.34, 0.02], cyan, sensorParts);
  marker("pelvis", [0.04525, 0, -0.08339], "pelvis IMU", [0.05, -0.36, 0], amber, sensorParts);
  marker("left_knee_link", [0, 0, 0], "encoder in every joint", [0.04, 0.14, -0.13], cyan, sensorParts);
  marker("left_ankle_roll_link", [0.03, 0, -0.03], "no foot force sensor", [0.05, 0.3, 0.1], "#f08a74", sensorParts);
  { // camera view cone, pitched 47.6 degrees down
    const p = 0.8307767, L = 0.5, v = Math.tan(29 * Math.PI / 180) * L, h = v * 4 / 3;
    const f = new THREE.Vector3(Math.cos(p), 0, -Math.sin(p)), u = new THREE.Vector3(Math.sin(p), 0, Math.cos(p)), rgt = new THREE.Vector3(0, -1, 0);
    const c = [[1, 1], [-1, 1], [-1, -1], [1, -1]].map(([a, b]) => f.clone().multiplyScalar(L).addScaledVector(rgt, a * h).addScaledVector(u, b * v));
    const pts = []; c.forEach((q, i) => pts.push(new THREE.Vector3(), q, q, c[(i + 1) % 4]));
    d435.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0xffb454, transparent: true, opacity: 0.6 })));
  }

  // compute and control (schematic placement)
  const computeParts = [];
  const tor = turns[bodyIdx("torso_link")];
  const chip = new THREE.Group(); chip.position.set(0.0, 0, 0.16);
  chip.add(overlay(new THREE.Mesh(new THREE.BoxGeometry(0.07, 0.11, 0.09), new THREE.MeshBasicMaterial({ color: 0xffb454, opacity: 0.45 }))));
  chip.add(overlay(new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(0.07, 0.11, 0.09)), new THREE.LineBasicMaterial({ color: 0xffd9a3 }))));
  { const t = sprite("computer: SONIC (schematic)", amber); t.position.set(0.05, -0.28, 0.3); chip.add(t);
    chip.add(overlay(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), t.position.clone()]), new THREE.LineBasicMaterial({ color: 0xffb454 })))); }
  tor.add(chip); computeParts.push(chip);
  { const t = sprite("each joint: its own PD loop", cyan); const g = new THREE.Group(); t.position.set(0.05, 0.4, -0.05); g.add(t);
    g.add(overlay(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), t.position.clone()]), new THREE.LineBasicMaterial({ color: 0x8adcf7 }))));
    turns[bodyIdx("right_knee_link")].add(g); computeParts.push(g); }
  const bus = overlay(new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xffb454, opacity: 0.55 }))); scene.add(bus);
  const pulses = G.joints.filter(j => !/hand_/.test(j.name)).map(() => { const s = overlay(new THREE.Mesh(new THREE.SphereGeometry(0.009, 6, 5), new THREE.MeshBasicMaterial({ color: 0xffd9a3 }))); scene.add(s); return s; });
  const bodyJoints = G.joints.map((j, i) => i).filter(i => !/hand_/.test(G.joints[i].name));

  // dimension line: standing height of the model
  const dim = new THREE.Group(); scene.add(dim);
  {
    G.joints.forEach((j, i) => setAngle(i, G.stand && /knee|hip|ankle|waist/.test(j.name) ? 0 : 0)); root.updateMatrixWorld(true);
    const box = new THREE.Box3(); meshes.forEach(({ m }) => { m.geometry.computeBoundingBox(); box.union(m.geometry.boundingBox.clone().applyMatrix4(m.matrixWorld)); });
    const x = -0.02, y = 0.46, z0 = box.min.z, z1 = box.max.z, P = (a, b, c) => new THREE.Vector3(a, b, c);
    dim.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints([P(x, y, z0), P(x, y, z1), P(x, y - .05, z0), P(x, y + .05, z0), P(x, y - .05, z1), P(x, y + .05, z1)]), new THREE.LineBasicMaterial({ color: 0x9cbdd6 })));
    const t = sprite(((z1 - z0)).toFixed(2) + " m", "#9cbdd6"); t.position.set(x, y, (z0 + z1) / 2); dim.add(t);
    const grid = new THREE.GridHelper(2, 20, 0x2f6f94, 0x17436a); grid.rotation.x = Math.PI / 2; grid.position.z = z0 - 0.002; scene.add(grid);
    $("scale").textContent = "Floor grid: 10 cm squares. Isometric projection.";
  }

  /* --- state --- */
  const layers = { Shell: true, Joints: true, Sensors: false, Compute: false };
  let sel = G.joints.findIndex(j => j.name === "left_elbow_joint"), hover = -1, sweeping = false, k = 0, raf = 0, phase = 0;
  function applyLayers() {
    meshes.forEach(({ m, l }) => { m.visible = layers.Shell; l.visible = true; l.material = layers.Shell ? edge : faint; });
    jointGroup.forEach(g => g.visible = layers.Joints); bones.forEach(b => b.line.visible = layers.Joints);
    sensorParts.forEach(g => g.visible = layers.Sensors); computeParts.forEach(g => g.visible = layers.Compute);
    bus.visible = layers.Compute; pulses.forEach(p => p.visible = layers.Compute && !reduced);
    dim.visible = k < 0.05 && !layers.Sensors && !layers.Compute;
    for (const n in layers) $("ly" + n).setAttribute("aria-pressed", layers[n]);
    kick();
  }
  const faint = new THREE.LineBasicMaterial({ color: 0x4a9fc4, transparent: true, opacity: 0.16 });

  function paintSel() {
    rings.forEach((r, i) => { const on = i === sel || i === hover; r.material.color.set(on ? 0xffb454 : 0x8adcf7); r.scale.setScalar(on ? 1.5 : 1); });
    meshes.forEach(({ m }) => m.material = jointOfBody[m.userData.body] === sel ? matSel : m.userData.base);
  }
  function showAngle() {
    const j = G.joints[sel], s = $("angle"); s.min = j.range[0]; s.max = j.range[1]; s.value = angles[sel];
    $("angleOut").textContent = Math.round(deg(angles[sel])) + "°"; s.setAttribute("aria-valuetext", $("angleOut").textContent);
  }
  function select(i) {
    sel = i; const j = G.joints[i]; $("jsel").value = i;
    $("readout").innerHTML = `<h3>${esc(nice(j.name))}</h3><div>${what(j.name)}</div><dl>
      <dt>Part</dt><dd>${partNo(i)}</dd>
      <dt>Range</dt><dd>${Math.round(deg(j.range[0]))}° to ${Math.round(deg(j.range[1]))}°</dd>
      <dt>Torque limit</dt><dd>${+j.force[1].toFixed(2)} N·m</dd>
      <dt>Axis</dt><dd>${j.axis.map((v, a) => v ? ["x (roll)", "y (pitch)", "z (yaw)"][a] : "").join("")}</dd>
      <dt>Name in file</dt><dd style="font-size:15px;overflow-wrap:anywhere">${j.name}</dd></dl>`;
    showAngle(); paintSel(); kick();
  }

  /* --- camera and loop --- */
  function resize() {
    const w = viewer.clientWidth, h = viewer.clientHeight; if (!w || !h) return;
    renderer.setSize(w, h, false); kick();
  }
  function placeCam() {
    const w = viewer.clientWidth || 1, h = viewer.clientHeight || 1, asp = w / h;
    const need = 1.55 + k * 1.15;                        // metres that must fit vertically
    let halfH = need / 2; const minHalfW = (1.0 + k * 1.1) / 2; if (halfH * asp < minHalfW) halfH = minHalfW / asp;
    halfH /= view.zoom;
    cam.left = -halfH * asp; cam.right = halfH * asp; cam.top = halfH; cam.bottom = -halfH; cam.updateProjectionMatrix();
    target.z = 0.66 + (view.zoom > 1.01 && sel >= 0 ? 0 : 0);
    cam.position.set(Math.cos(view.el) * Math.cos(view.az), Math.cos(view.el) * Math.sin(view.az), Math.sin(view.el)).multiplyScalar(6).add(target);
    cam.lookAt(target);
    const px = 2 * halfH / h;                            // metres per pixel
    labels.forEach(s => s.scale.set(22 * px * s.userData.aspect, 22 * px, 1));
  }
  // nudge 3D labels apart on screen and keep them inside the viewer
  function spreadLabels() {
    const w = viewer.clientWidth, h = viewer.clientHeight, placed = [], v = new THREE.Vector3();
    const shown = o => { for (; o; o = o.parent) if (!o.visible) return false; return true; };
    scene.updateMatrixWorld(true);
    labels.filter(shown).forEach(s => {
      s.getWorldPosition(v).project(cam);
      const bw = 22 * s.userData.aspect, x = (v.x + 1) * w / 2, y = (1 - v.y) * h / 2;
      const left = Math.max(2, Math.min(w - bw - 2, x - bw / 2));
      const free = t => placed.every(r => left + bw < r.l || left > r.r || t + 22 < r.t || t > r.b);
      let top = y - 11;
      for (const d of [0, -24, 24, -48, 48, -72, 72]) if (free(y - 11 + d)) { top = y - 11 + d; break; }
      placed.push({ l: left, r: left + bw, t: top, b: top + 22 });
      s.center.set((x - left) / bw, 0.5 + (top - (y - 11)) / 22);
    });
  }
  let visible = true;
  function frame(t) {
    raf = 0;
    if (sweeping) { const j = G.joints[sel]; phase += 0.022; setAngle(sel, j.range[0] + (j.range[1] - j.range[0]) * (0.5 - 0.5 * Math.cos(phase))); showAngle(); }
    updateBones(); placeCam(); root.updateMatrixWorld(true);
    if (layers.Compute) {
      const from = chip.getWorldPosition(new THREE.Vector3()), pts = [];
      bodyJoints.forEach((ji, n) => {
        const to = jointGroup[ji].getWorldPosition(new THREE.Vector3()); pts.push(from, to);
        if (!reduced) pulses[n].position.lerpVectors(from, to, ((t || 0) / 1400 + n * 0.13) % 1);
      });
      bus.geometry.setFromPoints(pts);
    }
    spreadLabels(); renderer.render(scene, cam);
    if (visible && (sweeping || (layers.Compute && !reduced))) kick();
  }
  function kick() { if (!raf) raf = requestAnimationFrame(frame); }

  /* --- input --- */
  const ray = new THREE.Raycaster(), tip = $("tip");
  function pick(e) {
    const r = canvas.getBoundingClientRect(); const p = new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1);
    root.updateMatrixWorld(true); ray.setFromCamera(p, cam);
    if (layers.Joints) {                                  // nearest ring on screen wins, so small and hidden joints stay reachable
      let best = -1, bd = 18; const v = new THREE.Vector3();
      jointGroup.forEach((g, i) => { g.getWorldPosition(v).project(cam); const d = Math.hypot((v.x - p.x) * r.width / 2, (v.y - p.y) * r.height / 2); if (d < bd) { bd = d; best = i; } });
      if (best >= 0) return best;
    }
    const h = ray.intersectObjects(meshes.map(o => o.m).filter(m => m.visible), false)[0];
    if (!h) return -1; const j = jointOfBody[h.object.userData.body]; return j === undefined ? -1 : j;
  }
  let drag = null;
  canvas.addEventListener("pointerdown", e => { drag = { x: e.clientX, y: e.clientY, moved: 0 }; try { canvas.setPointerCapture(e.pointerId); } catch (_) { } });
  canvas.addEventListener("pointermove", e => {
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY; drag.moved += Math.abs(dx) + Math.abs(dy);
      view.az -= dx * 0.008; view.el = Math.max(-0.2, Math.min(1.45, view.el + dy * 0.006)); tip.style.display = "none"; kick(); return;
    }
    const i = pick(e); if (i !== hover) { hover = i; paintSel(); kick(); }
    if (i >= 0) { const r = viewer.getBoundingClientRect(); tip.textContent = nice(G.joints[i].name); tip.style.display = "block"; tip.style.left = Math.min(e.clientX - r.left + 14, r.width - tip.offsetWidth - 6) + "px"; tip.style.top = (e.clientY - r.top + 12) + "px"; }
    else tip.style.display = "none";
  });
  canvas.addEventListener("pointerup", e => { if (drag && drag.moved < 8) { const i = pick(e); if (i >= 0) select(i); } drag = null; });
  canvas.addEventListener("pointercancel", () => drag = null);
  canvas.addEventListener("pointerleave", () => { if (!drag) { hover = -1; tip.style.display = "none"; paintSel(); kick(); } });
  canvas.addEventListener("wheel", e => { if (!e.ctrlKey && !e.shiftKey) return; e.preventDefault(); view.zoom = Math.max(0.6, Math.min(4, view.zoom * Math.exp(-(e.deltaY || e.deltaX) * 0.003))); kick(); }, { passive: false });
  canvas.addEventListener("keydown", e => {
    const m = { ArrowLeft: () => view.az += 0.15, ArrowRight: () => view.az -= 0.15, ArrowUp: () => view.el = Math.min(1.45, view.el + 0.1), ArrowDown: () => view.el = Math.max(-0.2, view.el - 0.1), "+": () => view.zoom = Math.min(4, view.zoom * 1.2), "=": () => view.zoom = Math.min(4, view.zoom * 1.2), "-": () => view.zoom = Math.max(0.6, view.zoom / 1.2) }[e.key];
    if (m) { e.preventDefault(); m(); kick(); }
  });
  for (const n in layers) $("ly" + n).onclick = () => { layers[n] = !layers[n]; applyLayers(); };
  $("explode").oninput = e => { k = e.target.value / 100; explode(k); target.z = 0.66; applyLayers(); };
  $("jsel").onchange = e => select(+e.target.value);
  $("angle").oninput = e => { stopSweep(); setAngle(sel, +e.target.value); showAngle(); kick(); };
  function stopSweep() { sweeping = false; $("sweep").setAttribute("aria-pressed", false); }
  $("sweep").onclick = () => { sweeping = !sweeping; $("sweep").setAttribute("aria-pressed", sweeping); const j = G.joints[sel]; phase = Math.acos(Math.max(-1, Math.min(1, 1 - 2 * (angles[sel] - j.range[0]) / (j.range[1] - j.range[0])))); kick(); };
  const pose = src => { stopSweep(); G.joints.forEach((j, i) => setAngle(i, src ? src[j.name] : 0)); showAngle(); kick(); };
  $("pStand").onclick = () => pose(G.stand); $("pZero").onclick = () => pose(null);
  $("vReset").onclick = () => { Object.assign(view, HOME); kick(); };
  $("zIn").onclick = () => { view.zoom = Math.min(4, view.zoom * 1.25); kick(); };
  $("zOut").onclick = () => { view.zoom = Math.max(0.6, view.zoom / 1.25); kick(); };
  $("groups").addEventListener("click", e => { const b = e.target.closest("button[data-j]"); if (!b) return; if (!layers.Joints) { layers.Joints = true; applyLayers(); } select(+b.dataset.j); $("viewer").scrollIntoView({ block: "center" }); });
  new ResizeObserver(resize).observe(viewer);
  new IntersectionObserver(es => { visible = es[0].isIntersecting; if (visible) kick(); }).observe(viewer);

  pose(G.stand); applyLayers(); select(sel); resize();
})();

/* ---------------- PD bench ---------------- */
(function () {
  const svg = $("pdsvg"), NS = "http://www.w3.org/2000/svg";
  // gains: SONIC's (teach/sonic.py KP, KD; arms x2.5 kp, x sqrt(2.5) kd). limit: XML. load: illustrative
  const M = { knee: { kp: 99.1, kd: 6.3, lim: 139, load: 14, I: 0.35 }, shoulder: { kp: 35.6, kd: 1.43, lim: 25, load: 6, I: 0.09 }, wrist: { kp: 42, kd: 1.69, lim: 5, load: 1.2, I: 0.03 } };
  let cur = "knee", q = 0, dq = 0, hist = [], raf = 0, last = 0, tau = 0, dragging = false;
  const C = [150, 130], L = 105;
  const el = (n, a, parent) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); (parent || svg).appendChild(e); return e; };
  const pt = (a, r) => [C[0] + Math.sin(a) * r, C[1] + Math.cos(a) * r];      // angle 0 = hanging down
  el("path", { d: `M ${pt(-1.5708, L + 14)} A ${L + 14} ${L + 14} 0 0 0 ${pt(1.5708, L + 14)}`, fill: "none", stroke: "#4a9fc4", "stroke-dasharray": "3 5" });
  el("line", { x1: C[0], y1: C[1], x2: C[0], y2: C[1] + L + 24, stroke: "#4a9fc4", "stroke-dasharray": "8 4 2 4" });
  el("rect", { x: C[0] - 34, y: C[1] - 50, width: 68, height: 40, fill: "#0d2444", stroke: "#4a9fc4" });
  const tArm = el("line", { stroke: "#ffb454", "stroke-width": 3, "stroke-dasharray": "7 6" }), arm = el("line", { stroke: "#1f9fd0", "stroke-width": 16, "stroke-linecap": "round" });
  el("circle", { cx: C[0], cy: C[1], r: 16, fill: "#061428", stroke: "#8adcf7", "stroke-width": 3 });
  const mass = el("circle", { r: 13, fill: "#8adcf7" }), handle = el("circle", { r: 15, fill: "#ffb454", stroke: "#061428", "stroke-width": 3, style: "cursor:grab" });
  const errT = el("text", { x: 292, y: 40, "font-size": 17 }), tqT = el("text", { x: 292, y: 100, "font-size": 17 });
  el("text", { x: 292, y: 20, "font-size": 15, style: "fill:#9cbdd6" }).textContent = "error q* − q";
  el("text", { x: 292, y: 80, "font-size": 15, style: "fill:#9cbdd6" }).textContent = "torque τ";
  el("rect", { x: 292, y: 112, width: 110, height: 14, fill: "none", stroke: "#4a9fc4" }); el("line", { x1: 347, y1: 108, x2: 347, y2: 130, stroke: "#9cbdd6" });
  const tqB = el("rect", { y: 113, height: 12, fill: "#1f9fd0" }), limT = el("text", { x: 292, y: 148, "font-size": 15, style: "fill:#9cbdd6" });
  el("text", { x: 20, y: 282, "font-size": 15, style: "fill:#9cbdd6" }).textContent = "angle over time (dashed: target)";
  el("rect", { x: 20, y: 290, width: 380, height: 80, fill: "#061428", stroke: "#4a9fc4" });
  const tline = el("line", { x1: 20, x2: 400, stroke: "#ffb454", "stroke-dasharray": "5 5" }), trace = el("polyline", { fill: "none", stroke: "#1f9fd0", "stroke-width": 2 });
  const yOf = a => 330 - a / 2 * 40;
  const val = () => ({ kp: +$("kp").value, kd: +$("kd").value, ff: +$("tff").value, qt: +$("qt").value * Math.PI / 180 });
  function step(h) {
    const v = val(), m = M[cur];
    tau = Math.max(-m.lim, Math.min(m.lim, v.kp * (v.qt - q) - v.kd * dq + v.ff));
    dq += (tau - m.load * Math.sin(q) - 0.02 * dq) / m.I * h; q += dq * h;
    if (q > 2.6) { q = 2.6; dq = 0; } if (q < -2.6) { q = -2.6; dq = 0; }
  }
  function draw() {
    const v = val(), m = M[cur], a = pt(q, L), t = pt(v.qt, L), h = pt(v.qt, L + 14);
    arm.setAttribute("x1", C[0]); arm.setAttribute("y1", C[1]); arm.setAttribute("x2", a[0]); arm.setAttribute("y2", a[1]);
    tArm.setAttribute("x1", C[0]); tArm.setAttribute("y1", C[1]); tArm.setAttribute("x2", t[0]); tArm.setAttribute("y2", t[1]);
    mass.setAttribute("cx", a[0]); mass.setAttribute("cy", a[1]); handle.setAttribute("cx", h[0]); handle.setAttribute("cy", h[1]);
    errT.textContent = deg(v.qt - q).toFixed(1) + "°"; tqT.textContent = tau.toFixed(1) + " N·m";
    const clip = Math.abs(tau) >= m.lim - 1e-6, w = Math.abs(tau) / m.lim * 55;
    tqB.setAttribute("x", tau >= 0 ? 347 : 347 - w); tqB.setAttribute("width", w); tqB.setAttribute("fill", clip ? "#f08a74" : "#1f9fd0");
    limT.textContent = clip ? "at the limit ±" + m.lim : "limit ±" + m.lim + " N·m";
    tline.setAttribute("y1", yOf(v.qt)); tline.setAttribute("y2", yOf(v.qt));
    trace.setAttribute("points", hist.map((a, i) => `${20 + i * 380 / 299},${Math.max(291, Math.min(369, yOf(a)))}`).join(" "));
    $("kpo").textContent = v.kp.toFixed(1); $("kdo").textContent = v.kd.toFixed(2); $("tffo").textContent = v.ff; $("qto").textContent = Math.round(deg(v.qt)) + "°";
    $("pdread").textContent = `τ = ${v.kp.toFixed(1)}×(${deg(v.qt).toFixed(0)}° − ${deg(q).toFixed(0)}°) − ${v.kd.toFixed(2)}×${(Math.abs(dq) < 0.005 ? 0 : dq).toFixed(2)} + ${v.ff} → ${tau.toFixed(1)} N·m` + (clip ? " (clipped)" : "");
  }
  let still = 0, t0 = 0;
  function run(now) {
    raf = 0; const h = 0.001, n = 16; for (let i = 0; i < n; i++) step(h);
    hist.push(q); if (hist.length > 300) hist.shift(); draw();
    still = Math.abs(dq) < 0.01 ? still + 1 : 0;
    if (still < 90) raf = requestAnimationFrame(run);
  }
  function go() {
    still = 0;
    if (reduced) { hist = []; for (let i = 0; i < 300; i++) { for (let k = 0; k < 16; k++) step(0.001); hist.push(q); } draw(); return; }
    if (!raf) raf = requestAnimationFrame(run);
  }
  function preset(name) {
    cur = name; const m = M[name]; $("kp").value = m.kp; $("kd").value = m.kd;
    $("kd").value = m.kd; $("tff").value = 0;
    document.querySelectorAll("[data-m]").forEach(b => b.setAttribute("aria-pressed", b.dataset.m === name)); q = 0; dq = 0; hist = []; go();
  }
  document.querySelectorAll("[data-m]").forEach(b => b.onclick = () => preset(b.dataset.m));
  ["kp", "kd", "tff", "qt"].forEach(id => $(id).addEventListener("input", go));
  const aim = e => {
    const r = svg.getBoundingClientRect(), s = Math.min(r.width / 420, r.height / 380), ox = r.left + (r.width - 420 * s) / 2, oy = r.top + (r.height - 380 * s) / 2;
    const x = (e.clientX - ox) / s - C[0], y = (e.clientY - oy) / s - C[1]; $("qt").value = Math.round(Math.max(-90, Math.min(90, deg(Math.atan2(x, y))))); go();
  };
  handle.addEventListener("pointerdown", e => { dragging = true; try { svg.setPointerCapture(e.pointerId); } catch (_) { } e.preventDefault(); });
  svg.addEventListener("pointermove", e => { if (dragging) aim(e); });
  svg.addEventListener("pointerup", () => dragging = false); svg.addEventListener("pointercancel", () => dragging = false);
  let started = false;
  new IntersectionObserver(es => { if (es[0].isIntersecting && !started) { started = true; go(); } }).observe(svg);
  preset("knee"); draw();
})();

/* ---------------- layer stack ---------------- */
(function () {
  const L = [
    ["Task and code", "RAX agent and its program; inverse kinematics to place a hand", "when asked", "goal → where hands and body should go", '<path d="M52 24l-12 7 12 7M98 24l12 7-12 7M82 20L68 42"/>'],
    ["Motion reference", "The video pipeline, or the agent's joint targets", "50 Hz", "10 future frames: 29 angles, speeds, body orientation", '<path d="M38 32q10-18 20 0t20 0t20 0t14-4"/>'],
    ["GEAR-SONIC, frozen", "Encoder 1247 → 64-number token. Decoder 994 → 29 joint actions", "50 Hz", "29 target angles + stiffness kp, damping kd", '<path d="M50 22h50v22H50zM62 22v-7M75 22v-7M88 22v-7M62 44v7M75 44v7M88 44v7"/>'],
    ["PD on each motor", "Turns each target into torque", "1 kHz in our simulator", "torque, clipped to the motor's limit", '<circle cx="75" cy="33" r="16"/><circle cx="75" cy="33" r="5"/><path d="M75 17v-7M91 33h9"/>'],
    ["Body", "34 kg robot, gravity, floor, pushes (MuJoCo)", "1 kHz in our simulator", "motion", '<circle cx="75" cy="14" r="5"/><path d="M75 19v18M75 24l-14 9M75 24l14 9M75 37l-10 18M75 37l10 18"/>'],
    ["Sensors", "Encoders and pelvis IMU, with noise and 10 ms delay added", "200 Hz", "noisy, late: rotation, acceleration, angles, contact flags", '<path d="M40 33h12l5-15 9 30 8-22 6 12 5-5h25"/>'],
    ["State estimator", "Contact-aided invariant EKF: which way is down, how fast", "200 Hz", "estimated state, still 10 ms old", '<path d="M45 46q30-40 60 0M45 46h60"/><circle cx="75" cy="26" r="4"/>'],
    ["Delay predictor", "Simulates a nominal copy forward by the delay, replaying our own commands", "50 Hz", "", '<path d="M44 33h50M84 22l14 11-14 11M106 20v26"/>']
  ];
  const slab = icon => `<svg class="iso" viewBox="0 0 150 92" aria-hidden="true"><polygon class="l" points="4,38 75,66 75,88 4,60"/><polygon class="r" points="146,38 75,66 75,88 146,60"/><polygon class="top" points="75,4 146,38 75,66 4,38"/><g fill="none" stroke="#e2f1fc" stroke-width="1.6" transform="translate(75 35) scale(.82) translate(-75 -33)">${icon}</g></svg>`;
  $("stack").innerHTML = L.map((l, i) => `<div class="layer">${slab(l[4])}<div><h4>${l[0]}</h4><p>${l[1]}</p></div><div class="rate">${l[2]}</div></div>` +
    (i < L.length - 1 ? `<div class="link"><div class="wire"><i style="animation-delay:${(i * 0.2).toFixed(1)}s"></i></div><span>${l[3]}</span></div>` : "")).join("");
  if (!reduced) {
    const els = [...document.querySelectorAll("#stack .layer")]; let i = 0, on = false;
    new IntersectionObserver(es => on = es[0].isIntersecting).observe($("stack"));
    setInterval(() => { if (!on) return; els.forEach((e, j) => e.classList.toggle("on", j === i)); i = i === els.length - 1 ? 2 : i + 1; }, 900);   // the control loop returns to SONIC
  }
})();

/* ---------------- charts ---------------- */
(function () {
  const COL = ["var(--s0)", "var(--s1)"];
  window.CHARTS.forEach(c => {
    const host = $("ch-" + c.id); if (!host) return;
    const col = c.single ? [COL[1]] : COL, val = v => Array.isArray(v) ? v[0] / v[1] : v / c.max, lab = v => Array.isArray(v) ? v[0] + "/" + v[1] : (c.unit === "°" ? v.toFixed(1) + "°" : v + c.unit);
    const full = c.pct ? 1 : 1;
    host.className = "chart";
    host.innerHTML = `<h3>${c.title}</h3><div class="sub">${c.sub}</div>` +
      (c.series.length > 1 ? `<div class="legend">${c.series.map((s, i) => `<span><i style="background:${col[i]}"></i>${s}</span>`).join("")}</div>` : "") +
      c.rows.map(([name, vals]) => `<div class="row"><div class="rl">${name}</div>${vals.map((v, i) =>
        `<div class="bar" title="${name}, ${c.series[i]}: ${lab(v)}"><div class="track">${val(v) > 0 ? `<div class="fill" style="width:${(val(v) / full * 100).toFixed(1)}%;background:${col[i]}"></div>` : ""}</div><div class="v">${lab(v)}</div></div>`).join("")}</div>`).join("") +
      `<details><summary>Table and source</summary><div class="scroll"><table><tr><th></th>${c.series.map(s => `<th>${s}</th>`).join("")}</tr>${c.rows.map(([n, v]) => `<tr><td>${n}</td>${v.map(x => `<td class="num">${lab(x)}</td>`).join("")}</tr>`).join("")}</table></div><p class="gk">${c.src}</p></details>`;
  });
})();

/* ---------------- results still running (window.RESULTS; null = test running) ---------------- */
(function () {
  const R = window.RESULTS || {}, b = R.ball, running = '<span class="reactor" aria-hidden="true"></span>';
  const has = v => v !== undefined && v !== null && v !== "";
  const scored = b && has(b.score), score = scored ? `${b.score} of ${b.outOf || 20}` : "";
  $("ballState").innerHTML = `<div class="state ${scored ? "" : "running"}">${running}${scored ? "Judged" : "Test running"}</div>` +
    `<p style="margin-top:10px">The agent has finished its controller. ${scored ? "" : "A judge is now trying it on 20 layouts it has never seen."} Score: <b class="num">${scored ? score : "test running"}</b></p>` +
    `<p class="gk">While developing, its rehearsals succeeded 26 of 30, across changing versions of the program. That is not the score.</p>` +
    (b && b.video ? `<video controls preload="metadata" src="${esc(b.video)}"></video><p class="gk">${esc(b.video)}</p>` : `<p class="gk">Video: ${scored ? "none recorded" : "after the test"}</p>`) +
    (b && b.note ? `<p>${esc(b.note)}</p>` : "");
  $("tlBall").innerHTML = scored ? `<b>Ball pick-up</b> with agent-written code: ${score} unseen layouts.` : `<b>Running now:</b> the judge on the agent's ball pick-up program. No score yet.`;
  $("evBall").textContent = scored ? `The ball task is the first with both. Score: ${score}, in simulation only.` : "The ball task is the first with both. The agent finished its program; the judged score is not in yet.";
  $("nxBall").innerHTML = scored ? `<b>Read the ball runs</b> (${score}) and add late sensors and pushes to that task.` : `<b>Finish judging the ball task</b> and record its score.`;
  const v = $("ballState").querySelector("video"); if (v) v.addEventListener("error", () => v.nextElementSibling.textContent = "Video file not found: " + b.video);

  const card = (title, val, note) => `<div class="res">${title}<b>${has(val) ? esc(val) : running + " test running"}</b>${note ? `<small>${note}</small>` : ""}</div>`;
  const f = R.futures || {}, m = R.memory || {};
  $("futres").innerHTML = card("Sandbox speed against real time", f.speed, "The aim is 10 to 100 times. That is a target, not a measurement.") +
    card("Success acting at once", f.without) + card("Success after trying 10 futures", f.withTen) + (f.note ? `<p>${esc(f.note)}</p>` : "");
  // a sheet with a filled result is no longer "being tested"
  const measured = id => document.querySelectorAll(`#${id} .idea .badge, .loop [data-r="${id}"]`).forEach(e => { e.className = "badge m"; e.textContent = "● MEASURED"; });
  if (has(f.withTen)) measured("futures");
  if (has(m.withMemory)) { measured("memory"); document.querySelectorAll('.loop [data-r="memory"] + span').forEach(e => e.textContent = "memory measured on its own, not yet joined to the 10-futures step"); }
  if (has(f.withTen) && has(m.withMemory)) $("nxTests").innerHTML = "<b>Wire the loop end to end</b> and test it as one piece.";
  $("memres").innerHTML = card("On the G1 sandbox, without memory", m.without) + card("On the G1 sandbox, with ICARUS", m.withMemory) + (m.note ? `<p>${esc(m.note)}</p>` : "");
})();

(function () {
  const all = [...document.querySelectorAll("section.sheet")];
  all.forEach((e, i) => e.querySelector(".sheetno").textContent = `sheet ${i + 1} of ${all.length}`);
})();

/* ---------------- ten futures (scripted illustration) ---------------- */
(function () {
  const view = $("futview"), canvas = $("fc"); let renderer;
  try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); }
  catch (e) { view.innerHTML = "<p style='padding:20px'>3D graphics could not start. The idea: ten copies each try a different reach, and only the best one is carried out.</p>"; return; }
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  const scene = new THREE.Scene(), cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 40); cam.up.set(0, 0, 1);
  const az = -0.5, el = 0.2, dir = new THREE.Vector3(Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el));
  const right = new THREE.Vector3(-Math.sin(az), Math.cos(az), 0), MID = new THREE.Vector3(0, 0, 0.66);
  scene.add(new THREE.HemisphereLight(0x9fdcff, 0x04101f, 1));
  const Qa = a => new THREE.Quaternion(a[1], a[2], a[3], a[0]);
  const byName = {}; G.joints.forEach(j => byName[j.name] = j);
  function tree() {
    const root = new THREE.Group(), nodes = [], turns = [];
    G.bodies.forEach(b => {
      const n = new THREE.Group(), t = new THREE.Group(); n.position.fromArray(b.pos); n.quaternion.copy(Qa(b.quat)); n.add(t);
      if (b.parent < 0) { n.position.set(0, 0, G.rootZ); root.add(n); } else turns[b.parent].add(n);
      nodes.push(n); turns.push(t);
    });
    function pose(a) {
      G.joints.forEach(j => {
        const t = turns[j.body], v = a[j.name] || 0, p = new THREE.Vector3().fromArray(j.pos);
        t.quaternion.setFromAxisAngle(new THREE.Vector3().fromArray(j.axis), v); t.position.copy(p).sub(p.clone().applyQuaternion(t.quaternion));
      });
    }
    return { root, nodes, turns, pose };
  }
  const unit = new THREE.CylinderGeometry(1, 1, 1, 6), ball = new THREE.SphereGeometry(1, 16, 12), Y = new THREE.Vector3(0, 1, 0);
  function ghost() {
    const r = tree(), mat = new THREE.MeshBasicMaterial({ color: 0x6fc7ee, transparent: true, opacity: 0.42, depthWrite: false });
    G.bodies.forEach((b, i) => {
      if (b.parent < 0) return;
      const v = new THREE.Vector3().fromArray(b.pos), len = v.length(), hand = /hand_/.test(b.name);
      if (len > 0.005) { const c = new THREE.Mesh(unit, mat); c.position.copy(v).multiplyScalar(0.5); c.quaternion.setFromUnitVectors(Y, v.clone().normalize()); const w = hand ? 0.008 : 0.024; c.scale.set(w, len, w); r.turns[b.parent].add(c); }
      if (!hand) { const d = new THREE.Mesh(ball, mat); d.scale.setScalar(0.03); r.turns[i].add(d); }
    });
    const head = new THREE.Mesh(ball, mat); head.scale.setScalar(0.085); head.position.set(0.01, 0, 0.42); r.turns[G.bodies.findIndex(b => b.name === "torso_link")].add(head);
    r.mat = mat; return r;
  }
  function solid() {
    const r = tree(), geo = {};
    const mats = [new THREE.MeshLambertMaterial({ color: 0x7cc8ee, flatShading: true }), new THREE.MeshLambertMaterial({ color: 0x3c86b8, flatShading: true })];
    const b64 = s => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u.buffer; };
    G.geoms.forEach(g => {
      if (!geo[g.mesh]) {
        const m = G.meshes[g.mesh], q = new Uint16Array(b64(m.v)), pos = new Float32Array(q.length);
        for (let i = 0; i < q.length; i++) pos[i] = m.lo[i % 3] + q[i] / 65535 * m.span[i % 3];
        const x = new THREE.BufferGeometry(); x.setAttribute("position", new THREE.BufferAttribute(pos, 3)); x.setIndex(new THREE.BufferAttribute(new Uint16Array(b64(m.f)), 1)); x.computeVertexNormals(); geo[g.mesh] = x;
      }
      const m = new THREE.Mesh(geo[g.mesh], mats[g.dark ? 1 : 0]); m.position.fromArray(g.pos); m.quaternion.copy(Qa(g.quat)); r.turns[g.body].add(m);
    });
    return r;
  }
  // ten candidate reaches: changes to shoulder pitch, shoulder roll, elbow; number 7 is the one that meets the ball
  const WIN = 6, aim = [-0.85, -0.18, 0.55];
  const off = [[0.55, -0.1, 0.3], [-0.45, -0.45, 0], [0.3, 0.25, -0.6], [0, -0.7, 0.5], [0.75, 0, -0.2], [-0.5, 0.2, -0.5], [0, 0, 0], [0.25, -0.35, 0.7], [-0.3, -0.6, -0.4], [0.45, 0.2, 0.5]];
  const goal = off.map(o => [aim[0] + o[0], aim[1] + o[1], aim[2] + o[2]]);
  const stand = G.stand, lerp = (a, b, t) => a + (b - a) * t;
  function reach(k, t) {
    const a = Object.assign({}, stand), g = goal[k];
    ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_joint"].forEach((n, i) => a[n] = lerp(stand[n] || 0, g[i], t));
    return a;
  }
  const tipBody = G.bodies.findIndex(b => b.name === "right_wrist_yaw_link");
  function tip(r) { r.root.updateMatrixWorld(true); return r.turns[tipBody].localToWorld(new THREE.Vector3(0.14, 0, 0)); }
  const probe = tree(); probe.pose(reach(WIN, 1)); const target = tip(probe);
  const orange = new THREE.MeshBasicMaterial({ color: 0xffb454 });
  const mkBall = () => { const m = new THREE.Mesh(ball, orange); m.scale.setScalar(0.045); scene.add(m); return m; };
  const ghosts = off.map(() => { const g = ghost(); scene.add(g.root); g.ball = mkBall(); return g; });
  const real = solid(); scene.add(real.root); const realBall = mkBall(); realBall.position.copy(target);
  const miss = off.map((_, k) => { probe.pose(reach(k, 1)); return tip(probe).distanceTo(target); });
  const labels = off.map(() => { const s = document.createElement("span"); $("futlabels").appendChild(s); return s; });

  const STEPS = [
    [1.6, "1. The present moment. The real robot stands, the ball is in front of it."],
    [1.6, "2. Copy the moment into the sandbox, ten times."],
    [2.6, "3. Each copy tries a different reach, faster than the real robot could."],
    [2.6, "4. Score them. Nine miss; number 7 reaches the ball."],
    [3.4, "5. Only the winner is carried out. It becomes the real movement."]];
  const ease = t => t < 0 ? 0 : t > 1 ? 1 : t * t * (3 - 2 * t);
  let step = 0, t = 0, playing = !reduced, seen = false, raf = 0, last = 0, cols = 5, cell = [];
  function layout() {
    const w = view.clientWidth || 1, h = view.clientHeight || 1; cols = w / h < 1.1 ? 2 : 5;
    const rows = 10 / cols, dx = cols === 2 ? 1.4 : 0.85, dz = cols === 2 ? 1.5 : 1.75;
    cell = off.map((_, k) => right.clone().multiplyScalar((k % cols - (cols - 1) / 2) * dx).add(new THREE.Vector3(0, 0, ((rows - 1) / 2 - Math.floor(k / cols)) * dz)));
    let halfH = (rows * dz + 0.15) / 2, halfW = (cols * dx + 0.2) / 2;
    if (halfW / halfH < w / h) halfW = halfH * w / h; else halfH = halfW * h / w;
    cam.left = -halfW; cam.right = halfW; cam.top = halfH; cam.bottom = -halfH; cam.updateProjectionMatrix();
    cam.position.copy(MID).addScaledVector(dir, 10); cam.lookAt(MID); renderer.setSize(w, h, false);
  }
  function draw() {
    const u = ease(t / STEPS[step][0]), spread = step === 0 ? 0 : step === 1 ? u : 1, back = step === 4 ? ease(t / 1.2) : 0;
    const act = step < 2 ? 0 : step === 2 ? u : 1, w = view.clientWidth, h = view.clientHeight, small = 1;
    const solidOn = step === 0 || (step === 4 && back >= 1);
    real.root.visible = realBall.visible = solidOn;
    // one robot alone is shown close up; the camera pulls back for the ten copies
    cam.zoom = step === 0 ? 2.2 : step === 1 ? lerp(2.2, 1, u) : step === 4 ? lerp(1, 2.2, ease((t - 0.6) / 0.9)) : 1; cam.updateProjectionMatrix();
    real.pose(step === 4 ? reach(WIN, ease((t - 1.3) / 1.4)) : stand);
    ghosts.forEach((g, k) => {
      const shown = step > 0 && !(step === 4 && (back >= 1 || (k !== WIN && back > 0.35)));
      const at = cell[k].clone().multiplyScalar(spread * (k === WIN && step === 4 ? 1 - back : 1));
      g.root.visible = g.ball.visible = shown; g.root.position.copy(at); g.ball.position.copy(target).add(at);
      g.pose(reach(k, step === 4 && k === WIN ? 1 - back : act));
      const win = k === WIN && step >= 3;
      g.mat.color.set(win ? 0x7fd6a5 : 0x6fc7ee); g.mat.opacity = step === 3 ? (win ? 0.95 : 0.2) : step === 4 ? (win ? 0.9 : 0.15) : 0.42;
      const l = labels[k], p = at.clone().add(new THREE.Vector3(0, 0, 1.42)).project(cam);
      l.hidden = !(step >= 1 && step <= 3 && spread > 0.9);
      l.style.left = (p.x + 1) / 2 * w + "px"; l.style.top = Math.max(2, (1 - p.y) / 2 * h - 8 * small) + "px";
      l.className = step === 3 ? (k === WIN ? "win" : "no") : "";
      l.textContent = step === 3 ? `${k + 1} ${k === WIN ? "✓ hit" : "✕ " + Math.round(miss[k] * 100) + " cm"}` : String(k + 1);
    });
    $("futcap").textContent !== STEPS[step][1] && ($("futcap").textContent = STEPS[step][1]);
    renderer.render(scene, cam);
  }
  function frame(now) {
    raf = 0; if (!playing || !seen) return;
    t += Math.min(0.05, last ? (now - last) / 1000 : 0); last = now;
    if (t >= STEPS[step][0]) { t = 0; step = (step + 1) % STEPS.length; }
    draw(); raf = requestAnimationFrame(frame);
  }
  function run() { $("futplay").textContent = playing ? "Pause" : "Play"; last = 0; if (playing && seen && !raf) raf = requestAnimationFrame(frame); }
  $("futplay").onclick = () => { playing = !playing; run(); };
  $("futstep").onclick = () => { playing = false; step = (step + 1) % STEPS.length; t = STEPS[step][0]; run(); draw(); };
  if (reduced) { step = 3; t = STEPS[3][0]; }
  new ResizeObserver(() => { layout(); draw(); }).observe(view);
  new IntersectionObserver(es => { seen = es[0].isIntersecting; if (seen) { draw(); run(); } }).observe(view);
  layout(); draw(); run();
})();

/* ---------------- sheet nav highlight ---------------- */
(function () {
  const links = [...document.querySelectorAll("nav a")];
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) links.forEach(a => {
    const on = a.getAttribute("href") === "#" + e.target.id; a.classList.toggle("on", on);
    if (on) { const bar = a.closest("ol"), r = a.getBoundingClientRect(), b = bar.getBoundingClientRect(); bar.scrollLeft += r.left + r.width / 2 - (b.left + b.width / 2); }  // keep the current sheet visible in the bar
  }); }), { rootMargin: "-30% 0px -65% 0px" });
  document.querySelectorAll("section.sheet").forEach(s => io.observe(s));
})();
