/* Lab OS 3D bench. All instruments, data and replays are simulated. No real hardware was used.
   Loaded on demand from demos.js, only when the scene scrolls near the viewport and WebGL exists.
   Illustrative scene of the four moves (read, check, act, verify); it draws no data and shows no recorded episode. */
import {
  WebGLRenderer, Scene, PerspectiveCamera, Group, Mesh, LineSegments, IcosahedronGeometry, BoxGeometry,
  EdgesGeometry, SphereGeometry, TubeGeometry, CatmullRomCurve3, Vector3, MeshBasicMaterial, LineBasicMaterial,
  BufferGeometry, Float32BufferAttribute, Color, MathUtils,
} from 'three';

const STEPS = [
  ['Read', 'Take in the state of a simulated instrument: channels, limits and queue.'],
  ['Check', 'Compare the plan with the written limits before anything moves.'],
  ['Act', 'Make one tool call against the simulated instrument.'],
  ['Verify', 'Read the result back and confirm it matches the plan.'],
];
const LEN = [2, 1.6, 2.2, 3.2];       // seconds per move
const TOTAL = LEN.reduce((a, b) => a + b, 0);

function css(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#888';
}

function lineGrid(w, h, nx, ny) {
  const p = [];
  for (let i = 0; i <= nx; i++) { const x = -w / 2 + (w * i) / nx; p.push(x, -h / 2, 0, x, h / 2, 0); }
  for (let j = 0; j <= ny; j++) { const y = -h / 2 + (h * j) / ny; p.push(-w / 2, y, 0, w / 2, y, 0); }
  const g = new BufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute(p, 3));
  return g;
}

function ease(t) { return t < 0 ? 0 : t > 1 ? 1 : 1 - Math.pow(1 - t, 3); }

export function mount(host, opts) {
  const RM = !!(opts && opts.reduced);
  let renderer;
  try {
    renderer = new WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'low-power' });
  } catch (e) {
    return false;
  }
  const canvas = renderer.domElement;
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', 'Interactive 3D bench: a model block, a call and readback wire, and a simulated instrument with a written-limits slab and a plotted trace. Illustrative.');
  canvas.tabIndex = 0;
  host.textContent = '';
  host.classList.add('scene-live');
  host.appendChild(canvas);

  const scene = new Scene();
  const camera = new PerspectiveCamera(34, 16 / 9, 0.1, 60);
  const rig = new Group();
  scene.add(rig);

  const col = { ink: new Color(), ink3: new Color(), sig: new Color(), line: new Color() };
  const mk = (cls, props) => new cls(props);

  // model block
  const model = new Group();
  model.position.set(-3.3, 0, 0);
  const coreGeo = new IcosahedronGeometry(0.95, 1);
  const modelEdges = new LineSegments(new EdgesGeometry(coreGeo), mk(LineBasicMaterial, { transparent: true, opacity: 0.95 }));
  const modelCore = new Mesh(new SphereGeometry(0.34, 24, 16), mk(MeshBasicMaterial, { transparent: true, opacity: 0.9 }));
  model.add(modelEdges, modelCore);
  rig.add(model);

  // instrument shell
  const inst = new Group();
  inst.position.set(2.3, 0, 0);
  const shellGeo = new BoxGeometry(4.5, 2.8, 1.3);
  const shell = new LineSegments(new EdgesGeometry(shellGeo), mk(LineBasicMaterial, { transparent: true, opacity: 0.9 }));
  const panel = new Mesh(new BoxGeometry(4.3, 2.6, 0.01), mk(MeshBasicMaterial, { transparent: true, opacity: 0.55 }));
  panel.position.z = 0.655;
  const grid = new LineSegments(lineGrid(4.1, 2.3, 8, 4), mk(LineBasicMaterial, { transparent: true, opacity: 0.35 }));
  grid.position.z = 0.67;
  const slab = new Mesh(new BoxGeometry(4.1, 1.35, 0.02), mk(MeshBasicMaterial, { transparent: true, opacity: 0.1 }));
  slab.position.set(0, 0.05, 0.69);
  const slabEdges = new LineSegments(new EdgesGeometry(slab.geometry), mk(LineBasicMaterial, { transparent: true, opacity: 0.7 }));
  slabEdges.position.copy(slab.position);
  inst.add(shell, panel, grid, slab, slabEdges);

  // trace
  const pts = [[-1.8, -0.1], [-1.4, 0.3], [-0.95, 0.25], [-0.5, -0.35], [0, -0.3], [0.5, 0.3], [1.0, 0.1], [1.5, 0.38], [1.85, 0.3]]
    .map(([x, y]) => new Vector3(x, y, 0.72));
  const curve = new CatmullRomCurve3(pts, false, 'catmullrom', 0.4);
  const SEG = 180, RAD = 6;
  const traceGeo = new TubeGeometry(curve, SEG, 0.028, RAD, false);
  const traceEnd = new Vector3();
  const traceIdx = traceGeo.index.count;
  const trace = new Mesh(traceGeo, mk(MeshBasicMaterial, { transparent: true }));
  const marker = new Mesh(new SphereGeometry(0.075, 16, 12), mk(MeshBasicMaterial, {}));
  const ring = new Mesh(new SphereGeometry(0.075, 16, 12), mk(MeshBasicMaterial, { transparent: true, opacity: 0 }));
  inst.add(trace, marker, ring);
  rig.add(inst);

  // wires and packets
  const wireCall = [new Vector3(-2.35, 0.4, 0), new Vector3(0.05, 0.4, 0)];
  const wireBack = [new Vector3(0.05, -0.4, 0), new Vector3(-2.35, -0.4, 0)];
  const wireGeo = (a) => new BufferGeometry().setFromPoints(a);
  const wires = [new LineSegments(wireGeo(wireCall), mk(LineBasicMaterial, { transparent: true, opacity: 0.5 })),
    new LineSegments(wireGeo(wireBack), mk(LineBasicMaterial, { transparent: true, opacity: 0.5 }))];
  rig.add(...wires);
  const pkCall = new Mesh(new SphereGeometry(0.1, 16, 12), mk(MeshBasicMaterial, { transparent: true, opacity: 0 }));
  const pkBack = new Mesh(new SphereGeometry(0.1, 16, 12), mk(MeshBasicMaterial, { transparent: true, opacity: 0 }));
  rig.add(pkCall, pkBack);

  const sigMats = [modelCore.material, marker.material, ring.material, pkCall.material, pkBack.material, trace.material];

  function theme() {
    col.ink.set(css('--ink'));
    col.ink3.set(css('--ink-3'));
    col.sig.set(css('--sig'));
    col.line.set(css('--line-2'));
    modelEdges.material.color.copy(col.ink);
    shell.material.color.copy(col.ink3);
    panel.material.color.set(css('--bg'));
    grid.material.color.copy(col.line);
    slab.material.color.copy(col.sig);
    slabEdges.material.color.copy(col.ink3);
    wires.forEach((w) => w.material.color.copy(col.ink3));
    sigMats.forEach((m) => m.color.copy(col.sig));
    trace.material.color.copy(col.ink);
  }
  theme();
  const themeObs = new MutationObserver(() => { theme(); draw(); });
  themeObs.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

  // caption and controls
  const cap = document.createElement('p');
  cap.className = 'scene-cap';
  cap.setAttribute('aria-live', 'off');
  const bar = document.createElement('div');
  bar.className = 'scene-bar';
  const play = document.createElement('button');
  play.type = 'button';
  play.className = 'scene-play';
  play.hidden = RM;
  bar.append(play);
  const chips = STEPS.map((s, k) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'scene-chip';
    b.textContent = s[0];
    b.addEventListener('click', () => {
      auto = false; stop(); clock = starts[k] + LEN[k] / 2; sync(); draw();
    });
    bar.append(b);
    return b;
  });
  host.append(bar, cap);

  const starts = [];
  LEN.reduce((a, l, i) => { starts[i] = a; return a + l; }, 0);

  // orbit state
  let yaw = -0.42, pitch = 0.16, vyaw = 0, vpitch = 0, dragging = false, lx = 0, ly = 0, idle = 0;
  const Y0 = -0.42, P0 = 0.16;
  canvas.addEventListener('pointerdown', (e) => { dragging = true; lx = e.clientX; ly = e.clientY; canvas.setPointerCapture(e.pointerId); canvas.classList.add('grab'); });
  canvas.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    vyaw = (e.clientX - lx) * 0.006; vpitch = (e.clientY - ly) * 0.004; lx = e.clientX; ly = e.clientY;
    yaw += vyaw; pitch = MathUtils.clamp(pitch + vpitch, -0.5, 0.6); idle = 0; draw();
  });
  const up = () => { dragging = false; canvas.classList.remove('grab'); };
  canvas.addEventListener('pointerup', up);
  canvas.addEventListener('pointercancel', up);
  canvas.addEventListener('dblclick', () => { yaw = Y0; pitch = P0; vyaw = vpitch = 0; draw(); });
  canvas.addEventListener('keydown', (e) => {
    const k = e.key;
    if (k === 'ArrowLeft') yaw -= 0.1; else if (k === 'ArrowRight') yaw += 0.1;
    else if (k === 'ArrowUp') pitch = MathUtils.clamp(pitch - 0.06, -0.5, 0.6); else if (k === 'ArrowDown') pitch = MathUtils.clamp(pitch + 0.06, -0.5, 0.6);
    else if (k === 'Home' || k === 'Escape') { yaw = Y0; pitch = P0; }
    else return;
    e.preventDefault(); idle = 0; draw();
  });

  // sizing
  function size() {
    const w = Math.max(280, host.clientWidth);
    const h = Math.round(Math.min(Math.max(w * (w < 560 ? 0.8 : 0.44), 280), 560));
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h, false);
    canvas.style.width = '100%';
    canvas.style.height = h + 'px';
    camera.aspect = w / h;
    camera.position.set(0, 0.5, w < 560 ? 14.5 : 9.6);
    camera.lookAt(0, 0, 0);
    camera.updateProjectionMatrix();
  }
  const ro = new ResizeObserver(() => { size(); draw(); });
  ro.observe(host);
  size();

  // timeline
  let clock = RM ? starts[3] + 2.6 : 0, auto = !RM, running = false, visible = true, last = 0, raf = 0, shown = -1;

  function stepAt(t) {
    for (let i = starts.length - 1; i > 0; i--) if (t >= starts[i]) return i;
    return 0;
  }
  function sync() {
    const s = stepAt(clock);
    if (s !== shown) {
      shown = s;
      cap.textContent = STEPS[s][1];
      chips.forEach((b, k) => b.setAttribute('aria-pressed', k === s ? 'true' : 'false'));
    }
    play.textContent = auto ? 'Pause' : 'Play';
  }

  function pose() {
    const s = stepAt(clock), u = (clock - starts[s]) / LEN[s];
    // defaults
    pkCall.material.opacity = 0; pkBack.material.opacity = 0;
    slab.material.opacity = 0.09; slabEdges.material.color.copy(col.ink3);
    ring.material.opacity = 0; ring.scale.setScalar(1);
    modelCore.scale.setScalar(1);
    let drawn = 0, tropa = 1;
    if (s === 0) { // read: readback packet comes home, previous trace is shown in full
      const e = ease(u);
      pkBack.position.lerpVectors(wireBack[0], wireBack[1], e);
      pkBack.material.opacity = Math.sin(Math.min(1, u) * Math.PI) * 1.0;
      modelCore.scale.setScalar(1 + 0.25 * ease((u - 0.6) * 2.5) * (1 - ease((u - 0.95) * 20)));
      drawn = 1; tropa = 0.35;
    } else if (s === 1) { // check: limits slab lights up
      const k = Math.sin(u * Math.PI);
      slab.material.opacity = 0.09 + 0.2 * k;
      slabEdges.material.color.lerpColors(col.ink3, col.sig, k);
      drawn = 1; tropa = 0.35 * (1 - ease(u)) + 0.0;
    } else if (s === 2) { // act: call packet goes out
      const e = ease(u);
      pkCall.position.lerpVectors(wireCall[0], wireCall[1], e);
      pkCall.material.opacity = Math.sin(Math.min(1, u) * Math.PI);
      drawn = 0;
    } else { // verify: trace is drawn, marker and ring land
      const e = ease(Math.min(1, u * 1.3));
      drawn = e; tropa = 1;
      const ph = Math.max(0, (u - 0.7) / 0.3);
      ring.material.opacity = ph > 0 && ph < 1 ? 0.5 * (1 - ph) : 0;
      ring.scale.setScalar(1 + ph * 3.2);
      pkBack.position.copy(wireBack[0]);
    }
    const n = Math.max(0, Math.min(traceIdx, Math.floor(drawn * SEG) * RAD * 6));
    traceGeo.setDrawRange(0, n);
    trace.visible = n > 0;
    trace.material.opacity = tropa;
    curve.getPoint(MathUtils.clamp(drawn, 0, 1), traceEnd);
    marker.position.copy(traceEnd);
    ring.position.copy(traceEnd);
    marker.visible = drawn > 0.02;
    marker.material.opacity = 1;
    wires[0].material.opacity = s === 2 ? 0.9 : 0.45;
    wires[1].material.opacity = s === 0 ? 0.9 : 0.45;
  }

  function draw(dt) {
    if (dt) model.rotation.y += dt * 0.35;
    rig.rotation.y = yaw + (RM ? 0 : Math.sin(performance.now() / 6000) * 0.07 * Math.min(1, idle / 3));
    rig.rotation.x = pitch;
    pose();
    renderer.render(scene, camera);
  }

  function frame(now) {
    raf = 0;
    if (!running) return;
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    clock = (clock + dt) % TOTAL;
    sync();
    if (!dragging) {
      yaw += vyaw; vyaw *= 0.92; pitch = MathUtils.clamp(pitch + vpitch, -0.5, 0.6); vpitch *= 0.92; idle += dt;
    }
    draw(dt);
    raf = requestAnimationFrame(frame);
  }
  function start() {
    if (!auto || running || RM || !visible || document.hidden) return;
    running = true; last = performance.now(); raf = requestAnimationFrame(frame);
  }
  function stop() { running = false; if (raf) cancelAnimationFrame(raf); raf = 0; }

  play.addEventListener('click', () => { auto = !auto; sync(); if (auto) start(); else stop(); });
  if ('IntersectionObserver' in window) {
    new IntersectionObserver((es) => { visible = es[0].isIntersecting; visible ? start() : stop(); }, { rootMargin: '80px' }).observe(host);
  }
  document.addEventListener('visibilitychange', () => { document.hidden ? stop() : start(); });

  sync();
  draw();
  start();
  return true;
}
