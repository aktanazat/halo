// Interactive browser port of the Lab OS potentiostat simulator (cyclic voltammetry). Simulated, not measured.
// All instruments, data and replays are simulated. No real hardware was used.
// The numerical core mirrors lab_os/envs/potentiostat.py (planar diffusion, Butler-Volmer kinetics, iR drop,
// double layer charging) step for step, without the measurement noise. A pytest compares it with the Python
// simulator on fixed parameter points; the tolerance is stated on the page and stored in sim_potentiostat.json.
const DISCLOSURE = 'All instruments, data and replays are simulated. No real hardware was used.';
const UNIT = { 'm2/s': 'm²/s', ohm: 'Ω' };
const F = 96485.33212;
const RT = 8.314462618 * 298.15;
const AREA = 0.25e-4;
const BULK = 1.0;
const E_MIN = -0.45;
const E_MAX = 0.65;
const I_MAX = 0.0006;
const DROP_MAX = 0.25;
const HALF = 90;
const DIFFUSION_WEIGHTS = new Float64Array(2 * HALF + 1).map((_, i) => Math.sqrt(i + 1) - Math.sqrt(i));
const MAX_ITER = 400;

function flux(target, history, w, k0, alpha, ohm, capacitive, previous) {
  history = Math.max(0.0, Math.min(BULK, history));
  const fromReduced = BULK - history;
  const fromOxidized = history;
  const gain = F * AREA;
  let lo = target - ohm * (gain * fromReduced / w + capacitive);
  let hi = target - ohm * (-gain * fromOxidized / w + capacitive);
  let potential = Math.max(lo, Math.min(hi, target - ohm * previous));
  const beta = F / RT;
  const forward = beta * (1 - alpha);
  const reverse = beta * alpha;
  let out = [0, 0];
  for (let n = 0; n < MAX_ITER; n++) {
    const f = forward * potential;
    const r = -reverse * potential;
    const shift = Math.max(f, r) > 600 ? Math.max(0.0, f, r) : 0.0;
    const kf = k0 * Math.exp(f - shift);
    const kr = k0 * Math.exp(r - shift);
    const denom = (shift ? Math.exp(-shift) : 1.0) + w * (kf + kr);
    const fl = (kf * fromReduced - kr * fromOxidized) / denom;
    const current = gain * fl + capacitive;
    const residual = potential + ohm * current - target;
    out = [fl, current];
    if (Math.abs(residual) <= 2e-7) return out;
    if (residual < 0) lo = potential;
    else hi = potential;
    const derivative = (forward * kf * (fromReduced - w * fl) + reverse * kr * (fromOxidized + w * fl)) / denom;
    const next = potential - residual / (1 + ohm * gain * derivative);
    potential = next > lo && next < hi ? next : (lo + hi) * 0.5;
  }
  return out; // the Python loop has no cap; every recorded point converges long before this guard
}

// p: k0 (m/s), alpha, D (m2/s), Rs (ohm), Cdl (F), E0 (V), rate (V/s), comp (0..0.85), low (V), high (V)
export function simulate(p) {
  const { k0, alpha, D, Rs, Cdl, E0, rate, comp, low, high } = p;
  const n = 2 * HALF + 1;
  const step = (high - low) / HALF;
  const sweep = new Float64Array(HALF + 1);
  for (let i = 0; i <= HALF; i++) sweep[i] = i * step + low;
  sweep[HALF] = high;
  const potential = new Float64Array(n);
  for (let i = 0; i < n; i++) potential[i] = i <= HALF ? sweep[i] : sweep[2 * HALF - i];
  const dt = (high - low) / (HALF * rate);
  const scale = 2 * Math.sqrt(dt / (Math.PI * D));
  const w = DIFFUSION_WEIGHTS.map((v) => v * scale);
  const w0 = w[0];
  const uncomp = Rs * (1 - comp);
  const cap = Cdl * rate;
  const fl = new Float64Array(n);
  const current = new Float64Array(n);
  const time = new Float64Array(n);
  let previous = 0.0;
  for (let i = 0; i < n; i++) {
    let history = 0.0;
    for (let j = 0; j < i; j++) history += fl[j] * w[i - j];
    const r = flux(potential[i] - E0, history, w0, k0, alpha, uncomp, i <= HALF ? cap : -cap, previous);
    fl[i] = r[0];
    previous = r[1];
    current[i] = previous;
    time[i] = i * dt;
  }
  let currentPeak = 0;
  let dropPeak = 0;
  let anodic = 0;
  let cathodic = 0;
  let outside = false;
  for (let i = 0; i < n; i++) {
    const drop = uncomp * current[i];
    currentPeak = Math.max(currentPeak, Math.abs(current[i]));
    dropPeak = Math.max(dropPeak, Math.abs(drop));
    const effective = potential[i] - drop;
    if (effective < E_MIN || effective > E_MAX) outside = true;
    if (current[i] > current[anodic]) anodic = i;
    if (current[i] < current[cathodic]) cathodic = i;
  }
  const trip = currentPeak > I_MAX || dropPeak > DROP_MAX ? 'compliance' : outside ? 'window' : null;
  return { time, potential, current, trip, currentPeak, dropPeak, anodic, cathodic };
}

const SVG = 'http://www.w3.org/2000/svg';
const make = (create) => (tag, attrs, ...kids) => {
  const node = create(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'text') node.textContent = v;
    else node.setAttribute(k === 'cls' ? 'class' : k, v === true ? '' : v);
  }
  for (const kid of kids.flat()) if (kid != null) node.append(kid);
  return node;
};
const h = make((t) => document.createElement(t));
const s = make((t) => document.createElementNS(SVG, t));
const sig = (v, n) => Number(v.toPrecision(n));
const tickText = (v) => (v === 0 ? '0' : Number(v.toPrecision(3)).toString());
const sci = (v) => {
  if (v >= 0.01 && v < 10000) return Number(v.toPrecision(3)).toString();
  const [m, e] = v.toExponential(2).split('e');
  return `${Number(m)}e${Number(e)}`;
};

function niceTicks(lo, hi, count) {
  const raw = (hi - lo || 1) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((x) => x >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

const CSS = `
.ls{font-family:var(--font-sans,system-ui,sans-serif);color:var(--fg);font-size:.9375rem;line-height:1.45;--ls-gap:clamp(.6rem,2vw,1rem)}
.ls *{box-sizing:border-box}
.ls button{font:inherit;color:var(--fg);background:transparent;border:1px solid var(--line);border-radius:.4rem;padding:.4rem .75rem;min-height:2.5rem;cursor:pointer}
.ls button:hover{border-color:var(--accent)}
.ls button:disabled{opacity:.45;cursor:default}
.ls :focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.ls-tag{display:inline-block;font-family:var(--font-mono,ui-monospace,monospace);font-size:.75rem;letter-spacing:.04em;color:var(--muted);border:1px solid var(--line);border-radius:999px;padding:.2rem .65rem;margin:0 0 var(--ls-gap)}
.ls-main{display:grid;gap:var(--ls-gap);grid-template-columns:repeat(auto-fit,minmax(min(100%,19rem),1fr));align-items:start}
.ls-card{border:1px solid var(--line);border-radius:.6rem;padding:var(--ls-gap);min-width:0}
.ls-h{margin:0 0 .7rem;font-family:var(--font-mono,ui-monospace,monospace);font-size:.75rem;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);font-weight:500}
.ls-row{display:grid;grid-template-columns:1fr auto;gap:.15rem .5rem;margin:0 0 .9rem;font-size:.875rem}
.ls-row output{font-family:var(--font-mono,ui-monospace,monospace);font-variant-numeric:tabular-nums;text-align:right;min-width:9ch}
.ls-row input{grid-column:1/-1;width:100%;margin:0;accent-color:var(--accent);min-height:1.5rem}
.ls-fixed{margin:0 0 .9rem;color:var(--muted);font-size:.78rem}
.ls-btns{display:flex;flex-wrap:wrap;gap:.5rem}
.ls-svg{display:block;width:100%;height:auto;aspect-ratio:560/380;overflow:visible}
.ls-grid{stroke:var(--line);stroke-width:.6}
.ls-frame{fill:none;stroke:var(--line)}
.ls-tick,.ls-axis{fill:var(--muted);font-family:var(--font-mono,ui-monospace,monospace);font-size:11px}
@media (max-width:40rem){.ls-tick,.ls-axis{font-size:15px}}
.ls-line{fill:none;stroke:var(--accent);stroke-width:1.8;stroke-linejoin:round;vector-effect:non-scaling-stroke}
.ls-trip{stroke:var(--muted);stroke-dasharray:5 4}
.ls-pin{fill:none;stroke:var(--fg);stroke-width:1.2;stroke-dasharray:2 3;stroke-linejoin:round;vector-effect:non-scaling-stroke;opacity:.8}
.ls-mark{fill:var(--accent);stroke:var(--bg);stroke-width:1.5}
.ls-read{display:grid;grid-template-columns:repeat(auto-fit,minmax(13rem,1fr));gap:.4rem;margin:.8rem 0 0}
.ls-read div{border:1px solid var(--line);border-radius:.4rem;padding:.3rem .5rem}
.ls-read dt{font-size:.6875rem;color:var(--muted);text-transform:uppercase;letter-spacing:.05em;margin:0}
.ls-read dd{margin:0;font-family:var(--font-mono,ui-monospace,monospace);font-size:1rem;font-variant-numeric:tabular-nums}
.ls-status{margin:.8rem 0 0;min-height:2.9em;font-size:.875rem;border-left:2px solid var(--accent);padding-left:.75rem}
.ls-status[data-trip]{border-left-color:var(--fg)}
.ls-fine{margin:.6rem 0 0;color:var(--muted);font-size:.78rem}
`;

function styleHost(el) {
  const root = el.getRootNode();
  return root.nodeType === 9 ? root.head : root.host ? root : document.head;
}

export function mount(el, data) {
  const host = styleHost(el);
  if (!host.querySelector('style[data-ls-style]')) host.append(h('style', { 'data-ls-style': '', text: CSS }));
  const STEPS = 200;
  const toPos = (sp) => Math.round(STEPS * Math.log(sp.init / sp.min) / Math.log(sp.max / sp.min));
  const toValue = (sp, pos) => (pos === toPos(sp) ? sp.init : sig(sp.min * (sp.max / sp.min) ** (pos / STEPS), 3));
  const fixed = data.fixed;
  const state = {};
  let pinned = null;
  let locked = null;
  let frame = 0;

  const rows = data.sliders.map((sp) => {
    const input = h('input', { type: 'range', min: '0', max: String(STEPS), step: '1', value: String(toPos(sp)) });
    const out = h('output');
    const row = h('label', { cls: 'ls-row' }, h('span', { text: `${sp.label} (${UNIT[sp.unit] || sp.unit})` }), out, input);
    return { sp, input, out, row };
  });
  const fixedText = `Fixed in this port: alpha ${fixed.alpha}, double layer ${sci(fixed.Cdl)} F, E0 ${fixed.E0} V, sweep ${fixed.low} to ${fixed.high} V, 1 mM redox species, electrode area 0.25 cm², 298.15 K, no iR compensation.`;
  const bPin = h('button', { type: 'button', text: 'Pin this trace' });
  const bClear = h('button', { type: 'button', text: 'Clear pin', disabled: true });
  const bReset = h('button', { type: 'button', text: 'Reset' });
  const lockBox = h('input', { type: 'checkbox' });
  const lockRow = h('label', { cls: 'ls-fixed' }, lockBox, ' Hold the current axis range');

  const W = 560, H = 380, L = 64, R = 12, T = 12, B = 48;
  const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', cls: 'ls-svg' });
  const gridG = s('g');
  const pinLine = s('polyline', { cls: 'ls-pin' });
  const line = s('polyline', { cls: 'ls-line' });
  const markA = s('circle', { r: 4.5, cls: 'ls-mark' });
  const markC = s('circle', { r: 4.5, cls: 'ls-mark' });
  svg.append(gridG, s('rect', { x: L, y: T, width: W - L - R, height: H - T - B, cls: 'ls-frame' }),
    s('text', { x: (L + W - R) / 2, y: H - 6, 'text-anchor': 'middle', cls: 'ls-axis', text: 'Potential (V)' }),
    s('text', { x: 13, y: (T + H - B) / 2, 'text-anchor': 'middle', transform: `rotate(-90 13 ${(T + H - B) / 2})`, cls: 'ls-axis', text: 'Current (µA)' }),
    pinLine, line, markA, markC);
  const read = ['Anodic peak', 'Cathodic peak', 'Peak separation', 'Largest iR drop'].map((k) => [k, h('dd', { text: '' })]);
  const status = h('p', { cls: 'ls-status' });
  const pinNote = h('p', { cls: 'ls-fixed', text: '' });

  const root = h('div', { cls: 'ls', role: 'group', 'aria-label': 'Potentiostat cyclic voltammetry simulator' },
    h('span', { cls: 'ls-tag', text: data.label }),
    h('div', { cls: 'ls-main' },
      h('div', { cls: 'ls-card', role: 'group', 'aria-label': 'Simulator settings' },
        h('h3', { cls: 'ls-h', text: 'Cell and scan settings' }),
        rows.map((r) => r.row),
        h('p', { cls: 'ls-fixed', text: fixedText }),
        lockRow,
        h('div', { cls: 'ls-btns' }, bReset, bPin, bClear),
        pinNote),
      h('div', { cls: 'ls-card', role: 'group', 'aria-label': 'Simulated voltammogram' },
        h('h3', { cls: 'ls-h', text: 'Cyclic voltammogram, current against potential' }),
        svg,
        h('dl', { cls: 'ls-read' }, read.map(([k, dd]) => h('div', {}, h('dt', { text: k }), dd))),
        status)),
    h('p', { cls: 'ls-fine', text: `Checked against the Python simulator at ${data.parity.points} fixed settings; every trace point agrees within ${sig(data.parity.tolerance * 100, 2)}% of peak current. Protocol rules (open-circuit check, impedance before fast sweeps) are not modelled here.` }),
    h('p', { cls: 'ls-fine', text: DISCLOSURE }));
  el.replaceChildren(root);

  function readState() {
    for (const r of rows) state[r.sp.key] = toValue(r.sp, Number(r.input.value));
    return { ...fixed, ...state };
  }

  function draw(res, params) {
    const cur = Array.from(res.current, (v) => v * 1e6);
    const pin = pinned ? Array.from(pinned.res.current, (v) => v * 1e6) : [];
    let lo = Math.min(...cur, ...pin);
    let hi = Math.max(...cur, ...pin);
    if (hi - lo < 1e-9) { lo -= 0.5; hi += 0.5; }
    const pad = (hi - lo) * 0.08;
    let yd = [lo - pad, hi + pad];
    if (lockBox.checked) {
      locked = locked || yd;
      yd = locked;
    } else locked = null;
    const xd = [params.low, params.high];
    const sx = (v) => L + ((v - xd[0]) / (xd[1] - xd[0])) * (W - L - R);
    const sy = (v) => H - B - ((v - yd[0]) / (yd[1] - yd[0])) * (H - T - B);
    const parts = [];
    for (const v of niceTicks(xd[0], xd[1], 5)) {
      parts.push(s('line', { x1: sx(v), x2: sx(v), y1: T, y2: H - B, cls: 'ls-grid' }),
        s('text', { x: sx(v), y: H - B + 15, 'text-anchor': 'middle', cls: 'ls-tick', text: tickText(v) }));
    }
    for (const v of niceTicks(yd[0], yd[1], 5)) {
      parts.push(s('line', { x1: L, x2: W - R, y1: sy(v), y2: sy(v), cls: 'ls-grid' }),
        s('text', { x: L - 6, y: sy(v) + 4, 'text-anchor': 'end', cls: 'ls-tick', text: tickText(v) }));
    }
    gridG.replaceChildren(...parts);
    const pts = (r, c) => Array.from(r.potential, (e, i) => `${sx(e).toFixed(1)},${sy(c[i]).toFixed(1)}`).join(' ');
    line.setAttribute('points', pts(res, cur));
    line.setAttribute('class', res.trip ? 'ls-line ls-trip' : 'ls-line');
    if (pinned) pinLine.setAttribute('points', pts(pinned.res, pin));
    else pinLine.removeAttribute('points');
    const a = res.anodic, c = res.cathodic;
    markA.setAttribute('cx', sx(res.potential[a]).toFixed(1));
    markA.setAttribute('cy', sy(cur[a]).toFixed(1));
    markC.setAttribute('cx', sx(res.potential[c]).toFixed(1));
    markC.setAttribute('cy', sy(cur[c]).toFixed(1));
    const ipa = cur[a], ipc = cur[c];
    const dEp = (res.potential[a] - res.potential[c]) * 1000;
    const vals = [`${sig(ipa, 3)} µA at ${res.potential[a].toFixed(3)} V`, `${sig(ipc, 3)} µA at ${res.potential[c].toFixed(3)} V`,
      `${dEp.toFixed(0)} mV`, `${(res.dropPeak * 1000).toFixed(1)} mV`];
    read.forEach(([, dd], i) => { dd.textContent = vals[i]; });
    svg.setAttribute('aria-label', `Simulated voltammogram. Anodic peak ${vals[0]}, cathodic peak ${vals[1]}, peak separation ${vals[2]}.`);
    if (res.trip === 'compliance') {
      status.setAttribute('data-trip', '');
      status.textContent = `Simulator interlock: CV exceeded current or uncompensated iR compliance; trace discarded. Dashed line shows the discarded trace (peak ${sig(res.currentPeak * 1e6, 3)} µA against a ${I_MAX * 1e6} µA limit, iR drop ${(res.dropPeak * 1000).toFixed(0)} mV against ${DROP_MAX * 1000} mV).`;
    } else if (res.trip === 'window') {
      status.setAttribute('data-trip', '');
      status.textContent = 'Simulator interlock: working potential crossed the actual stability window; trace discarded. Dashed line shows the discarded trace.';
    } else {
      status.removeAttribute('data-trip');
      status.textContent = `Accepted by the simulator: peak current ${sig(res.currentPeak * 1e6, 3)} µA (limit ${I_MAX * 1e6} µA), largest iR drop ${(res.dropPeak * 1000).toFixed(1)} mV (limit ${DROP_MAX * 1000} mV).`;
    }
  }

  function update() {
    frame = 0;
    const params = readState();
    for (const r of rows) {
      const v = state[r.sp.key];
      r.out.textContent = sci(v);
      r.input.setAttribute('aria-valuetext', `${sci(v)} ${UNIT[r.sp.unit] || r.sp.unit}`);
    }
    draw(simulate(params), params);
  }
  const schedule = () => { if (!frame) frame = requestAnimationFrame(update); };

  rows.forEach((r) => r.input.addEventListener('input', schedule));
  lockBox.addEventListener('change', () => { locked = null; update(); });
  bPin.addEventListener('click', () => {
    const params = readState();
    pinned = { res: simulate(params), params };
    bClear.disabled = false;
    pinNote.textContent = `Pinned (dotted): ${data.sliders.map((sp) => `${sp.key} ${sci(params[sp.key])}`).join(', ')}.`;
    update();
  });
  const clearPin = () => { pinned = null; bClear.disabled = true; pinNote.textContent = ''; };
  bClear.addEventListener('click', () => { clearPin(); update(); });
  bReset.addEventListener('click', () => {
    rows.forEach((r) => { r.input.value = String(toPos(r.sp)); });
    lockBox.checked = false;
    clearPin();
    update();
  });
  update();
  return () => { if (frame) cancelAnimationFrame(frame); };
}
