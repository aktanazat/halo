// All instruments, data and replays are simulated. No real hardware was used.
// Potentiostat bench presentation; physics is provided by the pinned public/demos/sim_potentiostat.js.

const UNIT = { 'm2/s': 'm²/s', ohm: 'Ω' };
// Compliance limits reported by the pinned model; these values are display-only here.
const I_MAX = 0.0006;
const DROP_MAX = 0.25;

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

export function mount(el, data, { simulate }) {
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
    const row = h('label', { cls: 'demo-slider' }, h('span', { text: `${sp.label} (${UNIT[sp.unit] || sp.unit})` }), out, input);
    return { sp, input, out, row };
  });
  const fixedText = `Fixed in this port: alpha ${fixed.alpha}, double layer ${sci(fixed.Cdl)} F, E0 ${fixed.E0} V, sweep ${fixed.low} to ${fixed.high} V, 1 mM redox species, electrode area 0.25 cm², 298.15 K, no iR compensation.`;
  const bPin = h('button', { type: 'button', text: 'Pin this trace' });
  const bClear = h('button', { type: 'button', text: 'Clear pin', disabled: true });
  const bReset = h('button', { type: 'button', text: 'Reset' });
  const lockBox = h('input', { type: 'checkbox' });
  const lockRow = h('label', { cls: 'demo-check' }, lockBox, 'Hold axis range');

  const L = 48, R = 12, T = 12, B = 40;
  let W = 560;
  const svg = s('svg', { role: 'img', cls: 'ls-svg' });
  const gridG = s('g');
  const pinLine = s('polyline', { cls: 'ls-pin' });
  const line = s('polyline', { cls: 'ls-line' });
  const markA = s('circle', { r: 4.5, cls: 'ls-mark' });
  const markC = s('circle', { r: 4.5, cls: 'ls-mark' });
  const plotFrame = s('rect', { x: L, y: T, cls: 'ls-frame' });
  const xLabel = s('text', { 'text-anchor': 'middle', text: 'Potential (V)' });
  const yLabel = s('text', { x: 13, 'text-anchor': 'middle', text: 'Current (µA)' });
  svg.append(gridG, plotFrame, xLabel, yLabel, pinLine, line, markA, markC);
  const read = ['Anodic peak', 'Cathodic peak', 'Peak separation', 'Largest iR drop'].map((k) => [k, h('dd', { text: '' })]);
  const status = h('p', { role: 'status' });
  const pinNote = h('p');

  const root = h('div', { role: 'group', 'aria-label': 'Potentiostat cyclic voltammetry simulator' },
    h('div', { cls: 'demo-app' },
      h('div', {},
        h('dl', { cls: 'demo-readouts' }, read.map(([key, dd]) => h('div', {}, h('dt', { text: key }), dd))),
        h('figure', { cls: 'demo-chart' },
          h('figcaption', { text: 'Cyclic voltammogram' }), svg)),
      h('div', { cls: 'demo-app-controls' },
        h('h3', { text: 'Cell and scan settings' }),
        rows.map(r => r.row), lockRow,
        h('div', { cls: 'demo-actions' }, bPin, bClear, bReset),
        h('div', { cls: 'demo-app-log' }, h('h3', { text: 'Run status' }), status, pinNote))),
    h('p', { cls: 'demo-note demo-app-note', text: fixedText }),
    h('p', { cls: 'demo-note demo-app-note', text: `Checked against the Python simulator at ${data.parity.points} fixed settings. Every trace point is within ${sig(data.parity.tolerance * 100, 2)}% of peak current. Protocol rules are outside this browser model.` }));
  el.replaceChildren(root);

  function readState() {
    for (const r of rows) state[r.sp.key] = toValue(r.sp, Number(r.input.value));
    return { ...fixed, ...state };
  }

  function draw(res, params) {
    const cur = Array.from(res.current, (v) => v * 1e6);
    const H = Math.max(210, Math.min(380, Math.round(W * .68)));
    const midY = (T + H - B) / 2;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    plotFrame.setAttribute('width', W - L - R);
    plotFrame.setAttribute('height', H - T - B);
    xLabel.setAttribute('x', (L + W - R) / 2);
    xLabel.setAttribute('y', H - 6);
    yLabel.setAttribute('y', midY);
    yLabel.setAttribute('transform', `rotate(-90 13 ${midY})`);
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
  }

  function report(res) {
    const a = res.anodic, c = res.cathodic;
    const ipa = res.current[a] * 1e6, ipc = res.current[c] * 1e6;
    const dEp = (res.potential[a] - res.potential[c]) * 1000;
    const vals = [`${sig(ipa, 3)}\u00a0µA at\u00a0${res.potential[a].toFixed(3)}\u00a0V`, `${sig(ipc, 3)}\u00a0µA at\u00a0${res.potential[c].toFixed(3)}\u00a0V`,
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

  const chart = svg.parentElement;
  let params, result;
  const observer = new ResizeObserver(([entry]) => {
    const width = Math.round(entry.contentRect.width);
    if (width <= L + R || width === W) return;
    W = width;
    draw(result, params);
  });
  W = chart.clientWidth || W;
  observer.observe(chart);

  function update() {
    frame = 0;
    params = readState();
    for (const r of rows) {
      const v = state[r.sp.key];
      r.out.textContent = sci(v);
      r.input.setAttribute('aria-valuetext', `${sci(v)} ${UNIT[r.sp.unit] || r.sp.unit}`);
    }
    result = simulate(params);
    draw(result, params);
    report(result);
  }
  const schedule = () => { if (!frame) frame = requestAnimationFrame(update); };

  rows.forEach((r) => r.input.addEventListener('input', schedule));
  lockBox.addEventListener('change', () => { locked = null; update(); });
  bPin.addEventListener('click', () => {
    const params = readState();
    pinned = { res: simulate(params), params };
    bClear.disabled = false;
    pinNote.textContent = `Pinned (dashed): ${data.sliders.map((sp) => `${sp.key} ${sci(params[sp.key])}`).join(', ')}.`;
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
  return () => { observer.disconnect(); if (frame) cancelAnimationFrame(frame); };
}
