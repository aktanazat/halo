// All instruments, data and replays are simulated. No real hardware was used.
// Potentiostat bench presentation; physics is provided by the pinned public/demos/sim_potentiostat.js.
import { mountConsole } from './instrument-console.js';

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
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const STEPS = 200;
  const toPos = (sp) => Math.round(STEPS * Math.log(sp.init / sp.min) / Math.log(sp.max / sp.min));
  const toValue = (sp, pos) => (pos === toPos(sp) ? sp.init : sig(sp.min * (sp.max / sp.min) ** (pos / STEPS), 3));
  const fixed = data.fixed;
  const state = {};
  let pinned = null;
  let locked = null;
  let frame = 0;
  let scanFrame = 0, scan = null, shownSample = null, profile = [];

  const rows = data.sliders.map((sp) => {
    const id = `cv-setting-${sp.key}`;
    const input = h('input', { id, type: 'range', min: '0', max: String(STEPS), step: '1', value: String(toPos(sp)) });
    const unit = UNIT[sp.unit] || sp.unit;
    const out = h('samp');
    const row = h('div', { cls: 'demo-slider' }, h('label', { for: id, text: sp.label }), h('output', { cls: 'telemetry-output', for: id }, out), input);
    return { sp, input, unit, out, row };
  });
  const fixedText = `Fixed in this port: alpha ${fixed.alpha}, double layer ${sci(fixed.Cdl)} F, E0 ${fixed.E0} V, sweep ${fixed.low} to ${fixed.high} V, 1 mM redox species, electrode area 0.25 cm², 298.15 K, no iR compensation.`;
  const bRun = h('button', { type: 'button', cls: 'demo-primary', text: 'Run scan' });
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
  const read = [['Anodic peak', 'µA', 'V'], ['Cathodic peak', 'µA', 'V'], ['Peak separation', 'mV'], ['Largest iR drop', 'mV']].map(([label, unit, extra]) => {
    const value = h('samp', { cls: 'telemetry-value' });
    const potential = extra && h('samp', { cls: 'telemetry-value' });
    const cell = h('dd', {}, value, ' ', h('small', { text: unit }));
    if (potential) cell.append(h('span', { cls: 'telemetry-secondary' }, 'at ', potential, ' ', h('small', { text: extra })));
    return { label, cell, value, potential };
  });
  const status = h('p', { role: 'status' });
  const pinNote = h('p');
  const consoleLog = h('div', { cls: 'console-log' });
  const instrument = mountConsole(el.parentElement.querySelector('[data-console]'), consoleLog);

  const root = h('div', { role: 'group', 'aria-label': 'Potentiostat cyclic voltammetry simulator' },
    h('div', { cls: 'demo-app' },
      h('div', {},
        h('dl', { cls: 'demo-readouts' }, read.map(({ label, cell }) => h('div', {}, h('dt', { text: label }), cell))),
        h('figure', { cls: 'demo-chart' },
          h('figcaption', { text: 'Cyclic voltammogram' }), svg),
        h('div', { cls: 'demo-run-note' }, status, pinNote)),
      h('div', { cls: 'demo-app-controls' },
        h('h3', { text: 'Cell and scan settings' }),
        rows.map(r => r.row), lockRow,
        h('div', { cls: 'demo-actions' }, bRun, bPin, bClear, bReset), consoleLog)),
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
    profile = Array.from(res.potential, (e, i) => `${sx(e).toFixed(1)},${sy(cur[i]).toFixed(1)}`);
    line.setAttribute('points', (shownSample === null ? profile : profile.slice(0, shownSample + 1)).join(' '));
    line.setAttribute('class', res.trip && shownSample === null ? 'ls-line ls-trip' : 'ls-line');
    if (pinned) pinLine.setAttribute('points', pts(pinned.res, pin));
    else pinLine.removeAttribute('points');
    const a = res.anodic, c = res.cathodic;
    markA.setAttribute('cx', sx(res.potential[a]).toFixed(1));
    markA.setAttribute('cy', sy(cur[a]).toFixed(1));
    markC.setAttribute('cx', sx(res.potential[c]).toFixed(1));
    markC.setAttribute('cy', sy(cur[c]).toFixed(1));
    for (const mark of [markA, markC]) mark.setAttribute('visibility', shownSample === null ? 'visible' : 'hidden');
  }

  function report(res) {
    const a = res.anodic, c = res.cathodic;
    const ipa = res.current[a] * 1e6, ipc = res.current[c] * 1e6;
    const dEp = (res.potential[a] - res.potential[c]) * 1000;
    const vals = [ipa.toFixed(1), ipc.toFixed(1), dEp.toFixed(0), (res.dropPeak * 1000).toFixed(1)];
    const aV = res.potential[a].toFixed(3), cV = res.potential[c].toFixed(3);
    read.forEach(({ value }, i) => { value.textContent = vals[i]; });
    read[0].potential.textContent = aV;
    read[1].potential.textContent = cV;
    svg.setAttribute('aria-label', `Simulated voltammogram. Anodic peak ${vals[0]} µA at ${aV} V, cathodic peak ${vals[1]} µA at ${cV} V, peak separation ${vals[2]} mV.`);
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

  function outcome() {
    return result.trip === 'compliance' ? 'Compliance trip' : result.trip === 'window' ? 'Window trip' : 'Trace accepted';
  }

  function settle() {
    instrument.state(result.trip ? 'Interlock' : 'Complete');
    instrument.time(result.time.at(-1));
    report(result);
  }

  function update() {
    frame = 0;
    shownSample = null;
    bPin.disabled = false;
    params = readState();
    for (const r of rows) {
      const reading = `${sci(state[r.sp.key])} ${r.unit}`;
      r.out.textContent = reading;
      r.input.setAttribute('aria-valuetext', reading);
    }
    result = simulate(params);
    draw(result, params);
    settle();
  }

  function flush() {
    if (!frame) return;
    cancelAnimationFrame(frame);
    update();
  }

  function finishScan(interrupted = false) {
    const active = scan;
    cancelAnimationFrame(scanFrame);
    scanFrame = 0;
    scan = null;
    active.phase(interrupted ? 'Interrupted' : outcome());
    bRun.textContent = 'Run scan';
    if (interrupted) {
      instrument.state('Stopped');
      status.textContent = 'Scan stopped before completion.';
      svg.setAttribute('aria-label', 'Simulated voltammogram, scan stopped');
      return;
    }
    shownSample = null;
    bPin.disabled = false;
    markA.removeAttribute('visibility');
    markC.removeAttribute('visibility');
    line.setAttribute('points', profile.join(' '));
    line.setAttribute('class', result.trip ? 'ls-line ls-trip' : 'ls-line');
    settle();
  }

  function advance(stamp) {
    scan.start ??= stamp;
    const times = result.time;
    const duration = Math.min(8000, Math.max(2400, times.at(-1) * 250));
    const elapsed = reduced.matches ? times.at(-1) : Math.min(1, (stamp - scan.start) / duration) * times.at(-1);
    const middle = (times.length - 1) / 2;
    if (!scan.reverse && elapsed >= times[middle]) {
      scan.phase('Sweep complete');
      scan.reverse = true;
      scan.phase = instrument.record(times[middle], `reverse_scan(${params.low} V)`, 'Running', 'reverse_scan');
    }
    instrument.time(elapsed);
    if (elapsed >= times.at(-1)) { finishScan(); return; }
    let sample = shownSample;
    while (sample + 1 < times.length && times[sample + 1] <= elapsed) sample++;
    if (sample !== shownSample) {
      shownSample = sample;
      line.setAttribute('points', profile.slice(0, sample + 1).join(' '));
    }
    scanFrame = requestAnimationFrame(advance);
  }

  bRun.addEventListener('click', () => {
    if (scan) {
      const time = result.time[shownSample];
      finishScan(true);
      instrument.record(time, 'stop_scan()', 'Interrupted', 'stop_scan');
      instrument.time(time);
      return;
    }
    flush();
    const phase = instrument.record(0, `forward_scan(${params.high} V, ${params.rate} V/s)`, 'Running', 'forward_scan');
    scan = { start: null, reverse: false, phase };
    shownSample = 0;
    bPin.disabled = true;
    instrument.state('Running');
    instrument.time(0);
    bRun.textContent = 'Stop scan';
    line.setAttribute('points', profile[0]);
    line.setAttribute('class', 'ls-line');
    markA.setAttribute('visibility', 'hidden');
    markC.setAttribute('visibility', 'hidden');
    read.forEach(({ value, potential }) => { value.textContent = '…'; if (potential) potential.textContent = '…'; });
    status.textContent = 'Acquiring trace.';
    svg.setAttribute('aria-label', 'Simulated voltammogram, acquiring');
    if (reduced.matches) advance(0);
    else scanFrame = requestAnimationFrame(advance);
  });

  for (const r of rows) {
    r.input.addEventListener('input', () => {
      if (scan) finishScan(true);
      if (!frame) frame = requestAnimationFrame(update);
    });
    r.input.addEventListener('change', () => {
      flush();
      instrument.record(0, `set_${r.sp.key}(${r.out.textContent})`, outcome(), `set_${r.sp.key}`);
    });
  }
  lockBox.addEventListener('change', () => {
    flush();
    locked = null;
    draw(result, params);
  });
  bPin.addEventListener('click', () => {
    flush();
    pinned = { res: result };
    bClear.disabled = false;
    pinNote.textContent = 'Reference trace pinned (dashed).';
    draw(result, params);
    instrument.record(result.time.at(-1), 'pin_trace()', 'Trace retained', 'pin_trace');
  });
  const clearPin = () => { pinned = null; bClear.disabled = true; pinNote.textContent = ''; };
  bClear.addEventListener('click', () => {
    flush();
    clearPin();
    draw(result, params);
    instrument.record(shownSample === null ? result.time.at(-1) : result.time[shownSample], 'clear_pin()', 'Trace removed', 'clear_pin');
  });
  bReset.addEventListener('click', () => {
    if (scan) finishScan(true);
    if (frame) cancelAnimationFrame(frame);
    rows.forEach((r) => { r.input.value = String(toPos(r.sp)); });
    lockBox.checked = false;
    clearPin();
    update();
    instrument.clear();
    instrument.record(0, 'reset()', outcome(), 'reset');
  });
  update();
  instrument.record(0, 'simulate_cv()', outcome(), 'simulate_cv');
  return () => {
    observer.disconnect();
    if (frame) cancelAnimationFrame(frame);
    if (scanFrame) cancelAnimationFrame(scanFrame);
  };
}
