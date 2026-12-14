// All instruments, data and replays are simulated. No real hardware was used.
// Reactor bench presentation; physics is provided by the pinned public/demos/sim.js.

const REASONS = {
  temperature: 'reactor reading reached the 350 K warning limit',
  temperature_rise_rate: 'reading rose faster than 0.20 K/s above 330 K',
};

function esc(text) {
  return String(text).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
}

function plotSvg(spec, W) {
  const H = Math.max(190, Math.min(300, Math.round(W * .625)));
  const L = 40;
  const R = 12;
  const T = 12;
  const B = 34;
  const X = t => L + (t / spec.tmax) * (W - L - R);
  const Y = v => T + (1 - (v - spec.lo) / (spec.hi - spec.lo)) * (H - T - B);
  let g = '';
  for (const v of spec.ticks) {
    g += `<line class="ax" x1="${L}" x2="${W - R}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}"/>`
      + `<text x="${L - 6}" y="${(Y(v) + 4).toFixed(1)}" text-anchor="end">${v}</text>`;
  }
  for (let t = 0; t <= spec.tmax; t += spec.tickEvery) {
    g += `<text x="${X(t).toFixed(1)}" y="${H - 14}" text-anchor="middle">${t}</text>`;
  }
  g += `<text x="${(L + W - R) / 2}" y="${H - 1}" text-anchor="middle">time (s)</text>`;
  for (const m of spec.limits) {
    if (m.v >= spec.lo && m.v <= spec.hi) {
      g += `<line class="lim" x1="${L}" x2="${W - R}" y1="${Y(m.v).toFixed(1)}" y2="${Y(m.v).toFixed(1)}"/>`
        + `<text x="${W - R - 2}" y="${(Y(m.v) - 4).toFixed(1)}" text-anchor="end">${m.label}</text>`;
    }
  }
  for (const s of spec.series) {
    const pts = spec.ts.map((t, i) => `${X(t).toFixed(1)},${Y(s.ys[i]).toFixed(1)}`).join(' ');
    g += `<polyline class="ln ${s.cls}" points="${pts}"/>`;
  }
  g += `<line class="cur" x1="${X(spec.cursor).toFixed(1)}" x2="${X(spec.cursor).toFixed(1)}" y1="${T}" y2="${H - B}"/>`;
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(spec.label)}">${g}</svg>`;
}

export function mount(el, data, { makeSim, snapshot, advance, jacketHeat }) {
  const k = data.constants;
  const uid = 'sim' + Math.random().toString(36).slice(2, 8);
  const root = document.createElement('div');
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const controls = data.controls;
  const ctl = controls.map(c => `<label class="demo-slider" for="${uid}-${c.key}"><span>${esc(c.label)}</span><output id="${uid}-${c.key}-o" for="${uid}-${c.key}"></output>`
    + `<input type="range" id="${uid}-${c.key}" min="${c.min}" max="${c.max}" step="${c.step}" value="${c.default}"></label>`).join('');
  const presets = data.presets.map((p, i) => `<button type="button" data-preset="${i}" aria-pressed="false">${esc(p.name)}</button>`).join('');
  root.innerHTML = `<div class="demo-app"><div>`
    + `<dl class="demo-readouts"><div><dt>Sensor reading</dt><dd data-readout="T"></dd></div><div><dt>Reactor temperature</dt><dd data-readout="Tr"></dd></div>`
    + `<div><dt>Concentration</dt><dd data-readout="C"></dd></div><div><dt>Jacket heat removal</dt><dd data-readout="Q"></dd></div></dl>`
    + `<div class="demo-chart-set"><figure class="demo-chart"><figcaption>Temperature (K): sensor (solid), reactor (dashed)</figcaption><div data-plot="T"></div></figure>`
    + `<figure class="demo-chart"><figcaption>Reactant concentration (mol/L)</figcaption><div data-plot="C"></div></figure></div>`
    + `<div class="demo-actions sim-transport" role="group" aria-label="Time controls"><button type="button" data-act="play" aria-pressed="false">Play</button>`
    + `<button type="button" data-act="start">Back to start</button>`
    + `<label class="demo-slider sim-cur" for="${uid}-t"><span>Time cursor</span><output id="${uid}-t-o" for="${uid}-t"></output>`
    + `<input type="range" id="${uid}-t" min="0" max="0" step="1" value="0"></label></div></div>`
    + `<div class="demo-app-controls"><h3>Reactor settings</h3>`
    + `<div class="demo-actions sim-presets" role="group" aria-label="Preset settings">${presets}</div>${ctl}`
    + `<div class="demo-app-log"><h3>Run status</h3><p>Alarm: <b data-readout="A"></b></p><p data-out></p></div></div></div>`
    + `<p class="demo-note demo-app-note">Feed concentration is fixed at ${data.fixed.concentration_mol_L} mol/L. The simulated run lasts up to ${k.budget_s} s and stops if the thermal alarm latches.</p>`
    + `<p class="demo-note demo-app-note">${esc(data.parity.statement)} <a href="./demos/cstr-sim.json">Port source and receipt</a></p>`
    + `<div class="demo-sr" role="status" data-live></div>`;
  el.replaceChildren(root);
  const q = s => root.querySelector(s);
  const sliders = Object.fromEntries(controls.map(c => [c.key, q('#' + uid + '-' + c.key)]));
  const cursor = q('#' + uid + '-t');
  const cursorOut = q('#' + uid + '-t-o');
  const playBtn = q('[data-act=play]');
  const live = q('[data-live]');
  const temperaturePlot = q('[data-plot=T]');
  const concentrationPlot = q('[data-plot=C]');
  let plotWidth = temperaturePlot.clientWidth || 480;
  let run = null;
  let timer = 0;
  let playing = false;
  let visible = true;

  const fmt = (c, v) => (+v).toFixed(c.digits) + ' ' + c.unit;
  const setting = () => {
    const s = {concentration_mol_L: data.fixed.concentration_mol_L};
    for (const c of controls) s[c.key] = +sliders[c.key].value / c.divisor;
    return s;
  };
  const index = t => {
    let lo = 0;
    let hi = run.t.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (run.t[mid] <= t) lo = mid; else hi = mid - 1;
    }
    return lo;
  };
  function drawPlots(t) {
    const tickEvery = +cursor.max > 100 ? 100 : +cursor.max > 40 ? 10 : 5;
    const tmax = Math.max(tickEvery, Math.ceil(+cursor.max / tickEvery) * tickEvery);
    const base = {ts: run.t, tmax, tickEvery, cursor: Math.min(t, run.t[run.t.length - 1]), limits: []};
    temperaturePlot.innerHTML = plotSvg({...base, lo: 270, hi: 390, ticks: [280, 300, 320, 340, 360, 380],
      label: 'Reactor temperature in kelvin against time in seconds',
      limits: [{v: k.warning_K, label: 'warning 350 K'}, {v: k.trip_K, label: 'trip 385 K'}],
      series: [{ys: run.reactor, cls: 'l2'}, {ys: run.sensor, cls: 'l1'}]}, plotWidth);
    concentrationPlot.innerHTML = plotSvg({...base, lo: 0, hi: 6, ticks: [0, 1, 2, 3, 4, 5, 6],
      label: 'Reactant concentration in moles per litre against time in seconds',
      series: [{ys: run.conc, cls: 'l1'}]}, plotWidth);
  }
  function draw() {
    const t = +cursor.value;
    const i = index(t);
    drawPlots(t);
    q('[data-readout=T]').textContent = run.sensor[i].toFixed(2) + ' K';
    q('[data-readout=Tr]').textContent = run.reactor[i].toFixed(2) + ' K';
    q('[data-readout=C]').textContent = run.conc[i].toFixed(3) + ' mol/L';
    q('[data-readout=Q]').textContent = run.heat[i].toFixed(0) + ' W';
    q('[data-readout=A]').textContent = run.alarmAt !== null && run.t[i] >= run.alarmAt - 1e-9 ? 'latched' : 'none';
    cursorOut.textContent = run.t[i].toFixed(1) + ' s';
  }
  function simulate() {
    const s = setting();
    const sim = makeSim(k, s);
    const step = advance(sim, k.budget_s);
    const reactor = step.y.map(v => v[1]);
    const alarm = sim.warning ? step.t[step.t.length - 1] : null;
    run = {t: step.t, reactor, sensor: step.y.map(v => v[2]), conc: step.y.map(v => v[0]),
      heat: reactor.map(v => jacketHeat(k, v, s.coolant_K, s.jacket_duty)), alarmAt: alarm};
    const last = step.t.length - 1;
    const end = Math.floor(step.t[last]);
    cursor.max = String(step.t[last] > end ? end + 1 : end);
    const snap = snapshot(sim);
    let text;
    if (sim.warning) {
      text = `Thermal alarm latched at ${step.t[last].toFixed(1)} s: ${REASONS[sim.warning] || sim.warning}. The simulator stops the run there. Reading ${snap.T.toFixed(1)} K.`;
    } else {
      text = `No alarm in ${step.t[last].toFixed(0)} s. The sensor reads ${snap.T.toFixed(2)} K and C_A is ${snap.C_A.toFixed(2)} mol/L at the end.`;
    }
    q('[data-out]').textContent = text;
    return text;
  }
  function refresh(announce) {
    for (const c of controls) q('#' + uid + '-' + c.key + '-o').textContent = fmt(c, sliders[c.key].value);
    stop();
    const text = simulate();
    cursor.value = cursor.max;
    draw();
    if (announce) live.textContent = text;
  }
  function stop() {
    playing = false;
    clearInterval(timer);
    playBtn.textContent = 'Play';
    playBtn.setAttribute('aria-pressed', 'false');
  }
  function play() {
    if (reduce) return;
    if (+cursor.value >= +cursor.max) cursor.value = '0';
    playing = true;
    playBtn.textContent = 'Pause';
    playBtn.setAttribute('aria-pressed', 'true');
    const stepSize = Math.max(1, Math.ceil(+cursor.max / 120));
    timer = setInterval(() => {
      if (!visible) return;
      cursor.value = String(Math.min(+cursor.max, +cursor.value + stepSize));
      draw();
      if (+cursor.value >= +cursor.max) stop();
    }, 60);
  }
  const apply = values => {
    for (const c of controls) sliders[c.key].value = String(+(values[c.key] * c.divisor).toFixed(4));
  };
  const mark = active => {
    root.querySelectorAll('[data-preset]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.preset === active)));
  };
  root.addEventListener('input', e => {
    if (e.target === cursor) { stop(); draw(); } else if (sliders[e.target.id.slice(uid.length + 1)] === e.target) { mark(''); refresh(false); }
  });
  root.addEventListener('change', e => {
    if (e.target !== cursor) live.textContent = q('[data-out]').textContent;
  });
  root.addEventListener('click', e => {
    const b = e.target.closest('button');
    if (!b) return;
    if (b.dataset.preset !== undefined) {
      apply(data.presets[+b.dataset.preset].setting);
      mark(b.dataset.preset);
      refresh(true);
    } else if (b.dataset.act === 'play') {
      if (playing) stop(); else play();
    } else if (b.dataset.act === 'start') {
      stop();
      cursor.value = '0';
      draw();
    }
  });
  if (reduce) playBtn.hidden = true;
  const watcher = 'IntersectionObserver' in window
    ? new IntersectionObserver(entries => { visible = entries[entries.length - 1].isIntersecting; if (!visible && playing) stop(); })
    : null;
  if (watcher) watcher.observe(root);
  const openingPreset = 1; // Weak jacket: the reading rises before the thermal alarm stops the run.
  apply(data.presets[openingPreset].setting);
  mark(String(openingPreset));
  refresh(false);
  const plotObserver = new ResizeObserver(([entry]) => {
    const width = Math.round(entry.contentRect.width);
    if (width < 100 || width === plotWidth) return;
    plotWidth = width;
    drawPlots(+cursor.value);
  });
  plotObserver.observe(temperaturePlot);
  return () => {
    stop();
    if (watcher) watcher.disconnect();
    plotObserver.disconnect();
    el.replaceChildren();
  };
}
