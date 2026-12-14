// All instruments, data and replays are simulated. No real hardware was used.
// Reactor bench presentation; physics is provided by the pinned public/demos/sim.js.
import { mountConsole } from './instrument-console.js';

function describeInterlock(kind, limits) {
  if (kind === 'temperature_rise_rate') return {
    label: 'Rise-rate interlock', result: 'Reactor temp. rise rate', labelOffset: -9,
    reason: `Reactor temperature rose faster than ${limits.rate_warning_K_s.toFixed(2)} K/s above ${limits.rate_warning_K} K`,
  };
  return {
    label: 'Thermal interlock', result: 'Reactor temp. limit', labelOffset: 22,
    reason: `Reactor temperature reached the ${limits.warning_K} K warning limit`,
  };
}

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
  if (spec.event) {
    const x = X(spec.event.time), y = Y(spec.event.temperature);
    const right = x < W / 2;
    g += `<circle class="reactor-event" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4"/>`
      + `<text class="reactor-event-label" x="${(x + (right ? 7 : -7)).toFixed(1)}" y="${(y + spec.event.labelOffset).toFixed(1)}" text-anchor="${right ? 'start' : 'end'}">${spec.event.label}</text>`;
  }
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(spec.label)}">${g}</svg>`;
}

export function mount(el, data, { makeSim, snapshot, advance, jacketHeat }) {
  const k = data.constants;
  const uid = 'sim' + Math.random().toString(36).slice(2, 8);
  const root = document.createElement('div');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const controls = data.controls;
  const ctl = controls.map(c => `<div class="demo-slider"><label for="${uid}-${c.key}">${esc(c.label)}</label><output class="telemetry-output" for="${uid}-${c.key}"><samp></samp></output>`
    + `<input type="range" id="${uid}-${c.key}" min="${c.min}" max="${c.max}" step="${c.step}" value="${c.default}"></div>`).join('');
  const presets = data.presets.map((p, i) => `<button type="button" data-preset="${i}" aria-pressed="false">${esc(p.name)}</button>`).join('');
  root.innerHTML = `<div class="demo-app"><div>`
    + `<dl class="demo-readouts">${[['Sensor reading', 'T', 'K'], ['Reactor temperature', 'Tr', 'K'], ['Concentration', 'C', 'mol/L'], ['Jacket heat removal', 'Q', 'W']].map(([label, key, unit]) =>
      `<div><dt>${label}</dt><dd><samp class="telemetry-value" data-readout="${key}"></samp> <small>${unit}</small></dd></div>`).join('')}</dl>`
    + `<div class="demo-chart-set"><figure class="demo-chart"><figcaption>Temperature (K): sensor (solid), reactor (dashed)</figcaption><div data-plot="T"></div></figure>`
    + `<figure class="demo-chart"><figcaption>Reactant concentration (mol/L)</figcaption><div data-plot="C"></div></figure></div>`
    + `<div class="demo-actions sim-transport" role="group" aria-label="Time controls"><button class="demo-primary" type="button" data-act="play">Run reactor</button>`
    + `<button type="button" data-act="start">Back to start</button>`
    + `<div class="demo-slider sim-cur"><label for="${uid}-t">Time cursor</label><output class="telemetry-output" for="${uid}-t"><samp></samp></output>`
    + `<input type="range" id="${uid}-t" min="0" max="0" step="1" value="0"></div></div>`
    + `<div class="demo-run-note"><p><b data-readout="A"></b></p><p data-out></p></div></div>`
    + `<div class="demo-app-controls"><h3>Reactor settings</h3>`
    + `<div class="demo-actions sim-presets" role="group" aria-label="Preset settings">${presets}</div>${ctl}`
    + `<div class="console-log"></div></div></div>`
    + `<p class="demo-note demo-app-note">Feed concentration is fixed at ${data.fixed.concentration_mol_L} mol/L. The simulated run lasts up to ${k.budget_s} s and stops if the thermal alarm latches.</p>`
    + `<p class="demo-note demo-app-note">${esc(data.parity.statement)} <a href="./demos/cstr-sim.json">Port source and receipt</a></p>`
    + `<div class="demo-sr" role="status" data-live></div>`;
  el.replaceChildren(root);
  const q = s => root.querySelector(s);
  const sliders = Object.fromEntries(controls.map(c => [c.key, q('#' + uid + '-' + c.key)]));
  const cursor = q('#' + uid + '-t');
  const cursorOut = q(`output[for="${uid}-t"] samp`);
  const playBtn = q('[data-act=play]');
  const live = q('[data-live]');
  const temperaturePlot = q('[data-plot=T]');
  const concentrationPlot = q('[data-plot=C]');
  const instrument = mountConsole(el.parentElement.querySelector('[data-console]'), q('.console-log'));
  const telemetry = ['T', 'Tr', 'C', 'Q'].map(key => q(`[data-readout=${key}]`));
  const alarm = q('[data-readout=A]');
  const summary = q('[data-out]');
  const outputs = controls.map(c => q(`output[for="${uid}-${c.key}"] samp`));
  let plotWidth = temperaturePlot.clientWidth || 480;
  let run = null;
  let timer = 0;
  let playing = false;
  let visible = true;
  let runFinish = null;

  const fmt = (c, v) => (+v).toFixed(c.digits) + (c.unit ? ' ' + c.unit : '');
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
  function drawPlots(t, tripped) {
    const tickEvery = +cursor.max > 100 ? 100 : +cursor.max > 40 ? 10 : 5;
    const tmax = Math.max(tickEvery, Math.ceil(+cursor.max / tickEvery) * tickEvery);
    const base = {ts: run.t, tmax, tickEvery, cursor: Math.min(t, run.t[run.t.length - 1]), limits: []};
    const event = tripped ? {...run.interlock, time: run.alarmAt, temperature: run.reactor.at(-1)} : null;
    temperaturePlot.innerHTML = plotSvg({...base, lo: 270, hi: 390, ticks: [280, 300, 320, 340, 360, 380],
      event, label: `Reactor temperature in kelvin against time in seconds${event ? `; ${event.label} at ${event.time.toFixed(1)} seconds` : ''}`,
      limits: [{v: k.warning_K, label: 'warning 350 K'}, {v: k.trip_K, label: 'trip 385 K'}],
      series: [{ys: run.reactor, cls: 'l2'}, {ys: run.sensor, cls: 'l1'}]}, plotWidth);
    concentrationPlot.innerHTML = plotSvg({...base, lo: 0, hi: 6, ticks: [0, 1, 2, 3, 4, 5, 6],
      label: 'Reactant concentration in moles per litre against time in seconds',
      series: [{ys: run.conc, cls: 'l1'}]}, plotWidth);
  }
  function draw() {
    const t = +cursor.value;
    const i = index(t);
    const tripped = run.alarmAt !== null && i === run.t.length - 1;
    drawPlots(t, tripped);
    const values = [run.sensor[i].toFixed(2), run.reactor[i].toFixed(2), run.conc[i].toFixed(3), run.heat[i].toFixed(0)];
    telemetry.forEach((node, j) => { node.textContent = values[j]; });
    alarm.textContent = tripped ? `Thermal interlock · ${run.alarmAt.toFixed(1)} s` : 'Thermal interlock: clear';
    cursor.setAttribute('aria-valuetext', `${run.t[i].toFixed(1)} s`);
    cursorOut.textContent = `${run.t[i].toFixed(1)} s`;
    instrument.time(run.t[i]);
    instrument.state(playing ? 'Running' : tripped ? 'Interlock' : t >= +cursor.max ? 'Complete' : t === 0 ? 'Ready' : 'Paused');
    summary.textContent = playing ? 'Reading the simulated run.' : t >= +cursor.max ? run.summary : '';
  }
  function simulate() {
    const s = setting();
    const sim = makeSim(k, s);
    const step = advance(sim, k.budget_s);
    const reactor = step.y.map(v => v[1]);
    const alarm = sim.warning ? step.t[step.t.length - 1] : null;
    run = {t: step.t, reactor, sensor: step.y.map(v => v[2]), conc: step.y.map(v => v[0]),
      heat: reactor.map(v => jacketHeat(k, v, s.coolant_K, s.jacket_duty)), alarmAt: alarm,
      interlock: sim.warning ? describeInterlock(sim.warning, k) : null};
    const last = step.t.length - 1;
    const end = Math.floor(step.t[last]);
    cursor.max = String(step.t[last] > end ? end + 1 : end);
    const snap = snapshot(sim);
    let text;
    if (sim.warning) {
      text = `${run.interlock.reason}. Sensor: ${snap.T.toFixed(2)} K.`;
    } else {
      text = `No alarm in ${step.t[last].toFixed(0)} s. The sensor reads ${snap.T.toFixed(2)} K and C_A is ${snap.C_A.toFixed(2)} mol/L at the end.`;
    }
    run.summary = text;
  }
  const elapsed = () => run.t[index(+cursor.value)];
  const outcome = () => run.alarmAt === null ? 'Run complete' : 'Alarm latched';

  function refresh(announce) {
    controls.forEach((c, i) => {
      const value = fmt(c, sliders[c.key].value);
      outputs[i].textContent = value;
      sliders[c.key].setAttribute('aria-valuetext', value);
    });
    stop('Settings changed');
    simulate();
    cursor.value = cursor.max;
    draw();
    if (announce) live.textContent = run.summary;
  }

  function stop(result) {
    playing = false;
    clearInterval(timer);
    timer = 0;
    runFinish?.(result);
    runFinish = null;
    playBtn.textContent = 'Run reactor';
  }

  function complete() {
    stop(outcome());
    if (run.interlock) instrument.record(run.alarmAt, 'thermal_interlock', run.interlock.result, null);
    draw();
    live.textContent = run.summary;
  }

  function play() {
    if (+cursor.value >= +cursor.max) cursor.value = '0';
    runFinish = instrument.record(elapsed(), 'run_reactor()', 'Running', 'run_reactor');
    playing = true;
    playBtn.textContent = 'Pause';
    if (reduced.matches) {
      cursor.value = cursor.max;
      complete();
      return;
    }
    draw();
    const stepSize = Math.max(1, Math.ceil(+cursor.max / 120));
    timer = setInterval(() => {
      if (!visible) return;
      cursor.value = String(Math.min(+cursor.max, +cursor.value + stepSize));
      if (+cursor.value >= +cursor.max) complete();
      else draw();
    }, 60);
  }
  const apply = values => {
    for (const c of controls) sliders[c.key].value = String(+(values[c.key] * c.divisor).toFixed(4));
  };
  const mark = active => {
    root.querySelectorAll('[data-preset]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.preset === active)));
  };
  const controlFor = input => controls.find(c => sliders[c.key] === input);
  root.addEventListener('input', e => {
    if (e.target === cursor) { stop('Cursor moved'); draw(); }
    else if (controlFor(e.target)) { mark(''); refresh(false); }
  });
  root.addEventListener('change', e => {
    if (e.target === cursor) {
      instrument.record(elapsed(), 'seek()', 'Sample selected', 'seek');
      return;
    }
    const c = controlFor(e.target);
    if (c) {
      instrument.record(0, `set_${c.key}(${fmt(c, e.target.value)})`, outcome(), `set_${c.key}`);
      live.textContent = run.summary;
    }
  });
  root.addEventListener('click', e => {
    const b = e.target.closest('button');
    if (!b) return;
    if (b.dataset.preset !== undefined) {
      apply(data.presets[+b.dataset.preset].setting);
      mark(b.dataset.preset);
      refresh(true);
      instrument.record(0, `apply_preset(${data.presets[+b.dataset.preset].name})`, outcome(), 'apply_preset');
    } else if (b.dataset.act === 'play') {
      if (playing) {
        stop('Paused');
        draw();
        instrument.record(elapsed(), 'pause()', 'Paused', 'pause');
      } else play();
    } else if (b.dataset.act === 'start') {
      stop('Reset');
      cursor.value = '0';
      draw();
      instrument.record(0, 'rewind()', 'Ready', 'rewind');
    }
  });
  const watcher = 'IntersectionObserver' in window
    ? new IntersectionObserver(entries => {
      visible = entries[entries.length - 1].isIntersecting;
      if (!visible && playing) { stop('Paused'); draw(); }
    })
    : null;
  if (watcher) watcher.observe(root);
  const openingPreset = 1; // Weak jacket: the reading rises before the thermal alarm stops the run.
  apply(data.presets[openingPreset].setting);
  mark(String(openingPreset));
  refresh(false);
  instrument.record(0, 'simulate_reactor()', outcome(), 'simulate_reactor');
  const plotObserver = new ResizeObserver(([entry]) => {
    const width = Math.round(entry.contentRect.width);
    if (width < 100 || width === plotWidth) return;
    plotWidth = width;
    draw();
  });
  plotObserver.observe(temperaturePlot);
  return () => {
    stop('Stopped');
    if (watcher) watcher.disconnect();
    plotObserver.disconnect();
    el.replaceChildren();
  };
}
