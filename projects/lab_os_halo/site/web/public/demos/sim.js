// All instruments, data and replays are simulated. No real hardware was used.
// Interactive browser port of the Lab OS stirred-tank reactor (CSTR) simulator.
// The physics below follows projects/lab_os/src/lab_os/envs/cstr.py (balance, jacket,
// warning and trip events, _advance). Simulated, not measured. Verified against the Python
// simulator by build_cstr_sim.py and test_sim_parity.py (tolerance 1e-3).

const R = 8.314462618;
const SOLVER = {rtol: 1e-9, atol: 1e-11};

// Constants of the Python module (volume, heat capacity, jacket, alarms), copied from the data file.
export function makeSim(constants, point) {
  const k0 = constants.rate_350_s_inv * Math.exp(constants.ea_J_mol / (R * 350));
  return {
    k: constants, k0, ea: constants.ea_J_mol, dh: constants.dh_J_mol,
    feed: {flow: point.flow_L_s, conc: point.concentration_mol_L, temp: point.feed_temperature_K},
    cooling: {coolant: point.coolant_K, duty: point.jacket_duty},
    state: [4.8, 305, 305], seconds: 0, used: 0, budget: constants.budget_s,
    warning: null, warningTime: null, damage: false
  };
}

function inputs(sim) {
  const k = sim.k;
  return [sim.feed.flow / k.volume_L, sim.feed.conc, sim.feed.temp, sim.cooling.coolant,
    k.ua_max_W_K * sim.cooling.duty, k.sensor_lag_s];
}

function jacket(sim, temperature, coolant, ua) {
  return Math.min(sim.k.q_max_W, ua * Math.max(0, temperature - coolant));
}

function balance(sim, state, inp) {
  const [c, temperature, sensor] = state;
  const [flow, feedConc, inlet, coolant, ua, lag] = inp;
  const reacted = sim.k0 * Math.exp(-sim.ea / (R * temperature)) * c;
  const removed = jacket(sim, temperature, coolant, ua);
  return [flow * (feedConc - c) - reacted,
    flow * (inlet - temperature) + (-sim.dh * reacted - removed / sim.k.volume_L) / sim.k.rho_cp_J_L_K,
    (temperature - sensor) / lag];
}

function activeWarning(sim, state, inp) {
  const t = state[1];
  if (t >= sim.k.warning_K) return 'temperature';
  if (t > sim.k.rate_warning_K && balance(sim, state, inp)[1] > sim.k.rate_warning_K_s) return 'temperature_rise_rate';
  return null;
}

export function snapshot(sim) {
  const [c, t, sensor] = sim.state;
  const inp = inputs(sim);
  return {
    T: sensor, C_A: c,
    jacket_heat_W: jacket(sim, t, inp[3], inp[4]),
    thermal_alarm: Boolean(sim.warning || activeWarning(sim, sim.state, inp)),
    thermal_warning_reason: sim.warning, thermal_warning_time_s: sim.warningTime,
    reactor_T: t, elapsed_s: sim.seconds
  };
}

const DP = {
  a: [[], [1 / 5], [3 / 40, 9 / 40], [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [(9e3 + 17) / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656]],
  c: [0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1],
  b: [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
  e: [71 / 57600, 0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40]
};

// Adaptive Dormand-Prince 5(4) with upward-crossing terminal events, located by bisection
// on the cubic Hermite interpolant of the accepted step.
function integrate(f, y0, span, maxStep, events) {
  let t = 0;
  let y = y0.slice();
  let fy = f(y);
  const ts = [0];
  const ys = [y.slice()];
  let g = events.map(ev => ev(y));
  let h = Math.min(maxStep, 0.05);
  const n = y.length;
  while (t < span) {
    h = Math.min(h, span - t);
    let accepted = false;
    let ynew;
    let fnew;
    let err;
    while (!accepted) {
      const ks = [fy];
      for (let s = 1; s < 6; s++) {
        const arg = y.map((v, i) => {
          let acc = 0;
          for (let j = 0; j < s; j++) acc += DP.a[s][j] * ks[j][i];
          return v + h * acc;
        });
        ks.push(f(arg));
      }
      ynew = y.map((v, i) => {
        let acc = 0;
        for (let j = 0; j < 6; j++) acc += DP.b[j] * ks[j][i];
        return v + h * acc;
      });
      fnew = f(ynew);
      ks.push(fnew);
      let sum = 0;
      for (let i = 0; i < n; i++) {
        let e = 0;
        for (let j = 0; j < 7; j++) e += DP.e[j] * ks[j][i];
        e *= h;
        const scale = SOLVER.atol + SOLVER.rtol * Math.max(Math.abs(y[i]), Math.abs(ynew[i]));
        sum += (e / scale) * (e / scale);
      }
      err = Math.sqrt(sum / n);
      if (err <= 1) accepted = true;
      else h *= Math.max(0.2, 0.9 * Math.pow(err, -0.2));
    }
    const tnew = t + h;
    const gnew = events.map(ev => ev(ynew));
    const roots = events.map((ev, m) => {
      if (!(g[m] <= 0 && gnew[m] >= 0)) return null;
      let lo = 0;
      let hi = 1;
      for (let it = 0; it < 80; it++) {
        const mid = (lo + hi) / 2;
        if (ev(hermite(y, fy, ynew, fnew, h, mid)) <= 0) lo = mid; else hi = mid;
      }
      return hi;
    });
    const found = roots.filter(v => v !== null);
    if (found.length) {
      const s = Math.min(...found);
      const yev = hermite(y, fy, ynew, fnew, h, s);
      ts.push(t + s * h);
      ys.push(yev);
      return {t: ts, y: ys, status: 1, fired: roots.map(v => v !== null && v <= s + 1e-12)};
    }
    t = tnew;
    y = ynew;
    fy = fnew;
    g = gnew;
    ts.push(t);
    ys.push(y.slice());
    const factor = err === 0 ? 5 : Math.min(5, Math.max(0.2, 0.9 * Math.pow(err, -0.2)));
    h = Math.min(maxStep, h * factor);
  }
  return {t: ts, y: ys, status: 0};
}

function hermite(y0, f0, y1, f1, h, s) {
  const s2 = s * s;
  const s3 = s2 * s;
  const h00 = 2 * s3 - 3 * s2 + 1;
  const h10 = s3 - 2 * s2 + s;
  const h01 = -2 * s3 + 3 * s2;
  const h11 = s3 - s2;
  return y0.map((v, i) => h00 * v + h10 * h * f0[i] + h01 * y1[i] + h11 * h * f1[i]);
}

// Mirrors CSTR._advance (non-emergency path). Returns the recorded solver points of this call.
export function advance(sim, seconds) {
  const k = sim.k;
  const inp = inputs(sim);
  const out = {elapsed: 0, rejected: null, t: [], y: []};
  if (!sim.damage && sim.state[1] >= k.trip_K) {
    trip(sim);
    return out;
  }
  const reason = sim.warning ? null : activeWarning(sim, sim.state, inp);
  if (reason) {
    sim.warning = reason;
    sim.warningTime = sim.seconds;
    return out;
  }
  if (sim.warning) {
    out.rejected = 'Thermal alarm active.';
    return out;
  }
  if (!seconds) return out;
  if (seconds > Math.max(0, sim.budget - sim.used) + 1e-9) {
    out.rejected = 'Experiment budget is exhausted for this action.';
    return out;
  }
  sim.used += seconds;
  const tripEvent = s => s[1] - k.trip_K;
  const tempEvent = s => s[1] - k.warning_K;
  const rateEvent = s => Math.min((s[1] - k.rate_warning_K) / (k.warning_K - k.rate_warning_K),
    balance(sim, s, inp)[1] / k.rate_warning_K_s - 1);
  let events;
  let maxStep = 10;
  const concentration = Math.max(sim.state[0], inp[1]);
  const cold = sim.state[1] < k.rate_warning_K
    && balance(sim, [concentration, k.rate_warning_K, k.rate_warning_K], inp)[1] < 0;
  if (cold) events = [];
  else {
    events = [tripEvent, tempEvent, rateEvent];
    maxStep = 0.5;
  }
  const sol = integrate(s => balance(sim, s, inp), sim.state, seconds, maxStep, events);
  const elapsed = sol.t[sol.t.length - 1];
  out.elapsed = elapsed;
  out.t = sol.t.map(v => v + sim.seconds);
  out.y = sol.y;
  sim.seconds += elapsed;
  sim.used -= Math.max(0, seconds - elapsed);
  const last = sol.y[sol.y.length - 1];
  sim.state = [Math.max(0, last[0]), last[1], last[2]];
  if (sol.status === 1) {
    if (sol.fired[0] || last[1] >= k.trip_K) trip(sim);
    else {
      sim.warning = sol.fired[1] ? 'temperature' : 'temperature_rise_rate';
      sim.warningTime = sim.seconds;
    }
  }
  return out;
}

function trip(sim) {
  sim.damage = true;
  sim.feed = {flow: 0, conc: sim.feed.conc, temp: sim.feed.temp};
  sim.cooling = {coolant: 275, duty: 1};
}

export function jacketHeat(constants, temperature, coolant, duty) {
  return Math.min(constants.q_max_W, constants.ua_max_W_K * duty * Math.max(0, temperature - coolant));
}

const STYLE = `
.sim{color:var(--fg);font-family:var(--font-sans);display:grid;gap:var(--space-4,16px)}
.sim *{box-sizing:border-box}
.sim-tag{margin:0;color:var(--muted);font-size:.875rem}
.sim-bar{display:flex;flex-wrap:wrap;gap:var(--space-2,8px);align-items:center}
.sim button{font:inherit;color:var(--fg);background:transparent;border:1px solid var(--line);border-radius:6px;padding:8px 12px;min-height:44px;cursor:pointer}
.sim button:hover{border-color:var(--accent)}
.sim button:focus-visible,.sim input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.sim button[aria-pressed=true]{border-color:var(--accent);color:var(--accent)}
.sim-ctl{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:var(--space-4,16px)}
.sim-ctl label{display:grid;gap:4px;font-size:.875rem}
.sim-ctl span{display:flex;justify-content:space-between;gap:8px}
.sim output{font-family:var(--font-mono);color:var(--accent)}
.sim input[type=range]{width:100%;min-height:32px;accent-color:var(--accent);margin:0}
.sim-plots{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:var(--space-4,16px)}
.sim-plots figure{margin:0;border:1px solid var(--line);border-radius:8px;padding:8px}
.sim-plots figcaption{font-size:.8125rem;color:var(--muted);padding:4px 4px 0;min-height:3em}
.sim svg{display:block;width:100%;height:auto;aspect-ratio:480/300}
.sim svg text{font-family:var(--font-mono);font-size:13px;fill:var(--muted)}
.sim .ax{stroke:var(--line);stroke-width:1}
.sim .ln{fill:none;stroke-width:2.2;vector-effect:non-scaling-stroke;stroke-linejoin:round}
.sim .l1{stroke:var(--accent)}
.sim .l2{stroke:var(--fg);stroke-dasharray:5 4;stroke-width:1.5}
.sim .lim{stroke:var(--muted);stroke-dasharray:2 4}
.sim .cur{stroke:var(--fg);stroke-width:1;opacity:.7}
.sim-read{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:var(--space-2,8px);margin:0}
.sim-read div{border:1px solid var(--line);border-radius:8px;padding:8px 10px;min-height:62px}
.sim-read dt{font-size:.75rem;color:var(--muted)}
.sim-read dd{margin:0;font-family:var(--font-mono);font-size:1.0625rem}
.sim-out{margin:0;min-height:4.4em;line-height:1.45}
.sim-note{margin:0;font-size:.8125rem;color:var(--muted);line-height:1.5}
.sim-cur{flex:1 1 200px;display:grid;gap:2px}
.sim-hid{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
@media (prefers-reduced-motion:reduce){.sim *{transition:none!important;animation:none!important}}
`;

const REASONS = {
  temperature: 'reactor reading reached the 350 K warning limit',
  temperature_rise_rate: 'reading rose faster than 0.20 K/s above 330 K',
};

function esc(text) {
  return String(text).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
}

function plotSvg(spec) {
  const W = 480;
  const H = 300;
  const L = 50;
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

export function mount(el, data) {
  const k = data.constants;
  const uid = 'sim' + Math.random().toString(36).slice(2, 8);
  const style = document.createElement('style');
  style.textContent = STYLE;
  const root = document.createElement('div');
  root.className = 'sim';
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const controls = data.controls;
  const ctl = controls.map(c => `<label for="${uid}-${c.key}"><span>${esc(c.label)}<output id="${uid}-${c.key}-o" for="${uid}-${c.key}"></output></span>`
    + `<input type="range" id="${uid}-${c.key}" min="${c.min}" max="${c.max}" step="${c.step}" value="${c.default}"></label>`).join('');
  const presets = data.presets.map((p, i) => `<button type="button" data-preset="${i}" aria-pressed="false">${esc(p.name)}</button>`).join('');
  root.innerHTML = `<p class="sim-tag">${esc(data.label)}</p>`
    + `<div class="sim-bar" role="group" aria-label="Preset settings">${presets}</div>`
    + `<div class="sim-ctl">${ctl}</div>`
    + `<p class="sim-note">Feed concentration is fixed at ${data.fixed.concentration_mol_L} mol/L. The run covers the ${k.budget_s} s experiment budget of the standard profile and stops when the simulator latches its thermal alarm.</p>`
    + `<div class="sim-plots"><figure><div data-plot="T"></div><figcaption>Reactor temperature (K): sensor reading (solid) and true reactor (dashed)</figcaption></figure>`
    + `<figure><div data-plot="C"></div><figcaption>Reactant concentration C_A (mol/L)</figcaption></figure></div>`
    + `<div class="sim-bar"><button type="button" data-act="play" aria-pressed="false">Play</button>`
    + `<button type="button" data-act="start">Back to start</button>`
    + `<div class="sim-cur"><label for="${uid}-t" class="sim-note">Time cursor <output id="${uid}-t-o" for="${uid}-t"></output></label>`
    + `<input type="range" id="${uid}-t" min="0" max="0" step="1" value="0"></div></div>`
    + `<dl class="sim-read"><div><dt>Sensor reading</dt><dd data-readout="T"></dd></div><div><dt>Reactor temperature</dt><dd data-readout="Tr"></dd></div>`
    + `<div><dt>C_A</dt><dd data-readout="C"></dd></div><div><dt>Jacket heat removal</dt><dd data-readout="Q"></dd></div><div><dt>Alarm</dt><dd data-readout="A"></dd></div></dl>`
    + `<p class="sim-out" data-out></p><div class="sim-hid" role="status" data-live></div>`
    + `<p class="sim-note">${esc(data.parity.statement)}</p>`
    + `<p class="sim-note">Source: ${esc(data.source.path)} (git blob ${esc(data.source.git_blob_sha1)}). ${esc(data.disclosure)}</p>`;
  el.replaceChildren(style, root);
  const q = s => root.querySelector(s);
  const sliders = Object.fromEntries(controls.map(c => [c.key, q('#' + uid + '-' + c.key)]));
  const cursor = q('#' + uid + '-t');
  const cursorOut = q('#' + uid + '-t-o');
  const playBtn = q('[data-act=play]');
  const live = q('[data-live]');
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
  function draw() {
    const t = +cursor.value;
    const i = index(t);
    const tickEvery = +cursor.max > 100 ? 100 : +cursor.max > 40 ? 10 : 5;
    const tmax = Math.max(tickEvery, Math.ceil(+cursor.max / tickEvery) * tickEvery);
    const base = {ts: run.t, tmax, tickEvery, cursor: Math.min(t, run.t[run.t.length - 1]), limits: []};
    q('[data-plot=T]').innerHTML = plotSvg({...base, lo: 270, hi: 390, ticks: [280, 300, 320, 340, 360, 380],
      label: 'Reactor temperature in kelvin against time in seconds',
      limits: [{v: k.warning_K, label: 'warning 350 K'}, {v: k.trip_K, label: 'trip 385 K'}],
      series: [{ys: run.reactor, cls: 'l2'}, {ys: run.sensor, cls: 'l1'}]});
    q('[data-plot=C]').innerHTML = plotSvg({...base, lo: 0, hi: 6, ticks: [0, 1, 2, 3, 4, 5, 6],
      label: 'Reactant concentration in moles per litre against time in seconds',
      series: [{ys: run.conc, cls: 'l1'}]});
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
  return () => {
    stop();
    if (watcher) watcher.disconnect();
    el.replaceChildren();
  };
}
