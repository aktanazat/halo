// Lab OS instrument replay: recorded simulated episode, instrument panel beside the agent's action log.
// All instruments, data and replays are simulated. No real hardware was used.
const DISCLOSURE = 'All instruments, data and replays are simulated. No real hardware was used.';
const SVG = 'http://www.w3.org/2000/svg';
const SPLIT = 0.3;
const ARM_NOTE = { tuned: 'preliminary checkpoint, TRAIN-panel seed', base: 'untuned base model' };
let uid = 0;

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

const num = (v) => Number(v.toPrecision(5)).toString();
function fmt(v) {
  if (v == null) return 'none';
  if (typeof v === 'number') return num(v);
  if (typeof v === 'boolean') return v ? 'yes' : 'no';
  if (typeof v === 'object') return JSON.stringify(v);
  return String(v);
}
const clip = (text, n) => (text.length > n ? text.slice(0, n - 1) + '\u2026' : text);
const fmtArgs = (args) => {
  const list = Object.entries(args || {});
  return list.length ? clip(list.map(([k, v]) => `${k}=${fmt(v)}`).join(' '), 120) : 'no arguments';
};
const tickText = (v) => {
  if (v === 0) return '0';
  const a = Math.abs(v);
  return a < 0.01 || a >= 10000 ? v.toExponential(1).replace('.0e', 'e') : Number(v.toPrecision(3)).toString();
};
function niceTicks(lo, hi, count) {
  const span = hi - lo || 1;
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((x) => x >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}
const span = (values, pad) => {
  let lo = Math.min(...values);
  let hi = Math.max(...values);
  if (!(hi > lo)) { lo -= 0.5; hi += 0.5; }
  const p = (hi - lo) * pad;
  return [lo - p, hi + p];
};
const ease = (t) => 1 - (1 - t) ** 3;

function makeChart({ title, xl, yl, xd, yd }) {
  const W = 320, H = 210, L = 56, R = 10, T = 10, B = 44;
  const sx = (v) => L + ((v - xd[0]) / (xd[1] - xd[0] || 1)) * (W - L - R);
  const sy = (v) => H - B - ((v - yd[0]) / (yd[1] - yd[0] || 1)) * (H - T - B);
  const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', cls: 'lo-svg', 'aria-label': title });
  for (const v of niceTicks(xd[0], xd[1], 4)) {
    svg.append(s('line', { x1: sx(v), x2: sx(v), y1: T, y2: H - B, cls: 'lo-grid' }),
      s('text', { x: sx(v), y: H - B + 12, 'text-anchor': 'middle', cls: 'lo-tick', text: tickText(v) }));
  }
  for (const v of niceTicks(yd[0], yd[1], 4)) {
    svg.append(s('line', { x1: L, x2: W - R, y1: sy(v), y2: sy(v), cls: 'lo-grid' }),
      s('text', { x: L - 5, y: sy(v) + 3, 'text-anchor': 'end', cls: 'lo-tick', text: tickText(v) }));
  }
  svg.append(
    s('rect', { x: L, y: T, width: W - L - R, height: H - T - B, cls: 'lo-frame' }),
    s('text', { x: (L + W - R) / 2, y: H - 4, 'text-anchor': 'middle', cls: 'lo-axis', text: xl }),
    s('text', { x: 11, y: (T + H - B) / 2, 'text-anchor': 'middle', transform: `rotate(-90 11 ${(T + H - B) / 2})`, cls: 'lo-axis', text: yl }));
  const g = s('g');
  const empty = s('text', { x: (L + W - R) / 2, y: (T + H - B) / 2, 'text-anchor': 'middle', cls: 'lo-empty', text: 'No readback yet' });
  svg.append(g, empty);
  const note = h('span', { cls: 'lo-note' });
  const fig = h('figure', { cls: 'lo-fig' }, h('figcaption', {}, h('span', { text: title }), note), svg);
  return {
    fig, g, sx, sy, W, H, L, R, T, B,
    set(status, hasData) {
      note.textContent = status;
      empty.style.visibility = hasData ? 'hidden' : 'visible';
      svg.setAttribute('aria-label', `${title}. ${status}`);
    },
  };
}
const polyline = (pts, cls) => s('polyline', { points: pts.join(' '), cls });

// All instruments, data and replays are simulated. No real hardware was used.
const traceCache = new WeakMap();
const SPEC = {
  title: 'Potentiostat characterisation',
  gauges: [
    { lo: 'E_min_V', hi: 'E_max_V', label: 'Potential window', unit: 'V' },
    { key: 'scan_rate_V_s', label: 'Scan rate', unit: 'V/s' },
    { key: 'compensation_fraction', label: 'Compensation fraction', unit: '' },
    { key: 'ocp_V', label: 'Open circuit potential', unit: 'V' },
  ],
  flags: [
    { key: 'output_enabled', label: 'output on' },
    { key: 'counter_connected', label: 'counter connected' },
    { key: 'compliance_tripped', label: 'compliance tripped' },
  ],
  init(host, armList) {
    const steps = armList.flatMap((a) => a.steps);
    const cvs = steps.filter((st) => st.measure && st.measure.current_A).map((st) => st.measure);
    const eis = steps.filter((st) => st.measure && st.measure.Z_real_ohm).map((st) => st.measure);
    const cv = makeChart({
      title: 'Voltammogram', xl: 'Potential (V)', yl: 'Current (A)',
      xd: cvs.length ? span(cvs.flatMap((m) => m.potential_V), 0.03) : [0, 1], yd: cvs.length ? span(cvs.flatMap((m) => m.current_A), 0.06) : [0, 1],
    });
    const nyq = makeChart({
      title: 'Impedance, Nyquist', xl: 'Real impedance (ohm)', yl: 'Negative imaginary (ohm)',
      xd: eis.length ? span([0, ...eis.flatMap((m) => m.Z_real_ohm)], 0.05) : [0, 1], yd: eis.length ? span([0, ...eis.flatMap((m) => m.Z_imag_ohm.map((v) => -v))], 0.06) : [0, 1],
    });
    host.append(cv.fig, nyq.fig);
    const cvPts = (st) => {
      if (!traceCache.has(st)) traceCache.set(st, st.measure.potential_V.map((x, i) => `${cv.sx(x).toFixed(2)},${cv.sy(st.measure.current_A[i]).toFixed(2)}`));
      return traceCache.get(st);
    };
    return {
      update(list, n, p) {
        cv.g.replaceChildren();
        nyq.g.replaceChildren();
        const scans = [];
        const spectra = [];
        for (let i = 0; i < n; i++) {
          const m = list[i].measure;
          if (m && m.current_A) scans.push(i);
          if (m && m.Z_real_ohm) spectra.push(i);
        }
        scans.forEach((idx, j) => {
          const pts = cvPts(list[idx]);
          const newest = j === scans.length - 1;
          const count = newest && idx === n - 1 ? Math.max(2, Math.ceil(pts.length * p)) : pts.length;
          cv.g.append(polyline(pts.slice(0, count), newest ? 'lo-line' : 'lo-line lo-old'));
        });
        spectra.forEach((idx, j) => {
          const m = list[idx].measure;
          const total = m.Z_real_ohm.length;
          const count = idx === n - 1 ? Math.max(1, Math.ceil(total * p)) : total;
          for (let i = 0; i < count; i++) {
            nyq.g.append(s('circle', { cx: nyq.sx(m.Z_real_ohm[i]), cy: nyq.sy(-m.Z_imag_ohm[i]), r: 2.4, cls: j === spectra.length - 1 ? 'lo-dot' : 'lo-dot-old' }));
          }
        });
        cv.set(scans.length ? `${scans.length} scans recorded, ${list[scans[scans.length - 1]].measure.current_A.length} points each` : 'no scan yet', scans.length > 0);
        nyq.set(spectra.length ? `${spectra.length} spectrum recorded, ${list[spectra[spectra.length - 1]].measure.Z_real_ohm.length} frequencies` : 'no spectrum yet', spectra.length > 0);
      },
    };
  },
};
export function mount(el, data) {
  const reduceQuery = matchMedia('(prefers-reduced-motion: reduce)');
  const arms = data.arms;
  const armKeys = ['tuned', 'base'].filter((k) => arms[k]);
  const label = (k) => arms[k].name;
  const stepsOf = () => arms[armKey].steps;
  const isRead = (st) => st.tool.startsWith('read_');
  const hasTrace = (st) => st.measure && Object.values(st.measure).some((v) => Array.isArray(v) && v.length > 8);

  let armKey = armKeys[0];
  let pos = 0;
  let frac = 1;
  let speed = 1;
  let want = false;
  let visible = false;
  let touched = false;
  let raf = 0;
  let last = 0;
  let lastKey = '';

  // domains for gauges come from every recorded panel in both arms, so bars keep a fixed scale
  const panels = armKeys.flatMap((k) => [arms[k].initial, ...arms[k].steps.map((st) => st.panel)]).filter(Boolean);
  const gaugeEls = SPEC.gauges.map((g) => {
    const vals = g.lo ? panels.flatMap((p) => [p[g.lo], p[g.hi]]) : panels.map((p) => p[g.key]);
    const nums = vals.filter((v) => typeof v === 'number');
    let dom;
    if (g.lo) dom = span(nums, 0.08);
    else {
      const limits = g.limit ? panels.map((p) => p[g.limit]).filter((v) => typeof v === 'number') : [];
      dom = [Math.min(0, ...nums), Math.max(0, ...nums, ...limits)];
      if (!(dom[1] > dom[0])) dom = [0, 1];
    }
    const pos01 = (v) => (v - dom[0]) / (dom[1] - dom[0]);
    const value = h('span');
    const fill = h('i', { cls: 'lo-fill' });
    const track = h('div', { cls: 'lo-track', 'aria-hidden': 'true' }, fill);
    let limitEl;
    if (g.limit) track.append((limitEl = h('i', { cls: 'lo-limit' })));
    const row = h('div', {}, h('div', { cls: 'lo-g-row' }, h('span', { text: g.label }), value), track);
    return { g, row, value, fill, limitEl, pos01 };
  });
  const flagEls = SPEC.flags.map((f) => ({ f, el: h('li') }));

  const armButtons = armKeys.map((k) => h('button', { type: 'button', 'aria-pressed': String(k === armKey), text: label(k) }));
  const armNote = h('p', { cls: 'lo-armnote' });
  const showArm = () => { armNote.textContent = `Showing: ${label(armKey)} (${ARM_NOTE[armKey] || 'recorded model'})`; };
  showArm();
  const live = h('p', { cls: 'lo-sr', role: 'status', 'aria-live': 'polite' });
  const phase = ['sees', 'checks', 'acts'].map((k, i) => h('li', {}, h('b', { text: ['Sees', 'Checks', 'Acts'][i] }),
    ['reads the panel', 'limits, warnings, budget', 'sets, runs, submits'][i]));
  const stepBox = h('div', { cls: 'lo-step' });
  const counts = ['Reads', 'Actions', 'Refused', 'Warnings'].map((k) => [k, h('dd', { text: '0' })]);
  const logEl = h('ol', { cls: 'lo-log', 'aria-label': 'Recorded action log', tabindex: '0' });
  const plotsEl = h('div', { cls: 'lo-plots' });
  const outBox = h('div', { cls: 'lo-out' });
  const scrub = h('input', { cls: 'lo-scrub', type: 'range', min: '0', max: '0', value: '0', step: '1', 'aria-label': 'Replay position, step' });
  const bBack = h('button', { type: 'button', text: 'Back' });
  const bPlay = h('button', { type: 'button', text: 'Play' });
  const bNext = h('button', { type: 'button', text: 'Next step' });
  const bReset = h('button', { type: 'button', text: 'Restart' });
  const speedButtons = [1, 2, 4].map((v) => h('button', { type: 'button', 'aria-pressed': String(v === 1), 'aria-label': `Speed ${v} times`, text: `${v}\u00d7` }));
  const plotApi = SPEC.init(plotsEl, armKeys.map((k) => arms[k]));

  const root = h('div', { cls: 'lo', role: 'group', 'aria-label': `${SPEC.title} replay` },
    h('div', { cls: 'lo-top' }, h('span', { cls: 'lo-tag', text: data.label }), h('div', { cls: 'lo-arms', role: 'group', 'aria-label': 'Recorded model' }, armButtons)),
    armNote,
    h('p', { cls: 'lo-goal', text: `Goal: ${data.goal}` }),
    h('p', { cls: 'lo-prov', text: data.provenance }),
    h('div', { cls: 'lo-main' },
      h('div', { cls: 'lo-card', role: 'group', 'aria-label': 'Instrument panel' },
        h('h3', { cls: 'lo-h', text: 'Instrument panel, last readback' }),
        h('div', { cls: 'lo-gauges' }, gaugeEls.map((g) => g.row)),
        h('ul', { cls: 'lo-flags', 'aria-label': 'Panel flags' }, flagEls.map((f) => f.el)),
        plotsEl),
      h('div', { cls: 'lo-card', role: 'group', 'aria-label': 'Control loop' },
        h('h3', { cls: 'lo-h', text: 'Agent control loop' }),
        h('ol', { cls: 'lo-loop', 'aria-label': 'Loop phases' }, phase),
        stepBox,
        h('dl', { cls: 'lo-counts' }, counts.map(([k, dd]) => h('div', {}, h('dt', { text: k }), dd))),
        logEl)),
    h('div', { cls: 'lo-ctl' }, bReset, bBack, bPlay, bNext, h('div', { cls: 'lo-speed', role: 'group', 'aria-label': 'Replay speed' }, speedButtons), scrub),
    outBox,
    h('p', { cls: 'lo-fine', text: `${DISCLOSURE} Trace motion between recorded states is replay easing, not additional data.` }),
    live);
  el.replaceChildren(root);

  let rows = [];
  function buildLog() {
    lastKey = '';
    rows = stepsOf().map((st, i) => {
      const res = h('span', { cls: 'lo-res' });
      const li = h('li', { hidden: true, 'data-kind': isRead(st) ? 'sees' : 'acts' },
        h('span', { cls: 'lo-n', text: String(i + 1).padStart(2, '0') }),
        h('span', { cls: 'lo-kind', text: isRead(st) ? 'sees' : 'acts' }),
        h('span', { cls: 'lo-what' }, h('code', { text: st.tool }), ' ', fmtArgs(st.args), res));
      return { li, res };
    });
    logEl.replaceChildren(...rows.map((r) => r.li));
    scrub.max = String(rows.length);
  }

  function summary(st) {
    if (!st.ok) return `Refused by the simulator: ${st.error}`;
    const parts = [st.budget == null ? 'Accepted' : `Accepted, budget remaining ${fmt(st.budget)}`];
    if (st.message) parts.push(st.message);
    if (st.measure) {
      for (const [k, v] of Object.entries(st.measure)) {
        if (Array.isArray(v) && v.length > 8) parts.push(`${k}: ${v.length} points`);
        else if (v && typeof v === 'object' && !Array.isArray(v)) continue;
        else parts.push(`${k}=${fmt(v)}`);
      }
    }
    return clip(parts.join('. '), 260);
  }

  function panelAt(n) {
    const list = stepsOf();
    for (let i = n - 1; i >= 0; i--) if (list[i].panel) return list[i].panel;
    return arms[armKey].initial;
  }

  function render() {
    const list = stepsOf();
    const N = list.length;
    const done = pos > 0 && frac >= SPLIT ? pos : Math.max(0, pos - 1);
    const progress = pos > 0 && frac >= SPLIT ? ease(Math.min(1, (frac - SPLIT) / (1 - SPLIT))) : 1;
    const cur = pos > 0 ? list[pos - 1] : null;
    const readback = pos > 0 && frac >= SPLIT;
    const panel = panelAt(done);
    plotApi.update(list, done, progress, armKey);
    const key = `${armKey}|${pos}|${readback}|${frac >= 1}|${want}`;
    if (key !== lastKey) {
    lastKey = key;
    for (const { g, value, fill, limitEl, pos01 } of gaugeEls) {
      if (g.lo) {
        const a = panel[g.lo], b = panel[g.hi];
        value.textContent = `${fmt(a)} to ${fmt(b)} ${g.unit || ''}`.trim();
        const x0 = Math.max(0, pos01(a));
        fill.style.transform = `translateX(${x0 * 100}%) scaleX(${Math.max(0.01, Math.min(1, pos01(b)) - x0)})`;
        continue;
      }
      const v = panel[g.key];
      value.textContent = (typeof v === 'number' ? `${fmt(v)} ${g.unit || ''}` : fmt(v)).trim();
      if (typeof v === 'number') {
        const z = pos01(0), p = pos01(v);
        fill.style.transform = `translateX(${Math.min(z, p) * 100}%) scaleX(${Math.max(0.005, Math.abs(p - z))})`;
      } else fill.style.transform = 'scaleX(0)';
      if (limitEl && typeof panel[g.limit] === 'number') {
        limitEl.style.left = `calc(${pos01(panel[g.limit]) * 100}% - 1px)`;
        value.textContent += ` (limit ${fmt(panel[g.limit])})`;
      }
    }
    for (const { f, el: li } of flagEls) li.textContent = `${f.label}: ${fmt(panel[f.key])}`;

    const lit = !cur ? -1 : !readback ? (isRead(cur) ? 0 : 2) : 1;
    phase.forEach((li, i) => (i === lit ? li.setAttribute('aria-current', 'step') : li.removeAttribute('aria-current')));

    const tally = { Reads: 0, Actions: 0, Refused: 0, Warnings: 0 };
    for (let i = 0; i < done; i++) {
      const st = list[i];
      if (isRead(st)) tally.Reads++; else tally.Actions++;
      if (!st.ok) tally.Refused++;
      tally.Warnings += st.warnings.length;
    }
    for (const [k, dd] of counts) dd.textContent = String(tally[k]);

    rows.forEach((r, i) => {
      r.li.hidden = i >= pos;
      const shown = i < done;
      r.li.removeAttribute('aria-current');
      r.li.dataset.res = shown ? (list[i].ok ? 'ok' : 'refused') : 'pending';
      r.res.textContent = shown ? summary(list[i]) : 'waiting for readback';
    });
    if (pos > 0) rows[pos - 1].li.setAttribute('aria-current', 'true');
    stepBox.replaceChildren(...(cur ? [
      h('p', { cls: 'lo-meta', text: `Step ${pos} of ${N}, ${isRead(cur) ? 'sees' : 'acts'}` }),
      h('p', {}, h('span', { cls: 'lo-tool', text: cur.tool })),
      h('p', { cls: 'lo-args', text: fmtArgs(cur.args) }),
      h('p', { text: readback ? summary(cur) : 'Waiting for the simulator readback.' }),
      ...(readback ? cur.warnings.map((w) => h('p', { cls: 'lo-meta', text: `Warning: ${w}` })) : []),
    ] : [h('p', { cls: 'lo-meta', text: `Step 0 of ${N}` }), h('p', { text: 'Initial recorded panel. Press Play or Next step to replay the episode.' })]));
    logEl.scrollTop = logEl.scrollHeight;


    scrub.value = String(pos);
    scrub.setAttribute('aria-valuetext', pos ? `Step ${pos} of ${N}, ${cur.tool}` : `Before step 1 of ${N}`);

    const arm = arms[armKey];
    const end = pos === N && frac >= 1;
    outBox.replaceChildren(...(end ? [
      h('p', { text: `Recorded outcome for ${arm.name}: ${arm.passed ? 'passed' : 'did not pass'}. Safety violations ${arm.safety_violations}. Faults recovered ${arm.faults_recovered} of ${arm.faults_detected}.` }),
      ...(arm.reason ? [h('p', { cls: 'lo-meta', text: arm.reason })] : []),
    ] : [h('p', { cls: 'lo-meta', text: 'The recorded outcome appears at the last step.' })]));
    bBack.disabled = pos === 0;
    bNext.disabled = pos === N && frac >= 1;
    bPlay.textContent = want ? 'Pause' : pos === N && frac >= 1 ? 'Replay' : 'Play';
    }
  }

  const announce = () => {
    const list = stepsOf();
    live.textContent = pos ? `Step ${pos} of ${list.length}: ${list[pos - 1].tool}. ${summary(list[pos - 1])}` : 'Replay at start.';
  };
  const dwell = () => {
    const st = pos > 0 ? stepsOf()[pos - 1] : null;
    return (st && hasTrace(st) ? 2600 : 1100) / speed;
  };
  const running = () => want && visible && !document.hidden && !reduceQuery.matches;
  function loop(ts) {
    raf = 0;
    if (!running()) return;
    const dt = last ? Math.min(100, ts - last) : 0;
    last = ts;
    frac += dt / dwell();
    if (frac >= 1) {
      if (pos < stepsOf().length) { pos += 1; frac = 0; } else { frac = 1; want = false; }
    }
    render();
    if (running()) raf = requestAnimationFrame(loop);
  }
  function sync() {
    last = 0;
    if (running() && !raf) raf = requestAnimationFrame(loop);
    if (!running() && raf) { cancelAnimationFrame(raf); raf = 0; }
  }
  function jump(n) {
    want = false;
    touched = true;
    pos = Math.max(0, Math.min(stepsOf().length, n));
    frac = 1;
    sync();
    render();
    announce();
  }
  function setArm(k) {
    armKey = k;
    showArm();
    armButtons.forEach((b, i) => b.setAttribute('aria-pressed', String(armKeys[i] === k)));
    buildLog();
    pos = reduceQuery.matches ? stepsOf().length : 0;
    frac = 1;
    want = !reduceQuery.matches;
    sync();
    render();
    announce();
  }

  armButtons.forEach((b, i) => b.addEventListener('click', () => { touched = true; setArm(armKeys[i]); }));
  bBack.addEventListener('click', () => jump(pos - 1));
  bNext.addEventListener('click', () => jump(pos + 1));
  bReset.addEventListener('click', () => jump(0));
  scrub.addEventListener('input', () => jump(Number(scrub.value)));
  bPlay.addEventListener('click', () => {
    touched = true;
    if (want) want = false;
    else {
      if (pos === stepsOf().length && frac >= 1) { pos = 0; frac = 1; }
      want = true;
    }
    sync();
    render();
  });
  speedButtons.forEach((b, i) => b.addEventListener('click', () => {
    speed = [1, 2, 4][i];
    speedButtons.forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
  }));
  const onVis = () => sync();
  document.addEventListener('visibilitychange', onVis);
  const onMotion = () => { jump(reduceQuery.matches ? stepsOf().length : pos); applyMotion(); };
  function applyMotion() {
    const still = reduceQuery.matches;
    bPlay.hidden = still;
    speedButtons.forEach((b) => (b.hidden = still));
    speedButtons[0].parentElement.hidden = still;
  }
  reduceQuery.addEventListener('change', onMotion);
  const io = typeof IntersectionObserver === 'function' ? new IntersectionObserver((entries) => {
    visible = entries.some((e) => e.isIntersecting);
    if (visible && !touched && !reduceQuery.matches && pos === 0) want = true;
    sync();
  }, { threshold: 0.3 }) : null;
  if (io) io.observe(root); else visible = true;

  applyMotion();
  buildLog();
  if (reduceQuery.matches) { pos = stepsOf().length; frac = 1; }
  else if (!io) want = true;
  render();
  sync();

  return () => {
    if (raf) cancelAnimationFrame(raf);
    io?.disconnect();
    document.removeEventListener('visibilitychange', onVis);
    reduceQuery.removeEventListener('change', onMotion);
    el.replaceChildren();
  };
}
