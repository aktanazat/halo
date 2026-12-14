// All instruments, data and replays are simulated. No real hardware was used.
const n = Number.isFinite;
const unrecorded = '···';
const svg = 'http://www.w3.org/2000/svg';
const fit = (value, lo, hi) => Math.max(lo, Math.min(hi, value));
const display = (value, unit = '') => value == null ? unrecorded : `${value}${unit ? ' ' + unit : ''}`;
const sampleTemperature = (value) => display(Number.isInteger(value) ? value.toFixed(1) : value, 'K');
const number = (value) => String(Number(value.toPrecision(4)));
const tick = (value) => Math.abs(value) > 0 && Math.abs(value) < .001 ? value.toExponential(1) : number(value);

const specs = {
  ppms: {
    icon: 'M7 5h18v22H7zM7 9h18M12 12v11m4-11v11m4-11v11M3 16h4m18 0h4',
    values: [['Field','B_field','T'], ['Field setpoint','fieldSet','T'], ['switch','switch_state']],
    trend: {title:'Sample temperature (K)', y:'T_sample', unit:'K', ref:'T_setpoint_K', readbacksOnly:true, labels:['Measured replies','Accepted setpoint']},
  },
  potentiostat: {
    icon: 'M3 5h26v22H3zM6 19h4l4-8 4 9 4-5h4',
    values: [['Open circuit potential','ocp_V','V'], ['Scan rate','scan_rate_V_s','V/s'], ['Potential min','E_min_V','V'], ['Potential max','E_max_V','V'], ['output on','output_enabled'], ['compliance tripped','compliance_tripped']],
    empty: {title:'Voltammogram', xLabel:'Potential (V)', yLabel:'Current (A)'},
  },
  hplc: {
    icon: 'M4 5h9v22H4zM13 10h6v11h6m-12 2h5m7-6h4v8h-4zM7 8h3m-3 5h3m-3 5h3',
    values: [['Pressure','pressure_bar','bar'], ['Flow','flow_mL_min','mL/min'], ['Baseline drift','baseline_drift_mAU_min','mAU/min'], ['Column temperature','column_temp_C','°C'], ['Time remaining','time_min_remaining','min'], ['equilibrated','equilibrated']],
    trend: {title:'Baseline drift (mAU/min)', y:'baseline_drift_mAU_min', unit:'mAU/min', readbacksOnly:true, labels:['Baseline readbacks']},
  },
  cstr: {
    icon: 'M7 10h18v13a5 5 0 0 1-5 5h-8a5 5 0 0 1-5-5zM16 4v15m-4 2 4-2 4 2M3 10h4m18 12h4',
    values: [['Temperature','T','K'], ['Concentration of A','C_A','mol/L'], ['Jacket heat','jacket_heat_W','W'], ['coolant_K','coolant_K','K'], ['Elapsed time','elapsed_s','s'], ['thermal_alarm','thermal_alarm']],
    trend: {title:'Recorded reactor temperature (K)', y:'T', unit:'K', readbacksOnly:true, labels:['Reactor readbacks']},
  },
  comparison: {
    icon: 'M3 5h26v18H3zM11 27h10m-5-4v4M3 9h26M7 16h6m4-2h7m-7 4h5',
    values: [['interlock_led','interlock_led'], ['temperature','temperature','K'], ['field_rate','field_rate','Oe/s'], ['tab','tab'], ['pressed','pressed'], ['plot','plot']],
    trend: {title:'Tool-call budget remaining', y:'budget', integer:true},
  },
  screencheck: {
    icon: 'M3 5h26v18H3zM11 27h10m-5-4v4M3 9h26M7 16h6m4-2h7m-7 4h5',
    values: [['app','app'], ['pressed','pressed'], ['budget','budget'], ['ok','ok'], ['kind','kind'], ['pending','pending']],
    trend: {title:'Tool-call budget remaining', y:'budget', integer:true},
  },
  manual2driver: {
    icon: 'M4 6h24v20H4zM4 10h24M8 15l4 3-4 3m7 0h7',
    values: [['section','section'], ['Probes used','probes_used'], ['probe_budget','probe_budget'], ['Simulated time','virtual_time_s','s'], ['mode','mode'], ['budget','budget']],
    trend: {title:'Probes used', y:'probes_used', integer:true},
  },
};

export function prepareGauge(kind, initial, steps) {
  const spec = specs[kind];
  let panel = initial || {};
  let fieldSet = null;
  let temperatureSet = panel.T_setpoint_K;
  let trace = null;
  let traceStep = -1;
  const signals = {};
  const frames = [{values: panel, readback: panel}];
  for (const [i, step] of steps.entries()) {
    const measurement = step.measure ?? step.measurement;
    const args = step.args ?? step.arguments;
    if (step.panel) {
      panel = step.panel;
      temperatureSet = panel.T_setpoint_K ?? temperatureSet;
    }
    if (step.ok) {
      if (kind === 'ppms' && step.tool === 'set_field' && n(args.field_T)) fieldSet = args.field_T;
      if (kind === 'ppms' && step.tool === 'set_temperature' && n(args.temperature_K)) temperatureSet = args.temperature_K;
      if (measurement && (kind === 'comparison' || kind === 'screencheck')) {
        if (measurement.element_id && Object.hasOwn(measurement, 'expected')) signals[measurement.element_id] = measurement.expected;
        if (measurement.tab) signals.tab = measurement.tab;
        if (measurement.pressed) signals.pressed = measurement.pressed;
      }
      if (kind === 'manual2driver') {
        if (measurement?.section) signals.section = measurement.section;
        if (measurement?.mode) signals.mode = measurement.mode;
      }
    }
    if (measurement?.uv_mAU || measurement?.current_A || measurement?.Z_real_ohm) {
      trace = measurement;
      traceStep = i + 1;
    }
    frames.push({
      values: {...panel, ...signals, T_setpoint_K: temperatureSet, fieldSet, budget: step.budget, ok: step.ok,
        ...(kind === 'ppms' && {T_sample: step.panel?.T_sample ?? measurement?.T_sample_K, settled: step.panel?.settled}),
        kind: step.readback?.kind, pending: step.readback?.pending && JSON.stringify(step.readback.pending)},
      trace, traceStep,
      waitSeconds: kind === 'ppms' && step.ok && step.tool === 'quench_recovery_or_stabilize' && args?.mode === 'stabilize' ? args.seconds : null,
      readback: step.panel,
    });
  }
  const trend = spec.trend && trendData(spec.trend, frames);
  const detail = kind === 'ppms' ? trendData(spec.trend, frames, 24, 29) : null;
  return {spec, frames, trend, detail};
}

function bounds(...series) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const values of series) if (values) {
    for (const value of values) if (n(value)) { lo = Math.min(lo, value); hi = Math.max(hi, value); }
  }
  return n(lo) ? [lo, hi] : null;
}

function union(left, right) {
  return left && right ? [Math.min(left[0], right[0]), Math.max(left[1], right[1])] : left || right;
}

function niceTicks([lo, hi], integer = false) {
  if (lo === hi) {
    const pad = integer ? 2 : Math.abs(lo) * .02 || 1;
    lo = integer ? Math.max(0, lo - pad) : lo - pad;
    hi += pad;
  }
  const minimum = Math.max(integer ? 1 : 0, (hi - lo) / 4);
  const power = 10 ** Math.floor(Math.log10(minimum));
  for (const multiplier of [1, 2, 2.5, 5, 10, 20]) {
    const step = multiplier * power;
    if (step < minimum || (integer && !Number.isInteger(step))) continue;
    const first = Math.floor(lo / step);
    const last = Math.ceil(hi / step);
    if (last - first <= 4) return Array.from({length: last - first + 1}, (_, i) => Number(((first + i) * step).toPrecision(12)));
  }
}

const X = 50, W = 278, Y = 12, H = 126;
const scale = (lo, hi, origin, size) => hi === lo ? () => origin + size / 2 : (value) => origin + size * (value - lo) / (hi - lo);

function callTicks([lo, hi]) {
  return [...new Set([lo, Math.round(lo + (hi - lo) / 3), Math.round(lo + (hi - lo) * 2 / 3), hi])];
}

function chartGeometry(chart, bx, by) {
  if (!bx || !by) return null;
  const xTicks = chart.fixedTicks ?? (chart.xLabel === 'Recorded call' ? callTicks(bx) : niceTicks(bx));
  const yTicks = niceTicks(by, chart.integer);
  return {xTicks, yTicks, sx:scale(xTicks[0], xTicks.at(-1), X, W), sy:scale(yTicks[0], yTicks.at(-1), Y + H, -H)};
}

function chartData(title, xLabel, yLabel, x, y, ref, options = {}) {
  const bx = bounds(x), by = bounds(y, ref);
  const chart = {title, xLabel, yLabel, x, y, ref, bx, by, ...options};
  chart.axes = chartGeometry(chart, bx, by);
  return chart;
}

function trendData({title, y, unit, ref, labels, readbacksOnly, integer}, frames, start = 0, end = frames.length - 1) {
  const window = start ? frames.slice(start, end + 1) : frames;
  const axis = window.map((_, index) => index + start);
  const values = window.map(frame => (readbacksOnly ? frame.readback : frame.values)?.[y]);
  const target = ref && window.map(frame => frame.values[ref]);
  return chartData(title, 'Recorded call', '', axis, values, target, {unit, readbacksOnly, labels, integer, start, end,
    fixedTicks: start === 24 ? [24, 26, 28, 29] : undefined});
}

const pairedAxes = new WeakMap();
function axesFor(chart, peer) {
  if (!peer || peer.title !== chart.title || !chart.x || !peer.x) return chart.axes;
  let peers = pairedAxes.get(chart);
  if (!peers) pairedAxes.set(chart, peers = new WeakMap());
  if (!peers.has(peer)) {
    const axes = chartGeometry(chart, union(chart.bx, peer.bx), union(chart.by, peer.by));
    peers.set(peer, axes);
    if (!pairedAxes.has(peer)) pairedAxes.set(peer, new WeakMap());
    pairedAxes.get(peer).set(chart, axes);
  }
  return peers.get(peer);
}

function chartAt(recording, frame, selected) {
  if (frame.trace) return measuredData(frame.trace);
  const detail = recording.detail;
  return (detail && selected >= detail.start && selected <= detail.end ? detail : recording.trend) || recording.spec.empty;
}

const settling = (value) => value === true ? 'Settled' : value === false ? 'Not settled' : 'Not reported';
const missingUV = {title:'UV chromatogram', xLabel:'Time (min)', yLabel:'Signal (mAU)', missing:'No UV trace recorded'};
const missingVoltammogram = {title:'Voltammogram', xLabel:'Potential (V)', yLabel:'Current (A)', missing:'No current trace recorded'};
const missingImpedance = {title:'Impedance, Nyquist', xLabel:'Real impedance (Ω)', yLabel:'−Imaginary (Ω)', missing:'No impedance trace recorded'};
const unavailableTrace = (chart) => chart.title === 'UV chromatogram' ? missingUV : chart.title === 'Voltammogram' ? missingVoltammogram : missingImpedance;

function paintAxes(grid, xTicks, yTicks, axes) {
  let guides = '';
  function label(value, x, y, anchor) {
    const text = document.createElementNS(svg, 'text');
    text.setAttribute('x', x);
    text.setAttribute('y', y);
    text.setAttribute('text-anchor', anchor);
    text.textContent = tick(value);
    return text;
  }
  xTicks.replaceChildren(...(axes?.xTicks ?? []).map(value => {
    const x = axes.sx(value);
    guides += `M${x} ${Y}V${Y + H}`;
    return label(value, x, 155, 'middle');
  }));
  yTicks.replaceChildren(...(axes?.yTicks ?? []).map(value => {
    const y = axes.sy(value);
    guides += `M${X} ${y}H${X + W}`;
    return label(value, X - 5, y + 4, 'end');
  }));
  grid.setAttribute('d', guides);
}

function traceNote(chart, frame, index, selected, ended) {
  const here = `Call ${String(selected).padStart(2, '0')}`;
  if (chart.missing) return chart.missing;
  if (ended) return `Recording ended after ${index} calls${frame.trace ? ` · trace from call ${frame.traceStep}` : ''}`;
  if (selected !== index) {
    const prior = `call ${String(frame.traceStep).padStart(2, '0')}`;
    return `${here} · awaiting reply${frame.trace ? ` · trace from ${prior}` : ''}`;
  }
  if (frame.trace) {
    const origin = String(frame.traceStep).padStart(2, '0');
    return index === frame.traceStep ? `${here} · ${chart.y.length.toLocaleString('en-US')} recorded points`
      : `${here} · showing the last trace, from call ${origin}`;
  }
  if (Number.isFinite(frame.waitSeconds)) return `${here} · ${frame.waitSeconds} simulated seconds · no sample readback`;
  const readback = chart.y?.[index - chart.start];
  if (n(readback)) {
    const clock = frame.readback?.elapsed_s;
    const settled = frame.readback?.settled;
    if (chart.title === 'Sample temperature (K)') return `${here} · ${sampleTemperature(readback)} · ${settling(settled)}`;
    return `${here} · ${display(readback, chart.unit)}${n(clock) ? ` at ${clock} simulated s` : ''}`;
  }
  if (n(frame.values.T_sample) && chart.unit === 'K') return `${here} · ${frame.values.T_sample} K transport result, not a telemetry point`;
  return `${here} · ${chart.y ? 'no new readback' : 'no trace recorded yet'}`;
}
const measuredCharts = new WeakMap();
function measuredData(m) {
  if (measuredCharts.has(m)) return measuredCharts.get(m);
  let chart;
  if (m.uv_mAU) {
    const {start, step, count} = m.time_min;
    chart = chartData('UV chromatogram', 'Time (min)', 'Signal (mAU)', m.uv_mAU.map((_, index) => index < count ? start + step * index : null), m.uv_mAU, null, {fixedTicks:[0, 3, 6, 9, 12]});
  } else if (m.current_A) {
    chart = chartData('Voltammogram', 'Potential (V)', 'Current (A)', m.potential_V, m.current_A);
  } else {
    chart = chartData('Impedance, Nyquist', 'Real impedance (Ω)', '−Imaginary (Ω)', m.Z_real_ohm, m.Z_imag_ohm.map(value => -value));
  }
  chart.geometry = line(chart, chart.axes, chart.y, chart.y.length);
  measuredCharts.set(m, chart);
  return chart;
}

function line(chart, axes, y, count, stepped = false, splitTail = false) {
  let d = '';
  let point = null;
  let join = false;
  for (let i = 0; i < count; i++) {
    if (!n(chart.x[i]) || !n(y[i])) {
      join = false;
      continue;
    }
    const x = axes.sx(chart.x[i]).toFixed(2);
    const h = axes.sy(y[i]).toFixed(2);
    if (join && splitTail && i === count - 1) return {d, point:[x, h], tail:`M${point[0]} ${point[1]}L${x} ${h}`};
    if (join && stepped) d += `H${x}V${h}`;
    else d += `${join ? 'L' : 'M'}${x} ${h}`;
    point = [x, h];
    join = true;
  }
  return {d, point};
}

export function mountGauge(pane) {
  pane.innerHTML = `<div class="rt-pane-head rt-state-head"><h3 class="rt-pane-title">Instrument state</h3><svg viewBox="0 0 32 32" aria-hidden="true"><path></path></svg></div>
    <p class="rt-primary" aria-label="Primary readout" hidden><span class="rt-primary-sample"></span><span aria-hidden="true">·</span><span class="rt-primary-setpoint"></span><span aria-hidden="true">·</span><span class="rt-primary-settling"></span></p>
    <figure class="rt-telemetry"><figcaption class="rt-section-label"></figcaption><svg class="rt-plot" viewBox="0 0 341 181" role="img">
      <path class="rt-plot-grid"/>
      <path class="rt-plot-axis" d="M50 12V138H328"/>
      <g data-axis="y-ticks"/><g data-axis="x-ticks"/>
      <text x="189" y="175" text-anchor="middle" data-axis="x"></text><text x="56" y="23" data-axis="y"></text>
      <path class="rt-trace-cursor" hidden/><path class="rt-trace-ref"/><path class="rt-trace"/><path class="rt-trace-draw" pathLength="1"/><path class="rt-trace-samples"/><circle class="rt-trace-tip" r="3.25" hidden/>
    </svg><p class="rt-trace-note"></p><div class="rt-key" aria-hidden="true"><span></span><span></span></div></figure>
    <dl class="rt-metrics"></dl><div class="rt-meter" aria-hidden="true" hidden><i class="rt-meter-fill"></i><i class="rt-meter-mark"></i></div>`;
  const find = (selector) => pane.querySelector(selector);
  const metrics = find('.rt-metrics');
  const primary = find('.rt-primary');
  const primarySample = find('.rt-primary-sample');
  const primarySetpoint = find('.rt-primary-setpoint');
  const primarySettling = find('.rt-primary-settling');
  const icon = find('.rt-state-head path');
  const meter = find('.rt-meter');
  const fill = find('.rt-meter-fill');
  const mark = find('.rt-meter-mark');
  const caption = find('figcaption');
  const plot = find('.rt-plot');
  const grid = find('.rt-plot-grid');
  const plotAxis = find('.rt-plot-axis');
  const xTicks = find('[data-axis="x-ticks"]');
  const yTicks = find('[data-axis="y-ticks"]');
  const xLabel = find('[data-axis="x"]');
  const yLabel = find('[data-axis="y"]');
  const trace = find('.rt-trace');
  const drawingTrace = find('.rt-trace-draw');
  const samples = find('.rt-trace-samples');
  const cursor = find('.rt-trace-cursor');
  const tracePosition = find('.rt-trace-note');
  const reference = find('.rt-trace-ref');
  const dot = find('.rt-trace-tip');
  const key = find('.rt-key');
  const keys = [...key.children];
  let values = [];
  let spec = null;
  let oldChart = null;
  let drawing = false;

  let oldAxes = null;
  const progress = (fraction) => {
    if (!drawing) return;
    if (fraction >= 1) {
      drawingTrace.removeAttribute('stroke-dasharray');
      drawingTrace.removeAttribute('stroke-dashoffset');
      dot.toggleAttribute('hidden', !dot.hasAttribute('cx'));
      drawing = false;
    } else {
      drawingTrace.setAttribute('stroke-dashoffset', String(1 - fraction));
    }
  };
  return {
    progress,
    show(recording, index, animate = false, selected = index, peer = null) {
      if (spec !== recording.spec) {
        spec = recording.spec;
        icon.setAttribute('d', spec.icon);
        primary.hidden = spec !== specs.ppms;
        values = spec.values.map(([label]) => {
          const row = document.createElement('div');
          row.className = 'rt-metric';
          const dt = document.createElement('dt');
          dt.textContent = label;
          const dd = document.createElement('dd');
          dd.className = 'rt-value';
          row.append(dt, dd);
          return dd;
        });
        metrics.replaceChildren(...values.map(value => value.parentNode));
      }
      const frame = recording.frames[index];
      if (spec === specs.ppms) {
        const sample = frame.values.T_sample;
        const setpoint = frame.values.T_setpoint_K;
        const settled = frame.values.settled;
        primarySample.textContent = sample == null ? 'No sample readback' : `${sampleTemperature(sample)} sample`;
        primarySetpoint.textContent = n(setpoint) ? `${display(setpoint, 'K')} setpoint` : 'Setpoint not reported';
        primarySettling.textContent = settled === true ? 'Settled' : settled === false ? 'Not settled' : 'Settling not reported';
      }
      spec.values.forEach(([, field, unit], i) => {
        const value = field === 'settled' ? settling(frame.values[field])
          : field === 'T_sample' ? frame.values[field] == null ? 'No readback' : sampleTemperature(frame.values[field])
          : display(frame.values[field], unit);
        values[i].textContent = value;
        values[i].title = value;
      });
      const {field_limit_T, B_field, fieldSet} = frame.values;
      const fieldMeter = n(field_limit_T) && field_limit_T > 0 && n(B_field);
      meter.hidden = !fieldMeter;
      if (fieldMeter) {
        fill.style.transform = `scaleX(${fit(Math.abs(B_field) / field_limit_T, 0, 1)})`;
        mark.hidden = !n(fieldSet);
        if (n(fieldSet)) mark.style.left = `${fit(Math.abs(fieldSet) / field_limit_T, 0, 1) * 100}%`;
      }
      const ended = selected >= recording.frames.length;
      const peerFrame = peer?.frames[Math.min(selected - (index < selected && !ended ? 1 : 0), peer.frames.length - 1)];
      let chart = chartAt(recording, frame, selected);
      const other = peerFrame && chartAt(peer, peerFrame, selected);
      if (!frame.trace && peerFrame?.trace) chart = unavailableTrace(other);
      const axes = axesFor(chart, other);
      if (chart !== oldChart || axes !== oldAxes) {
        oldChart = chart;
        oldAxes = axes;
        caption.textContent = chart.title;
        plot.hidden = Boolean(chart.missing);
        plotAxis.toggleAttribute('hidden', !axes);
        plot.toggleAttribute('data-readbacks', Boolean(chart.readbacksOnly));
        paintAxes(grid, xTicks, yTicks, axes);
        xLabel.textContent = chart.xLabel;
        yLabel.textContent = chart.yLabel;
        key.hidden = !chart.labels;
        keys.forEach((item, i) => {
          item.textContent = chart.labels?.[i] || '';
          item.hidden = !chart.labels?.[i];
        });
      }
      const note = traceNote(chart, frame, index, selected, ended);
      const labels = chart.labels ? ` ${chart.labels[0]} are dots${chart.ref ? '; accepted setpoint is dashed' : ''}.` : '';
      tracePosition.textContent = note;
      plot.setAttribute('aria-label', `${chart.title}; ${chart.xLabel}${chart.yLabel ? ', ' + chart.yLabel : ''}.${labels} ${note}`);
      const recordedTrace = Boolean(frame.trace);
      const start = chart.start ?? 0;
      const count = recordedTrace ? chart.y.length : Math.max(0, Math.min(index - start + 1, chart.y?.length ?? 0));
      const revealTrace = recordedTrace && frame.traceStep === index && animate;
      const geometry = recordedTrace && axes === chart.axes ? chart.geometry : null;
      const {d, tail} = geometry ?? (axes && !chart.readbacksOnly ? line(chart, axes, chart.y, count, false, animate && !recordedTrace) : {d:''});
      trace.setAttribute('d', revealTrace ? '' : d);
      reference.setAttribute('d', axes && chart.ref ? line(chart, axes, chart.ref, count, true).d : '');
      drawingTrace.setAttribute('d', revealTrace ? d : tail ?? '');
      drawing = revealTrace || Boolean(tail);
      let marks = '';
      if (chart.readbacksOnly && axes) {
        for (let i = 0; i < count; i++) if (n(chart.y[i])) marks += `M${axes.sx(chart.x[i]).toFixed(2)} ${axes.sy(chart.y[i]).toFixed(2)}h.05`;
      }
      samples.setAttribute('d', marks);
      const callX = axes && !recordedTrace && !ended ? axes.sx(selected) : null;
      cursor.toggleAttribute('hidden', !n(callX));
      if (n(callX)) cursor.setAttribute('d', `M${callX} ${Y}V${Y + H}`);
      const hasReadback = n(callX) && selected === index && n(chart.y[selected - start]);
      dot.toggleAttribute('hidden', !hasReadback || drawing);
      if (hasReadback) {
        dot.setAttribute('cx', callX);
        dot.setAttribute('cy', axes.sy(chart.y[selected - start]));
      } else {
        dot.removeAttribute('cx');
      }
      if (drawing) {
        drawingTrace.setAttribute('stroke-dasharray', '1 1');
        progress(0);
      } else {
        drawingTrace.removeAttribute('stroke-dasharray');
        drawingTrace.removeAttribute('stroke-dashoffset');
      }
    },
  };
}
