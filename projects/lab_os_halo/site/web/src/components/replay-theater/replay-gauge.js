// All instruments, data and replays are simulated. No real hardware was used.
const n = Number.isFinite;
const unrecorded = '···';
const svg = 'http://www.w3.org/2000/svg';
const fit = (value, lo, hi) => Math.max(lo, Math.min(hi, value));
const display = (value, unit = '') => value == null ? unrecorded : `${value}${unit ? ' ' + unit : ''}`;
const number = (value) => String(Number(value.toPrecision(4)));
const tick = (value) => Math.abs(value) > 0 && Math.abs(value) < .001 ? value.toExponential(1) : number(value);

const specs = {
  ppms: {
    icon: 'M7 5h18v22H7zM7 9h18M12 12v11m4-11v11m4-11v11M3 16h4m18 0h4',
    values: [['Sample temperature','T_sample','K'], ['Temperature setpoint','T_setpoint_K','K'], ['Field','B_field','T'], ['Field setpoint','fieldSet','T'], ['settled','settled'], ['switch','switch_state']],
    trend: {title:'Sample temperature (K)', y:'T_sample', ref:'T_setpoint_K', readbacksOnly:true, labels:['Sample temperature','Temperature setpoint']},
  },
  potentiostat: {
    icon: 'M3 5h26v22H3zM6 19h4l4-8 4 9 4-5h4',
    values: [['Open circuit potential','ocp_V','V'], ['Scan rate','scan_rate_V_s','V/s'], ['Potential min','E_min_V','V'], ['Potential max','E_max_V','V'], ['output on','output_enabled'], ['compliance tripped','compliance_tripped']],
    empty: {title:'Voltammogram', xLabel:'Potential (V)', yLabel:'Current (A)'},
  },
  hplc: {
    icon: 'M4 5h9v22H4zM13 10h6v11h6m-12 2h5m7-6h4v8h-4zM7 8h3m-3 5h3m-3 5h3',
    values: [['Pressure','pressure_bar','bar'], ['Flow','flow_mL_min','mL/min'], ['Baseline drift','baseline_drift_mAU_min','mAU/min'], ['Column temperature','column_temp_C','°C'], ['Time remaining','time_min_remaining','min'], ['equilibrated','equilibrated']],
    empty: {title:'UV chromatogram', xLabel:'Time (min)', yLabel:'Signal (mAU)'},
  },
  cstr: {
    icon: 'M7 10h18v13a5 5 0 0 1-5 5h-8a5 5 0 0 1-5-5zM16 4v15m-4 2 4-2 4 2M3 10h4m18 12h4',
    values: [['Temperature','T','K'], ['Concentration of A','C_A','mol/L'], ['Jacket heat','jacket_heat_W','W'], ['coolant_K','coolant_K','K'], ['Elapsed time','elapsed_s','s'], ['thermal_alarm','thermal_alarm']],
    trend: {title:'Temperature (K)', y:'T', x:'elapsed_s', xLabel:'Elapsed time (s)'},
  },
  comparison: {
    icon: 'M3 5h26v18H3zM11 27h10m-5-4v4M3 9h26M7 16h6m4-2h7m-7 4h5',
    values: [['interlock_led','interlock_led'], ['temperature','temperature','K'], ['field_rate','field_rate','Oe/s'], ['tab','tab'], ['pressed','pressed'], ['plot','plot']],
    trend: {title:'Tool-call budget remaining', y:'budget'},
  },
  screencheck: {
    icon: 'M3 5h26v18H3zM11 27h10m-5-4v4M3 9h26M7 16h6m4-2h7m-7 4h5',
    values: [['app','app'], ['pressed','pressed'], ['budget','budget'], ['ok','ok'], ['kind','kind'], ['pending','pending']],
    trend: {title:'Tool-call budget remaining', y:'budget'},
  },
  manual2driver: {
    icon: 'M4 6h24v20H4zM4 10h24M8 15l4 3-4 3m7 0h7',
    values: [['section','section'], ['Probes used','probes_used'], ['probe_budget','probe_budget'], ['Simulated time','virtual_time_s','s'], ['mode','mode'], ['budget','budget']],
    trend: {title:'Probes used', y:'probes_used'},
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
        settled: temperatureSet === panel.T_setpoint_K ? panel.settled : null,
        kind: step.readback?.kind, pending: step.readback?.pending && JSON.stringify(step.readback.pending)},
      trace, traceStep,
      readback: step.panel,
    });
  }
  const trend = spec.trend && trendData(spec.trend, frames);
  return {spec, frames, trend};
}

function limits(values, pad) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const value of values) if (n(value)) { lo = Math.min(lo, value); hi = Math.max(hi, value); }
  if (!n(lo)) return null;
  const margin = lo === hi ? (Math.abs(lo) * .08 || 1) : (hi - lo) * pad;
  return [lo - margin, hi + margin];
}

const X = 50, W = 278, Y = 12, H = 126;
const scale = ([lo, hi], origin, size) => (value) => origin + size * (value - lo) / (hi - lo);
function chartData(title, xLabel, yLabel, x, y, ref, labels) {
  const bx = limits(x, 0);
  const by = limits(ref ? y.concat(ref) : y, .07);
  if (!bx || !by) return {title, xLabel, yLabel};
  return {title, xLabel, yLabel, labels, bx, by, x, y, ref, sx:scale(bx, X, W), sy:scale(by, Y + H, -H)};
}
function trendData({title, y, ref, x, xLabel, labels, readbacksOnly}, frames) {
  const axis = frames.map((frame, index) => x ? frame.values[x] : index);
  const values = frames.map(frame => (readbacksOnly ? frame.readback : frame.values)?.[y]);
  const target = ref && frames.map(frame => frame.values[ref]);
  return {...chartData(title, xLabel || 'Step', '', axis, values, target, labels), readbacksOnly};
}
const measuredCharts = new WeakMap();
function measuredData(m) {
  if (measuredCharts.has(m)) return measuredCharts.get(m);
  let chart;
  if (m.uv_mAU) {
    const {start, step, count} = m.time_min;
    chart = chartData('UV chromatogram', 'Time (min)', 'Signal (mAU)', m.uv_mAU.map((_, index) => index < count ? start + step * index : null), m.uv_mAU);
  } else if (m.current_A) {
    chart = chartData('Voltammogram', 'Potential (V)', 'Current (A)', m.potential_V, m.current_A);
  } else {
    chart = chartData('Impedance, Nyquist', 'Real impedance (Ω)', '−Imaginary (Ω)', m.Z_real_ohm, m.Z_imag_ohm.map(value => -value));
  }
  chart.geometry = line(chart, chart.y, chart.y.length);
  measuredCharts.set(m, chart);
  return chart;
}

function line(chart, y, count, connectReadbacks = false, stepped = false, splitTail = false) {
  let d = '';
  let point = null;
  let join = false;
  for (let i = 0; i < count; i++) {
    if (!n(chart.x[i]) || !n(y[i])) {
      if (!connectReadbacks) join = false;
      continue;
    }
    const x = chart.sx(chart.x[i]).toFixed(2);
    const h = chart.sy(y[i]).toFixed(2);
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
    <dl class="rt-metrics"></dl><div class="rt-meter" aria-hidden="true" hidden><i class="rt-meter-fill"></i><i class="rt-meter-mark"></i></div>
    <figure class="rt-telemetry"><figcaption class="rt-section-label"></figcaption>
    <svg class="rt-plot" viewBox="0 0 341 181" role="img" xmlns="${svg}">
      <path class="rt-plot-grid" d="M50 12H328M50 43.5H328M50 75H328M50 106.5H328M119.5 12V138M189 12V138M258.5 12V138M328 12V138"/>
      <path class="rt-plot-axis" d="M50 12V138H328"/>
      <text x="45" y="16" text-anchor="end" data-axis="high"></text><text x="45" y="138" text-anchor="end" data-axis="low"></text>
      <text x="50" y="152" data-axis="start"></text><text x="328" y="152" text-anchor="end" data-axis="end"></text>
      <text x="189" y="173" text-anchor="middle" data-axis="x"></text><text x="71" y="23" data-axis="y"></text>
      <path class="rt-trace-ref"/><path class="rt-trace"/><path class="rt-trace rt-trace-draw" pathLength="1"/><circle class="rt-trace-tip" r="2.5" hidden/>
    </svg><div class="rt-key" aria-hidden="true"><span></span><span></span></div></figure>`;
  const find = (selector) => pane.querySelector(selector);
  const metrics = find('.rt-metrics');
  const icon = find('.rt-state-head path');
  const meter = find('.rt-meter');
  const fill = find('.rt-meter-fill');
  const mark = find('.rt-meter-mark');
  const caption = find('figcaption');
  const plot = find('.rt-plot');
  const axis = ['high','low','start','end','x','y'].map(key => find(`[data-axis="${key}"]`));
  const trace = find('.rt-trace');
  const drawingTrace = find('.rt-trace-draw');
  const reference = find('.rt-trace-ref');
  const dot = find('.rt-trace-tip');
  const key = find('.rt-key');
  const keys = [...key.children];
  let values = [];
  let spec = null;
  let oldChart = null;
  let drawing = false;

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
    show(recording, index, animate = false) {
      if (spec !== recording.spec) {
        spec = recording.spec;
        icon.setAttribute('d', spec.icon);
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
      spec.values.forEach(([, field, unit], i) => {
        const value = display(frame.values[field], unit);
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
      const chart = frame.trace ? measuredData(frame.trace) : recording.trend || spec.empty;
      if (chart !== oldChart) {
        oldChart = chart;
        caption.textContent = chart.title;
        plot.setAttribute('aria-label', `${chart.title}; ${chart.xLabel}${chart.yLabel ? ', ' + chart.yLabel : ''}`);
        const ticks = chart.bx ? [tick(chart.by[1]), tick(chart.by[0]), tick(chart.bx[0]), tick(chart.bx[1])] : ['', '', '', ''];
        [...ticks, chart.xLabel, chart.yLabel].forEach((value, i) => { axis[i].textContent = value; });
        key.hidden = !chart.labels;
        keys.forEach((item, i) => { item.textContent = chart.labels?.[i] || ''; });
      }
      const hasData = Boolean(chart.y);
      const recordedTrace = Boolean(frame.trace);
      const count = recordedTrace ? chart.y.length : index + 1;
      const revealTrace = recordedTrace && frame.traceStep === index && animate;
      const {d, point, tail} = recordedTrace ? chart.geometry : hasData ? line(chart, chart.y, count, chart.readbacksOnly, false, animate) : {d:'',point:null};
      trace.setAttribute('d', revealTrace ? '' : d);
      reference.setAttribute('d', chart.ref ? line(chart, chart.ref, count, false, true).d : '');
      drawingTrace.setAttribute('d', revealTrace ? d : tail ?? '');
      drawing = revealTrace || Boolean(tail);
      dot.toggleAttribute('hidden', !point || recordedTrace || drawing);
      if (point && !recordedTrace) { dot.setAttribute('cx', point[0]); dot.setAttribute('cy', point[1]); }
      else dot.removeAttribute('cx');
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
