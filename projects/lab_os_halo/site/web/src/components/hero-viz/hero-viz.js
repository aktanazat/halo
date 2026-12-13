// All instruments, data and replays are simulated. No real hardware was used.
import { recordings } from './hero-recordings.js';

const disclosure = 'All instruments, data and replays are simulated. No real hardware was used.';
const diagram = new URL('./hero-lab.svg', import.meta.url);
const tour = ['ppms', 'potentiostat', 'screencheck', 'hplc', 'cstr', 'manual2driver'];
const stationOrder = ['manual2driver', 'ppms', 'potentiostat', 'cstr', 'hplc', 'screencheck'];
const positions = [[143, 96], [330, 96], [517, 96], [143, 343], [330, 343], [517, 343]];
const glyphs = { ack: '·', check: '✓', retry: '↻', reject: '×', warn: '!' };
const labels = {
  T_setpoint_K: 'Temperature setpoint', T_sample: 'Sample temperature', T_sample_K: 'Sample temperature',
  temperature_K: 'Temperature', resistance_ohm: 'Resistance', ocp_V: 'Open-circuit potential',
  E_min_V: 'Lower potential', E_max_V: 'Upper potential', pressure_bar: 'Pressure',
  baseline_drift_mAU_min: 'Baseline drift', temperature_C: 'Column temperature',
  flow_mL_min: 'Flow', flow_L_s: 'Feed flow', T: 'Temperature', C_A: 'Concentration of A',
};
const starts = new Map();
const timeline = [];
for (const key of tour) {
  starts.set(key, timeline.length);
  for (const step of recordings[key].steps) timeline.push({ key, step });
}
const staticCall = timeline.findIndex(({ key, step }) => key === 'ppms' && step[0] === 28);
const presentations = new WeakMap();
const beat = 2520;
const sentAt = .22;
const responseAt = .34;
const returnedAt = .60;
const samples = 50;
const ppmsSteps = recordings.ppms.steps;
const targetFields = ['temperature_K', 'T_setpoint_K'];
const sampleFields = ['T_sample', 'T_sample_K'];

function trace(wire) {
  const result = new Float32Array((samples + 1) * 2);
  const length = wire.getTotalLength();
  for (let i = 0; i <= samples; i += 1) {
    const p = wire.getPointAtLength(i * length / samples);
    result[i * 2] = p.x;
    result[i * 2 + 1] = p.y;
  }
  return { points: result, gap: 8 / length };
}

function position(pulse, { points }, progress) {
  const point = Math.max(0, Math.min(samples - 0.0001, progress * samples));
  const i = Math.floor(point) * 2;
  const fraction = point % 1;
  const x = points[i] + fraction * (points[i + 2] - points[i]);
  const y = points[i + 1] + fraction * (points[i + 3] - points[i + 1]);
  pulse.style.transform = `translate(${x}px,${y}px)`;
}

function fieldValue(key, value, unit) {
  if (value === '') return '""';
  const exact = key === 'T_sample' && Number.isInteger(value) ? value.toFixed(1) : String(value);
  return unit ? `${exact} ${unit}` : exact;
}

function temperatureTrack(fields) {
  return ppmsSteps.flatMap(([call, , , , readings]) => {
    const reading = readings.find(([field, , unit]) => fields.includes(field) && unit === 'K');
    return reading ? [{ call, reading }] : [];
  });
}

const targets = temperatureTrack(targetFields);
const measured = temperatureTrack(sampleFields);
const temperatures = [...targets, ...measured].map(({ reading }) => reading[1]);
const low = Math.min(...temperatures);
const high = Math.max(...temperatures);
const callStart = ppmsSteps[0][0];
const callSpan = ppmsSteps.at(-1)[0] - callStart;

function temperatureFrame(through) {
  const description = [];
  const markup = [['target', labels.T_setpoint_K, targets], ['sample', labels.T_sample, measured]]
    .map(([series, label, track]) => {
      const observed = track.filter(({ call }) => call <= through);
      if (!observed.length) return '';
      const points = observed.map(({ call, reading }) => [
        12 + 96 * (call - callStart) / callSpan,
        (29 - 23 * (reading[1] - low) / (high - low)).toFixed(2),
      ]);
      description.push(`${label}: ${observed.map(({ call, reading }) => `call ${call}, ${fieldValue(...reading)}`).join('; ')}`);
      const dots = points.map(([x, y], i) =>
        `<circle cx="${x}" cy="${y}" r="2.05" data-call="${observed[i].call}"/>`).join('');
      return `<g class="hv-${series}"><path d="M${points.map(point => point.join(' ')).join('L')}"/>${dots}</g>`;
    }).join('');
  return { markup, description: description.join('. ') || 'PPMS' };
}

const temperatureFrames = ppmsSteps.map(([call]) => temperatureFrame(call));
const emptyFrame = temperatureFrame(0);

async function createPlayer(slot) {
  const response = await fetch(diagram);
  if (!response.ok) return null;
  const svg = new DOMParser().parseFromString(await response.text(), 'image/svg+xml').documentElement;
  if (svg.localName !== 'svg') return null;

  const scene = document.createElement('figure');
  scene.className = 'hv-scene';
  scene.innerHTML = `
    <div class="hv-map"><div class="hv-aura"></div><div class="hv-camera"></div></div>
    <div class="hv-hud">
      <div class="hv-header">
        <p class="hv-identity"><strong></strong><span></span></p>
        <button class="hv-pause" type="button" aria-label="Pause replay" aria-pressed="false">
          <svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
            <path class="hv-pause-mark" d="M5 3h2v10H5zm4 0h2v10H9z"/>
            <path class="hv-play-mark" d="M5 3l8 5-8 5z"/>
          </svg>
        </button>
      </div>
      <p class="hv-call"></p>
      <dl class="hv-readings"><div><dt></dt><dd></dd></div><div><dt></dt><dd></dd></div></dl>
      <p class="hv-result"><span aria-hidden="true"></span><span></span></p>
      <div class="hv-monitor">
        <svg class="hv-spark" viewBox="0 0 120 35" role="img" aria-label="PPMS">
          <path class="hv-spark-base" d="M0 34h120"/><g></g>
        </svg>
        <ol class="hv-ticker" aria-label="Replay calls"></ol>
      </div>
    </div>
    <figcaption class="hv-disclosure">${disclosure}</figcaption>`;
  const $ = selector => scene.querySelector(selector);
  const map = $('.hv-map');
  const camera = $('.hv-camera');
  const aura = $('.hv-aura');
  const pause = $('.hv-pause');
  const name = $('.hv-identity strong');
  const arm = $('.hv-identity span');
  const call = $('.hv-call');
  const readingKeys = scene.querySelectorAll('.hv-readings dt');
  const readingValues = scene.querySelectorAll('.hv-readings dd');
  const [symbol, result] = scene.querySelectorAll('.hv-result span');
  const plot = $('.hv-spark');
  const curves = plot.querySelector('g');
  const ticker = $('.hv-ticker');
  const media = matchMedia('(prefers-reduced-motion: reduce)');
  const events = new AbortController();
  const options = { signal: events.signal };
  const stations = new Map();
  camera.append(svg);
  slot.append(scene);

  const command = $('[data-hv-pulse="command"]');
  const readback = $('[data-hv-pulse="readback"]');
  const trail = $('[data-hv-pulse="trail"]');
  const tail = [...trail.children];
  const backplane = $('.hv-backplane');
  const scan = $('.hv-scan-strip');
  let active;
  let step;
  let index = media.matches ? staticCall : 0;
  let local;
  let still;
  let phase;
  let openingFrame = false;
  let frameId = 0;
  let visible = false;
  let paused = false;
  let previousTime = null;
  let elapsed = 0;
  let drift = 0;
  let aimX = 0;
  let aimY = 0;
  let x = 0;
  let y = 0;

  stationOrder.forEach((key, index) => {
    const [left, top] = positions[index];
    const button = document.createElement('button');
    button.className = 'hv-select';
    button.type = 'button';
    button.style.left = `${left / 660 * 100}%`;
    button.style.top = `${top / 432 * 100}%`;
    button.setAttribute('aria-label', recordings[key].name);
    button.setAttribute('aria-pressed', 'false');
    button.addEventListener('click', () => {
      select(key === 'ppms' && media.matches ? staticCall : starts.get(key), paused || media.matches);
    }, options);
    map.append(button);
    const wire = $(`[data-hv-wire="${key}"]`);
    const drawing = $(`[data-hv-station="${key}"]`);
    wire.classList.remove('hv-active');
    drawing.classList.remove('hv-active');
    stations.set(key, { button, drawing, wire, track: trace(wire) });
  });

  function setPlot({ markup, description }) {
    curves.innerHTML = markup;
    plot.setAttribute('aria-label', description);
  }

  function moveSignal(head, progress, direction) {
    const { track } = active;
    position(head, track, progress);
    for (let i = 0; i < tail.length; i += 1) {
      position(tail[i], track, progress - direction * track.gap * (i + 1));
    }
  }

  function show(next) {
    if (phase === next) return;
    phase = next;
    scene.dataset.phase = next;
    svg.dataset.hvPhase = next;
    const checked = next === 'checked';
    const [, , status, description, readings] = step;
    const setpointCommand = step === ppmsSteps[0];
    svg.dataset.hvState = checked ? status : 'pending';
    command.style.opacity = next === 'command' ? '1' : '0';
    readback.style.opacity = next === 'return' ? '1' : checked && !still ? '.52' : '0';
    trail.style.opacity = next === 'command' || next === 'return' ? '.78' : checked && !still ? '.65' : '0';
    if (checked) {
      ticker.children[local].setAttribute('data-done', '');
      if (!plot.hasAttribute('hidden')) setPlot(temperatureFrames[local]);
      if (!still) moveSignal(readback, .12, -1);
    }
    if (checked || next === 'command') {
      for (let i = 0; i < readingValues.length; i += 1) {
        const reading = checked || setpointCommand ? readings[i] : null;
        const missingSample = setpointCommand && !reading;
        const field = missingSample ? 'T_sample' : reading?.[0];
        readingKeys[i].textContent = setpointCommand && reading ? labels.T_setpoint_K : labels[field] || field || '';
        const series = !plot.hasAttribute('hidden') && (targetFields.includes(field) ? 'target' : sampleFields.includes(field) ? 'sample' : '');
        if (series) readingKeys[i].dataset.series = series;
        else delete readingKeys[i].dataset.series;
        readingValues[i].textContent = reading ? fieldValue(...reading) : missingSample ? 'Not read yet' : '';
      }
      symbol.textContent = checked ? glyphs[status] : '…';
      result.textContent = checked ? description : setpointCommand ? 'Awaiting acknowledgment' : 'Awaiting response';
    }
  }

  function select(to, freeze, preload = false) {
    const startChecked = freeze || preload;
    index = to;
    still = freeze;
    openingFrame = preload && !freeze;
    elapsed = 0;
    phase = null;
    const { key, step: next } = timeline[to];
    const station = stations.get(key);
    local = to - starts.get(key);
    if (active !== station) {
      if (active) {
        active.button.setAttribute('aria-pressed', 'false');
        active.wire.classList.remove('hv-active');
        active.drawing.classList.remove('hv-active');
      }
      active = station;
      active.button.setAttribute('aria-pressed', 'true');
      active.wire.classList.add('hv-active');
      active.drawing.classList.add('hv-active');
      name.textContent = recordings[key].name;
      arm.textContent = recordings[key].arm;
      plot.toggleAttribute('hidden', key !== 'ppms');
      ticker.replaceChildren(...recordings[key].steps.map(([number]) => {
        const mark = document.createElement('li');
        mark.textContent = number;
        return mark;
      }));
    }
    if (key === 'ppms' && local === 0) setPlot(emptyFrame);
    for (let i = 0; i < ticker.children.length; i += 1) {
      const mark = ticker.children[i];
      mark.toggleAttribute('data-done', i < local);
      if (i === local) mark.setAttribute('aria-current', 'step');
      else mark.removeAttribute('aria-current');
    }
    step = next;
    call.textContent = `${step[0]} / ${step[1]}`;
    moveSignal(command, 0, 1);
    show(startChecked ? 'checked' : 'command');
  }

  function tick(now) {
    const delta = previousTime === null ? 0 : Math.min(now - previousTime, 50);
    previousTime = now;
    elapsed += delta;
    drift += delta;
    if (elapsed >= beat) select((index + 1) % timeline.length, false);

    const progress = elapsed / beat;
    if (openingFrame) {
      show('checked');
    } else if (progress < sentAt) {
      show('command');
      moveSignal(command, progress / sentAt, 1);
    } else if (progress < responseAt) {
      show('respond');
    } else if (progress < returnedAt) {
      const back = 1 - (progress - responseAt) / (returnedAt - responseAt);
      show('return');
      moveSignal(readback, back, -1);
    } else {
      show('checked');
    }

    x += (aimX - x) * .055;
    y += (aimY - y) * .055;
    const float = Math.sin(drift / 4200);
    camera.style.translate = `${x + float * 2.2}px ${y + Math.sin(drift / 5600) * 1.2}px`;
    backplane.style.transform = `translate(${x * -.48}px,${y * -.48 + float}px)`;
    aura.style.transform = `translate3d(${x * -.75}px,${y * -.75}px,0)`;
    const sweep = ((drift + 2450) % 8500) / 8500;
    scan.style.transform = `translateY(${sweep * 423 - 92}px)`;
    scan.style.opacity = Math.sin(sweep * Math.PI) * .52;
    frameId = requestAnimationFrame(tick);
  }

  function sync() {
    const run = visible && !paused && !media.matches && document.visibilityState === 'visible';
    if (run && !frameId) frameId = requestAnimationFrame(tick);
    if (!run && frameId) {
      cancelAnimationFrame(frameId);
      frameId = 0;
      previousTime = null;
    }
  }

  function resetPointer() {
    aimX = 0;
    aimY = 0;
  }

  scene.addEventListener('pointermove', event => {
    if (!frameId || event.pointerType === 'touch') return;
    const bounds = scene.getBoundingClientRect();
    aimX = ((event.clientX - bounds.left) / bounds.width - .5) * 9;
    aimY = ((event.clientY - bounds.top) / bounds.height - .5) * 7;
  }, { ...options, passive: true });
  scene.addEventListener('pointerleave', resetPointer, options);
  pause.addEventListener('click', () => {
    paused = !paused;
    pause.setAttribute('aria-label', paused ? 'Play replay' : 'Pause replay');
    pause.setAttribute('aria-pressed', String(paused));
    sync();
  }, options);
  media.addEventListener('change', () => {
    if (media.matches) {
      resetPointer();
      x = y = 0;
      camera.style.translate = '';
      backplane.style.transform = '';
      aura.style.transform = '';
      scan.style.transform = '';
      scan.style.opacity = '';
      select(staticCall, true);
    }
    sync();
  }, options);
  document.addEventListener('visibilitychange', sync, options);
  const observer = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    sync();
  });
  select(index, media.matches, true);
  observer.observe(scene);
  slot.dataset.hvReady = '';

  return () => {
    cancelAnimationFrame(frameId);
    observer.disconnect();
    events.abort();
    scene.remove();
    delete slot.dataset.hvReady;
    presentations.delete(slot);
  };
}

export function mountHeroViz(root = document.getElementById('hero-viz')) {
  const slot = root?.matches('[data-hv-slot]') ? root : root?.querySelector('[data-hv-slot]');
  if (!slot) return Promise.resolve(null);
  if (!presentations.has(slot)) presentations.set(slot, createPlayer(slot));
  return presentations.get(slot);
}

mountHeroViz();
