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
  mode: 'Mode', seconds: 'Requested duration',
};
const starts = new Map();
const timeline = [];
for (const key of tour) {
  starts.set(key, timeline.length);
  for (const step of recordings[key].steps) timeline.push({ key, step });
}
const openingCall = timeline.findIndex(({ key, step }) => key === 'ppms' && step[0] === 26);
const presentations = new WeakMap();
const beat = 2520;
const sentAt = .22;
const responseAt = .34;
const returnedAt = .60;
const samples = 50;
const ppmsSteps = recordings.ppms.steps;
const targetFields = ['temperature_K', 'T_setpoint_K'];
const sampleFields = ['T_sample', 'T_sample_K'];
const ppmsBeats = [
  ['setpoint', 'Setpoint'], ['unsettled', 'Not settled'], ['stabilize', 'Wait request'],
  ['settled', 'Settled'], ['transport', 'Transport'],
];
const callStart = ppmsSteps[0][0];
const callX = call => 40 + 35 * (call - callStart);
const temperatureY = kelvin => (40 - (kelvin - 6) * 5.5).toFixed(2);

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

function temperatureFrame(through) {
  const targets = [];
  const samples = [];
  const description = [];
  for (const [call, , , , readings] of ppmsSteps) {
    if (call > through) break;
    for (const reading of readings) {
      const [field, value, unit] = reading;
      if (unit !== 'K') continue;
      const target = targetFields.includes(field);
      if (!target && !sampleFields.includes(field)) continue;
      const label = `${target ? labels.T_setpoint_K : labels.T_sample}: call ${call}, ${fieldValue(...reading)}`;
      description.push(label);
      const x = callX(call) + (target ? -4 : 4);
      const y = temperatureY(value);
      const detail = `data-call="${call}"><title>${label}</title>`;
      if (target) targets.push(`<path d="M${x - 3} ${y}h6" ${detail}</path>`);
      else samples.push(`<circle cx="${x}" cy="${y}" r="2.8" ${detail}</circle>`);
    }
  }
  return {
    markup: `<g class="hv-target">${targets.join('')}</g><g class="hv-sample">${samples.join('')}</g>`,
    description: `PPMS recorded points by call, not a continuous trace.${description.length ? ` ${description.join('; ')}.` : ''}`,
  };
}

const temperatureFrames = ppmsSteps.map(([call]) => temperatureFrame(call));
const emptyFrame = temperatureFrame(0);

async function createPlayer(slot) {
  const diagramSlot = slot.closest('.story-stage')?.querySelector('[data-hv-map]');
  if (!diagramSlot) return null;
  const response = await fetch(diagram);
  if (!response.ok) return null;
  const svg = new DOMParser().parseFromString(await response.text(), 'image/svg+xml').documentElement;
  if (svg.localName !== 'svg') return null;

  const scene = document.createElement('figure');
  scene.className = 'hv-scene';
  scene.innerHTML = `
    <div class="hv-hud">
      <div class="hv-header">
        <p class="hv-identity"><strong></strong><span></span></p>
        <button class="hv-pause" type="button" aria-label="Play replay" aria-pressed="true">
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
        <div class="hv-plot-head"><span>Temperature · K</span><span data-hv-beat-note></span></div>
        <svg class="hv-spark" data-hv-plot viewBox="0 0 200 46" role="img" aria-label="PPMS recorded points by call">
          <rect data-hv-cursor x="28" y="3" width="24" height="40" rx="4" aria-hidden="true"/>
          <path class="hv-spark-base" d="M22 7h176M22 23.5h176M22 40h176" aria-hidden="true"/>
          <g class="hv-scale" aria-hidden="true"><text x="16" y="7">12</text><text x="16" y="23.5">9</text><text x="16" y="40">6</text></g>
          <g data-hv-points></g>
        </svg>
        <ol class="hv-ticker" aria-label="Replay calls"></ol>
      </div>
    </div>
    <p class="hv-disclosure">${disclosure}</p>
  `;
  const $ = selector => scene.querySelector(selector);
  const map = document.createElement('div');
  map.className = 'hv-map hv-map-player';
  map.innerHTML = '<div class="hv-aura"></div><div class="hv-camera"></div>';
  const inMap = selector => map.querySelector(selector);
  const camera = inMap('.hv-camera');
  const aura = inMap('.hv-aura');
  const pause = $('.hv-pause');
  const name = $('.hv-identity strong');
  const arm = $('.hv-identity span');
  const call = $('.hv-call');
  const readingKeys = scene.querySelectorAll('.hv-readings dt');
  const readingValues = scene.querySelectorAll('.hv-readings dd');
  const [symbol, result] = scene.querySelectorAll('.hv-result span');
  const plot = $('.hv-spark');
  const curves = $('[data-hv-points]');
  const cursor = $('[data-hv-cursor]');
  const beatNote = $('[data-hv-beat-note]');
  const ticker = $('.hv-ticker');
  const media = matchMedia('(prefers-reduced-motion: reduce)');
  const events = new AbortController();
  const options = { signal: events.signal };
  const stations = new Map();
  camera.append(svg);
  slot.append(scene);
  diagramSlot.prepend(map);

  const command = inMap('[data-hv-pulse="command"]');
  const readback = inMap('[data-hv-pulse="readback"]');
  const trail = inMap('[data-hv-pulse="trail"]');
  const tail = [...trail.children];
  const backplane = inMap('.hv-backplane');
  const scan = inMap('.hv-scan-strip');
  let active;
  let step;
  let index = openingCall;
  let local;
  let still;
  let phase;
  let openingFrame = false;
  let frameId = 0;
  let visible = false;
  let paused = true;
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
      select(key === 'ppms' ? openingCall : starts.get(key), paused || media.matches);
    }, options);
    map.append(button);
    const wire = inMap(`[data-hv-wire="${key}"]`);
    const drawing = inMap(`[data-hv-station="${key}"]`);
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
    if (scene.hasAttribute('data-hv-beat')) {
      beatNote.textContent = checked ? ppmsBeats[local][1] : 'Awaiting reply';
    }
    const [, , status, description, readings] = step;
    const setpointCommand = step === ppmsSteps[0];
    const unsettled = step === ppmsSteps[1];
    const waiting = step === ppmsSteps[2];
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
        readingKeys[i].textContent = checked && unsettled ? (i === 0 ? 'Target accepted' : 'Sample readback')
          : setpointCommand && reading ? labels.T_setpoint_K : labels[field] || field || '';
        const series = !plot.hasAttribute('hidden') && (targetFields.includes(field) ? 'target' : sampleFields.includes(field) ? 'sample' : '');
        if (series) readingKeys[i].dataset.series = series;
        else delete readingKeys[i].dataset.series;
        readingValues[i].textContent = checked && waiting && i === 1 ? `${reading[1]} simulated seconds`
          : reading ? fieldValue(...reading) : missingSample ? 'Not read yet' : '';
      }
      symbol.textContent = checked ? glyphs[status] : '…';
      result.textContent = checked ? (unsettled ? 'Not settled' : waiting ? 'Accepted · no sample readback' : description)
        : setpointCommand ? 'Awaiting acknowledgment' : 'Awaiting response';
    }
  }

  function select(to, freeze) {
    index = to;
    still = freeze;
    openingFrame = freeze;
    elapsed = 0;
    phase = null;
    const { key, step: next } = timeline[to];
    const ppms = key === 'ppms';
    const station = stations.get(key);
    local = to - starts.get(key);
    scene.dataset.hvCall = next[0];
    if (ppms) {
      scene.dataset.hvBeat = ppmsBeats[local][0];
      cursor.setAttribute('x', callX(next[0]) - 12);
    } else {
      delete scene.dataset.hvBeat;
    }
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
      plot.toggleAttribute('hidden', !ppms);
      ticker.replaceChildren(...recordings[key].steps.map(([number]) => {
        const mark = document.createElement('li');
        if (ppms) {
          const seek = document.createElement('button');
          seek.type = 'button';
          seek.dataset.hvSeek = number;
          seek.textContent = number;
          seek.setAttribute('aria-label', `Call ${number}: ${ppmsBeats[number - callStart][1]}`);
          mark.append(seek);
        } else {
          mark.textContent = number;
        }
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
    show(freeze ? 'checked' : 'command');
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
  function setPaused(value) {
    paused = value;
    pause.setAttribute('aria-label', paused ? 'Play replay' : 'Pause replay');
    pause.setAttribute('aria-pressed', String(paused));
    sync();
  }
  pause.addEventListener('click', () => setPaused(!paused), options);
  ticker.addEventListener('focusin', () => setPaused(true), options);
  ticker.addEventListener('click', event => {
    const seek = event.target.closest('[data-hv-seek]');
    if (!seek) return;
    setPaused(true);
    select(starts.get('ppms') + Number(seek.dataset.hvSeek) - callStart, true);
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
      setPaused(true);
      select(index, true);
    }
    sync();
  }, options);
  document.addEventListener('visibilitychange', sync, options);
  const observer = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    sync();
  });
  select(index, true);
  observer.observe(scene);
  slot.dataset.hvReady = '';
  diagramSlot.dataset.hvReady = '';

  return () => {
    cancelAnimationFrame(frameId);
    observer.disconnect();
    events.abort();
    scene.remove();
    map.remove();
    delete diagramSlot.dataset.hvReady;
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
