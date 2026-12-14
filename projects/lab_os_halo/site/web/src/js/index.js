/* Home recorded PPMS replay. All instruments, data and replays are simulated. No real hardware was used. */
const root = document.querySelector('[data-ppms-replay]');
const find = (selector) => root.querySelector(selector);
const trace = find('.home-trace');
const grid = find('[data-chart-grid]');
const setpointPath = find('[data-setpoint]');
const sampleGroup = find('[data-samples]');
const cursor = find('[data-cursor]');
const slider = find('[data-call-slider]');
const previous = find('[data-previous]');
const next = find('[data-next]');
const play = find('[data-play]');
const sampleOutput = find('[data-current-sample]');
const setpointOutput = find('[data-current-setpoint]');
const settledOutput = find('[data-current-settled]');
const callCount = find('[data-call-count]');
const actionName = find('[data-action-name]');
const status = find('[data-replay-status]');
const motion = matchMedia('(prefers-reduced-motion: reduce)');
const samples = [];
const setpoints = [];
let steps = [];
let currentCall = Number(slider.value);
let timer = 0;
let low = Infinity;
let high = -Infinity;
let plotRight = 0;
const plotLeft = 36;
const plotTop = 10;

function svgElement(name, attributes, text) {
  const element = document.createElementNS('http://www.w3.org/2000/svg', name);
  for (const key in attributes) element.setAttribute(key, attributes[key]);
  if (text !== undefined) element.textContent = text;
  return element;
}

function acceptedSetpoint(row) {
  return row.tool === 'set_temperature' && row.ok === true ? row.args?.temperature_K : undefined;
}

function collectTrace() {
  for (const [index, row] of steps.entries()) {
    const sample = row.panel?.T_sample;
    if (Number.isFinite(sample)) {
      samples.push({ index, value: sample });
      low = Math.min(low, sample);
      high = Math.max(high, sample);
    }
    const value = acceptedSetpoint(row) ?? (row.tool === 'read_telemetry' ? row.panel?.T_setpoint_K : undefined);
    if (Number.isFinite(value) && value !== setpoints.at(-1)?.value) {
      setpoints.push({ index, value });
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
  }
  const padding = Math.max((high - low) * .12, .5);
  low -= padding;
  high += padding;
}

function chartX(index) {
  return plotLeft + index / Math.max(steps.length - 1, 1) * (plotRight - plotLeft);
}

function updateCursor() {
  const x = chartX(currentCall - 1);
  cursor.setAttribute('x1', x);
  cursor.setAttribute('x2', x);
}

function drawTrace(width, height) {
  if (width < 80 || height < 48) return;
  const bottom = height - 24;
  plotRight = width - 12;
  const chartY = (value) => bottom - (value - low) / (high - low) * (bottom - plotTop);
  trace.setAttribute('viewBox', `0 0 ${width} ${height}`);

  const axes = document.createDocumentFragment();
  for (const fraction of [0, .25, .5, .75, 1]) {
    const value = low + fraction * (high - low);
    const y = chartY(value);
    axes.append(
      svgElement('line', { x1: plotLeft, x2: plotRight, y1: y, y2: y }),
      svgElement('text', { x: plotLeft - 7, y, 'dominant-baseline': 'middle', 'text-anchor': 'end' }, value.toFixed(1)),
    );
  }
  const lastIndex = steps.length - 1;
  for (const index of [0, Math.round(lastIndex / 2), lastIndex]) {
    const x = chartX(index);
    axes.append(
      svgElement('line', { x1: x, x2: x, y1: plotTop, y2: bottom }),
      svgElement('text', { x, y: height - 5, 'text-anchor': 'middle' }, index + 1),
    );
  }
  grid.replaceChildren(axes);

  let path = '';
  for (const { index, value } of setpoints) {
    const x = chartX(index);
    const y = chartY(value);
    path += path ? `H${x}V${y}` : `M${x} ${y}`;
  }
  setpointPath.setAttribute('d', path ? `${path}H${plotRight}` : '');
  sampleGroup.replaceChildren(...samples.map(({ index, value }) => svgElement('circle', { cx: chartX(index), cy: chartY(value), r: 3 })));
  cursor.setAttribute('y1', plotTop);
  cursor.setAttribute('y2', bottom);
  updateCursor();
}

function kelvin(value) {
  if (!Number.isFinite(value)) return 'n/a';
  return `${Number.isInteger(value) ? value.toFixed(1) : value} K`;
}

function setCall(call) {
  currentCall = Math.max(1, Math.min(steps.length, call));
  const row = steps[currentCall - 1];
  const sample = kelvin(row.panel?.T_sample);
  const target = kelvin(acceptedSetpoint(row) ?? row.panel?.T_setpoint_K);
  const settled = row.panel?.settled === true ? 'Yes' : row.panel?.settled === false ? 'No' : 'n/a';
  sampleOutput.textContent = sample;
  setpointOutput.textContent = target;
  settledOutput.textContent = settled;
  slider.value = currentCall;
  callCount.textContent = `Call ${currentCall} / ${steps.length}`;
  const seconds = row.args?.seconds;
  const timed = Number.isFinite(seconds);
  actionName.textContent = timed ? `${row.tool} · ${seconds} s` : row.tool;
  const action = row.tool.replaceAll('_', ' ') + (timed ? `, ${seconds} simulated seconds` : '');
  slider.setAttribute('aria-valuetext', `Call ${currentCall} of ${steps.length}: ${action}. Sample ${sample}. Setpoint ${target}. Settled: ${settled}.`);
  previous.disabled = currentCall === 1;
  next.disabled = currentCall === steps.length;
  updateCursor();
}

function updatePlaybackControl() {
  play.disabled = !steps.length || motion.matches;
  play.textContent = timer ? 'Pause' : 'Play';
  play.setAttribute('aria-label', `${play.textContent} the recorded replay`);
  play.title = motion.matches ? 'Playback is disabled in reduced motion. Step or scrub through the recording.' : '';
}

function stopPlayback() {
  clearInterval(timer);
  timer = 0;
  updatePlaybackControl();
}

play.addEventListener('click', () => {
  if (timer) {
    stopPlayback();
    return;
  }
  if (currentCall === steps.length) setCall(1);
  timer = setInterval(() => {
    setCall(currentCall + 1);
    if (currentCall === steps.length) stopPlayback();
  }, 1800);
  updatePlaybackControl();
});

function stepBy(delta) {
  stopPlayback();
  setCall(currentCall + delta);
  status.textContent = slider.getAttribute('aria-valuetext');
}

previous.addEventListener('click', () => stepBy(-1));
next.addEventListener('click', () => stepBy(1));
slider.addEventListener('input', () => { stopPlayback(); setCall(Number(slider.value)); });
motion.addEventListener('change', stopPlayback);

async function loadReplay() {
  try {
    const response = await fetch('./demos/ppms.json');
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const payload = await response.json();
    const rows = payload?.arms?.tuned?.steps;
    if (!Array.isArray(rows) || !rows.length) throw new Error('Recorded tuned steps are unavailable.');
    steps = rows;
    collectTrace();
  } catch {
    status.textContent = 'The PPMS replay could not load. Open All demos for the full exhibit.';
    status.classList.remove('sr');
    return;
  }
  slider.max = steps.length;
  slider.disabled = false;
  setCall(currentCall);
  updatePlaybackControl();
  new ResizeObserver(([entry]) => drawTrace(entry.contentRect.width, entry.contentRect.height)).observe(trace);
  status.textContent = 'Replay ready.';
}

loadReplay();

const instrumentStrip = document.querySelector('.home-instrument-strip');
instrumentStrip.addEventListener('focusin', ({ target }) => {
  if (!target.matches('.home-instrument:focus-visible') || instrumentStrip.scrollWidth <= instrumentStrip.clientWidth) return;
  const stripLeft = instrumentStrip.getBoundingClientRect().left;
  const gutter = parseFloat(getComputedStyle(instrumentStrip).scrollPaddingInlineStart);
  instrumentStrip.scrollBy({ left: target.getBoundingClientRect().left - stripLeft - gutter, behavior: 'instant' });
});
