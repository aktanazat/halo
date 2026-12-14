// All instruments, data and replays are simulated. No real hardware was used.
import { PPMS, limits } from './ppms-core.js';
import { plan, startTrace, traceAction } from './ppms-plan.js';
import { plot } from './ppms-plot.js';
import recorded from './ppms-replay.js';
import archive from './ppms-commands.js';
import { mountConsole } from './instrument-console.js';

const mounted = new WeakMap();
const goalK = 10;
const total = archive.steps.length;
const commandText = (tool, args) => `${tool}(${JSON.stringify(args)})`;

function sequenceCommand(tool, args) {
  if (tool === 'set_temperature') return [tool, `set_temperature(${args.temperature_K} K)`];
  if (tool === 'quench_recovery_or_stabilize') return ['stabilize', `stabilize(${args.seconds} s)`];
  if (tool === 'set_field') return [tool, `set_field(${args.field_T} T, ${args.rate_T_s} T/s)`];
  if (tool === 'set_switch_heater') return [tool, 'set_switch_heater(on)'];
  return [tool, `${tool}()`];
}

export function mountSimLab(root = document.getElementById('sim-lab')) {
  if (!root) return null;
  if (mounted.has(root)) return mounted.get(root);
  const get = key => root.querySelector(`[data-sl-${key}]`);
  const form = get('form');
  const phase = get('phase');
  const replay = get('replay');
  const announce = get('announce');
  const enabled = root.querySelectorAll('[data-sl-enable]');
  const sweep = root.querySelectorAll('[data-sl-sweep] input');
  const watch = get('watch'), next = get('next');
  const challenge = get('challenge'), count = get('count'), proof = get('proof');
  const target = get('challenge-k'), hold = get('challenge-hold');
  const drillActions = challenge.querySelectorAll('button');
  const progress = get('progress');
  const instrument = mountConsole(root.querySelector('[data-console]'), get('log'));
  const readout = ['sample', 'chamber', 'field'].map(get);
  const temperature = plot(get('temperature'), 'sample');
  const magnet = plot(get('magnet'), 'field');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const listeners = new AbortController();
  const opts = { signal: listeners.signal };
  let run = startTrace();
  let mode = 'idle', state = run.points[0], time = 0, index = 0;
  let frame = 0, previous = 0, motion = null, visible = false;
  let previewPending = true;
  let playing = false, step = 0, lastSettled = null;
  let calls = 0, proved = false;
  let commandIndex = 0, commandFinish = null;

  function charts() {
    const overlay = replay.checked ? recorded.samples : [];
    temperature.compose(run, overlay);
    magnet.compose(run, overlay);
    draw();
  }

  function draw() {
    temperature.draw(time, state);
    magnet.draw(time, state);
  }

  function status(label, verified = false, transition = false) {
    phase.textContent = label;
    phase.toggleAttribute('data-sl-verified', verified);
    phase.toggleAttribute('data-sl-confirmed', transition);
  }

  function panel() {
    const values = [state.sample.toFixed(3), state.chamber.toFixed(3), state.field.toFixed(3)];
    for (let i = 0; i < readout.length; i++) {
      if (readout[i].textContent !== values[i]) readout[i].textContent = values[i];
    }
    instrument.time(time);
    if (mode === 'sweep') revealSequenceCommands();
  }

  function revealSequenceCommands() {
    const { commands } = run;
    while (commandIndex < commands.length) {
      const { start, end, tool, args, result } = commands[commandIndex];
      if (start > time) break;
      if (!commandFinish) {
        const [name, text] = sequenceCommand(tool, args);
        commandFinish = instrument.record(start, text, 'Running', name);
      }
      if (end > time) break;
      commandFinish(result);
      commandFinish = null;
      commandIndex++;
    }
  }

  function position(value) {
    time = value;
    while (index + 1 < run.points.length && run.points[index + 1].time <= time) index++;
    const point = run.points[index];
    const next = run.points[index + 1];
    if (!next || next.time === point.time) {
      state = point;
      return;
    }
    const t = (time - point.time) / (next.time - point.time);
    state = {
      chamber: point.chamber + (next.chamber - point.chamber) * t,
      sample: point.sample + (next.sample - point.sample) * t,
      field: point.field + (next.field - point.field) * t,
      phase: point.phase,
    };
  }

  function pause() {
    if (frame) cancelAnimationFrame(frame);
    frame = 0;
    previous = 0;
  }

  function complete() {
    if (!motion) return;
    const work = motion;
    motion = null;
    pause();
    if (work.draw) {
      position(work.to);
      panel();
      draw();
    }
    work.done();
  }

  function animate(stamp) {
    frame = 0;
    const work = motion;
    if (previous) work.elapsed += stamp - previous;
    previous = stamp;
    const fraction = work.elapsed / work.duration;
    if (fraction >= 1) { complete(); return; }
    if (work.draw) {
      position(work.from + (work.to - work.from) * fraction);
      if (mode === 'sweep' && phase.textContent !== state.phase) status(state.phase);
      panel();
      draw();
    }
    schedule();
  }

  function schedule() {
    if (motion && !reduced.matches && visible && !document.hidden && !frame &&
        (mode !== 'watch' || playing)) frame = requestAnimationFrame(animate);
  }

  function move(to, duration, done, drawStep = true) {
    motion = { from: time, to, duration, elapsed: 0, done, draw: drawStep };
    if (reduced.matches || !duration) complete();
    else schedule();
  }

  function syncMode() {
    for (const input of sweep) input.disabled = form.elements.mode.value !== 'sweep';
  }

  function syncControls() {
    const watching = mode === 'watch' && (step < total || Boolean(motion));
    watch.textContent = !watching ? 'Play replay' : reduced.matches ? 'Restart replay' :
      playing ? 'Pause replay' : 'Resume replay';
    next.disabled = !watching;
    challenge.disabled = mode !== 'challenge';
    const locked = Boolean(motion) || proved;
    target.readOnly = hold.readOnly = locked;
    for (const button of drillActions) button.setAttribute('aria-disabled', String(locked));
  }

  function begin(nextMode, sim) {
    previewPending = false;
    pause();
    motion = null;
    playing = false;
    mode = nextMode;
    step = time = index = 0;
    lastSettled = null;
    run = startTrace(sim);
    state = run.points[0];
    commandIndex = 0;
    commandFinish = null;
    instrument.clear();
    instrument.state('Ready');
    instrument.time(0);
    progress.hidden = true;
    progress.textContent = '';
    announce.textContent = '';
    status('Ready');
  }

  function clearChallenge() {
    calls = 0;
    proved = false;
    count.textContent = calls;
    proof.textContent = 'Readback pending';
    target.value = target.defaultValue;
    hold.value = hold.defaultValue;
  }

  function reset() {
    begin('idle');
    instrument.record(0, 'reset()', 'Ready', 'reset');
    clearChallenge();
    form.reset();
    syncMode();
    syncControls();
    charts();
    panel();
  }

  function call(tool, args, archiveStep = null) {
    const isWatch = archiveStep !== null;
    const number = isWatch ? ++step : ++calls;
    if (!isWatch) count.textContent = calls;
    progress.textContent = isWatch ? `Call ${number} / ${total}` : `Your call ${number}`;
    progress.hidden = false;
    const { sim } = run;
    const finish = instrument.record(time, commandText(tool, args), 'Running', tool);
    const error = traceAction(run, tool, args, tool);
    const length = run.time - time;
    const isRead = tool === 'read_telemetry';
    const settled = isRead && !error && sim.settled;
    const confirmed = settled && !sim.quenched && !sim.pending.size;
    const transition = confirmed && lastSettled === false;
    if (isRead) lastSettled = settled;
    const verified = isWatch ? confirmed : confirmed && sim.target === goalK &&
      Math.abs(sim.sample - goalK) <= limits.sampleBand;
    let label = error ?? 'Readback pending';
    if (!error) {
      if (isRead) label = verified && !isWatch ? 'settled: true · 10 K verified' : `settled: ${settled}`;
      else if (sim.result?.diagnoses) label = `Diagnosis: ${sim.result.diagnoses.join(', ')}`;
      else if (sim.result?.recovered) label = 'Contact recovered · readback pending';
      else if (tool === 'measure_transport') label = `Ideal ${sim.result.ideal_resistance_ohm.toPrecision(4)} Ω · Archived ${archiveStep.recordedResistance} Ω`;
      else if (tool === 'submit_result') label = 'Instrument parked · grading not replayed';
    }
    const mismatch = isWatch && (error === null) !== archiveStep.ok;
    status('Executing call');
    instrument.state('Running');
    if (!isWatch && length) announce.textContent = 'Stabilizing…';
    position(time);
    charts();
    const duration = isWatch ? (playing ? Math.min(850, 320 + length * 2) : 0) : length ? 720 : 0;
    move(run.time, duration, () => {
      if (mismatch) label = 'Live response differs from the archive.';
      finish(label);
      if (mismatch || (!isWatch && error)) instrument.state('Blocked');
      else if (isWatch) instrument.state(step === total ? 'Complete' : playing ? 'Running' : 'Paused');
      else instrument.state(verified ? 'Complete' : 'Ready');
      status(label, verified, transition || (verified && !isWatch));
      if (!isWatch) {
        proved = verified;
        proof.textContent = verified ? '10 K verified' : label;
        announce.textContent = verified ? `10 K verified in ${calls} calls.` : label;
      } else {
        if (mismatch || step === total) playing = false;
        if (transition || step === total || mismatch) announce.textContent = label;
        if (playing) move(time, transition ? 1000 : 180, watchNext, false);
      }
      syncControls();
    });
    syncControls();
  }

  function watchNext() {
    if (step < total) {
      const command = archive.steps[step];
      call(command.tool, command.args, command);
    }
  }

  function watchToggle() {
    if (mode === 'watch' && (step < total || motion) && !reduced.matches) {
      playing = !playing;
      if (!playing) {
        pause();
        instrument.state('Paused');
      } else if (motion) {
        instrument.state('Running');
        schedule();
      } else watchNext();
      syncControls();
      return;
    }
    begin('watch', new PPMS('standard', archive.scenario));
    run.horizon = run.sim.budget;
    playing = !reduced.matches;
    watchNext();
  }

  function startChallenge() {
    begin('challenge');
    clearChallenge();
    instrument.record(0, 'start_drill()', 'Ready', 'start_drill');
    status('Set temperature, stabilize, then read telemetry.');
    syncControls();
    charts();
    panel();
    target.focus({ preventScroll: true });
  }

  function yourCall(tool, args) {
    if (mode === 'challenge' && !motion && !proved) call(tool, args);
  }

  function runSequence(preview = false) {
    begin('sweep');
    const values = form.elements;
    run = plan({ mode: values.mode.value, targetK: values.targetK.valueAsNumber,
      returnK: values.returnK.valueAsNumber, hold: values.hold.valueAsNumber,
      targetT: values.targetT.valueAsNumber, returnT: values.returnT.valueAsNumber, rate: values.rate.valueAsNumber });
    position(0);
    instrument.state('Running');
    status(state.phase);
    charts();
    panel();
    syncControls();
    move(run.time, run.time ? Math.min(10000, Math.max(2200, run.time * 18)) : 0, () => {
      instrument.state(run.error ? 'Blocked' : 'Complete');
      status(run.error ?? state.phase, run.verified);
      if (preview) return;
      announce.textContent = run.verified
        ? `Readback verified. Sample ${state.sample.toFixed(3)} K. Field ${state.field.toFixed(3)} T.`
        : (run.error ?? 'Readback not verified.');
    });
  }

  function visibility() {
    if (document.hidden || !visible) {
      pause();
      if (motion) instrument.state('Paused');
    } else if (previewPending) runSequence(true);
    else if (motion) {
      if (mode !== 'watch' || playing) instrument.state('Running');
      schedule();
    }
  }

  const observer = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    visibility();
  });
  observer.observe(root);
  const resize = new ResizeObserver(charts);
  resize.observe(root);
  form.addEventListener('submit', event => {
    event.preventDefault();
    runSequence();
  }, opts);
  form.addEventListener('input', () => { previewPending = false; }, opts);
  form.addEventListener('change', event => { if (event.target.name === 'mode') syncMode(); }, opts);
  get('reset').addEventListener('click', reset, opts);
  watch.addEventListener('click', watchToggle, opts);
  next.addEventListener('click', () => {
    playing = false;
    if (motion?.draw) complete();
    else {
      if (motion) { pause(); motion = null; }
      watchNext();
    }
  }, opts);
  get('start').addEventListener('click', startChallenge, opts);
  get('set').addEventListener('click', () => yourCall('set_temperature', { temperature_K: target.valueAsNumber }), opts);
  get('stabilize').addEventListener('click', () => yourCall('quench_recovery_or_stabilize',
    { mode: 'stabilize', seconds: hold.valueAsNumber }), opts);
  get('read').addEventListener('click', () => yourCall('read_telemetry', {}), opts);
  replay.addEventListener('change', charts, opts);
  reduced.addEventListener('change', () => {
    if (reduced.matches) {
      playing = false;
      if (motion?.draw) complete();
      else { pause(); motion = null; }
      if (mode === 'watch' && step < total) instrument.state('Paused');
    }
    syncControls();
  }, opts);
  document.addEventListener('visibilitychange', visibility, opts);
  for (const fieldset of enabled) fieldset.disabled = false;
  syncMode();
  get('archive-count').textContent = total;
  syncControls();
  root.setAttribute('data-sl-live', '');
  if (reduced.matches) runSequence(true);
  else charts();

  function destroy() {
    reset();
    pause();
    listeners.abort();
    observer.disconnect();
    resize.disconnect();
    replay.checked = false;
    for (const fieldset of enabled) fieldset.disabled = true;
    for (const key of ['temperature', 'magnet']) get(key).width = 300;
    root.removeAttribute('data-sl-live');
    mounted.delete(root);
  }
  const api = { reset, destroy };
  mounted.set(root, api);
  return api;
}

mountSimLab();
