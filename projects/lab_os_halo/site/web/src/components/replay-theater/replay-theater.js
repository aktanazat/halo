// All instruments, data and replays are simulated. No real hardware was used.
import {mountGauge, prepareGauge} from './replay-gauge.js';

const disclosure = 'All instruments, data and replays are simulated. No real hardware was used.';
const suites = new Map([
  ['ppms', {name:'PPMS', opening:25, watch:'The temperature command is accepted before the sample reaches its target.'}],
  ['potentiostat', {name:'Potentiostat', watch:'Watch the cell checks before the impedance test and voltage sweep.'}],
  ['hplc', {name:'HPLC', watch:'Follow the baseline warning, the detector re-zero and the two recorded UV traces.'}],
  ['cstr', {name:'Reactor', watch:'The simulated clock never advances: the archive records 305 K at 0 s, even as wait calls are refused.'}],
  ['comparison', {name:'ScreenCheck', watch:'Follow the settings checks and the recorded plot readback.'}],
  ['screencheck', {name:'Stock ScreenCheck', watch:'Watch the screen reject repeated calls that use the wrong argument keys.'}],
  ['manual2driver', {name:'Manual2Driver', watch:'Watch the manual lookup and instrument probes before the driver and checker are submitted.'}],
]);
const screenPeer = new Map([['comparison','screencheck'], ['screencheck','comparison']]);
const stockWatch = {
  ppms: 'Watch the repeated field commands rejected by the simulator.',
  potentiostat: 'Watch the impedance test fail repeatedly after the cell checks.',
  hplc: 'Watch the failed injections send the run back to diagnostics.',
  comparison: 'Watch the repeated rejected temperature entries.',
};
const watchFor = (kind, arm) => (arm.id === 'base' && stockWatch[kind]) || suites.get(kind).watch;
const typeRate = .068;
const typedLimit = 96;
const fadeMs = 320;
const drawMs = 980;
const nextAt = 1000;
const readHold = 1900;
const scaleProgress = (time, duration) => Math.max(0, Math.min(1, time / duration));
const checkpoint = 'Recorded replay · earlier Lab OS checkpoint · TRAIN case';
const pairedCheckpoint = 'Paired TRAIN replay · stock vs earlier checkpoint';
const historical = 'Historical stock-only replay · not a tuned result';
const readbackHash = '#ppms-readback';
const compareHash = '#ppms-compare';
const ppmsHash = () => location.hash === readbackHash || location.hash === compareHash;
const routeKey = () => ppmsHash() ? 'ppms' : location.hash.startsWith('#demo-') ? location.hash.slice(6) : '';
const ordinal = (index) => String(index).padStart(2, '0');
const make = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
};
const pretty = (value) => JSON.stringify(value, null, 2);
const instrumentFields = new Set(['panel', 'measure', 'measurement']);

function readArms(data) {
  if (!data.arms) return [{name: 'Stock Gemma', tag: historical, initial: data.initial_panel, steps: data.steps}];
  const entries = Array.isArray(data.arms) ? data.arms.map(arm => [arm.name === 'Stock Gemma' ? 'base' : 'tuned', arm]) : Object.entries(data.arms);
  return entries.sort(([a], [b]) => a === b ? 0 : a === 'tuned' ? -1 : 1).map(([id, arm]) => ({
    id,
    name: arm.name,
    tag: id === 'tuned' ? checkpoint : 'Recorded replay · stock Gemma · TRAIN case',
    ending: arm.reason?.startsWith('Station tool-call budget exhausted') ? 'Call budget exhausted without a valid submission'
      : arm.passed === true ? 'Archive marks this replay as passed' : arm.steps.at(-1)?.done ? 'Final plot readback accepted' : '',
    initial: arm.initial ?? data.initial_panel,
    steps: arm.steps,
  }));
}

function formatStep(step) {
  const argKey = Object.hasOwn(step, 'args') ? 'args' : 'arguments';
  const reply = {};
  const details = [];
  for (const key of ['ok', 'error', 'message', 'warnings']) {
    if (Object.hasOwn(step, key)) reply[key] = step[key];
  }
  for (const [key, value] of Object.entries(step)) {
    if (key === argKey || key === 'tool' || Object.hasOwn(reply, key)) continue;
    if (value !== null && instrumentFields.has(key)) details.push([key, value]);
    else reply[key] = value;
  }
  return {call: pretty({tool: step.tool, [argKey]: step[argKey]}), reply: pretty(reply), details};
}

function keyReadback(kind, step) {
  if (step.ok === false) return 'ok: false';
  const panel = step.panel;
  const measured = step.measure ?? step.measurement;
  const args = step.args ?? step.arguments;
  if (kind === 'ppms') {
    if (typeof panel?.settled === 'boolean') return `settled: ${panel.settled}`;
    if (step.tool === 'set_temperature') return `Temperature setpoint: ${args.temperature_K} K`;
    if (step.tool === 'set_field') return `Field setpoint: ${args.field_T} T`;
  }
  if (kind === 'potentiostat' && typeof panel?.compliance_tripped === 'boolean') return `compliance tripped: ${panel.compliance_tripped}`;
  if (kind === 'hplc' && typeof panel?.equilibrated === 'boolean') return `equilibrated: ${panel.equilibrated}`;
  if (kind === 'cstr' && panel?.T != null) return `Temperature: ${panel.T} K`;
  if (kind === 'comparison' && measured?.element_id && Object.hasOwn(measured, 'expected')) return `${measured.element_id}: ${measured.expected}`;
  if (kind === 'manual2driver') {
    if (measured?.section) return `section: ${measured.section}`;
    if (panel?.probes_used != null && step.tool === 'probe_instrument') return `Probes used: ${panel.probes_used}`;
  }
  if (step.done === true) return 'done: true';
  return Object.hasOwn(step, 'ok') ? `ok: ${step.ok}` : step.tool;
}

function actionLabel(step) {
  const args = step.args ?? step.arguments;
  if (step.tool === 'read_telemetry') return 'Read sample telemetry';
  if (step.tool === 'measure_transport') return 'Measure transport';
  if (step.tool === 'set_temperature' && Number.isFinite(args?.temperature_K)) return `Set target to ${args.temperature_K} K`;
  if (step.tool === 'quench_recovery_or_stabilize' && args?.mode === 'stabilize' && Number.isFinite(args.seconds)) return `Stabilize for ${args.seconds} simulated seconds`;
  if (step.tool === 'read_reactor_state' && Number.isFinite(args?.wait_s)) return `Read reactor state (${args.wait_s} s wait)`;
  if (step.tool === 'diagnose_or_purge' && args?.mode === 'rezero') return 'Re-zero the detector';
  return step.tool;
}

function replyLabel(kind, step, cue) {
  if (step.ok === false) return `Rejected${step.error ? `: ${step.error}` : ''}`;
  const panel = step.panel;
  const args = step.args ?? step.arguments;
  const measurement = step.measure ?? step.measurement;
  if (kind === 'ppms') {
    if (Number.isFinite(panel?.T_sample)) return `${panel.T_sample} K sample · ${cue}`;
    if (step.tool === 'set_temperature') return `Accepted ${args.temperature_K} K target · no sample readback`;
    if (step.tool === 'quench_recovery_or_stabilize' && args?.mode === 'stabilize') return 'Stabilization accepted · no sample readback';
    if (Number.isFinite(measurement?.T_sample_K)) return `Transport result · ${measurement.T_sample_K} K sample`;
  }
  if (kind === 'hplc') {
    if (measurement?.uv_mAU) return `Recorded ${measurement.uv_mAU.length.toLocaleString('en-US')} UV samples`;
    if (Number.isFinite(panel?.baseline_drift_mAU_min)) return `${panel.baseline_drift_mAU_min} mAU/min baseline drift${step.warnings?.length ? ' · warning' : ''}`;
  }
  if (kind === 'cstr' && Number.isFinite(panel?.elapsed_s)) return `${panel.T} K at ${panel.elapsed_s} simulated seconds`;
  return step.done === true ? 'Result recorded' : step.ok === true && cue === 'ok: true' ? 'Accepted' : cue;
}

const chainMarkup = `<ol class="rt-chain" role="list" aria-label="Recorded action chain">
  <li class="rt-phase rt-phase-call"><span class="rt-phase-label">1 · Call</span><strong class="rt-action"></strong></li>
  <li class="rt-phase rt-phase-reply"><span class="rt-phase-label">2 · Reply</span><strong class="rt-outcome"></strong></li>
  <li class="rt-phase rt-phase-next"><span class="rt-phase-label">3 · Next recorded action</span><button class="rt-follow" type="button" hidden></button><span class="rt-chain-end" tabindex="-1" hidden>End of recording</span></li>
</ol>`;
const logMarkup = `${chainMarkup}<details class="rt-transcript"><summary>Call and response data</summary><div class="rt-log-body">
  <div class="rt-code-block rt-call-block"><p class="rt-section-label">Call arguments</p><pre class="rt-code rt-call" tabindex="0"></pre></div>
  <div class="rt-readback"><span></span></div>
  <div class="rt-code-block rt-response-block"><p class="rt-section-label">Instrument response</p><div class="rt-response"></div></div>
</div></details>`;

function mountLog(pane, gauge, seek) {
  const get = (selector) => pane.querySelector(selector);
  const call = document.createTextNode('');
  get('.rt-call').append(call);
  const callBlock = get('.rt-call-block');
  const responseBlock = get('.rt-response-block');
  const response = get('.rt-response');
  const readback = get('.rt-readback');
  const field = readback.querySelector('span');
  const [callPhase, replyPhase, nextPhase] = pane.querySelectorAll('.rt-phase');
  const action = get('.rt-action');
  const outcome = get('.rt-outcome');
  const follow = get('.rt-follow');
  const ending = get('.rt-chain-end');
  let step, nextStep, summary;
  let arm, index, transcript, cue, typing, responseAt;
  follow.addEventListener('click', () => {
    seek(index + 1);
    (follow.hidden ? ending : follow).focus({preventScroll: true});
  });
  let disclosed = false;
  let animating = false;

  function clear() {
    transcript = null;
    call.data = field.textContent = action.textContent = outcome.textContent = follow.textContent = '';
    follow.hidden = ending.hidden = true;
    for (const phase of [callPhase, replyPhase, nextPhase]) phase.removeAttribute('aria-current');
    replyPhase.removeAttribute('data-rejected');
    response.replaceChildren();
    response.style.opacity = field.style.opacity = '';
    readback.style.setProperty('--rt-pulse', 0);
    callBlock.scrollTop = responseBlock.scrollTop = 0;
  }
  function stage(current) {
    for (const phase of [callPhase, replyPhase, nextPhase]) {
      if (phase === current) phase.setAttribute('aria-current', 'step');
      else phase.removeAttribute('aria-current');
    }
  }
  function showNext() {
    if (nextStep && follow.hidden) {
      follow.textContent = `${ordinal(index + 1)} · ${actionLabel(nextStep)} →`;
      follow.hidden = false;
    }
    ending.hidden = Boolean(nextStep);
  }
  function disclose(animate) {
    if (disclosed) return;
    disclosed = true;
    const reply = make('pre', 'rt-code rt-reply', transcript.reply);
    reply.tabIndex = 0;
    const details = make('div', 'rt-details');
    details.append(...transcript.details.map(([field, value]) => {
      const detail = make('details');
      detail.append(make('summary', '', field), make('pre', 'rt-code', pretty(value)));
      return detail;
    }));
    response.replaceChildren(reply, details);
    field.textContent = cue;
    field.title = cue;
    outcome.textContent = summary;
    replyPhase.toggleAttribute('data-rejected', step.ok === false);
    stage(replyPhase);
    gauge?.show(arm.gauge, index, animate);
  }
  function settle() {
    if (!transcript) return;
    call.data = transcript.call;
    disclose(false);
    showNext();
    stage(null);
    response.style.opacity = field.style.opacity = '';
    readback.style.setProperty('--rt-pulse', 0);
    gauge?.progress(1);
    animating = false;
  }
  return {
    clear,
    settle,
    begin(kind, record, to, animate) {
      clear();
      arm = record;
      index = to;
      step = record.steps[to - 1];
      nextStep = record.steps[to];
      cue = keyReadback(kind, step);
      summary = replyLabel(kind, step, cue);
      action.textContent = `${ordinal(to)} · ${actionLabel(step)}`;
      transcript = formatStep(step);
      disclosed = false;
      animating = animate;
      if (!animate) { settle(); return 0; }
      gauge.show(arm.gauge, to - 1, false, to);
      stage(callPhase);
      response.style.opacity = field.style.opacity = '0';
      typing = Math.min(typedLimit, transcript.call.length) / typeRate;
      responseAt = typing + 115;
      return responseAt + readHold;
    },
    frame(elapsed) {
      if (!animating) return;
      const chars = elapsed >= typing ? transcript.call.length : Math.floor(elapsed * typeRate);
      if (chars > call.length) call.appendData(transcript.call.slice(call.length, chars));
      const age = elapsed - responseAt;
      if (age < 0) return;
      disclose(true);
      const fade = scaleProgress(age, fadeMs);
      if (age <= fadeMs || response.style.opacity) {
        response.style.opacity = field.style.opacity = fade === 1 ? '' : String(fade);
      }
      const pulse = (1 - scaleProgress(age, 920)) * Math.min(1, age / 140);
      readback.style.setProperty('--rt-pulse', pulse);
      gauge?.progress(scaleProgress(age, drawMs));
      if (age >= nextAt) {
        showNext();
        stage(nextPhase);
        animating = false;
      }
    },
  };
}

function mountTimeline(list, seek) {
  let buttons = [];
  let active = 0;
  const revealCurrent = () => {
    const button = buttons[active - 1];
    if (!button || !list.getClientRects().length) return;
    const row = button.getBoundingClientRect();
    const area = list.getBoundingClientRect();
    if (row.top < area.top) list.scrollTop -= area.top - row.top;
    else if (row.bottom > area.bottom) list.scrollTop += row.bottom - area.bottom;
  };
  list.parentElement.addEventListener('toggle', revealCurrent);
  return {
    list,
    populate(arm) {
      active = 0;
      let previous = '';
      let count = 0;
      buttons = arm ? arm.steps.map((step, i) => {
        const signature = step.ok === false ? step.tool : '';
        count = signature === previous ? count + 1 : 1;
        previous = signature;
        const li = make('li', 'rt-step-item');
        const button = make('button', 'rt-step');
        button.type = 'button';
        button.dataset.ok = String(step.ok);
        button.title = count > 1 && signature ? `${step.tool} · ${count} consecutive rejections` : step.tool;
        button.tabIndex = -1;
        const dot = make('i', 'rt-dot');
        dot.setAttribute('aria-hidden', 'true');
        const stepNumber = make('span', 'rt-step-n', ordinal(i + 1));
        if (count > 1 && signature) {
          const repeat = make('span', 'rt-repeat', `↻${count}`);
          repeat.setAttribute('aria-label', `${count} consecutive rejections`);
          stepNumber.prepend(repeat);
        }
        button.append(dot, make('span', 'rt-step-name', step.tool), stepNumber);
        button.addEventListener('click', () => seek(i + 1));
        li.append(button);
        return button;
      }) : [];
      list.replaceChildren(...buttons.map(button => button.parentNode));
      list.scrollTop = 0;
    },
    show(to) {
      const next = Math.min(to, buttons.length);
      if (active === next) return;
      const old = buttons[active - 1];
      if (old) { old.removeAttribute('aria-current'); old.tabIndex = -1; }
      active = next;
      const button = buttons[next - 1];
      button.setAttribute('aria-current', 'step');
      button.tabIndex = 0;
      revealCurrent();
    },
    focus() { buttons[active - 1]?.focus({preventScroll:true}); },
  };
}

function mountLane(seek) {
  const node = make('section', 'rt-pane rt-lane');
  node.innerHTML = `<div class="rt-pane-head"><h3 class="rt-pane-title"></h3><span class="rt-lane-count"></span></div>
    <details class="rt-calls"><summary>Inspect calls</summary><ol class="rt-steps" aria-label="Recorded steps"></ol></details>
    ${logMarkup}<div class="rt-lane-chart"></div><p class="rt-lane-end"></p>`;
  const title = node.querySelector('h3');
  const gauge = mountGauge(node.querySelector('.rt-lane-chart'));
  const log = mountLog(node, gauge, seek);
  const count = node.querySelector('.rt-lane-count');
  const end = node.querySelector('.rt-lane-end');
  const timeline = mountTimeline(node.querySelector('.rt-steps'), seek);
  let record;
  let lastStep = 0;
  return {
    node, timeline, log,
    populate(arm) {
      record = arm;
      lastStep = 0;
      title.textContent = arm?.name ?? '';
      node.setAttribute('aria-label', arm?.name ?? 'Recorded steps');
      title.title = arm?.tag ?? '';
      count.textContent = end.textContent = '';
      timeline.populate(arm);
      log.clear();
    },
    show(kind, index, animate) {
      const total = record.steps.length;
      const step = Math.min(index, total);
      timeline.show(step);
      count.textContent = `${ordinal(step)} / ${ordinal(total)}`;
      if (index > total && lastStep === step && end.textContent) return 0;
      end.textContent = '';
      lastStep = step;
      return log.begin(kind, record, step, animate && index <= total);
    },
    revealEnding(index) {
      if (index < record.steps.length || end.textContent) return;
      end.textContent = record.ending ? `Recording ended · ${record.ending}` : 'Recording ended';
    },
  };
}

function mount(host) {
  const source = host.dataset.replaySource ? new URL(host.dataset.replaySource, document.baseURI) : new URL('./data/', import.meta.url);
  const fallback = host.querySelector('.rt-fallback');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const shell = make('div', 'rt-shell');
  shell.setAttribute('role', 'region');
  shell.setAttribute('aria-label', 'Recorded replays');
  shell.tabIndex = 0;
  shell.innerHTML = `<nav class="rt-suites" aria-label="Replay suites"></nav>
    <header class="rt-meta"><div><p class="rt-label"></p><h2 class="rt-title"></h2></div>
      <div class="rt-arms" role="group" aria-label="Replay view"></div></header>
    <div class="rt-guidance"><p class="rt-watch"></p><div class="rt-marks" role="group" aria-label="Jump to recorded evidence" hidden></div></div>
    <div class="rt-deck">
      <section class="rt-pane rt-timeline" aria-label="Replay timeline">
        <div class="rt-pane-head"><h3 class="rt-pane-title">Timeline</h3><span class="rt-count"></span></div>
        <div class="rt-tools"><button type="button" class="rt-control rt-prev" aria-label="Previous step" title="Previous step (←)"><svg viewBox="0 0 12 12" aria-hidden="true"><path d="M8 2 4 6l4 4"/></svg></button>
          <button type="button" class="rt-control rt-play" title="Play or pause (Space)">Play</button>
          <button type="button" class="rt-control rt-next" aria-label="Next step" title="Next step (→)"><svg viewBox="0 0 12 12" aria-hidden="true"><path d="m4 2 4 4-4 4"/></svg></button></div>
        <input class="rt-range" type="range" aria-label="Replay step" min="1" max="1" value="1" step="1">
        <details class="rt-calls"><summary>Inspect calls</summary><ol class="rt-steps" aria-label="Recorded steps"></ol></details>
      </section>
      <section class="rt-pane rt-log" aria-label="Transcript">
        <div class="rt-pane-head"><h3 class="rt-pane-title">Recorded action chain</h3><span class="rt-log-icon" aria-hidden="true"><i></i><i></i><i></i></span></div>
        ${logMarkup}
      </section>
      <section class="rt-pane rt-state" aria-label="Instrument state"></section>
      <div class="rt-split" hidden></div>
    </div>
    <p class="rt-foot">${disclosure}</p><p class="rt-sr" role="status"></p>`;
  const get = (selector) => shell.querySelector(selector);
  const nav = get('.rt-suites');
  const label = get('.rt-label');
  const title = get('.rt-title');
  const watch = get('.rt-watch');
  const marks = get('.rt-marks');
  const armsNode = get('.rt-arms');
  const play = get('.rt-play');
  const previous = get('.rt-prev');
  const next = get('.rt-next');
  const range = get('.rt-range');
  const count = get('.rt-count');
  const status = get('.rt-sr');
  const deck = get('.rt-deck');
  const timelineTitle = get('.rt-timeline .rt-pane-title');
  const logPane = get('.rt-log');
  const statePane = get('.rt-state');
  const split = get('.rt-split');
  const gauge = mountGauge(statePane);
  const log = mountLog(logPane, gauge, seek);
  const timeline = mountTimeline(get('.rt-steps'), seek);
  const lanes = [mountLane(seek), mountLane(seek)];
  split.append(...lanes.map(lane => lane.node));

  const navLinks = new Map();
  const missingAnchors = [];
  for (const [id, suite] of suites) {
    const anchor = replayLink(id, 'rt-suite', suite.name);
    navLinks.set(id, anchor);
    nav.append(anchor);
    const existing = document.getElementById(`demo-${id}`);
    if (!existing || host.contains(existing)) {
      const marker = make('span', 'rt-route');
      marker.id = `demo-${id}`;
      marker.setAttribute('aria-hidden', 'true');
      missingAnchors.push(marker);
    }
  }
  shell.hidden = Boolean(fallback);
  if (fallback) fallback.before(...missingAnchors, shell);
  else host.append(...missingAnchors, shell);

  const records = new Map();
  const modeButtons = new Map();
  let key = '';
  let arm = null;
  let arms = [];
  let compare = false;
  let total = 0;
  let index = 0;
  let finished = false;
  let currentLoad = null;
  let playing = false;
  let visible = !('IntersectionObserver' in window);
  let raf = 0;
  let last = null;
  let elapsed = 0;
  let duration = 0;

  function navigate(kind, hash) {
    if (location.hash !== hash) history.pushState(null, '', hash);
    void select(kind);
  }
  function replayLink(kind, className, text) {
    const anchor = make('a', className, text);
    anchor.href = `#demo-${kind}`;
    anchor.addEventListener('click', (event) => {
      if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      navigate(kind, anchor.hash);
    });
    return anchor;
  }
  function transport() {
    play.textContent = playing ? 'Pause' : 'Play';
    play.disabled = !total || motion.matches;
    play.title = motion.matches ? 'Playback disabled by reduced motion; use the timeline.' : 'Play or pause (Space)';
    previous.disabled = !total || index <= 1;
    next.disabled = !total || index >= total;
    range.disabled = !total;
  }
  function syncRaf() {
    if (!visible || document.hidden || motion.matches) {
      cancelAnimationFrame(raf);
      raf = 0;
      last = null;
      return;
    }
    if (playing && !raf) raf = requestAnimationFrame(tick);
  }
  function pause() {
    playing = false;
    cancelAnimationFrame(raf);
    raf = 0;
    last = null;
    transport();
  }
  function settle() {
    if (!total) return;
    if (compare) for (const lane of lanes) { lane.log.settle(); lane.revealEnding(index); }
    else log.settle();
    duration = elapsed = 0;
  }
  function showStep(to, animate, announce) {
    index = to;
    range.value = String(to);
    count.textContent = `${ordinal(to)} / ${ordinal(total)}`;
    const position = `${to} / ${total}`;
    let stepLabel = position;
    duration = elapsed = 0;
    last = null;
    if (compare) {
      for (const lane of lanes) duration = Math.max(duration, lane.show(key, to, animate));
      stepLabel += ' · Shared call ordinal';
      if (!animate) for (const lane of lanes) lane.revealEnding(index);
    } else {
      const step = arm.steps[to - 1];
      stepLabel += ` · ${step.tool}`;
      timeline.show(to);
      duration = log.begin(key, arm, to, animate);
    }
    range.setAttribute('aria-valuetext', stepLabel);
    if (announce) status.textContent = stepLabel;
    transport();
  }
  function tick(now) {
    raf = 0;
    if (!playing || !visible || document.hidden || motion.matches) return;
    if (last !== null) elapsed += now - last;
    last = now;
    if (compare) for (const lane of lanes) lane.log.frame(elapsed);
    else log.frame(elapsed);
    if (elapsed >= duration) {
      if (compare) for (const lane of lanes) lane.revealEnding(index);
      if (index === total) {
        finished = true;
        settle();
        pause();
        return;
      }
      showStep(index + 1, true, false);
    }
    syncRaf();
  }
  function seek(to, timelineToFocus) {
    if (!total) return;
    pause();
    finished = false;
    showStep(Math.max(1, Math.min(to, total)), false, true);
    timelineToFocus?.focus();
  }
  function chooseMode(mode, start) {
    pause();
    finished = false;
    compare = mode === 'compare';
    arm = compare ? null : mode;
    deck.classList.toggle('rt-compare', compare);
    timeline.list.hidden = logPane.hidden = statePane.hidden = compare;
    split.hidden = !compare;
    label.textContent = compare ? pairedCheckpoint : arm.tag;
    timelineTitle.textContent = compare ? 'Shared call number' : 'Timeline';
    watch.textContent = watchFor(key, compare ? arms[0] : arm);
    for (const [candidate, button] of modeButtons) button.setAttribute('aria-pressed', String(candidate === mode));
    if (compare) {
      const [tuned, stock] = arms;
      tuned.gauge ??= prepareGauge(key, tuned.initial, tuned.steps);
      stock.gauge ??= prepareGauge(key, stock.initial, stock.steps);
      lanes[0].populate(stock);
      lanes[1].populate(tuned);
      total = Math.max(tuned.steps.length, stock.steps.length);
    } else {
      arm.gauge ??= prepareGauge(key, arm.initial, arm.steps);
      timeline.populate(arm);
      total = arm.steps.length;
    }
    range.max = String(total);
    showStep(Math.min(start, total), false, true);
    const landmarks = key === 'ppms' && (compare || arm.id === 'tuned')
      ? [[26, '26 · Readback'], [27, '27 · Wait'], [28, '28 · Settled']]
      : key === 'hplc' && (compare || arm.id === 'tuned')
        ? [[6, '06 · Re-zero'], [15, '15 · UV trace'], [22, '22 · UV trace']]
        : key === 'cstr' ? [[4, '04 · Wait refused'], [60, '60 · Last refusal']] : [];
    marks.replaceChildren(...landmarks.map(([call, text]) => {
      const button = make('button', 'rt-chip', text);
      button.type = 'button';
      button.addEventListener('click', () => seek(call));
      return button;
    }));
    marks.hidden = !landmarks.length;
  }

  function openReplay(kind) {
    const suite = suites.get(kind);
    const atReadback = kind === 'ppms' && location.hash === readbackHash;
    const paired = kind === 'ppms' && location.hash === compareHash && arms.length > 1;
    chooseMode(paired ? 'compare' : arms[0], atReadback ? 26 : suite.opening ?? 1);
  }

  async function select(kind) {
    if (kind === key && (total || currentLoad)) return;
    pause();
    currentLoad?.abort();
    currentLoad = null;
    key = kind;
    arm = null;
    total = 0;
    index = 0;
    transport();
    const suite = suites.get(kind);
    title.textContent = suite.name;
    deck.hidden = true;
    watch.textContent = suite.watch;
    marks.hidden = true;
    label.textContent = '';
    shell.setAttribute('aria-busy', 'true');
    for (const [id, anchor] of navLinks) {
      if (id === kind) anchor.setAttribute('aria-current', 'page');
      else anchor.removeAttribute('aria-current');
    }
    armsNode.replaceChildren();
    modeButtons.clear();
    timelineTitle.textContent = 'Timeline';
    timeline.list.hidden = logPane.hidden = false;
    split.hidden = true;
    timeline.populate(null);
    count.textContent = '';
    log.clear();
    statePane.hidden = false;
    statePane.style.visibility = 'hidden';
    let controller = null;
    try {
      let data = records.get(kind);
      if (!data) {
        if (source.origin !== location.origin) throw new Error('Replay source must be same-origin');
        controller = new AbortController();
        currentLoad = controller;
        const response = await fetch(new URL(`${kind}.json`, source), {signal: controller.signal, mode: 'same-origin'});
        if (!response.ok) throw new Error(`Replay status ${response.status}`);
        data = await response.json();
        if (currentLoad !== controller) return;
        records.set(kind, data);
      }
      arms = readArms(data);
      if (arms.length > 1) {
        for (const [mode, name] of [[arms[0], 'Tuned'], [arms[1], 'Stock'], ['compare', 'Stock vs tuned']]) {
          const button = make('button', 'rt-chip', name);
          button.type = 'button';
          if (mode !== 'compare') button.title = mode.name;
          button.addEventListener('click', () => {
            if (button.getAttribute('aria-pressed') !== 'true') chooseMode(mode, index);
          });
          modeButtons.set(mode, button);
          armsNode.append(button);
        }
      } else armsNode.append(make('span', 'rt-chip', arms[0].name));
      if (screenPeer.has(kind)) armsNode.append(replayLink(screenPeer.get(kind), 'rt-chip', kind === 'comparison' ? 'Historical stock' : 'TRAIN pair'));
      shell.classList.remove('rt-unavailable');
      if (fallback) fallback.hidden = true;
      shell.hidden = false;
      const selectedTab = navLinks.get(kind);
      if (selectedTab.offsetLeft < nav.scrollLeft || selectedTab.offsetLeft + selectedTab.offsetWidth > nav.scrollLeft + nav.clientWidth) {
        nav.scrollLeft = selectedTab.offsetLeft - 8;
      }
      deck.hidden = false;
      openReplay(kind);
      statePane.style.visibility = '';
    } catch (error) {
      if (error.name === 'AbortError' || kind !== key || (controller && currentLoad !== controller)) return;
      deck.hidden = true;
      deck.classList.remove('rt-compare');
      shell.hidden = false;
      shell.classList.add('rt-unavailable');
      label.textContent = 'Replay unavailable';
      watch.textContent = 'The player could not load this recording. The static PPMS example and archive links below still work.';
      status.textContent = `${suite.name} · Replay unavailable. See the static evidence below.`;
      if (fallback) fallback.hidden = false;
    }
    currentLoad = null;
    shell.removeAttribute('aria-busy');
  }

  function route() {
    if (!location.hash) { void select('ppms'); return; }
    const route = routeKey();
    if (!suites.has(route)) return;
    if (ppmsHash() && key === 'ppms' && total) openReplay(route);
    else void select(route);
    const anchor = document.getElementById(location.hash.slice(1));
    if (anchor && !host.contains(anchor) && !anchor.contains(host)) host.scrollIntoView({block: 'start', behavior: 'instant'});
  }
  function togglePlay() {
    if (!total || motion.matches) return;
    if (playing) { pause(); settle(); return; }
    playing = true;
    if (duration === 0) showStep(finished ? 1 : index, true, false);
    finished = false;
    transport();
    syncRaf();
  }
  play.addEventListener('click', togglePlay);
  range.addEventListener('input', () => seek(range.valueAsNumber));
  previous.addEventListener('click', () => seek(index - 1));
  next.addEventListener('click', () => seek(index + 1));
  shell.addEventListener('keydown', (event) => {
    if (!total || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const inSteps = event.target.closest('.rt-step');
    if (!inSteps && event.target !== shell) return;
    const {key: pressed} = event;
    let destination;
    if (pressed === 'ArrowLeft' || (inSteps && pressed === 'ArrowUp')) destination = index - 1;
    else if (pressed === 'ArrowRight' || (inSteps && pressed === 'ArrowDown')) destination = index + 1;
    else if (pressed === 'Home') destination = 1;
    else if (pressed === 'End') destination = total;
    else if (pressed === ' ' && !inSteps) { event.preventDefault(); if (!event.repeat) togglePlay(); return; }
    else return;
    event.preventDefault();
    const lane = compare && lanes.find(candidate => candidate.node.contains(inSteps));
    seek(destination, inSteps ? (lane ? lane.timeline : timeline) : null);
  });
  shell.addEventListener('toggle', (event) => {
    if (event.target.matches('.rt-transcript, .rt-details details') && event.target.open && playing) { pause(); settle(); }
  }, true);
  shell.addEventListener('focusin', (event) => {
    if (playing && event.target.matches('.rt-follow')) { pause(); settle(); }
  });
  motion.addEventListener('change', () => { pause(); settle(); });
  document.addEventListener('visibilitychange', syncRaf);
  window.addEventListener('hashchange', route);
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; syncRaf(); });
    observer.observe(deck);
  }
  if (suites.has(routeKey())) route();
  else void select('ppms');
}

const host = document.getElementById('replay-theater');
if (host) mount(host);
