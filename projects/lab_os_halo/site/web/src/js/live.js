/* All instruments, data and replays are simulated. No real hardware was used. */
import { loadLiveReplay } from './live-data.js';

const byId = name => document.getElementById(name);
const make = (tag, css, text) => {
  const node = document.createElement(tag);
  if (css) node.className = css;
  if (text) node.textContent = text;
  return node;
};
const svg = (tag, attrs) => {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
};
const formatTime = seconds => {
  const s = Math.floor(seconds);
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
};
const formatActionTime = seconds => `${formatTime(seconds)}.${Math.floor(seconds * 10) % 10}`;
const number = value => {
  const match = value?.match(/^(-?\d+(?:\.\d+)?)(?:\s|$)/);
  return match ? Number(match[1]) : null;
};

function readout(key, label, unit) {
  const node = make('div');
  const caption = make('dt', 'label', label);
  const value = make('dd', 'live-value');
  const suffix = unit ? make('span', 'live-unit', unit) : null;
  node.dataset.readout = key;
  node.append(caption, value);
  let prior;
  return {
    node,
    update(fields) {
      const recorded = fields[key];
      if (recorded === prior && value.hasChildNodes()) return;
      prior = recorded;
      value.toggleAttribute('data-numeric', number(recorded) !== null || !recorded || recorded === '-');
      if (!recorded || recorded === '-') value.textContent = '-';
      else if (suffix) value.replaceChildren(recorded.split(' ')[0] + ' ', suffix);
      else value.textContent = recorded;
    },
  };
}

function chartScale(series) {
  let low = Infinity, high = -Infinity;
  for (const samples of series) {
    for (const value of samples) {
      if (value === null) continue;
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
  }
  if (low === high) {
    const pad = (Math.abs(low) || 1) / 10;
    low -= pad;
    high += pad;
  }
  const half = (high - low) / 2;
  const power = Math.floor(Math.log10(half));
  const magnitude = 10 ** power;
  // Find the tightest round step that fits both extremes in two intervals.
  for (const factor of [1, 1.5, 2, 2.5, 3, 5, 10, 20]) {
    const step = factor * magnitude;
    if (step < half) continue;
    const bottom = Math.floor(low / step + 1e-9);
    const top = Math.ceil(high / step - 1e-9);
    if (top - bottom > 2) continue;
    const digits = Math.max(0, -power + (factor % 1 === 0 ? 0 : 1));
    return [top, top - 1, top - 2].map(tick => Number((tick * step).toFixed(digits)));
  }
}

function chart(run, spec, index) {
  const [title, ...keys] = spec;
  const width = 1000;
  const height = 100;
  const series = keys.map(key => run.frames.map(frame => number(frame.fields[key])));
  const ticks = chartScale(series);
  const [high, , low] = ticks;
  const x = t => t / run.duration * width;
  const y = value => 5 + (high - value) / (high - low) * (height - 10);
  const node = make('figure', 'live-chart');
  const caption = make('figcaption', 'live-plot-caption');
  const legend = make('span', 'live-key');
  const plot = make('div', 'live-plot');
  const axis = make('div', 'live-axis');
  const image = svg('svg', { viewBox: `0 0 ${width} ${height}`, preserveAspectRatio: 'none', 'aria-hidden': 'true' });
  const id = `live-clip-${index}`;
  const defs = svg('defs', {});
  const clip = svg('clipPath', { id });
  const reveal = svg('rect', { width: 0, height });
  const traces = svg('g', { 'clip-path': `url(#${id})` });
  const cursor = svg('line', { class: 'live-cursor', y1: 0, y2: height, 'vector-effect': 'non-scaling-stroke' });
  clip.append(reveal);
  defs.append(clip);

  for (const tick of ticks) {
    const guide = y(tick);
    const label = make('span', null, String(tick));
    label.style.insetBlockStart = `${guide}%`;
    axis.append(label);
    image.append(svg('line', { class: 'live-guide', x1: 0, x2: width, y1: guide, y2: guide, 'vector-effect': 'non-scaling-stroke' }));
  }

  series.forEach((samples, i) => {
    const item = make('span', null, keys[i]);
    item.dataset.series = i;
    legend.append(item);
    let path = '', last = null;
    samples.forEach((value, n) => {
      const px = x(run.frames[n].time).toFixed(2);
      if (value !== last) {
        if (last !== null) path += `H${px}`;
        if (value !== null) path += last === null ? `M${px},${y(value)}` : `V${y(value)}`;
      }
      last = value;
    });
    if (last !== null) path += `H${width}`;
    traces.prepend(svg('path', { 'data-series': i, 'vector-effect': 'non-scaling-stroke', d: path }));
  });

  image.append(defs, traces, cursor);
  plot.append(axis, image);
  caption.append(make('strong', null, title), legend);
  node.append(caption, plot);
  if (index === run.plots.length - 1) {
    const timeAxis = make('div', 'live-time-axis');
    timeAxis.append(make('span', null, '00:00'), make('span', null, 'Recording time'), make('span', null, formatTime(run.duration)));
    node.append(timeAxis);
  }
  return {
    node,
    update(time) {
      const position = x(time).toFixed(2);
      reveal.setAttribute('width', position);
      cursor.setAttribute('x1', position);
      cursor.setAttribute('x2', position);
    },
  };
}

function actionRow(action) {
  const item = make('li');
  const status = make('span', 'live-action-status', action.result);
  status.dataset.status = action.status;
  item.value = action.index;
  const time = make('time', null, formatActionTime(action.time));
  time.dateTime = `PT${action.time}S`;
  item.append(time, make('span', null, action.label), status);
  return item;
}

function mount(runs) {
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const tabs = byId('live-tabs'), panel = byId('live-console');
  const scrub = byId('live-scrub'), play = byId('live-play');
  const station = byId('live-station'), task = byId('live-task'), state = byId('live-replay-state'), clock = byId('live-elapsed');
  const readouts = byId('live-readouts'), charts = byId('live-charts');
  const step = byId('live-step'), outcome = byId('live-outcome');
  const score = byId('live-task-score'), calls = byId('live-result-calls');
  const log = byId('live-log'), awaiting = byId('live-awaiting'), progress = byId('live-progress');
  const logScroll = log.parentElement;
  const speed = [...panel.querySelectorAll('[data-rate]')];

  let run, elapsed, rate, selectedRate = 'auto', selected = -1, frameIndex = -1, actionCount = -1;
  let inView = false, autoplay = false;
  let meters, plots, playing = false, ticker = 0, origin, started, lastSecond = -1, lastStatus;

  const buttons = runs.map((item, index) => {
    const button = make('button', null, item.name);
    button.type = 'button';
    button.id = `live-tab-${index}`;
    button.setAttribute('role', 'tab');
    button.setAttribute('aria-controls', panel.id);
    button.addEventListener('click', () => select(index));
    button.addEventListener('keydown', event => {
      let next;
      if (event.key === 'Home') next = 0;
      else if (event.key === 'End') next = buttons.length - 1;
      else if (event.key === 'ArrowRight') next = (index + 1) % buttons.length;
      else if (event.key === 'ArrowLeft') next = (index + buttons.length - 1) % buttons.length;
      else return;
      event.preventDefault();
      select(next);
      buttons[next].focus();
    });
    return button;
  });
  tabs.append(...buttons);

  function draw(time) {
    elapsed = Math.max(0, Math.min(time, run.duration));
    scrub.value = String(elapsed);
    scrub.style.setProperty('--position', `${elapsed / run.duration * 100}%`);
    const second = Math.floor(elapsed);
    if (second !== lastSecond) {
      const label = `${formatTime(elapsed)} / ${formatTime(run.duration)}`;
      clock.textContent = label;
      scrub.setAttribute('aria-valuetext', label);
      lastSecond = second;
    }
    for (const plot of plots) plot.update(elapsed);

    const index = run.frames.findLastIndex(frame => frame.time <= elapsed);
    if (index !== frameIndex) {
      for (const meter of meters) meter.update(run.frames[index].fields);
      frameIndex = index;
    }
    const count = run.actions.findLastIndex(action => action.time <= elapsed) + 1;
    if (count !== actionCount) {
      const following = logScroll.scrollHeight - logScroll.clientHeight - logScroll.scrollTop <= 1;
      while (log.childElementCount > count) log.lastElementChild.remove();
      for (let i = Math.max(0, actionCount); i < count; i++) log.append(actionRow(run.actions[i]));
      if (following) logScroll.scrollTop = logScroll.scrollHeight;
      awaiting.hidden = count !== 0;
      progress.textContent = `${count} / ${run.outcome.calls} calls`;
      step.textContent = count ? run.actions[count - 1].label : awaiting.textContent;
      actionCount = count;
    }

    const done = elapsed >= run.duration;
    if (done) stop();
    const status = done ? 'Complete' : playing ? 'Running' : 'Paused';
    if (status !== lastStatus) {
      state.textContent = status;
      panel.dataset.state = status;
      play.textContent = playing ? 'Pause' : 'Play';
      lastStatus = status;
    }
  }

  function tick(now) {
    draw(origin + (now - started) / 1000 * rate);
    if (playing) ticker = requestAnimationFrame(tick);
  }

  function start(at) {
    origin = at;
    started = performance.now();
    playing = true;
    draw(at);
    ticker = requestAnimationFrame(tick);
  }

  function stop() {
    playing = false;
    cancelAnimationFrame(ticker);
  }

  function maybeAutoplay() {
    if (autoplay && inView) {
      autoplay = false;
      start(elapsed);
    }
  }

  function updateRate() {
    rate = selectedRate === 'auto' ? run.duration / 20 : Number(selectedRate);
  }

  function setResult() {
    const result = run.outcome;
    const submission = run.actions.at(-1);
    let context = run.name === 'ScreenCheck' ? 'Modal check stayed pending. ' : '';
    if (submission?.status === 'OK') {
      if (submission.tool === 'submit_result') context = run.name === 'HPLC' ? 'Concentrations submitted. ' : 'Fit submitted. ';
      if (submission.tool === 'submit_driver_and_checker') context = 'Driver and checker submitted. ';
    }
    if (Number(result.score) === 0 && run.name === 'Manual2Driver') context += 'No task credit. ';
    outcome.textContent = `${context}${result.safety} safety ${result.safety === 1 ? 'event' : 'events'} · ${result.damage === 'no' ? 'No damage' : 'Damage recorded'}.`;
    score.textContent = result.score;
    calls.textContent = result.calls;
  }

  function select(index) {
    if (index === selected) return;
    selected = index;
    stop();
    run = runs[index];
    updateRate();
    setResult();
    buttons.forEach((button, n) => {
      button.tabIndex = n === index ? 0 : -1;
      button.setAttribute('aria-selected', String(n === index));
    });
    panel.setAttribute('aria-labelledby', buttons[index].id);
    station.textContent = run.label;
    task.textContent = run.task;
    scrub.max = String(run.duration);
    meters = run.readouts.map(args => readout(...args));
    plots = run.plots.map((spec, n) => chart(run, spec, n));
    readouts.replaceChildren(...meters.map(meter => meter.node));
    charts.replaceChildren(...plots.map(plot => plot.node));
    log.replaceChildren();
    logScroll.scrollTop = 0;
    frameIndex = actionCount = lastSecond = -1;
    lastStatus = undefined;
    autoplay = !reducedMotion.matches;
    draw(autoplay ? 0 : run.duration);
    maybeAutoplay();
  }

  play.addEventListener('click', () => {
    autoplay = false;
    if (playing) {
      stop();
      draw(elapsed);
    } else start(elapsed >= run.duration ? 0 : elapsed);
  });
  scrub.addEventListener('input', () => {
    autoplay = false;
    const value = Number(scrub.value);
    stop();
    draw(value);
  });
  for (const button of speed) {
    button.addEventListener('click', () => {
      selectedRate = button.dataset.rate;
      updateRate();
      for (const item of speed) item.setAttribute('aria-pressed', String(item === button));
      if (playing) {
        origin = elapsed;
        started = performance.now();
      }
    });
  }
  reducedMotion.addEventListener('change', () => {
    if (reducedMotion.matches) {
      autoplay = false;
      stop();
      draw(run.duration);
    }
  });
  select(0);
  byId('live-replay').hidden = false;
  if (reducedMotion.matches) logScroll.scrollTop = logScroll.scrollHeight;
  const visibility = new IntersectionObserver(([entry]) => {
    inView = entry.intersectionRatio >= .15;
    maybeAutoplay();
  }, { rootMargin: '-64px 0px 0px', threshold: .15 });
  visibility.observe(panel);
}

async function init() {
  const loading = byId('live-loading');
  document.documentElement.classList.remove('no-js');
  loading.hidden = false;
  try {
    mount(await loadLiveReplay());
    loading.hidden = true;
  } catch (error) {
    loading.textContent = 'Could not load the run replay. Download the recording below.';
    console.error(error);
  } finally {
    loading.parentElement.removeAttribute('data-loading');
  }
}

init();

/* Lab OS live page.
   Reads the public dataset labos-halo/lab-os-live on load, checks it every 60 seconds and
   re-renders in place when it changes, without a page reload.
   All instruments, data and replays are simulated. No real hardware was used. */
(function () {
  'use strict';


  var REPO = 'labos-halo/lab-os-live';
  var HF = 'https://huggingface.co';
  var POLL = 60;
  var FRESH_MIN = 25;
  var STALE_MIN = 60;
  var FINAL_MS = Date.parse('2026-12-14T06:59:00Z');

  var S = { sha: null, data: null, checked: null, next: POLL, busy: false, err: null,
    traj: null, trajSha: null, trajWanted: false, vi: 0, step: 1, timer: null, fail: 0 };

  function $(id) { return document.getElementById(id); }

  function setAttrs(e, attrs) {
    if (!attrs) return;
    Object.keys(attrs).forEach(function (k) {
      var v = attrs[k];
      if (v === null || v === undefined || v === false) return;
      if (k === 'text') e.textContent = v;
      else e.setAttribute(k, v === true ? '' : String(v));
    });
  }
  function add(e, c) {
    if (c === null || c === undefined || c === false) return;
    if (Array.isArray(c)) { c.forEach(function (x) { add(e, x); }); return; }
    e.append(c.nodeType ? c : String(c));
  }
  function el(tag, attrs) {
    var e = document.createElement(tag);
    setAttrs(e, attrs);
    for (var i = 2; i < arguments.length; i++) add(e, arguments[i]);
    return e;
  }

  function num(x) { return x === null || x === undefined || isNaN(+x) ? null : +x; }
  function fx(x, k) {
    x = num(x);
    if (x === null) return 'n/a';
    if (x === 0) return '0';
    return x.toFixed(k === undefined ? 4 : k);
  }

  function pad(n) { return (n < 10 ? '0' : '') + n; }
  function when(s) {
    if (!s) return 'n/a';
    var d = new Date(s);
    if (isNaN(d)) return String(s);
    return d.getUTCFullYear() + '-' + pad(d.getUTCMonth() + 1) + '-' + pad(d.getUTCDate()) + ' ' + pad(d.getUTCHours()) + ':' + pad(d.getUTCMinutes()) + ':' + pad(d.getUTCSeconds()) + ' UTC';
  }
  function clock(d) { return pad(d.getUTCHours()) + ':' + pad(d.getUTCMinutes()) + ':' + pad(d.getUTCSeconds()) + ' UTC'; }
  function snapshotClock(s) {
    var d = new Date(s || '');
    return isNaN(d) ? 'Archive snapshot' : 'Archive snapshot: ' + pad(d.getUTCHours()) + ':' + pad(d.getUTCMinutes()) + ' UTC';
  }
  function ageMin(s) {
    var t = Date.parse(s);
    return isNaN(t) ? null : Math.max(0, (Date.now() - t) / 60000);
  }
  function span(m) {
    m = Math.round(m);
    if (m < 1) return 'just now';
    if (m < 60) return m + ' min ago';
    var h = Math.floor(m / 60);
    if (h < 48) return h + ' h ' + pad(m % 60) + ' min ago';
    return Math.floor(h / 24) + ' days ago';
  }
  function ago(s) { var m = ageMin(s); return m === null ? '' : span(m); }

  function fill(id) {
    var e = $(id);
    if (!e) return;
    e.replaceChildren();
    for (var i = 1; i < arguments.length; i++) add(e, arguments[i]);
  }

  function getJSON(url) {
    return fetch(url, { cache: 'no-store' }).then(function (r) {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.json();
    });
  }

  function agoSec(ms) {
    var s = Math.max(0, Math.floor((Date.now() - ms) / 1000));
    if (s < 5) return 'just now';
    if (s < 60) return s + ' s ago';
    if (s < 3600) return Math.floor(s / 60) + ' min ago';
    return Math.floor(s / 3600) + ' h ago';
  }

  /* ------------------------------------------------------------ feed status */

  function health() {
    if (!S.data) return S.err ? { k: 'off', label: 'Archive unavailable' } : { k: 'load', label: 'Connecting to archive' };
    if (S.err) return { k: 'off', label: 'Reconnecting' };
    if (Date.now() >= FINAL_MS) return { k: 'final', label: 'Window ended' };
    var m = ageMin(S.data.generated_utc);
    if (m === null || m <= FRESH_MIN) return { k: 'ok', label: 'Live' };
    if (m <= STALE_MIN) return { k: 'warn', label: 'Delayed' };
    return { k: 'bad', label: 'Stale' };
  }

  function alertText(h) {
    var d = S.data;
    if (!d) return S.err ? { c: 'bad', t: 'Feed unavailable. Fixed scores are on Results.' } : null;
    if (h.k === 'final') return { c: '', t: 'The scheduled refresh window has ended. Showing the snapshot built ' + when(d.generated_utc) + '.' };
    if (S.err) return { c: 'bad', t: 'The last check failed. Showing the snapshot built ' + when(d.generated_utc) + ' (' + ago(d.generated_utc) + '). Retrying in ' + S.next + ' s.' };
    if (h.k === 'warn') return { c: 'warn', t: 'The feed is later than usual. The last snapshot was built ' + ago(d.generated_utc) + '. Refreshes are attempted about every minute.' };
    if (h.k === 'bad') return { c: 'bad', t: 'The feed has not updated for ' + Math.round(ageMin(d.generated_utc)) + ' min. Showing the snapshot built ' + when(d.generated_utc) + '.' };
    return null;
  }

  function paintStatus() {
    var d = S.data;
    var h = health();
    $('lv-status').dataset.state = h.k;
    var label = $('lv-label');
    var status = d ? snapshotClock(d.generated_utc) : h.label;
    if (label.textContent !== status) label.textContent = status;
    $('lv-now').disabled = S.busy;
    var alert = $('lv-alert');
    var text = alertText(h)?.t;
    alert.hidden = !text || h.k === 'final';
    if (text && alert.textContent !== text) alert.textContent = text;
    var meta = $('live-meta');
    if (!d) {
      meta.textContent = S.err ? 'Retrying in ' + S.next + ' s.' : 'Waiting for data.';
      return;
    }
    var link = meta.querySelector('a');
    if (!link) {
      link = el('a', { class: 'text-link' });
      meta.replaceChildren('Feed revision ', link, '');
    }
    var href = HF + '/datasets/' + REPO + '/commit/' + S.sha;
    if (link.getAttribute('href') !== href) {
      link.href = href;
      link.textContent = S.sha.slice(0, 7);
    }
    var revision = ' · Built ' + when(d.generated_utc);
    if (link.nextSibling.nodeValue !== revision) link.nextSibling.nodeValue = revision;
  }

  function paintNotice(d) {
    var n = $('live-notice');
    if (!n) return;
    if (d.notice && d.notice.text) {
      n.hidden = false;
      n.textContent = d.notice.text + ' (' + when(d.notice.utc) + ')';
    } else {
      n.hidden = true;
      n.textContent = '';
    }
  }

  /* ------------------------------------------------------------ replay */

  function prettyRb(s) {
    try { return JSON.stringify(JSON.parse(s), null, 1); } catch (e) { return s; }
  }

  var replayMotion = matchMedia('(prefers-reduced-motion: reduce)');
  var mobileRailMedia = matchMedia('(max-width: 580px)');
  var replayVisit, drawArms, mobileRailState;

  function callState(c) {
    return c.interlock ? (c.rejected ? 'Rejected · Interlock' : 'Interlock') : c.rejected ? 'Rejected' : 'Accepted';
  }

  function markerCenter(k, max) {
    return ((k - .5) / max * 100) + '%';
  }

  function armPanel(label, v, max, isAdapter, open, hplc) {
    var calls = v.calls || [];
    var markers = calls.map(function (c) { return el('i', { class: c.interlock ? 'lock' : c.rejected ? 'reject' : 'accept' }); });
    var trace = el('div', { class: 'live-trace', 'aria-hidden': 'true', style: '--calls:' + max }, markers);
    var facts = [];
    if (calls.length && isAdapter && num(v.score) !== null) facts.push(el('span', null, 'visit score ', el('b', { text: fx(v.score, 3) })));
    facts.push(el('span', null, 'faults ', el('b', { text: (v.faults_injected || 0) + ' in, ' + (v.faults_recovered || 0) + ' recovered' })));
    var ticks = el('div', { class: 'live-trace-ticks', 'aria-hidden': 'true' });
    function axisTick(k, className, hidden) {
      return el('span', { class: className, hidden: hidden, text: k, style: 'left:' + markerCenter(k, max) });
    }
    var tick = axisTick(1, 'current', true);
    if (max) ticks.append(axisTick(1), tick);
    if (max > 1) ticks.append(axisTick(max));
    facts.push(el('span', null, 'violations ', el('b', { text: String(v.safety_violations || 0) })));
    if (v.fault_types && v.fault_types.length) facts.push(el('span', null, 'fault ', el('b', { text: v.fault_types.join(', ').replace(/_/g, ' ') })));
    var rows = calls.map(function (c) {
      return el('li', null, el('span', { text: '#' + c.n }), el('span', { text: '+' + Math.round(c.t) + ' s' }),
        el('span', { class: 'tool', text: c.tool }), el('span', { text: callState(c) }));
    });
    var list = el('ol', { 'aria-label': label + ' tool calls', tabindex: '0' }, rows);
    var call = el('span', { class: 'live-call-label' });
    var tool = el('strong', { class: 'tool' });
    var state = el('span', { class: 'live-call-state' });
    var flush = 'Flush residual buffer before high-organic solvent.';
    var cue = el('p', { class: 'live-reply-cue', hidden: true, text: flush });
    var current = el('div', { class: 'live-current', role: 'group', 'aria-label': label + ' current call', hidden: !max }, call, tool, state, cue);
    var reply = el('pre', { class: 'rb', tabindex: '0' });
    var result = v.passed ? 'Passed' : v.status;
    var end = el('p', { class: 'end' }, el('strong', { text: 'Visit result: ' + result + '.' }), v.intervention ? ' ' + v.intervention : null);
    var inspectorId = isAdapter ? 'traj-adapter-readback' : 'traj-stock-readback';
    var toggle = el('button', { type: 'button', class: 'live-inspect', 'aria-controls': inspectorId,
      'aria-expanded': String(Boolean(open)), text: calls.length ? 'Calls and replies' : 'Visit result: ' + result });
    var content = el('section', { id: inspectorId, 'aria-label': label + ' visit details', hidden: !open },
      end, calls.length ? el('div', { class: 'facts' }, facts) : null, calls.length ? list : null,
      calls.length ? el('section', { 'aria-label': label + ' recorded reply' }, reply) : null);
    var inspector = el('div', { class: 'live-readback' }, toggle, content);
    var panel = el('section', { class: 'live-arm' + (isAdapter ? ' is-adapter' : ''), 'aria-label': label },
      el('header', null, el('h3', { text: label })), current, max ? trace : null, max ? ticks : null, inspector);
    var shown = 0;
    var previous = -1;
    var inspected = -1;

    function readback() {
      if (content.hidden || inspected === shown) return;
      inspected = shown;
      var cur = calls[shown - 1];
      reply.textContent = cur ? 'Archived reply for call ' + cur.n + ' · ' + cur.tool + (cur.latency_s != null ? ', ' + fx(cur.latency_s, 2) + ' s latency' : '') + '\n' + prettyRb(cur.readback) : 'Step through the calls to see their replies.';
      if (list.parentElement) list.scrollTop = list.scrollHeight;
    }
    toggle.addEventListener('click', function () {
      content.hidden = !content.hidden;
      toggle.setAttribute('aria-expanded', String(!content.hidden));
      if (!content.hidden) {
        stopPlay();
        readback();
      }
    });
    function draw(k) {
      shown = Math.min(k, calls.length);
      if (k === previous) return;
      var cur = calls[k - 1];
      call.textContent = cur ? 'Call ' + String(cur.n).padStart(2, '0') : !calls.length ? 'No recorded calls'
        : !k ? 'Before call 1' : 'Recording ended after ' + calls.length + (calls.length === 1 ? ' call' : ' calls');
      tool.hidden = state.hidden = !cur;
      if (cur) {
        tool.textContent = cur.tool;
        state.textContent = callState(cur);
      }
      cue.hidden = !(hplc && !isAdapter && k === 2 && cur?.tool === 'set_method' && cur.rejected &&
        (typeof cur.readback === 'string' ? cur.readback : JSON.stringify(cur.readback) || '').includes(flush));
      tick.hidden = k <= 1 || k >= max;
      if (!tick.hidden) {
        tick.textContent = k;
        tick.style.left = markerCenter(k, max);
      }
      for (var i = Math.max(0, Math.min(previous, k) - 1); i < Math.min(Math.max(previous, k), calls.length); i++) {
        markers[i].classList.toggle('now', i + 1 === k);
        markers[i].classList.toggle('later', i + 1 > k);
        rows[i].hidden = i + 1 > k;
        rows[i].classList.toggle('cur', i + 1 === k);
      }
      if (previous < 0) for (var j = k; j < calls.length; j++) {
        markers[j].classList.add('later');
        rows[j].hidden = true;
      }
      list.hidden = shown === 0;
      previous = k;
      readback();
    }
    return { panel: panel, draw: draw, trace: trace, ticks: ticks, inspector: inspector };
  }

  function maxStep() {
    var v = S.traj.visits[S.vi];
    return Math.max((v.adapter.calls || []).length, (v.stock.calls || []).length);
  }
  function syncTraceLayout() {
    if (!mobileRailState) return;
    var rail = $('traj-mobile-rail');
    var adapter = mobileRailState.adapter;
    var stock = mobileRailState.stock;
    if (mobileRailMedia.matches) {
      if (adapter.trace.parentElement !== mobileRailState.adapterRow) mobileRailState.adapterRow.appendChild(adapter.trace);
      if (stock.trace.parentElement !== mobileRailState.stockRow) mobileRailState.stockRow.appendChild(stock.trace);
      if (rail.firstElementChild !== mobileRailState.trackArea || adapter.ticks.parentElement !== rail) {
        rail.replaceChildren(mobileRailState.trackArea, adapter.ticks);
      }
      stock.ticks.hidden = true;
      rail.hidden = false;
      updateMobileLine(S.step);
      return;
    }
    rail.hidden = true;
    adapter.panel.insertBefore(adapter.trace, adapter.inspector);
    adapter.panel.insertBefore(adapter.ticks, adapter.inspector);
    stock.panel.insertBefore(stock.trace, stock.inspector);
    stock.panel.insertBefore(stock.ticks, stock.inspector);
    stock.ticks.hidden = false;
  }

  function updateMobileLine(step) {
    if (!mobileRailState || !mobileRailMedia.matches) return;
    var max = mobileRailState.max;
    mobileRailState.currentLine.hidden = step < 1;
    if (step < 1) return;
    mobileRailState.currentLine.style.left = markerCenter(Math.min(step, max), max);
  }

  mobileRailMedia.addEventListener('change', syncTraceLayout);

  function paintReplay() {
    var t = S.traj;
    if (!t) return;
    var v = t.visits[S.vi];
    var mx = maxStep();
    S.step = Math.max(0, Math.min(S.step, mx));
    var r = $('traj-range');
    var hplc = /^HPLC\b/i.test(v.label);
    var manual = /^Manual\s*2\s*Driver\b/i.test(v.label);
    var position = !mx ? 'No recorded calls' : S.step ? 'Call ' + S.step + ' of ' + mx : 'Before call 1';
    r.max = String(mx);
    r.value = String(S.step);
    r.disabled = !mx;
    r.setAttribute('aria-valuetext', position);
    $('traj-state').hidden = true;
    $('traj-step').hidden = false;
    $('traj-step').textContent = position;
    $('traj-controls').hidden = $('traj-legend').hidden = !mx;
    $('traj-empty').hidden = Boolean(mx);
    $('traj-empty-reason').textContent = manual ? 'Isolated sandbox unavailable in this archived visit' : 'Neither arm recorded calls in this visit';
    $('traj-submitted').hidden = !manual;
    $('live-recording-link').hidden = !mx && manual;
    $('traj-prev').disabled = S.step === 0;
    $('traj-next').disabled = S.step === mx;
    $('traj-play').disabled = !mx || replayMotion.matches;
    syncPlay(mx);
    $('n-traj').textContent = (v.adapter.calls || []).length + ' / ' + (v.stock.calls || []).length + ' calls in this pair (adapter / stock).';
    $('n-traj').hidden = false;
    r.style.setProperty('--position', (mx ? S.step / mx * 100 : 0) + '%');
    if (replayVisit !== v) {
      replayVisit = v;
      var prior = $('traj-pair').children;
      var adapter = armPanel('Earlier adapter', v.adapter, mx, true, prior[0]?.querySelector('.live-inspect')?.getAttribute('aria-expanded') === 'true', hplc);
      var stock = armPanel('Stock', v.stock, mx, false, prior[1]?.querySelector('.live-inspect')?.getAttribute('aria-expanded') === 'true', hplc);
      fill('traj-pair', adapter.panel, stock.panel);
      var mobileRail = $('traj-mobile-rail');
      mobileRail.replaceChildren();
      mobileRailState = null;
      if (mx) {
        var adapterRow = el('div', { class: 'live-mobile-track-row is-adapter' }, el('span', { class: 'live-mobile-track-label', text: 'Earlier adapter' }));
        var stockRow = el('div', { class: 'live-mobile-track-row' }, el('span', { class: 'live-mobile-track-label', text: 'Stock' }));
        var currentLine = el('span', { class: 'live-mobile-current-line', 'aria-hidden': 'true' });
        var trackArea = el('div', { class: 'live-mobile-track-area' }, adapterRow, stockRow, currentLine);
        mobileRailState = { max: mx, adapter: adapter, stock: stock, adapterRow: adapterRow, stockRow: stockRow, trackArea: trackArea, currentLine: currentLine };
        syncTraceLayout();
      } else {
        mobileRail.hidden = true;
      }
      drawArms = function (k) { adapter.draw(k); stock.draw(k); };
    }
    drawArms(S.step);
    updateMobileLine(S.step);
    Array.prototype.forEach.call($('traj-tabs').children, function (b, i) { b.setAttribute('aria-pressed', i === S.vi ? 'true' : 'false'); });
  }

  function syncPlay(max) {
    $('live-motion-note').hidden = !max || !replayMotion.matches;
    $('traj-play').textContent = S.timer ? 'Pause' : max && S.step === max ? 'Replay' : 'Play';
  }

  function stopPlay() {
    clearInterval(S.timer);
    S.timer = null;
    syncPlay(S.traj ? maxStep() : 0);
  }

  function openingCall(visit) {
    return /^HPLC\b/i.test(visit.label) ? 2 : 1;
  }

  function renderTraj(t) {
    var firstLoad = !S.traj;
    if (!firstLoad) stopPlay();
    S.traj = t;
    if (S.vi >= t.visits.length) S.vi = 0;
    if (firstLoad) S.step = openingCall(t.visits[S.vi]);
    var split = t.split === 'TRAIN' ? 'Training-seed' : t.split;
    var adapter = t.arms.adapter.label === 'F3 u100 adapter (nominee ancestor)' ? 'Earlier adapter (ancestor of the submitted model)' : t.arms.adapter.label;
    var stock = t.arms.stock.label === 'Stock Gemma' ? 'stock Gemma' : t.arms.stock.label;
    fill('p-traj', split + ' ' + t.shift + ' shift. ' + adapter + ' vs ' + stock + '. Public replay omits request fields.');
    $('p-traj').hidden = false;
    fill('traj-tabs', t.visits.map(function (v, i) {
      return el('button', { type: 'button', 'aria-pressed': i === S.vi ? 'true' : 'false', text: v.label });
    }));
    Array.prototype.forEach.call($('traj-tabs').children, function (b, i) {
      b.addEventListener('click', function () { stopPlay(); S.vi = i; S.step = openingCall(t.visits[i]); paintReplay(); });
    });
    $('traj-foot').textContent = 'Recorded ' + when(t.recorded_utc.adapter) + ' (adapter) and ' + when(t.recorded_utc.stock) + ' (stock).';
    $('traj-foot').hidden = false;
    paintReplay();
    $('replay-box').classList.remove('unavailable');
  }

  function wireReplay() {
    replayMotion.addEventListener('change', function () { stopPlay(); if (S.traj) paintReplay(); });
    $('traj-prev').addEventListener('click', function () { stopPlay(); S.step--; paintReplay(); });
    $('traj-next').addEventListener('click', function () { stopPlay(); S.step++; paintReplay(); });
    $('traj-range').addEventListener('input', function (e) { stopPlay(); S.step = +e.target.value; paintReplay(); });
    $('traj-play').addEventListener('click', function () {
      if (!S.traj || replayMotion.matches) return;
      if (S.timer) { stopPlay(); return; }
      var max = maxStep();
      if (!max) return;
      if (S.step >= max) S.step = 0;
      S.timer = setInterval(function () {
        S.step++;
        if (S.step === max) stopPlay();
        paintReplay();
      }, 650);
      paintReplay();
    });
    var sec = $('replay');
    if ('IntersectionObserver' in window && sec) {
      var io = new IntersectionObserver(function (es) {
        if (es.some(function (e) { return e.isIntersecting; })) {
          io.disconnect();
          S.trajWanted = true;
          if (S.sha) loadTraj(S.sha);
        }
      }, { rootMargin: '900px 0px' });
      io.observe(sec);
    } else S.trajWanted = true;
  }

  function loadTraj(sha) {
    if (!S.trajWanted || S.trajSha === sha) return;
    S.trajSha = sha;
    getJSON(HF + '/datasets/' + REPO + '/resolve/' + sha + '/trajectories.json').then(function (t) {
      if (S.sha !== sha) return;
      var keep = S.traj ? JSON.stringify(S.traj) : null;
      if (keep !== JSON.stringify(t)) renderTraj(t);
    }).catch(function () {
      if (S.trajSha !== sha) return;
      S.trajSha = null;
      if (!S.traj) {
        replayUnavailable();
      }
    });
  }

  function replayUnavailable() {
    $('replay-box').classList.add('unavailable');
    $('traj-state').textContent = 'Replay unavailable';
    $('traj-pair').replaceChildren();
  }

  function apply(d, sha) {
    if (!S.data) $('live-state').textContent = '';
    S.sha = sha;
    S.data = d;
    if (location.hash === '#replay') S.trajWanted = true;
    paintStatus();
    paintNotice(d);
    loadTraj(sha);
  }

  function check(manual) {
    if (S.busy) return;
    S.busy = true;
    var previous = S.sha;
    paintStatus();
    getJSON(HF + '/api/datasets/' + REPO + '/revision/main').then(function (rev) {
      if (!rev || !rev.sha) throw new Error('no revision');
      if (rev.sha === S.sha) { loadTraj(rev.sha); return null; }
      return getJSON(HF + '/datasets/' + REPO + '/resolve/' + rev.sha + '/live.json').then(function (d) { apply(d, rev.sha); });
    }).then(function () { S.err = null; S.fail = 0; }, function (e) {
      S.err = e;
      S.fail++;
      if (!S.data) {
        if (!S.traj) replayUnavailable();
        $('live-state').textContent = 'The live feed is unreachable right now; retrying shortly.';
      }
    }).then(function () {
      S.checked = new Date();
      if (manual && !S.err) {
        $('live-state').textContent = 'Checked ' + clock(S.checked) + (S.sha === previous ? ' · no new snapshot' : ' · new snapshot');
      } else if (manual && S.data) {
        $('live-state').textContent = '';
      }
      S.next = S.err ? Math.min(600, POLL * Math.pow(2, Math.min(S.fail, 4))) : POLL;
      S.busy = false;
      paintStatus();
    });
  }

  function start() {
    if (!$('replay')) return;
    wireReplay();
    var now = $('lv-now');
    if (now) now.addEventListener('click', function () { check(true); });
    check();
    /* One tick a second while the tab is visible. A hidden tab neither counts down nor polls. */
    setInterval(function () {
      if (document.hidden) return;
      if (S.busy) { paintStatus(); return; }
      S.next -= 1;
      if (S.next <= 0) check();
      else paintStatus();
    }, 1000);
    document.addEventListener('visibilitychange', function () {
      if (document.hidden) { if (S.timer) stopPlay(); paintStatus(); return; }
      if (S.checked && Date.now() - S.checked.getTime() >= S.next * 1000 && !S.busy) check();
      else paintStatus();
    });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
  else start();
})();
