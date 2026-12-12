// All instruments, data and replays are simulated. No real hardware was used.
// Shared replay module for the cstr, manual2driver, screencheck and comparison suites. Each suite
// JSON names this file in its "module" field and carries its own recorded data.
const SUITES = {
  cstr: {
    title: 'Stirred-tank reactor',
    blurb: 'A simulated continuous stirred-tank reactor. The recorded Gemma run set the feed and cooling, then repeated one reactor-state call that the simulator rejected for a missing argument. Values shown are the simulator\u2019s own readings; rejected actions change nothing.',
    series: [['T', 'Temperature', 'K'], ['C_A', 'Concentration of A', 'mol/L'], ['jacket_heat_W', 'Jacket heat', 'W']]
  },
  manual2driver: {
    title: 'Manual to driver',
    blurb: 'A simulated instrument with a manual. The recorded agent reads manual sections, probes the instrument within a probe budget, then submits a driver and checker.',
    series: [['probes_used', 'Probes used (budget 30)', ''], ['virtual_time_s', 'Simulated time', 's']]
  },
  screencheck: {
    title: 'Screen check',
    blurb: 'A simulated instrument screen. The recorded Gemma run tried many actions; the simulator rejected nearly all of them for argument keys, and one start-run action was accepted. Shown as recorded.',
    series: []
  },
  comparison: {
    title: 'Stock and tuned, one recorded case',
    blurb: 'Both arms attempted the same simulated screen task. Playback is synchronized by action number, not by time.',
    series: []
  }
};
const SVG = 'http://www.w3.org/2000/svg';
const text = v => (v !== null && typeof v === 'object') ? JSON.stringify(v) : String(v);

export function mount(el, data) {
  const kind = data.arms ? 'comparison' : data.case[0];
  const suite = SUITES[kind];
  const arms = data.arms || [{name: data.run, steps: data.steps}];
  const total = Math.max(...arms.map(arm => arm.steps.length));
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let index = reduced.matches ? total : 0;
  let timer = null;
  let visible = true;
  const root = document.createElement('div');
  root.className = 'replay';
  root.setAttribute('role', 'group');
  root.setAttribute('aria-label', suite.title + ' replay');
  root.innerHTML = `<style>
.replay{box-sizing:border-box;min-width:0;background:var(--bg);color:var(--fg);font-family:var(--font-sans);border:1px solid var(--line);padding:clamp(1rem,3vw,2rem);display:grid;gap:1rem;line-height:1.5}
.replay *{box-sizing:border-box}.replay p,.replay h3,.replay h4,.replay dl,.replay dd{margin:0}
.replay .tag{font:600 .8rem/1.2 var(--font-mono);letter-spacing:.06em;text-transform:uppercase;color:var(--accent)}
.replay .meta{color:var(--muted);font-size:.9rem;overflow-wrap:anywhere}
.replay .bar{display:flex;flex-wrap:wrap;gap:.5rem;align-items:center}
.replay button,.replay select{font:inherit;color:var(--fg);background:var(--bg);border:1px solid var(--line);border-radius:0;padding:.55rem 1rem;min-height:2.75rem;cursor:pointer}
.replay button:hover,.replay select:hover{border-color:var(--accent)}
.replay button:focus-visible,.replay select:focus-visible,.replay input:focus-visible{outline:3px solid var(--accent);outline-offset:3px}
.replay button[hidden]{display:none}
.replay .pos{font:.95rem var(--font-mono);margin-left:auto}
.replay input[type=range]{width:100%;min-height:2rem;accent-color:var(--accent)}
.replay .arms{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,21rem),1fr));gap:1rem;align-items:start}
.replay .arm{border:1px solid var(--line);padding:1rem;display:grid;gap:.75rem;min-width:0}
.replay .arm h3{font-size:1.05rem}
.replay .ribbon{display:flex;flex-wrap:wrap;gap:.25rem}
.replay .ribbon button{min-width:2.5rem;min-height:2.5rem;padding:.2rem .35rem;font:.8rem var(--font-mono);border-style:solid}
.replay .ribbon button.err{border-style:dashed}
.replay .ribbon button[aria-current=step]{background:var(--accent);color:var(--bg);border-color:var(--accent)}
.replay .ribbon button.future{color:var(--muted)}
.replay .card{border-top:1px solid var(--line);padding-top:.75rem;display:grid;gap:.5rem;min-height:15rem;align-content:start}
.replay .tool{font:600 1.05rem var(--font-mono);overflow-wrap:anywhere}
.replay dl{display:grid;grid-template-columns:minmax(6rem,max-content) 1fr;gap:.2rem .75rem;font-size:.9rem}
.replay dt{color:var(--muted)}.replay dd{font-family:var(--font-mono);overflow-wrap:anywhere}
.replay .charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,17rem),1fr));gap:1rem}
.replay figure{margin:0;display:grid;gap:.25rem;min-width:0}
.replay figcaption{font-size:.9rem}.replay figcaption b{font-family:var(--font-mono);font-weight:600}
.replay svg{width:100%;height:auto;display:block;border:1px solid var(--line)}
.replay .sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
@media (prefers-reduced-motion:reduce){.replay *{transition:none!important;animation:none!important}}
</style>
<p class="tag">Replay of a simulated episode</p>
<h3 class="title"></h3>
<p class="meta blurb"></p>
<p class="meta context"></p>
<div class="bar" role="group" aria-label="Replay controls">
<button type="button" class="reset">Restart</button><button type="button" class="previous">Previous action</button><button type="button" class="play">Play</button><button type="button" class="next">Next action</button>
<label class="meta">Speed <select class="speed"><option value="1400">Slow</option><option value="900" selected>Normal</option><option value="450">Fast</option></select></label>
<span class="pos" aria-hidden="true"></span></div>
<label class="meta">Action number<input type="range" min="0" step="1" class="range"></label>
<div class="arms"></div>
<div class="charts"></div>
<p class="meta provenance"></p>
<p class="meta source"></p>
<p class="meta disclosure"></p>
<p class="sr status" role="status"></p>`;
  el.replaceChildren(root);
  const $ = s => root.querySelector(s);
  const range = $('.range');
  range.max = String(total);
  $('.title').textContent = suite.title;
  $('.blurb').textContent = suite.blurb;
  $('.context').textContent = data.arms
    ? `One recorded case: ${data.goal} The tuned arm is a preliminary checkpoint on a TRAIN-panel seed. It is not the shipped model and this is not an evaluation result.`
    : `One recorded run, one arm: ${data.run}. Case ${data.case.join(' / ')}. Every value below is read from the recorded episode.`;
  $('.provenance').textContent = data.provenance || '';
  const { case: sourceCase, path, git_blob_sha1: blob } = data.source;
  $('.source').textContent = `Source: ${sourceCase ? `recorded case ${sourceCase}` : path} (git blob ${blob})`;
  $('.disclosure').textContent = data.disclosure;


  const views = arms.map(arm => {
    const box = document.createElement('div');
    box.className = 'arm';
    const head = document.createElement('h3');
    head.textContent = arm.name;
    const score = document.createElement('p');
    score.className = 'meta';
    if ('score' in arm) score.textContent = `Recorded case task score: ${arm.score}. Actions recorded: ${arm.steps.length}.`;
    else score.textContent = `Actions recorded: ${arm.steps.length}.`;
    const ribbon = document.createElement('div');
    ribbon.className = 'ribbon';
    ribbon.setAttribute('role', 'group');
    ribbon.setAttribute('aria-label', `${arm.name}: recorded actions`);
    const buttons = arm.steps.map((step, k) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = step.ok ? String(k + 1) : `${k + 1}\u00d7`;
      if (!step.ok) b.className = 'err';
      b.setAttribute('aria-label', `Action ${k + 1}, ${step.tool}, ${step.ok ? 'accepted' : 'rejected'}`);
      b.addEventListener('click', () => go(k + 1, true));
      b.addEventListener('keydown', event => {
        const to = {ArrowRight: k + 1, ArrowLeft: k - 1, Home: 0, End: arm.steps.length - 1}[event.key];
        if (to === undefined || to < 0 || to >= buttons.length) return;
        event.preventDefault();
        go(to + 1, true);
        buttons[to].focus();
      });
      ribbon.append(b);
      return b;
    });
    const card = document.createElement('div');
    card.className = 'card';
    box.append(head, score, ribbon, card);
    $('.arms').append(box);
    return {arm, buttons, card};
  });

  function row(list, name, value) {
    const dt = document.createElement('dt'); dt.textContent = name;
    const dd = document.createElement('dd'); dd.textContent = text(value);
    list.append(dt, dd);
  }
  function entries(list, label, obj) {
    for (const [key, value] of Object.entries(obj || {})) row(list, `${label} ${key}`, value);
  }

  function fill(view) {
    const {arm, card} = view;
    card.replaceChildren();
    const title = document.createElement('h4');
    title.className = 'tool';
    const list = document.createElement('dl');
    if (index === 0) {
      title.textContent = 'Start of the recorded episode';
      entries(list, 'state', data.initial_panel);
      card.append(title, list);
      return;
    }
    const step = arm.steps[index - 1];
    if (!step) {
      title.textContent = `No further actions: this arm ended at action ${arm.steps.length}.`;
      card.append(title);
      return;
    }
    title.textContent = `${index}. ${step.tool}`;
    row(list, 'result', step.ok ? (step.done ? 'accepted, episode ended' : 'accepted') : 'rejected');
    if (step.error) row(list, 'message', step.error);
    entries(list, 'argument', step.arguments);
    entries(list, 'measured', step.measurement);
    entries(list, 'state', step.panel);
    entries(list, 'readback', step.readback);
    if (step.budget !== undefined) row(list, 'budget left', step.budget);
    card.append(title, list);
  }

  function line(points, w, h, lo, hi, upTo, stroke, dash, width) {
    const n = Math.max(total, 1);
    const coords = [];
    points.forEach((v, i) => {
      if (v === null || v === undefined || i > upTo) return;
      coords.push(`${(6 + (w - 12) * i / n).toFixed(1)},${(h - 16 - (h - 26) * (v - lo) / (hi - lo)).toFixed(1)}`);
    });
    const poly = document.createElementNS(SVG, 'polyline');
    poly.setAttribute('points', coords.join(' '));
    poly.setAttribute('fill', 'none');
    poly.setAttribute('stroke', stroke);
    poly.setAttribute('stroke-width', width);
    if (dash) poly.setAttribute('stroke-dasharray', dash);
    return {poly, last: coords.length ? coords[coords.length - 1].split(',') : null};
  }

  function chart(spec) {
    const fig = document.createElement('figure');
    const cap = document.createElement('figcaption');
    const w = 320, h = 120;
    const svg = document.createElementNS(SVG, 'svg');
    svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', `${spec.label} per recorded action`);
    fig.append(cap, svg);
    const all = spec.lines.flatMap(l => l.values).filter(v => typeof v === 'number');
    let lo = Math.min(...all), hi = Math.max(...all);
    if (lo === hi) { lo -= 1; hi += 1; }
    return {fig, update() {
      svg.replaceChildren();
      const parts = [];
      spec.lines.forEach((l, n) => {
        const dash = n ? '5 3' : '';
        svg.append(line(l.values, w, h, lo, hi, total, 'var(--line)', '2 3', 1.5).poly);
        const done = line(l.values, w, h, lo, hi, index, 'var(--accent)', dash, 2.5);
        svg.append(done.poly);
        if (done.last) {
          const dot = document.createElementNS(SVG, 'circle');
          dot.setAttribute('cx', done.last[0]); dot.setAttribute('cy', done.last[1]); dot.setAttribute('r', 4); dot.setAttribute('fill', 'var(--accent)');
          svg.append(dot);
        }
        const v = l.values[Math.min(index, l.values.length - 1)];
        parts.push(`${spec.lines.length > 1 ? l.name + (n ? ' (dashed) ' : ' (solid) ') : ''}${typeof v === 'number' ? v : 'not recorded'}`);
      });
      for (const [x, y, anchor, label] of [[6, 10, 'start', `${hi}`], [6, h - 18, 'start', `${lo}`], [w - 6, h - 3, 'end', `action ${total}`], [6, h - 3, 'start', 'start']]) {
        const t = document.createElementNS(SVG, 'text');
        t.setAttribute('x', x); t.setAttribute('y', y); t.setAttribute('text-anchor', anchor);
        t.setAttribute('fill', 'var(--muted)'); t.setAttribute('font-size', '10'); t.setAttribute('font-family', 'var(--font-mono)');
        t.textContent = label;
        svg.append(t);
      }
      cap.replaceChildren(`${spec.label}${spec.unit ? ' (' + spec.unit + ')' : ''}: `);
      const b = document.createElement('b'); b.textContent = parts.join(' | '); cap.append(b);
    }};
  }

  const charts = [];
  const hold = $('.charts');
  for (const [key, label, unit] of suite.series) {
    const values = [data.initial_panel && typeof data.initial_panel[key] === 'number' ? data.initial_panel[key] : null,
      ...arms[0].steps.map(s => typeof s.panel[key] === 'number' ? s.panel[key] : null)];
    if (values.every(v => v === null)) continue;
    charts.push(chart({label, unit, lines: [{name: arms[0].name, values}]}));
  }
  if (data.arms) {
    charts.push(chart({label: 'Tool-call budget remaining', unit: '', lines: arms.map(arm => ({
      name: arm.name, values: [null, ...arm.steps.map(s => typeof s.budget === 'number' ? s.budget : null)]}))}));
  }
  for (const c of charts) hold.append(c.fig);
  hold.hidden = charts.length === 0;

  function render(announce) {
    range.value = String(index);
    $('.pos').textContent = `${index} / ${total}`;
    $('.previous').disabled = index === 0;
    $('.next').disabled = index === total;
    for (const view of views) {
      view.buttons.forEach((b, k) => {
        if (k + 1 === index) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
        b.classList.toggle('future', k + 1 > index);
        b.tabIndex = (k + 1 === index || (index === 0 && k === 0)) ? 0 : -1;
      });
      fill(view);
    }
    for (const c of charts) c.update();
    if (announce) {
      const names = views.map(v => { const s = v.arm.steps[index - 1]; return s ? `${v.arm.name}: ${s.tool}, ${s.ok ? 'accepted' : 'rejected'}` : `${v.arm.name}: none`; });
      $('.status').textContent = index === 0 ? 'Start of the recorded episode.' : `Action ${index} of ${total}. ${names.join('. ')}.`;
    }
  }
  function stop() { clearInterval(timer); timer = null; $('.play').textContent = 'Play'; }
  function go(to, announce) { stop(); index = Math.max(0, Math.min(total, to)); render(announce); }
  $('.reset').addEventListener('click', () => go(0, true));
  $('.previous').addEventListener('click', () => go(index - 1, true));
  $('.next').addEventListener('click', () => go(index + 1, true));
  range.addEventListener('input', () => go(Number(range.value), true));
  function tick() { index = Math.min(total, index + 1); render(false); if (index === total) stop(); }
  function start() {
    stop();
    if (!visible || document.hidden || reduced.matches) return;
    if (index === total) { index = 0; render(false); }
    $('.play').textContent = 'Pause';
    timer = setInterval(tick, Number($('.speed').value));
  }
  $('.play').addEventListener('click', () => { if (timer) { stop(); $('.status').textContent = `Paused at action ${index} of ${total}.`; } else start(); });
  $('.speed').addEventListener('change', () => { if (timer) start(); });
  const onVisibility = () => { if (document.hidden) stop(); };
  document.addEventListener('visibilitychange', onVisibility);
  const observer = 'IntersectionObserver' in window ? new IntersectionObserver(list => {
    visible = list[list.length - 1].isIntersecting;
    if (!visible) stop();
  }) : null;
  observer?.observe(root);
  const onMotion = () => {
    $('.play').hidden = reduced.matches;
    $('.speed').parentElement.hidden = reduced.matches;
    if (reduced.matches) { stop(); index = total; render(false); }
  };
  reduced.addEventListener('change', onMotion);
  onMotion();
  render(false);
  return () => {
    stop(); observer?.disconnect();
    document.removeEventListener('visibilitychange', onVisibility);
    reduced.removeEventListener('change', onMotion);
    root.remove();
  };
}
