/* Lab OS live page.
   Reads the public dataset labos-halo/lab-os-live on load, checks it every 60 seconds and
   re-renders in place when it changes, without a page reload.
   All instruments, data and replays are simulated. No real hardware was used. */
(function () {
  'use strict';

  var LO = window.LO || { RM: false };
  var REPO = 'labos-halo/lab-os-live';
  var HF = 'https://huggingface.co';
  var POLL = 60;
  var FRESH_MIN = 25;
  var STALE_MIN = 60;
  var FINAL_MS = Date.parse('2026-12-14T06:59:00Z');
  var RING = 69.12;
  var SHORT = { hplc: 'HPLC', ppms: 'PPMS', potentiostat: 'Pot', cstr: 'CSTR', manual2driver: 'M2D', screencheck: 'Screen' };
  var VTAG = { 'nominee': 'on', 'previous nominee': 'hi', 'meets bar': 'hi', 'below bar': '', 'floor miss': 'lo',
    'screening': '', 'n=4 pending': 'hi', 'closed': 'lo', 'queued': 'lo' };

  var S = { sha: null, data: null, content: null, prev: {}, checked: null, next: POLL, busy: false, err: null,
    traj: null, trajSha: null, trajWanted: false, vi: 0, step: 1, timer: null, charts: [], okAt: 0, fail: 0, rows: {} };
  var ROW_HOSTS = ['live-score', 'live-runs', 'live-chall', 'live-screen-tbl', 'live-m2d-log', 'live-m2d-probes', 'live-m2d-nz'];

  /* ------------------------------------------------------------ helpers */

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
  var NS = 'http://www.w3.org/2000/svg';
  function sv(tag, attrs) {
    var e = document.createElementNS(NS, tag);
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
  function sg(x, k) { x = num(x); return x === null ? 'n/a' : (x >= 0 ? '+' : '') + x.toFixed(k === undefined ? 4 : k); }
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
  function tag(text, cls) { return el('span', { class: 'tag' + (cls ? ' ' + cls : ''), text: text }); }
  function table(caption, head, rows) {
    return el('table', { class: 'tbl' },
      caption ? el('caption', { text: caption }) : null,
      el('thead', null, el('tr', null, head.map(function (h, i) {
        return el('th', { scope: 'col', class: i === 0 ? 'lead' : (h.cls || null), text: h.t || h });
      }))),
      el('tbody', null, rows));
  }
  function fill(id) {
    var e = $(id);
    if (!e) return;
    e.replaceChildren();
    for (var i = 1; i < arguments.length; i++) add(e, arguments[i]);
  }
  /* Wide tables scroll sideways on phones. The box takes focus so a keyboard can scroll it, and borrows the caption as its name. */
  var capN = 0;
  function scrollBox(t) {
    var box = el('div', { class: 'scroll-x', tabindex: '0', role: 'region' }, t);
    var c = t.querySelector('caption');
    if (c) { c.id = 'lv-cap-' + (++capN); box.setAttribute('aria-labelledby', c.id); }
    return box;
  }
  /* Re-use the number element and write the exact value immediately. */
  function setNum(id, text, small, val, dec, plus) {
    var e = $(id);
    if (!e) return;
    var n = e.querySelector('.cv');
    var sm = e.querySelector('small');
    if (!n) {
      n = el('span', { class: 'cv' });
      sm = el('small');
      e.replaceChildren(n, sm);
    }
    sm.textContent = small;
    n.textContent = val == null ? text : formatNum(val, dec || 0, plus);
  }
  function formatNum(val, dec, plus) {
    return (plus && val >= 0 ? '+' : '') + val.toFixed(dec);
  }
  function getJSON(url) {
    return fetch(url, { cache: 'no-store' }).then(function (r) {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.json();
    });
  }
  function afterPaint(fn) {
    if (LO.RM) { fn(); return; }
    requestAnimationFrame(function () { requestAnimationFrame(fn); });
  }
  function flash(e) {
    if (!e || LO.RM) return;
    e.classList.remove('flash');
    void e.offsetWidth;
    e.classList.add('flash');
  }

  /* Row diff. Rows are keyed by their text; a row whose key was not in the last render slides in and pulses. */
  function diffRows(id) {
    var host = $(id);
    if (!host) return;
    var rows = host.querySelectorAll('tbody tr, .live-log > li');
    var seen = Object.create(null);
    var fresh = [];
    var before = S.rows[id];
    Array.prototype.forEach.call(rows, function (r) {
      var k = r.textContent.replace(/\s+/g, ' ').trim();
      seen[k] = (seen[k] || 0) + 1;
      if (before && !(before[k] >= seen[k])) fresh.push(r);
    });
    S.rows[id] = seen;
    if (LO.RM || !fresh.length || fresh.length > 12) return;
    fresh.forEach(function (r, i) {
      r.style.setProperty('--i', String(i));
      r.classList.add('row-new');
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
    if (!d) return S.err ? { c: 'bad', t: 'The feed is unreachable right now. Retrying in ' + S.next + ' s. Fixed results are on the Results page.' } : null;
    if (h.k === 'final') return { c: '', t: 'The scheduled refresh window has ended. Showing the snapshot built ' + when(d.generated_utc) + '.' };
    if (S.err) return { c: 'bad', t: 'The last check failed. Showing the snapshot built ' + when(d.generated_utc) + ' (' + ago(d.generated_utc) + '). Retrying in ' + S.next + ' s.' };
    if (h.k === 'warn') return { c: 'warn', t: 'The feed is later than usual. The last snapshot was built ' + ago(d.generated_utc) + '. Refreshes are attempted about every minute.' };
    if (h.k === 'bad') return { c: 'bad', t: 'The feed has not updated for ' + Math.round(ageMin(d.generated_utc)) + ' min. The numbers below come from the snapshot built ' + when(d.generated_utc) + '.' };
    return null;
  }

  function paintStatus() {
    var h = health();
    var box = $('lv-status');
    if (box) box.setAttribute('data-state', h.k);
    var lab = $('lv-label');
    if (lab) {
      var label = S.data ? snapshotClock(S.data.generated_utc) : h.label;
      if (lab.textContent !== label) lab.textContent = label;
    }
    var ring = $('lv-ring');
    if (ring) ring.style.strokeDashoffset = String(RING * (1 - Math.max(0, Math.min(1, S.next / POLL))));
    var cnt = $('lv-count');
    if (cnt) cnt.textContent = S.busy ? 'checking' : (document.hidden ? 'paused' : 'next ' + S.next + ' s');
    var ag = $('lv-ago');
    if (ag) {
      var t = S.okAt ? 'Checked ' + agoSec(S.okAt) : (S.err ? 'No successful check yet' : 'Connecting');
      if (ag.textContent !== t) ag.textContent = t;
    }
    var al = $('lv-alert');
    if (al) {
      var a = alertText(h);
      if (a) {
        al.hidden = false;
        al.className = 'live-notice' + (a.c ? ' ' + a.c : '');
        if (al.textContent !== a.t) al.textContent = a.t;
      } else if (!al.hidden) { al.hidden = true; al.textContent = ''; }
    }
    var meta = $('live-meta');
    if (!meta) return;
    var d = S.data;
    if (!d) {
      meta.textContent = S.err ? 'Feed unreachable, retrying in ' + S.next + ' s.' : 'Waiting for data.';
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
    var details = ', built ' + when(d.generated_utc) + ' (' + ago(d.generated_utc) + '). Checked ' +
      (S.checked ? clock(S.checked) : 'n/a') + '.';
    if (link.nextSibling.nodeValue !== details) link.nextSibling.nodeValue = details;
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

  /* ------------------------------------------------------------ scoreboard */



  function barRow(name, full, stock, cand, lo, hi, vals, total) {
    var tn = el('i', { style: '--v:0' });
    var ts = el('i', { style: '--v:0' });
    var rg = (lo !== null && hi !== null && hi > lo) ? el('b', { class: 'rg', style: '--a:' + lo + ';--b:' + hi }) : null;
    var row = el('div', { class: 'lv-bar' + (total ? ' total' : '') },
      el('div', { class: 'nm' }, name, full ? el('small', { text: full }) : null),
      el('div', { class: 'tracks' },
        el('span', { class: 'track nom' }, tn, rg),
        el('span', { class: 'track stock s' }, ts)),
      el('div', { class: 'vals' }, el('b', { text: vals[0] }), el('br'), vals[1]));
    afterPaint(function () {
      tn.style.setProperty('--v', String(Math.max(0, Math.min(1, num(cand) || 0))));
      ts.style.setProperty('--v', String(Math.max(0, Math.min(1, num(stock) || 0))));
    });
    return row;
  }

  function renderScore(d) {
    var sb = d.scoreboard;
    var o = sb.overall;
    if (!o.cand.n) {
      var reported = num(d.judge_route_mean);
      fill('live-score', el('p', { class: 'lv-empty', text: reported === null ? 'Judge-route run pending.' : 'Detailed matched rows are not available here.' }));
      fill('live-bars');
      fill('live-runs');
      return;
    }
    var rows = sb.suites.map(function (s) {
      var c = s.cand;
      return el('tr', null,
        el('th', { scope: 'row', text: s.label }),
        el('td', { text: fx(s.stock.mean) }),
        el('td', { class: 'hi', text: fx(c.mean) }),
        el('td', { class: s.delta > 0 ? 'pos hi' : 'mute', text: sg(s.delta) }),
        el('td', { class: 'sp', text: c.runs ? fx(c.run_min) + ' to ' + fx(c.run_max) : 'n/a' }),
        el('td', { class: 'sp', text: c.seeds ? fx(c.seed_min) + ' to ' + fx(c.seed_max) : 'n/a' }));
    });
    rows.push(el('tr', { class: 'total' },
      el('th', { scope: 'row', text: 'Equal-weight mean' }),
      el('td', { text: fx(o.stock.mean, 6) }),
      el('td', { class: 'hi', text: fx(o.cand.mean, 6) }),
      el('td', { class: 'pos', text: sg(o.delta, 6) }),
      el('td', { class: 'sp', text: fx(o.cand.min) + ' to ' + fx(o.cand.max) }),
      el('td', { class: 'sp', text: num(o.cand.seed_min) !== null && num(o.cand.seed_max) !== null ? fx(o.cand.seed_min) + ' to ' + fx(o.cand.seed_max) : 'n/a' })));
    fill('live-score', scrollBox(table('Means over ' + o.cand.n + ' simulated team runs of the nominee' +
      '. Run range is the lowest and highest run mean; seed range is the lowest and highest single harness seed where per-seed values exist.',
    ['Suite', 'Stock', 'Nominee', 'Delta', 'Nominee run range', 'Nominee seed range'], rows)));

    var bars = sb.suites.map(function (s) {
      var c = s.cand;
      return barRow(SHORT[s.suite] || s.label, SHORT[s.suite] && SHORT[s.suite] !== s.label ? s.label : '',
        s.stock.mean, c.mean, c.runs ? num(c.run_min) : null, c.runs ? num(c.run_max) : null,
        [fx(c.mean, 3), fx(s.stock.mean, 3)], false);
    });
    bars.push(barRow('All', 'Equal-weight mean', o.stock.mean, o.cand.mean, num(o.cand.min), num(o.cand.max), [fx(o.cand.mean, 3), fx(o.stock.mean, 3)], true));
    fill('live-bars',
      el('div', { class: 'lv-legend', 'aria-hidden': 'true' },
        el('span', null, el('i'), 'Nominee, mean over runs'),
        el('span', null, el('i', { class: 's' }), 'Stock, mean over runs'),
        el('span', null, el('i', { class: 'r' }), 'Lowest and highest nominee run')),
      el('div', { class: 'lv-bars', 'aria-hidden': 'true' },
        el('div', { class: 'lv-bars-axis' }, el('div', { class: 'lv-ticks' }, el('span', { text: '0' }), el('span', { text: '0.5' }), el('span', { text: '1' }))), bars));

    var seen = {};
    var runRows = sb.runs.map(function (r) {
      seen[r.label] = (seen[r.label] || 0) + 1;
      var sd = r.seeds.cand || {};
      return el('tr', null,
        el('th', { scope: 'row', text: r.label + (seen[r.label] > 1 ? ', repeat ' + seen[r.label] : '') }),
        el('td', { class: 'txt' }, tag(r.kind)),
        el('td', { text: fx(r.stock, 6) }),
        el('td', { class: 'hi', text: fx(r.cand, 6) }),
        el('td', { class: 'pos', text: sg(r.delta, 6) }),
        ['0', '1', '2'].map(function (k) { return el('td', { class: 'sp', text: sd[k] === undefined ? 'n/a' : fx(sd[k]) }); }));
    });
    fill('live-runs', scrollBox(table('Judge-image replays ran the literal judge command in the pinned image; fresh pairs ran the submitted harness. Per-seed values are the nominee arm.',
      ['Run', { t: 'Kind', cls: 'txt' }, 'Stock', 'Nominee', 'Delta', 'Seed 0', 'Seed 1', 'Seed 2'], runRows)));
  }

  /* ------------------------------------------------------------ charts */

  function niceStep(range, n) {
    var raw = range / n;
    var p = Math.pow(10, Math.floor(Math.log10(raw)));
    var f = raw / p;
    return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
  }

  function hourTicks(t0, t1) {
    var spanH = (t1 - t0) / 3600000;
    var step = [1, 2, 3, 6, 12, 24, 48].filter(function (h) { return spanH / h <= 6; })[0] || 96;
    var out = [];
    var t = Math.ceil(t0 / (step * 3600000)) * step * 3600000;
    for (; t <= t1; t += step * 3600000) out.push({ t: t, day: step >= 24 });
    return out;
  }

  function tickLabel(tk) {
    var d = new Date(tk.t);
    var md = pad(d.getUTCMonth() + 1) + '-' + pad(d.getUTCDate());
    return tk.day ? md : md + ' ' + pad(d.getUTCHours()) + ':00';
  }

  /* Dot chart: x is time (UTC), y is a score difference against stock. */
  function dotChart(host, rows, label) {
    host.replaceChildren();
    if (!rows.length) return;
    var W = Math.max(260, (host.clientWidth || 600) - 28);
    var H = W < 480 ? 220 : 250;
    var L = 44, R = 12, T = 12, B = 30;
    var ts = rows.map(function (r) { return r.t; });
    var t0 = Math.min.apply(null, ts), t1 = Math.max.apply(null, ts);
    if (t1 - t0 < 3600000) { t0 -= 1800000; t1 += 1800000; }
    var ys = rows.map(function (r) { return r.y; });
    var y0 = Math.min(0, Math.min.apply(null, ys)), y1 = Math.max(0, Math.max.apply(null, ys));
    var st = niceStep((y1 - y0) || 1, 4);
    y0 = Math.floor(y0 / st) * st;
    y1 = Math.ceil(y1 / st) * st;
    function X(t) { return L + (W - L - R) * (t - t0) / (t1 - t0); }
    function Y(v) { return T + (H - T - B) * (1 - (v - y0) / ((y1 - y0) || 1)); }
    var g = [];
    for (var v = y0; v <= y1 + st / 2; v += st) {
      g.push(sv('line', { class: Math.abs(v) < st / 1000 ? 'zero' : 'grid', x1: L, x2: W - R, y1: Y(v), y2: Y(v) }));
      g.push(sv('text', { x: L - 8, y: Y(v) + 4, 'text-anchor': 'end', text: v.toFixed(2) }));
    }
    hourTicks(t0, t1).forEach(function (tk) {
      g.push(sv('text', { x: X(tk.t), y: H - B + 18, 'text-anchor': 'middle', text: tickLabel(tk) }));
    });
    var pts = rows.map(function (r, i) {
      return { r: r, x: X(r.t), y: Y(r.y), c: sv('circle', { class: 'pt ' + r.cls, cx: X(r.t).toFixed(1), cy: Y(r.y).toFixed(1), r: 4.5, style: '--i:' + Math.min(i, 60) }) };
    });
    pts.forEach(function (p) { g.push(p.c); });
    var svg = sv('svg', { class: 'lv-chart', viewBox: '0 0 ' + W + ' ' + H, width: W, height: H, role: 'img', 'aria-label': label }, g);
    var tip = el('div', { class: 'lv-tip', 'aria-hidden': 'true' });
    host.append(svg, tip);
    var hot = null;
    function off() { tip.classList.remove('on'); if (hot) hot.c.classList.remove('hot'); hot = null; }
    function move(e) {
      var b = svg.getBoundingClientRect();
      var px = (e.clientX - b.left) * (W / b.width), py = (e.clientY - b.top) * (H / b.height);
      var best = null, bd = 28 * 28;
      pts.forEach(function (p) { var dd = (p.x - px) * (p.x - px) + (p.y - py) * (p.y - py); if (dd < bd) { bd = dd; best = p; } });
      if (!best) { off(); return; }
      if (hot !== best) {
        if (hot) hot.c.classList.remove('hot');
        hot = best;
        best.c.classList.add('hot');
        tip.replaceChildren(best.r.tip[0], el('small', { text: best.r.tip[1] }), el('small', { text: best.r.tip[2] }));
      }
      tip.classList.add('on');
      var tw = tip.offsetWidth;
      var left = best.x + 14 + 14 + tw > host.clientWidth ? best.x + 14 - 14 - tw : best.x + 28;
      tip.style.left = Math.max(4, left) + 'px';
      tip.style.top = Math.max(4, best.y + 14 - 16) + 'px';
    }
    svg.addEventListener('pointermove', move);
    svg.addEventListener('pointerdown', move);
    svg.addEventListener('pointerleave', off);
  }

  function registerChart(id, rows, label) {
    var host = $(id);
    if (!host) return;
    var rec = S.charts.filter(function (c) { return c.id === id; })[0];
    if (!rec) { rec = { id: id, w: 0 }; S.charts.push(rec); }
    rec.rows = rows;
    rec.label = label;
    rec.w = host.clientWidth;
    dotChart(host, rows, label);
  }

  var resizeT = null;
  function onResize() {
    clearTimeout(resizeT);
    resizeT = setTimeout(function () {
      S.charts.forEach(function (c) {
        var host = $(c.id);
        if (!host || !c.rows || Math.abs(host.clientWidth - c.w) < 8) return;
        c.w = host.clientWidth;
        host.classList.add('still');
        dotChart(host, c.rows, c.label);
      });
    }, 160);
  }

  /* ------------------------------------------------------------ challengers and screening */

  function summary(items) {
    return el('div', { class: 'lv-sum' }, items.map(function (it) { return el('span', null, it[0] + ' ', el('b', { text: it[1] })); }));
  }

  function renderChall(d) {
    var rows = d.selection_wides || [];
    setNum('n-chall', String(rows.length), 'Selection-only wide verdicts', rows.length, 0, false);
    fill('p-chall', 'Selection-only wide evaluations compare each candidate with stock, not with the nominee. These are not judge scores. Last source result: ' + (rows.length ? when(rows[0].utc) : 'none yet') + '.');
    var best = rows.reduce(function (a, r) { return num(r.delta) !== null && (a === null || r.delta > a) ? r.delta : a; }, null);
    var host = $('live-chall-chart');
    if (host) {
      if (rows.length) {
        var pos = rows.filter(function (r) { return r.delta >= 0; }).length;
        $('live-chall-sum').replaceChildren(summary([['Wide results', rows.length], ['Above stock', pos], ['Highest delta', sg(best, 3)]]));
        registerChart('live-chall-chart', rows.map(function (r) {
          return { t: Date.parse(r.utc), y: +r.delta, cls: r.delta >= 0 ? 'pass' : 'neg',
            tip: [r.candidate, 'Delta vs stock ' + sg(r.delta) + ', ' + r.n + ' seeds', when(r.utc)] };
        }).filter(function (p) { return !isNaN(p.t); }), 'Wide selection results over time. Each dot is a candidate; the vertical position is its difference against stock.');
      } else { $('live-chall-sum').replaceChildren(); host.replaceChildren(el('p', { class: 'lv-empty', text: 'No wide selection results yet.' })); }
    }
    fill('live-chall', rows.length ? scrollBox(table('Wide selection results, newest to oldest. Delta is candidate minus stock.',
      ['Candidate', 'Seeds', 'Candidate mean', 'Delta vs stock', 'Result UTC'],
      rows.slice(0, 30).map(function (r) { return el('tr', null,
        el('th', { scope: 'row', text: r.candidate }), el('td', { text: r.n }),
        el('td', { text: fx(r.mean) }), el('td', { text: sg(r.delta) }),
        el('td', { text: when(r.utc) })); }))) : el('p', { class: 'lv-empty', text: 'No wide selection results yet.' }));
  }

  function renderScreen(d) {
    var rows = d.selection_screens || [];
    setNum('n-screen', String(rows.length), 'Selection-only screens', rows.length, 0, false);
    fill('p-screen', 'These team selection screens are not judge scores. Delta is candidate minus stock. Last source result: ' + (rows.length ? when(rows[0].utc) : 'none yet') + '.');
    $('screen-range').textContent = rows.length ? when(rows[0].utc) : 'No results';
    var host = $('live-screen');
    if (host) {
      if (rows.length) {
        var pass = rows.filter(function (r) { return r.passed; }).length;
        $('live-screen-sum').replaceChildren(summary([['Screens', rows.length], ['Passed', pass], ['Did not pass', rows.length - pass]]));
        registerChart('live-screen', rows.map(function (r) {
          return { t: Date.parse(r.utc), y: +r.delta, cls: r.passed ? 'pass' : (r.delta < 0 ? 'neg' : 'fail'),
            tip: [r.candidate, (r.passed ? 'Passed screen' : 'Did not pass screen') + ', delta ' + sg(r.delta) + ', ' + r.n + ' seeds', when(r.utc)] };
        }).filter(function (p) { return !isNaN(p.t); }), 'Selection screens over time. Filled dots passed the screen; open dots did not. The vertical position is the difference against stock.');
      } else { $('live-screen-sum').replaceChildren(); host.replaceChildren(el('p', { class: 'lv-empty', text: 'No selection screens yet.' })); }
    }
    fill('live-screen-tbl', rows.length ? scrollBox(table('Selection screens, newest to oldest.',
      ['Candidate', 'Seeds', 'Delta vs stock', 'Screen decision', 'Result UTC'],
      rows.slice(0, 30).map(function (r) { return el('tr', null,
        el('th', { scope: 'row', text: r.candidate }), el('td', { text: r.n }),
        el('td', { text: sg(r.delta) }), el('td', { text: r.passed ? 'Passed screen' : 'Did not pass screen' }),
        el('td', { text: when(r.utc) })); }))) : el('p', { class: 'lv-empty', text: 'No selection screens yet.' }));
    fill('live-queue', 'Screen decisions are selection-only; they do not establish judge performance.');
  }

  /* ------------------------------------------------------------ Manual2Driver */

  function statusTag(s) { return tag(s, s === 'in progress' ? 'on' : (s === 'finished' ? '' : 'lo')); }

  function renderM2D(d) {
    var m = d.m2d;
    fill('live-m2d-prose', el('p', { text: m.status }), el('h3', { text: 'Diagnosis' }),
      el('ul', null, m.diagnosis.map(function (t) { return el('li', { text: t }); })));
    fill('live-m2d-log', el('ol', { class: 'live-log' }, m.log.slice().reverse().map(function (e) {
      return el('li', null, el('span', { class: 'd', text: e.date }),
        el('h3', null, e.title, tag(e.status, e.status === 'open' ? 'on' : 'lo')),
        el('p', null, el('b', { text: 'Tried' }), e.tried),
        el('p', null, el('b', { text: 'Measured' }), e.measured));
    })));
    var rows = [];
    (m.probes || []).forEach(function (p, pi) {
      if (!p.policies.length) {
        rows.push(el('tr', null, el('th', { scope: 'row', text: 'Probe ' + (pi + 1) }), el('td', { class: 'txt' }, statusTag(p.status)),
          el('td', { class: 'txt mute', text: 'running' }), el('td', { text: 'n/a' }), el('td', { text: 'n/a' }), el('td', { text: 'n/a' }), el('td', { class: 'sp', text: when(p.utc) })));
        return;
      }
      var n = p.policies.length;
      p.policies.forEach(function (q, i) {
        var cells = i ? [] : [el('th', { scope: 'row', rowspan: n, text: 'Probe ' + (pi + 1) }), el('td', { class: 'txt', rowspan: n }, statusTag(p.status))];
        cells.push(el('td', { class: 'txt' }, 'Policy ' + (i + 1)),
          el('td', { text: q.episodes === null || q.episodes === undefined ? 'n/a' : q.episodes }),
          el('td', { class: num(q.mean_task_score) > 0 ? 'hi' : 'mute', text: fx(q.mean_task_score, 3) }),
          el('td', { text: fx(q.no_submit_frac, 2) }));
        if (!i) cells.push(el('td', { class: 'sp', rowspan: n, text: when(p.utc) }));
        rows.push(el('tr', { class: i ? 'cont' : null }, cells));
      });
    });
    fill('live-m2d-probes', rows.length ? scrollBox(table('Mean task score and the share of episodes with no driver submitted, per policy.',
      ['Probe', { t: 'Status', cls: 'txt' }, { t: 'Policy', cls: 'txt' }, 'Episodes', 'Mean task score', 'No submit', 'Finished'], rows))
      : el('p', { class: 'lv-empty', text: 'No probe results yet.' }));
    var nz = m.compass_nonzero || [];
    fill('live-m2d-nz', nz.length ? scrollBox(table('Internal harness candidates with a Manual2Driver mean above zero, with their run count and every floor they broke on the other suites.',
      ['Candidate', 'n', 'M2D', 'Mean', { t: 'Floors broken', cls: 'txt' }, { t: 'Verdict', cls: 'txt' }],
      nz.map(function (c, i) {
        return el('tr', null, el('th', { scope: 'row', text: 'Candidate ' + (i + 1) }), el('td', { text: c.n }),
          el('td', { class: 'hi', text: fx(c.m2d, 3) }), el('td', { text: fx(c.mean) }),
          el('td', { class: 'txt', text: c.floors_failed.map(function (s) { return SHORT[s]; }).join(', ') || 'none' }),
          el('td', { class: 'txt' }, tag(c.verdict, VTAG[c.verdict])));
      })))
      : el('p', { class: 'lv-empty', text: 'No screen result above zero yet.' }));
  }

  /* ------------------------------------------------------------ release */

  function renderRelease(d) {
    var r = d.release;
    var keep = $('live-links').querySelector('[data-keep]');
    fill('live-links', r.links.map(function (l) {
      return el('a', { href: l.url, text: l.label }, el('small', { text: l.repo + (l.pinned ? ' @ ' + l.pinned.slice(0, 8) : '') }));
    }));
    if (keep) $('live-links').appendChild(keep);
    var rp = r.reproduce || {};
    if (rp.command) $('live-cmd').textContent = rp.command;
    if (rp.image) fill('live-repro', el('dl', { class: 'kv' }, el('dt', { text: 'Image' }), el('dd', null, el('code', { text: rp.image }))));
    fill('live-recipe', el('ol', { class: 'live-steps' }, r.recipe.concat(rp.steps || []).map(function (s) { return el('li', { text: s }); })));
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
    var current = el('div', { class: 'live-current', 'aria-label': label + ' current call', hidden: !max }, call, tool, state, cue);
    var reply = el('pre', { class: 'rb', tabindex: '0', 'aria-label': 'Archived call reply' });
    var result = v.passed ? 'Passed' : v.status;
    var end = el('p', { class: 'end' }, el('strong', { text: 'Visit result: ' + result + '.' }), v.intervention ? ' ' + v.intervention : null);
    var inspector = el('details', { class: 'live-readback', open: open },
      el('summary', { text: calls.length ? 'Inspect calls and replies' : 'Visit result: ' + result }),
      end, calls.length ? el('div', { class: 'facts' }, facts) : null, calls.length ? list : null, calls.length ? reply : null);
    var panel = el('section', { class: 'live-arm' + (isAdapter ? ' is-adapter' : ''), 'aria-label': label },
      el('header', null, el('h3', { text: label })), current, max ? trace : null, max ? ticks : null, inspector);
    var shown = 0;
    var previous = -1;
    var inspected = -1;

    function readback() {
      if (!inspector.open || inspected === shown) return;
      inspected = shown;
      var cur = calls[shown - 1];
      reply.textContent = cur ? 'Archived reply for call ' + cur.n + ' · ' + cur.tool + (cur.latency_s != null ? ', ' + fx(cur.latency_s, 2) + ' s latency' : '') + '\n' + prettyRb(cur.readback) : 'Step through the calls to see their replies.';
      if (list.parentElement) list.scrollTop = list.scrollHeight;
    }
    inspector.addEventListener('toggle', function () {
      if (!inspector.open) return;
      if (S.timer) stopPlay();
      readback();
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
    $('traj-controls').hidden = $('traj-legend').hidden = $('traj-axis-label').hidden = !mx;
    $('traj-empty').hidden = Boolean(mx);
    $('traj-empty-reason').textContent = manual ? 'Isolated sandbox unavailable in this archived visit' : 'Neither arm recorded calls in this visit';
    $('traj-submitted').hidden = !manual;
    $('live-recording-link').hidden = !mx && manual;
    $('traj-prev').disabled = S.step === 0;
    $('traj-next').disabled = S.step === mx;
    $('traj-play').disabled = !mx || replayMotion.matches;
    syncPlay(mx);
    setNum('n-traj', (v.adapter.calls || []).length + ' / ' + (v.stock.calls || []).length, 'Tool calls for this visit, n=1 simulated replay each');
    if (replayVisit !== v) {
      replayVisit = v;
      var prior = $('traj-pair').children;
      var adapter = armPanel('Earlier adapter', v.adapter, mx, true, prior[0]?.querySelector('.live-readback')?.open, hplc);
      var stock = armPanel('Stock', v.stock, mx, false, prior[1]?.querySelector('.live-readback')?.open, hplc);
      fill('traj-pair', adapter.panel, stock.panel);
      var mobileRail = $('traj-mobile-rail');
      mobileRail.classList.remove('live-mobile-rail-loading');
      mobileRail.replaceChildren();
      mobileRailState = null;
      if (mx) {
        var adapterRow = el('div', { class: 'live-mobile-track-row' }, el('span', { class: 'live-mobile-track-label', text: 'Earlier adapter' }));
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
    $('traj-play').setAttribute('aria-pressed', String(Boolean(S.timer)));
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
    fill('p-traj', t.note + ' Shift totals. Earlier adapter: ' + t.arms.adapter.report.replace(/^Displayed TRAIN outcomes: /, '') +
      ' Stock model: ' + t.arms.stock.report.replace(/^Displayed TRAIN outcomes: /, ''));
    fill('traj-tabs', t.visits.map(function (v, i) {
      return el('button', { type: 'button', 'aria-pressed': i === S.vi ? 'true' : 'false', text: v.label });
    }));
    Array.prototype.forEach.call($('traj-tabs').children, function (b, i) {
      b.addEventListener('click', function () { stopPlay(); S.vi = i; S.step = openingCall(t.visits[i]); paintReplay(); });
    });
    $('traj-foot').textContent = 'Recorded ' + when(t.recorded_utc.adapter) + ' (adapter) and ' + when(t.recorded_utc.stock) + ' (stock). Simulator visit verdicts, not judge scores.';
    paintReplay();
    var box = $('replay-box');
    box.classList.remove('loading');
    box.classList.add('ready');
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
      var keep = S.traj ? JSON.stringify(S.traj) : null;
      if (keep !== JSON.stringify(t)) renderTraj(t);
    }).catch(function () {
      S.trajSha = null;
      if (!S.traj) {
        replayUnavailable();
        fill('p-traj', 'Replays could not be loaded; retrying at the next check.');
      }
    });
  }

  function replayUnavailable() {
    $('replay-box').classList.remove('loading');
    $('traj-state').textContent = 'Replay unavailable';
    $('traj-pair').replaceChildren();
  }

  /* ------------------------------------------------------------ update loop */

  var SECTIONS = {
    scoreboard: function (d) { return [d.scoreboard, d.nominee]; },
    challengers: function (d) { return d.selection_wides; },
    screening: function (d) { return d.selection_screens; },
    m2d: function (d) { return d.m2d; },
    release: function (d) { return d.release; }
  };

  function apply(d, sha) {
    var initial = !S.data;
    S.sha = sha;
    if (S.content === d.content_sha256 && !initial) { S.data = d; paintStatus(); loadTraj(sha); return; }
    S.data = d;
    S.content = d.content_sha256;
    var changed = [];
    Object.keys(SECTIONS).forEach(function (k) {
      var j = JSON.stringify(SECTIONS[k](d));
      if (S.prev[k] !== undefined && S.prev[k] !== j) changed.push(k);
      S.prev[k] = j;
    });
    [renderScore, renderChall, renderScreen, renderM2D, renderRelease].forEach(function (f) {
      try { f(d); } catch (e) { if (window.console) console.error(e); }
    });
    ROW_HOSTS.forEach(diffRows);
    document.documentElement.classList.add('lv-ready');
    paintNotice(d);
    var st = $('live-state');
    if (initial) {
      st.textContent = `Showing snapshot built ${when(d.generated_utc)}.`;
      if (location.hash === '#replay') S.trajWanted = true;
    } else {
      st.textContent = 'Updated without reload at ' + clock(new Date()) + (changed.length ? ': ' + changed.join(', ') + '.' : '.');
      changed.forEach(function (k) { flash($(k)); });
    }
    paintStatus();
    loadTraj(sha);
  }

  function check() {
    if (S.busy) return;
    S.busy = true;
    paintStatus();
    getJSON(HF + '/api/datasets/' + REPO + '/revision/main').then(function (rev) {
      if (!rev || !rev.sha) throw new Error('no revision');
      if (rev.sha === S.sha) { loadTraj(rev.sha); return null; }
      return getJSON(HF + '/datasets/' + REPO + '/resolve/' + rev.sha + '/live.json').then(function (d) { apply(d, rev.sha); });
    }).then(function () { S.err = null; S.fail = 0; S.okAt = Date.now(); }, function (e) {
      S.err = e;
      S.fail++;
      if (!S.data) {
        if (!S.traj) replayUnavailable();
        $('live-state').textContent = 'The live feed is unreachable right now; retrying shortly.';
        Array.prototype.forEach.call($('live-stats').querySelectorAll('.stat .n'), function (n) { n.classList.remove('lv-load'); n.textContent = 'n/a'; });
        ['live-score', 'live-runs', 'live-chall', 'live-screen-tbl', 'live-m2d-log', 'live-m2d-probes', 'live-m2d-nz'].forEach(function (id) {
          if ($(id) && $(id).querySelector('.lv-skel')) fill(id, el('p', { class: 'lv-empty', text: 'Waiting for the live feed.' }));
        });
      }
    }).then(function () {
      S.checked = new Date();
      S.next = S.err ? Math.min(600, POLL * Math.pow(2, Math.min(S.fail, 4))) : POLL;
      S.busy = false;
      paintStatus();
    });
  }

  function revealArchive() {
    var exhibit = document.querySelector('.lv-exhibits');
    var target = $(location.hash.slice(1));
    if (!target || !exhibit?.contains(target)) return;
    exhibit.open = true;
    target.scrollIntoView({ block: 'start', behavior: 'instant' });
  }

  function start() {
    if (!$('live-stats')) return;
    wireReplay();
    window.addEventListener('hashchange', revealArchive);
    revealArchive();
    var now = $('lv-now');
    if (now) now.addEventListener('click', function () { check(); });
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
    window.addEventListener('resize', onResize);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
  else start();
})();
