/* Lab OS live data layer. It polls the public live feed, updates data-live-* hooks in place and emits events. It sets no styles. */
/* Contract: HOOKS.md. All instruments, data and replays are simulated. No real hardware was used. */
(function () {
  'use strict';
  var REPO = 'labos-halo/lab-os-live';
  var HF = 'https://huggingface.co';
  var DOC = document;
  var ROOT = DOC.documentElement;
  var HOOKS = '[data-live],[data-live-list],[data-live-var],[data-live-age],[data-live-state],[data-live-next]';
  var INTERVAL = Math.min(600, Math.max(30, parseInt(ROOT.getAttribute('data-live-interval') || '60', 10) || 60));
  var CHANGED_MS = 2600;
  var NEW_MS = 3600;
  var RM = !!(window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches);

  var L = { data: null, sha: null, content: null, okAt: 0, checkedAt: 0, nextAt: 0, fail: 0, busy: false,
    started: false, timer: 0, tick: 0, subs: [], sections: {}, state: '', error: null };

  /* ------------------------------------------------------------ values */

  function num(x) { return typeof x === 'number' && isFinite(x) ? x : null; }
  function dig(o, path) {
    var p = path.split('.');
    for (var i = 0; i < p.length; i++) { if (o === null || o === undefined) return undefined; o = o[p[i]]; }
    return o;
  }
  function overall(d) {
    var o = dig(d, 'scoreboard.overall');
    return o && o.cand && o.stock && o.cand.n >= 1 && o.stock.n >= 1 ? o : null;
  }
  function unit(v) { v = num(v); return v !== null && v >= -1 && v <= 1 ? v : undefined; }
  function suiteOf(d, key) {
    var s = dig(d, 'scoreboard.suites') || [];
    for (var i = 0; i < s.length; i++) if (s[i].suite === key) return s[i];
    return null;
  }
  function len(a) { return Array.isArray(a) ? a.length : undefined; }
  var ALIAS = {
    mean: function (d) { var o = overall(d); return o ? unit(o.cand.mean) : undefined; },
    stock: function (d) { var o = overall(d); return o ? unit(o.stock.mean) : undefined; },
    gain: function (d) { var o = overall(d); return o ? unit(o.delta) : undefined; },
    runs: function (d) { var o = overall(d); return o ? o.cand.n : undefined; },
    'run-min': function (d) { var o = overall(d); return o ? unit(o.cand.min) : undefined; },
    'run-max': function (d) { var o = overall(d); return o ? unit(o.cand.max) : undefined; },
    nominee: function (d) { return dig(d, 'nominee.name'); },
    built: function (d) { return d.generated_utc; },
    ledger: function (d) { return dig(d, 'updated.ledger'); },
    'n-challengers': function (d) { return len(d.selection_wides); },
    'n-screens': function (d) { return len(d.selection_screens); },
    'n-jobs': function (d) { return len(dig(d, 'azure_jobs.jobs')); }
  };
  /* suite.<key>.mean|stock|delta, with the feed's suite keys */
  function resolve(d, key) {
    if (ALIAS[key]) return ALIAS[key](d);
    var m = /^suite\.([a-z0-9]+)\.(mean|stock|delta)$/.exec(key);
    if (m) {
      var s = suiteOf(d, m[1]);
      if (!s || !overall(d)) return undefined;
      return unit(m[2] === 'mean' ? s.cand.mean : m[2] === 'stock' ? s.stock.mean : s.delta);
    }
    return dig(d, key);
  }

  /* ------------------------------------------------------------ formatting */

  function pad(n) { return (n < 10 ? '0' : '') + n; }
  function utc(s) {
    var t = new Date(s);
    if (isNaN(t.getTime())) return String(s);
    return t.getUTCFullYear() + '-' + pad(t.getUTCMonth() + 1) + '-' + pad(t.getUTCDate()) + ' ' + pad(t.getUTCHours()) + ':' + pad(t.getUTCMinutes()) + ' UTC';
  }
  function ago(ms) {
    var s = Math.max(0, Math.floor((Date.now() - ms) / 1000));
    if (s < 5) return 'just now';
    if (s < 60) return s + ' s ago';
    if (s < 3600) return Math.floor(s / 60) + ' min ago';
    if (s < 86400) return Math.floor(s / 3600) + ' h ago';
    return Math.floor(s / 86400) + ' d ago';
  }
  function decOf(el, v) {
    var a = el.getAttribute('data-dec');
    if (a !== null && a !== '') return Math.max(0, Math.min(8, parseInt(a, 10) || 0));
    return Math.floor(v) === v ? 0 : 6;
  }
  function numText(v, dec, plus) { return (plus && v >= 0 ? '+' : '') + v.toFixed(dec); }
  function textOf(el, v) {
    if (typeof v === 'number') return numText(v, decOf(el, v), el.hasAttribute('data-plus'));
    if (typeof v === 'boolean') {
      var y = el.getAttribute('data-yes'), n = el.getAttribute('data-no');
      return v ? (y !== null ? y : 'yes') : (n !== null ? n : 'no');
    }
    if (Array.isArray(v)) return v.join(', ');
    if (v === null || v === undefined) return '';
    if (el.getAttribute('data-fmt') === 'utc') return utc(v);
    return String(v);
  }

  /* ------------------------------------------------------------ writing a value */

  function mark(el, attr, ms) {
    if (!el || !el.setAttribute) return;
    el.setAttribute(attr, '');
    clearTimeout(el['__t' + attr]);
    el['__t' + attr] = setTimeout(function () { el.removeAttribute(attr); }, ms);
  }
  function tween(el, from, to, dec, plus) {
    cancelAnimationFrame(el.__raf || 0);
    var t0 = 0, dur = 900;
    function step(t) {
      if (!t0) t0 = t;
      var p = Math.min(1, (t - t0) / dur);
      var e = 1 - Math.pow(1 - p, 3);
      el.textContent = numText(from + (to - from) * e, dec, plus);
      if (p < 1) el.__raf = requestAnimationFrame(step);
      else el.textContent = numText(to, dec, plus);
    }
    el.__raf = requestAnimationFrame(step);
  }
  /* Write v into el. Returns true when the visible value changed. */
  function write(el, v, instant) {
    if (v === undefined || v === null || (typeof v === 'object' && !Array.isArray(v))) return false;
    var next = textOf(el, v);
    var cur = el.textContent;
    if (cur === next) { el.__lv = v; return false; }
    var counted = el.hasAttribute('data-count');
    if (counted && typeof v === 'number') el.setAttribute('data-count', v.toFixed(decOf(el, v)));
    if (typeof v === 'number' && !instant && !RM && !DOC.hidden && (!counted || el.__counted)) {
      var from = typeof el.__lv === 'number' ? el.__lv : parseFloat(cur);
      if (isFinite(from)) { tween(el, from, v, decOf(el, v), el.hasAttribute('data-plus')); el.__lv = v; return true; }
    }
    cancelAnimationFrame(el.__raf || 0);
    el.textContent = next;
    el.__lv = v;
    return true;
  }

  /* ------------------------------------------------------------ bindings */

  function bindAll(d, initial) {
    var nodes = DOC.querySelectorAll('[data-live]');
    Array.prototype.forEach.call(nodes, function (el) {
      if (write(el, resolve(d, el.getAttribute('data-live')))) mark(el, 'data-live-changed', CHANGED_MS);
    });
    var vars = DOC.querySelectorAll('[data-live-var]');
    Array.prototype.forEach.call(vars, function (el) {
      el.getAttribute('data-live-var').split(';').forEach(function (pair) {
        var kv = pair.split(':');
        if (kv.length !== 2) return;
        var v = resolve(d, kv[1].trim());
        if (typeof v === 'number') el.style.setProperty(kv[0].trim(), String(v));
      });
    });
    var lists = DOC.querySelectorAll('[data-live-list]');
    Array.prototype.forEach.call(lists, function (box) { renderList(box, d, initial); });
  }

  var LISTS = {
    challengers: { rows: function (d) { return d.selection_wides; }, id: function (r) { return r.candidate + '|' + r.utc; } },
    screens: { rows: function (d) { return d.selection_screens; }, id: function (r) { return r.candidate + '|' + r.utc; } },
    jobs: { rows: function (d) { return dig(d, 'azure_jobs.jobs'); }, id: function (r) { return r.name; } },
    suites: { rows: function (d) { return dig(d, 'scoreboard.suites'); }, id: function (r) { return r.suite; } },
    runs: { rows: function (d) { return dig(d, 'scoreboard.runs'); }, id: function (r) { return r.label; } },
    'm2d-log': { rows: function (d) { return dig(d, 'm2d.log'); }, id: function (r) { return r.date + '|' + r.title; }, reverse: true },
    'm2d-nonzero': { rows: function (d) { return dig(d, 'm2d.compass_nonzero'); }, id: function (r) { return r.name; } }
  };

  function fillRow(row, item, quiet, instant) {
    Array.prototype.forEach.call(row.querySelectorAll('[data-field]'), function (el) {
      if (write(el, dig(item, el.getAttribute('data-field')), instant) && !quiet) mark(el, 'data-live-changed', CHANGED_MS);
    });
  }
  function renderList(box, d, initial) {
    var spec = LISTS[box.getAttribute('data-live-list')];
    var tpl = box.querySelector('template');
    if (!spec || !tpl) return;
    var rows = spec.rows(d);
    if (!Array.isArray(rows)) return;
    rows = spec.reverse ? rows.slice().reverse() : rows.slice();
    rows = rows.slice(0, Math.max(1, parseInt(box.getAttribute('data-live-limit') || '30', 10) || 30));
    if (!box.__rendered) {
      Array.prototype.slice.call(box.children).forEach(function (c) { if (c !== tpl) box.removeChild(c); });
    }
    var have = box.__rows || (box.__rows = Object.create(null));
    var want = Object.create(null);
    var seen = !!box.__rendered;
    var prev = null;
    rows.forEach(function (item) {
      var k = String(spec.id(item));
      want[k] = true;
      var row = have[k];
      if (!row) {
        row = tpl.content.children[0].cloneNode(true);
        row.setAttribute('data-live-key', k);
        have[k] = row;
        fillRow(row, item, true, true);
        if (seen && !initial) mark(row, 'data-live-new', NEW_MS);
      } else fillRow(row, item, initial, false);
      var at = prev ? prev.nextElementSibling : box.querySelector(':scope > :not(template)');
      if (row !== at) box.insertBefore(row, at);
      prev = row;
    });
    Object.keys(have).forEach(function (k) {
      if (!want[k]) { if (have[k].parentNode) have[k].parentNode.removeChild(have[k]); delete have[k]; }
    });
    box.__rendered = true;
    box.setAttribute('data-live-count', String(rows.length));
    if (rows.length) box.removeAttribute('data-live-empty'); else box.setAttribute('data-live-empty', '');
  }

  /* ------------------------------------------------------------ status and tickers */

  function stateNow() {
    if (DOC.hidden) return 'paused';
    if (!L.okAt) return L.fail ? 'error' : 'connecting';
    if (L.fail) return 'error';
    return Date.now() - L.okAt > INTERVAL * 2500 ? 'stale' : 'ok';
  }
  function paintTickers() {
    var st = stateNow();
    Array.prototype.forEach.call(DOC.querySelectorAll('[data-live-state]'), function (el) {
      if (el.getAttribute('data-live-state') !== st) el.setAttribute('data-live-state', st);
    });
    Array.prototype.forEach.call(DOC.querySelectorAll('[data-live-age]'), function (el) {
      var kind = el.getAttribute('data-live-age');
      var at = kind === 'feed' ? Date.parse(L.data && L.data.generated_utc) : L.okAt;
      var t = at && isFinite(at) ? ago(at) : (kind === 'feed' ? '' : (L.fail ? 'not yet' : 'connecting'));
      if (el.textContent !== t) el.textContent = t;
    });
    Array.prototype.forEach.call(DOC.querySelectorAll('[data-live-next]'), function (el) {
      var t = L.busy ? 'checking' : DOC.hidden ? 'paused' : L.nextAt ? Math.max(0, Math.round((L.nextAt - Date.now()) / 1000)) + ' s' : '';
      if (el.textContent !== t) el.textContent = t;
    });
    if (st !== L.state) {
      L.state = st;
      emit('live:status', status());
    }
  }
  function status() {
    return { state: L.state || stateNow(), okAt: L.okAt, checkedAt: L.checkedAt, nextAt: L.nextAt, fail: L.fail, sha: L.sha };
  }
  function emit(name, detail) {
    try { DOC.dispatchEvent(new CustomEvent(name, { detail: detail })); } catch (e) { /* old engine */ }
  }

  /* ------------------------------------------------------------ polling */

  function getJSON(url, ms) {
    var ctl = window.AbortController ? new AbortController() : null;
    var t = ctl ? setTimeout(function () { ctl.abort(); }, ms) : 0;
    return fetch(url, { cache: 'no-store', signal: ctl ? ctl.signal : undefined }).then(function (r) {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.json();
    }).then(function (j) { clearTimeout(t); return j; }, function (e) { clearTimeout(t); throw e; });
  }
  var SECTIONS = {
    scoreboard: function (d) { return [d.scoreboard, d.nominee]; },
    challengers: function (d) { return d.selection_wides; },
    screening: function (d) { return d.selection_screens; },
    training: function (d) { return d.azure_jobs; },
    m2d: function (d) { return d.m2d; },
    release: function (d) { return d.release; }
  };
  function accept(d, sha) {
    var initial = !L.data;
    var prev = L.data;
    L.sha = sha;
    if (!initial && L.content && L.content === d.content_sha256) { L.data = d; return; }
    L.data = d;
    L.content = d.content_sha256;
    var changed = [];
    Object.keys(SECTIONS).forEach(function (k) {
      var j = JSON.stringify(SECTIONS[k](d));
      if (L.sections[k] !== undefined && L.sections[k] !== j) changed.push(k);
      L.sections[k] = j;
    });
    bindAll(d, initial);
    emit('live:update', { data: d, prev: prev, sha: sha, changed: changed, initial: initial, at: Date.now() });
    L.subs.slice().forEach(function (fn) { try { fn({ data: d, prev: prev, sha: sha, changed: changed, initial: initial, at: Date.now() }); } catch (e) { if (window.console) console.error(e); } });
  }
  function check() {
    if (L.busy) return Promise.resolve();
    L.busy = true;
    clearTimeout(L.timer);
    paintTickers();
    return getJSON(HF + '/api/datasets/' + REPO + '/revision/main', 8000).then(function (rev) {
      if (!rev || !rev.sha) throw new Error('no revision');
      if (rev.sha === L.sha) return null;
      return getJSON(HF + '/datasets/' + REPO + '/resolve/' + rev.sha + '/live.json', 12000).then(function (d) { accept(d, rev.sha); });
    }).catch(function () {
      return getJSON(HF + '/datasets/' + REPO + '/resolve/main/live.json?t=' + Date.now(), 12000).then(function (d) { accept(d, L.sha || 'main'); });
    }).then(function () { L.fail = 0; L.okAt = Date.now(); }, function (e) { L.fail++; L.error = e; }).then(function () {
      L.busy = false;
      L.checkedAt = Date.now();
      schedule();
      paintTickers();
      emit('live:status', status());
    });
  }
  function schedule() {
    clearTimeout(L.timer);
    if (DOC.hidden) return;
    var wait = (L.fail ? Math.min(600, INTERVAL * Math.pow(2, Math.min(L.fail, 4))) : INTERVAL) * 1000;
    L.nextAt = Date.now() + wait;
    L.timer = setTimeout(check, wait);
  }

  function start(opts) {
    if (L.started) return;
    var c = navigator.connection;
    if (c && c.saveData && !(opts && opts.force)) return;
    L.started = true;
    check();
    L.tick = setInterval(function () { if (!DOC.hidden) paintTickers(); }, 1000);
    DOC.addEventListener('visibilitychange', function () {
      if (DOC.hidden) { clearTimeout(L.timer); paintTickers(); return; }
      if (L.nextAt && Date.now() >= L.nextAt && !L.busy) check();
      else if (!L.busy) { var left = Math.max(1000, L.nextAt - Date.now()); clearTimeout(L.timer); L.nextAt = Date.now() + left; L.timer = setTimeout(check, left); }
      paintTickers();
    });
  }

  window.LiveData = {
    version: 1,
    get data() { return L.data; },
    get sha() { return L.sha; },
    start: start,
    refresh: function () {
      if (!L.started) { start({ force: true }); return Promise.resolve(); }
      return check();
    },
    status: status,
    subscribe: function (fn) {
      L.subs.push(fn);
      start();
      if (L.data) fn({ data: L.data, prev: null, sha: L.sha, changed: [], initial: true, at: Date.now() });
      return function () { var i = L.subs.indexOf(fn); if (i >= 0) L.subs.splice(i, 1); };
    }
  };

  function auto() {
    if (!DOC.querySelector(HOOKS)) return;
    if (window.requestIdleCallback) requestIdleCallback(function () { start(); }, { timeout: 3000 });
    else setTimeout(start, 1200);
  }
  if (DOC.readyState === 'complete') auto(); else window.addEventListener('load', auto, { once: true });
})();
