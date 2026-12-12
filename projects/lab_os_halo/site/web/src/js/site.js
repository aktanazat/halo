/* Lab OS shell script. All instruments, data and replays are simulated. No real hardware was used. */
/* Theme, menu, reveal, number tweens, tabs, copy and contents tracking. No libraries, no layout animation. */
(function () {
  'use strict';
  var d = document, root = d.documentElement;
  var mq = window.matchMedia ? matchMedia('(prefers-reduced-motion: reduce)') : null;
  var RM = root.classList.contains('rm') || !!(mq && mq.matches);
  function $(s, c) { return (c || d).querySelector(s); }
  function $$(s, c) { return Array.prototype.slice.call((c || d).querySelectorAll(s)); }
  function clamp(v, a, b) { return Math.min(b, Math.max(a, v)); }

  /* ---------- theme ---------- */
  var themeBtn = $('.theme-btn');
  function setTheme(t, persist) {
    root.setAttribute('data-theme', t);
    $$('meta[name="theme-color"]').forEach(function (m) { m.setAttribute('content', t === 'light' ? '#f2f0e9' : '#07080a'); });
    if (themeBtn) themeBtn.setAttribute('aria-label', t === 'light' ? 'Switch to dark theme' : 'Switch to light theme');
    if (persist) { try { localStorage.setItem('lo-theme', t); } catch (e) { /* storage unavailable */ } }
  }
  setTheme(root.getAttribute('data-theme') || 'dark', false);
  if (themeBtn) {
    themeBtn.addEventListener('click', function () {
      var next = root.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
      var swap = function () { setTheme(next, true); d.dispatchEvent(new CustomEvent('lo:theme')); };
      if (!RM && d.startViewTransition) d.startViewTransition(swap); else swap();
    });
  }
  if (window.matchMedia) {
    var sysq = matchMedia('(prefers-color-scheme: light)');
    var onSys = function (e) {
      var stored = null;
      try { stored = localStorage.getItem('lo-theme'); } catch (x) { /* none */ }
      if (stored !== 'light' && stored !== 'dark') { setTheme(e.matches ? 'light' : 'dark', false); d.dispatchEvent(new CustomEvent('lo:theme')); }
    };
    if (sysq.addEventListener) sysq.addEventListener('change', onSys);
  }

  /* ---------- compact navigation ---------- */
  var menuBtn = $('.menu-btn');
  var panel = $('#menu-panel');
  var behind = $$('main, .site-foot');
  function menu(open) {
    d.body.classList.toggle('menu-open', open);
    if (menuBtn) { menuBtn.setAttribute('aria-expanded', open ? 'true' : 'false'); menuBtn.setAttribute('aria-label', open ? 'Close menu' : 'Open menu'); }
    if (panel) panel.inert = !open;
    behind.forEach(function (el) { el.inert = open; });
  }
  if (menuBtn && panel) {
    menu(false);
    menuBtn.addEventListener('click', function () {
      var open = !d.body.classList.contains('menu-open');
      menu(open);
      if (open) { var a = $('a', panel); if (a) setTimeout(function () { a.focus({ preventScroll: true }); }, 60); }
    });
    panel.addEventListener('click', function (e) { if (e.target.closest('a')) menu(false); });
    d.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && d.body.classList.contains('menu-open')) { menu(false); menuBtn.focus(); }
    });
    window.addEventListener('resize', function () { if (d.body.classList.contains('menu-open') && !menuBtn.getClientRects().length) menu(false); });
  }

  /* ---------- number tweens ---------- */
  function fmt(v, dec, plus) { return (plus && v >= 0 ? '+' : '') + v.toFixed(dec); }
  function count(el, to, dec, dur) {
    if (!el) return;
    var plus = el.hasAttribute('data-plus');
    var from = parseFloat(el.textContent);
    if (!isFinite(from)) from = 0;
    if (RM || from === to) { el.textContent = fmt(to, dec, plus); return; }
    var t0 = performance.now(), D = dur || 1300;
    if (el.__raf) cancelAnimationFrame(el.__raf);
    function step(now) {
      var k = clamp((now - t0) / D, 0, 1);
      var e = k === 1 ? 1 : 1 - Math.pow(2, -10 * k);
      el.textContent = fmt(from + (to - from) * e, dec, plus);
      if (k < 1) el.__raf = requestAnimationFrame(step); else el.__raf = 0;
    }
    el.__raf = requestAnimationFrame(step);
  }
  function settle(el) {
    el.__counted = true;
    el.textContent = fmt(parseFloat(el.getAttribute('data-count')), parseInt(el.getAttribute('data-dec') || '0', 10), el.hasAttribute('data-plus'));
  }
  function runCounters(scope) {
    var list = $$('[data-count]', scope);
    if (scope.hasAttribute && scope.hasAttribute('data-count')) list.push(scope);
    list.forEach(function (el) {
      if (el.__counted) return;
      var to = parseFloat(el.getAttribute('data-count'));
      if (RM || to === 0) { settle(el); return; }
      el.__counted = true;
      el.textContent = fmt(0, parseInt(el.getAttribute('data-dec') || '0', 10), el.hasAttribute('data-plus'));
      count(el, to, parseInt(el.getAttribute('data-dec') || '0', 10), 1500);
    });
  }

  /* ---------- reveal ---------- */
  var io = null;
  function reveal(el) { el.classList.add('in'); runCounters(el); }
  function observe(el) {
    if (!el || el.__obs) return;
    el.__obs = true;
    if (io) io.observe(el); else reveal(el);
  }
  /* Children before parents, so a list reveals row by row and its container stays put. */
  var AUTO = ['.loop > li', '.steps > li', '.people > li', '.duo > div', '.links > a', '.spec > div', '.band .stat',
    '.hero-copy > *', '.res-copy > *', '.demo-heading > *', '.res-stage > *', '.band-note', '.finale > *', '.w-hero > *'];
  function tagAuto() {
    AUTO.forEach(function (sel) {
      var groups = new Map();
      $$(sel).forEach(function (el) {
        if (el.hasAttribute('data-r') || el.closest('.res-desk') || el.querySelector('[data-r]')) return;
        if (el.parentNode.closest && el.parentNode.closest('[data-r]')) return;
        el.setAttribute('data-r', '');
        var p = el.parentNode, n = groups.get(p) || 0;
        groups.set(p, n + 1);
        el.style.setProperty('--d', Math.min(n * 70, 420) + 'ms');
      });
    });
  }
  function startReveal() {
    tagAuto();
    var all = $$('[data-r]');
    if (RM || !('IntersectionObserver' in window)) {
      all.forEach(function (el) { el.classList.add('in'); });
      $$('[data-count]').forEach(settle);
      return;
    }
    /* The initial observer entries already contain geometry from layout. */
    var initial = true;
    io = new IntersectionObserver(function (ents) {
      var fold = innerHeight * 0.94;
      ents.forEach(function (en) {
        var el = en.target;
        var opening = initial && el.hasAttribute('data-r') && en.boundingClientRect.top < fold;
        if (!opening && !en.isIntersecting) return;
        if (opening) el.classList.add('fold');
        reveal(el);
        io.unobserve(el);
      });
      initial = false;
    }, { threshold: 0, rootMargin: '0px 0px -6% 0px' });
    all.forEach(observe);
    $$('[data-count]').forEach(function (n) { if (!n.closest('[data-r]')) observe(n); });
  }

  /* ---------- scroll progress ---------- */
  var line = $('.scroll-line');
  var ticking = false;
  function frame() {
    ticking = false;
    var y = scrollY, h = y > 0 ? root.scrollHeight - innerHeight : 0;
    if (line) line.style.setProperty('--sp', (h > 0 ? clamp(y / h, 0, 1) : 0).toFixed(4));
    root.classList.toggle('scrolled', y > 8);
  }
  function onScroll() { if (!ticking) { ticking = true; requestAnimationFrame(frame); } }
  window.addEventListener('scroll', onScroll, { passive: true });
  window.addEventListener('resize', onScroll);
  onScroll();

  /* ---------- copy ---------- */
  var announce = $('#lo-announce');
  function say(t) { if (announce) { announce.textContent = ''; setTimeout(function () { announce.textContent = t; }, 30); } }
  function copyText(txt) {
    if (navigator.clipboard && navigator.clipboard.writeText) return navigator.clipboard.writeText(txt);
    return new Promise(function (ok, no) {
      var ta = d.createElement('textarea');
      ta.value = txt; ta.setAttribute('readonly', ''); ta.style.cssText = 'position:fixed;left:-999px;top:0';
      d.body.appendChild(ta); ta.select();
      try { if (d.execCommand('copy')) ok(); else no(); } catch (e) { no(e); } finally { d.body.removeChild(ta); }
    });
  }
  d.addEventListener('click', function (e) {
    var b = e.target.closest ? e.target.closest('[data-copy]') : null;
    if (!b) return;
    var src = d.getElementById(b.getAttribute('data-copy'));
    if (!src) return;
    copyText((src.innerText || src.textContent).replace(/\s+$/, '')).then(function () {
      var label = b.getAttribute('data-label') || b.textContent;
      b.setAttribute('data-label', label);
      b.setAttribute('data-done', '');
      b.textContent = 'Copied';
      say('Copied to clipboard');
      setTimeout(function () { b.removeAttribute('data-done'); b.textContent = label; }, 1800);
    }, function () { say('Copy failed. Select the text and copy it.'); });
  });

  /* ---------- tabs ---------- */
  $$('[data-tabs]').forEach(function (box) {
    var tabs = $$('[role="tab"]', box);
    var panels = tabs.map(function (t) { return d.getElementById(t.getAttribute('aria-controls')); });
    function sel(i, focus) {
      tabs.forEach(function (t, k) {
        var on = k === i;
        t.setAttribute('aria-selected', on ? 'true' : 'false');
        t.tabIndex = on ? 0 : -1;
        if (panels[k]) panels[k].hidden = !on;
      });
      if (focus) tabs[i].focus();
    }
    tabs.forEach(function (t, i) {
      t.addEventListener('click', function () { sel(i, false); });
      t.addEventListener('keydown', function (e) {
        var n = tabs.length, k = i;
        if (e.key === 'ArrowRight') k = (i + 1) % n;
        else if (e.key === 'ArrowLeft') k = (i + n - 1) % n;
        else if (e.key === 'Home') k = 0;
        else if (e.key === 'End') k = n - 1;
        else return;
        e.preventDefault(); sel(k, true);
      });
    });
    sel(0, false);
  });

  /* ---------- contents tracking (writeup contents, live section bar) ---------- */
  function spy(links, targets, scroller) {
    if (!links.length || !('IntersectionObserver' in window)) return;
    var cur = null;
    function set(id) {
      if (id === cur) return;
      cur = id;
      var onLink = null;
      links.forEach(function (a) {
        var on = a.getAttribute('href') === '#' + id;
        a.classList.toggle('on', on);
        if (on) { a.setAttribute('aria-current', 'location'); onLink = a; } else a.removeAttribute('aria-current');
      });
      if (!onLink || !scroller) return;
      var r = onLink.getBoundingClientRect(), sr = scroller.getBoundingClientRect();
      if (scroller.scrollHeight > scroller.clientHeight && (r.top < sr.top || r.bottom > sr.bottom)) scroller.scrollTop += r.top - sr.top - sr.height / 3;
      if (scroller.scrollWidth > scroller.clientWidth && (r.left < sr.left || r.right > sr.right)) scroller.scrollLeft += r.left - sr.left - sr.width / 3;
    }
    var sio = new IntersectionObserver(function () {
      var best = null;
      targets.forEach(function (t) { if (t.getBoundingClientRect().top < innerHeight * 0.32) best = t.id; });
      set(best || targets[0].id);
    }, { rootMargin: '-12% 0px -66% 0px', threshold: 0 });
    targets.forEach(function (t) { sio.observe(t); });
  }
  [['.toc', '.toc'], ['.lv-nav', '.lv-nav ul']].forEach(function (p) {
    var box = $(p[0]);
    if (!box) return;
    var ls = $$('a[href^="#"]', box);
    var ts = ls.map(function (a) { return d.getElementById(a.getAttribute('href').slice(1)); }).filter(Boolean);
    if (ts.length) spy(ls, ts, $(p[1]));
  });

  /* ---------- boot ---------- */
  function boot() { startReveal(); d.dispatchEvent(new CustomEvent('lo:ready')); }
  if (d.readyState === 'loading') d.addEventListener('DOMContentLoaded', boot); else boot();

  window.LO = { RM: RM, count: count, observe: observe, fmt: fmt, $: $, $$: $$, clamp: clamp };
})();
