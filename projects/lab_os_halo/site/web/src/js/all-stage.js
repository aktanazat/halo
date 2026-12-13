/* Lab OS stage layer: nav thumb, section counter, trace field, demo host.
   All instruments, data and replays are simulated. No real hardware was used. */
(function () {
  'use strict';
  var LO = window.LO, d = document, root = d.documentElement;
  if (!LO) return;
  var $ = LO.$, $$ = LO.$$, RM = LO.RM;

  /* ---------- glass nav: sliding thumb under the hovered or current page link ---------- */
  var nav = $('.nav'), ul = $('.nav-links ul');
  if (nav && ul) {
    var links = $$('a', ul), cur = $('a[aria-current="page"]', ul);
    var place = function (a) {
      if (!a || !a.offsetWidth) { ul.style.setProperty('--tw', '0px'); links.forEach(function (l) { l.classList.remove('on'); }); return; }
      ul.style.setProperty('--tx', a.offsetLeft + 'px');
      ul.style.setProperty('--tw', a.offsetWidth + 'px');
      links.forEach(function (l) { l.classList.toggle('on', l === a); });
    };
    var settle = function () {
      nav.classList.add('nt');
      place(cur);
      nav.classList.add('has-thumb');
      requestAnimationFrame(function () { requestAnimationFrame(function () { nav.classList.remove('nt'); }); });
    };
    links.forEach(function (a) {
      a.addEventListener('mouseenter', function () { place(a); });
      a.addEventListener('focus', function () { place(a); });
    });
    ul.addEventListener('mouseleave', function () { place(cur); });
    ul.addEventListener('focusout', function () { place(cur); });
    settle();
    if (d.fonts && d.fonts.ready) d.fonts.ready.then(settle);
    window.addEventListener('resize', settle);
  }

  /* ---------- section counter ---------- */
  var secs = $$('.res').filter(function (s) { return $('.res-index', s) && $('h2', s); });
  if (secs.length && 'IntersectionObserver' in window) {
    var ind = d.createElement('div');
    ind.className = 'sec-ind pill';
    ind.setAttribute('aria-hidden', 'true');
    ind.innerHTML = '<b></b><span></span>';
    d.body.appendChild(ind);
    var vis = new Set(), show = function () {
      var best = null;
      secs.forEach(function (s) { if (vis.has(s)) best = s; });
      if (!best) { ind.classList.remove('on'); return; }
      ind.childNodes[0].textContent = $('.res-index', best).textContent.trim();
      ind.childNodes[1].textContent = $('h2', best).textContent.trim();
      ind.classList.add('on');
    };
    var so = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) vis.add(e.target); else vis.delete(e.target); });
      show();
    }, { rootMargin: '-46% 0px -50% 0px' });
    secs.forEach(function (s) { so.observe(s); });
  }

  /* ---------- trace field on the overview ---------- */
  function rgb(h) {
    h = h.trim().replace('#', '');
    if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
    return [parseInt(h.slice(0, 2), 16) || 0, parseInt(h.slice(2, 4), 16) || 0, parseInt(h.slice(4, 6), 16) || 0];
  }
  function field(hero) {
    var host = d.createElement('div');
    host.className = 'field';
    host.setAttribute('aria-hidden', 'true');
    hero.insertBefore(host, hero.childNodes[0]);
    if (!hero.classList.contains('stage')) return;
    var cv = d.createElement('canvas'), ctx = cv.getContext('2d');
    if (!ctx) return;
    host.appendChild(cv);
    var N = 9, W = 0, H = 0, K = 0.5, ink, sig, run = false, raf = 0, last = 0, t0 = performance.now();
    var tr = [], i;
    for (i = 0; i < N; i++) tr.push({ b: (i + 0.5) / N, a: 0.035 + 0.05 * ((i * 7) % 5) / 4, f1: 0.004 + 0.0018 * ((i * 3) % 4), f2: 0.011 + 0.002 * ((i * 5) % 3), s1: 0.25 + 0.07 * i, s2: 0.18 + 0.05 * ((i * 2) % 5), p: i * 1.9 });
    var mid = Math.floor(N / 2);
    function colors() {
      var cs = getComputedStyle(root);
      ink = rgb(cs.getPropertyValue('--ink'));
      sig = rgb(cs.getPropertyValue('--sig'));
    }
    function draw(t) {
      ctx.clearRect(0, 0, W, H);
      ctx.lineJoin = 'round';
      var y0 = 0.22, span = 0.6, cx = ((t * 34 * K) % (W + 160 * K)) - 80 * K, my = 0;
      tr.forEach(function (o, k) {
        var base = H * (y0 + span * o.b), amp = H * o.a;
        ctx.beginPath();
        for (var x = 0; x <= W; x += 3) {
          var y = base + amp * (0.6 * Math.sin(x / K * o.f1 + t * o.s1 + o.p) + 0.4 * Math.sin(x / K * o.f2 - t * o.s2 + o.p * 2)) + 1.1 * K * Math.sin(x * 1.3 + k * 9);
          if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          if (k === mid && Math.abs(x - cx) < 2) my = y;
        }
        var c = k === mid ? sig : ink;
        ctx.strokeStyle = 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + (k === mid ? 0.75 : 0.1 + 0.05 * (k % 3)) + ')';
        ctx.lineWidth = (k === mid ? 1.7 : 1.1) * K * 1.6;
        ctx.stroke();
      });
      ctx.fillStyle = 'rgba(' + ink[0] + ',' + ink[1] + ',' + ink[2] + ',.16)';
      ctx.fillRect(cx, 0, Math.max(1, K * 1.5), H);
      ctx.fillStyle = 'rgb(' + sig[0] + ',' + sig[1] + ',' + sig[2] + ')';
      ctx.beginPath();
      ctx.arc(cx, my, 3.4 * K * 1.6, 0, 6.2832);
      ctx.fill();
    }
    function size() {
      var w = host.clientWidth, h = host.clientHeight;
      if (!w || !h) return;
      K = w > 800 ? 0.5 : 0.75;
      W = cv.width = Math.round(w * K);
      H = cv.height = Math.round(h * K);
      draw(RM ? 3 : (performance.now() - t0) / 1000);
    }
    function tick(now) {
      raf = 0;
      if (!run) return;
      if (now - last >= 40) { last = now; draw((now - t0) / 1000); }
      raf = requestAnimationFrame(tick);
    }
    function go(v) {
      run = v && !d.hidden;
      if (run && !raf) raf = requestAnimationFrame(tick);
    }
    colors();
    size();
    if ('ResizeObserver' in window) new ResizeObserver(size).observe(host); else window.addEventListener('resize', size);
    d.addEventListener('lo:theme', function () { colors(); draw(RM ? 3 : (performance.now() - t0) / 1000); });
    if (!RM && 'IntersectionObserver' in window) {
      var seen = false;
      new IntersectionObserver(function (es) { seen = es[0].isIntersecting; go(seen); }).observe(host);
      d.addEventListener('visibilitychange', function () { go(seen); });
    }
  }
  $$('.hero').forEach(field);

  /* ---------- demo host: lazy-load data-demo mounts ---------- */
  var initialDemo = d.body.dataset.page === 'demos'
    ? d.getElementById(location.hash.slice(1)) : null;
  if (initialDemo && !initialDemo.matches('.demo-section')) initialDemo = null;
  if (initialDemo) {
    var releaseDemoJump = function () { initialDemo = null; };
    ['wheel', 'touchstart', 'pointerdown', 'keydown', 'hashchange'].forEach(function (event) {
      window.addEventListener(event, releaseDemoJump, { once: true, passive: true });
    });
  }
  $$('[data-demo]').forEach(function (el) {
    var name = el.getAttribute('data-demo'), fallback = $('.demo-fallback', el), started = false;
    fallback.textContent = 'Loading demo…';
    function load() {
      if (started) return;
      started = true;
      var base = new URL('./demos/', d.baseURI);
      fetch(new URL(name + '.json', base)).then(function (r) {
        if (!r.ok) throw new Error(r.status);
        return r.json();
      }).then(async function (data) {
        var file = data.module || name + '.js';
        if (!/^[a-z0-9_-]+\.js$/.test(file)) throw new Error('Invalid demo module');
        var mod = await import(/* @vite-ignore */ new URL(file, base).href);
        el.textContent = '';
        mod.mount(el, data);
        el.setAttribute('data-mounted', '');
        if (initialDemo && (initialDemo.contains(el) ||
            (el.compareDocumentPosition(initialDemo) & Node.DOCUMENT_POSITION_FOLLOWING))) {
          initialDemo.scrollIntoView({ block: 'start', behavior: 'instant' });
        }
      }).catch(function () {
        fallback.textContent = 'The demo could not load. Refresh the page to try again. All instruments, data and replays are simulated. No real hardware was used.';
        el.replaceChildren(fallback);
        el.setAttribute('data-failed', '');
      });
    }
    if ('IntersectionObserver' in window) {
      var io = new IntersectionObserver(function (es) { if (es[0].isIntersecting) { io.disconnect(); load(); } }, { rootMargin: '320px 0px' });
      io.observe(el);
    } else load();
  });
})();
