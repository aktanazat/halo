/* Lab OS shell script. All instruments, data and replays are simulated. No real hardware was used. */
/* Theme, menu, tabs, copy and contents tracking. */
(function () {
  'use strict';
  var d = document, root = d.documentElement;
  var mq = window.matchMedia ? matchMedia('(prefers-reduced-motion: reduce)') : null;
  var RM = root.classList.contains('rm') || !!(mq && mq.matches);
  function $(s, c) { return (c || d).querySelector(s); }
  function $$(s, c) { return Array.prototype.slice.call((c || d).querySelectorAll(s)); }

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
      setTheme(next, true);
      d.dispatchEvent(new CustomEvent('lo:theme'));
    });
  }

  /* ---------- compact navigation ---------- */
  var menuBtn = $('.menu-btn');
  var panel = $('#menu-panel');
  if (menuBtn && panel) {
    var behind = $$('.skip, main, .site-foot');
    var desktop = matchMedia('(min-width:1100px)');
    var entryLink = $('a[href]', panel);
    var desktopLink = $('.nav-links a[aria-current="page"]') || $('.brand');
    var open = false;

    function setMenu(next, restore) {
      open = next;
      d.body.classList.toggle('menu-open', open);
      menuBtn.setAttribute('aria-expanded', String(open));
      menuBtn.setAttribute('aria-label', open ? 'Close menu' : 'Open menu');
      panel.inert = !open;
      behind.forEach(function (el) { el.inert = open; });
      if (open) {
        panel.scrollTop = 0;
        if (entryLink && panel.offsetHeight) entryLink.focus({ preventScroll: true });
      } else if (restore) {
        (desktop.matches ? desktopLink : menuBtn).focus({ preventScroll: true });
      }
    }

    menuBtn.addEventListener('click', function () { setMenu(!open, true); });
    panel.addEventListener('click', function (e) {
      if (e.target.closest('a[href]') && !e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey) setMenu(false, true);
    });
    d.addEventListener('keydown', function (e) {
      if (!open) return;
      if (e.key === 'Escape') { e.preventDefault(); setMenu(false, true); return; }
      if (e.key !== 'Tab') return;
      var tabbable = $$('.nav a[href], .nav button, #menu-panel a[href]').filter(function (el) {
        return !el.disabled && el.tabIndex >= 0 && el.getClientRects().length;
      });
      if (!tabbable.length) return;
      var active = tabbable.indexOf(d.activeElement), end = tabbable.length - 1;
      if (active < 0 || (e.shiftKey ? active === 0 : active === end)) {
        e.preventDefault();
        tabbable[e.shiftKey ? end : 0].focus();
      }
    });
    desktop.addEventListener('change', function () {
      if (open && desktop.matches) {
        var active = d.activeElement;
        setMenu(false, active === menuBtn || panel.contains(active) || active === d.body);
      }
    });
  }

  /* A feed link may be inserted after boot. Leave off-site destinations out of the Space frame. */
  if (window.parent !== window) {
    function openFeedLinkOutsideFrame(e) {
      var link = e.target.closest && e.target.closest('a[href]:not([target])');
      if (!link || !/^https?:$/.test(link.protocol) || link.origin === location.origin) return;
      link.target = '_blank';
      link.relList.add('noopener', 'noreferrer');
    }
    d.addEventListener('click', openFeedLinkOutsideFrame, true);
    d.addEventListener('auxclick', openFeedLinkOutsideFrame, true);
  }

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
    var scroller = $(p[1]);
    if (ts.length) spy(ls, ts, scroller);
    if (box === scroller) return;
    function updateOverflow() {
      box.toggleAttribute('data-more', scroller.scrollLeft < scroller.scrollWidth - scroller.clientWidth - 1);
    }
    scroller.addEventListener('scroll', updateOverflow, { passive: true });
    var sizes = new ResizeObserver(updateOverflow);
    sizes.observe(scroller);
    Array.from(scroller.children).forEach(function (item) { sizes.observe(item); });
    updateOverflow();
  });

  window.LO = { RM: RM, $: $, $$: $$ };
})();
