/* Lab OS shell script. All instruments, data and replays are simulated. No real hardware was used. */
/* Shared boot, navigation, reveal and copy controls. */
(function () {
  'use strict';
  var d = document, root = d.documentElement;
  var motion = matchMedia('(prefers-reduced-motion: reduce)');
  root.classList.replace('no-js', 'js');
  function $(s, c) { return (c || d).querySelector(s); }
  function $$(s, c) { return Array.prototype.slice.call((c || d).querySelectorAll(s)); }

  var nav = $('.nav');
  if (nav) {
    function syncScroll() { nav.toggleAttribute('data-scrolled', window.scrollY > 40); }
    window.addEventListener('scroll', syncScroll, { passive: true });
    window.addEventListener('pageshow', syncScroll);
    syncScroll();

    var menu = $('.menu-btn', nav);
    var panel = $('#menu-panel', nav);
    if (menu && panel) {
      var mobile = matchMedia('(max-width: 820px)');
      var open = false;

      function setMenu(next) {
        open = next;
        nav.toggleAttribute('data-menu-open', next);
        menu.setAttribute('aria-expanded', String(next));
        if (next) panel.scrollTop = 0;
      }

      menu.addEventListener('click', function () { setMenu(!open); });
      nav.addEventListener('keydown', function (event) {
        if (!open || event.key !== 'Escape') return;
        event.preventDefault();
        setMenu(false);
        menu.focus({ preventScroll: true });
      });
      nav.addEventListener('focusout', function (event) {
        if (open && event.relatedTarget && !nav.contains(event.relatedTarget)) setMenu(false);
      });
      d.addEventListener('pointerdown', function (event) {
        if (open && !nav.contains(event.target)) setMenu(false);
      });
      mobile.addEventListener('change', function () {
        if (!mobile.matches) {
          var active = d.activeElement;
          if (active === menu || (open && active === d.body)) {
            ($('a[aria-current="page"]', panel) || $('a', panel)).focus({ preventScroll: true });
          }
        } else if (panel.contains(d.activeElement)) {
          menu.focus({ preventScroll: true });
        }
        setMenu(false);
      });
      nav.setAttribute('data-menu-ready', '');
    }
  }

  if (!motion.matches && 'IntersectionObserver' in window) {
    var pending = $$('main > .section, .reveal').filter(function (item) {
      return item.getBoundingClientRect().top >= window.innerHeight;
    });
    if (pending.length) {
      function reveal(item) {
        observer.unobserve(item);
        item.setAttribute('data-reveal', 'shown');
        item.removeEventListener('focusin', revealOnFocus);
      }
      function revealOnFocus(event) { reveal(event.currentTarget); }
      var observer = new IntersectionObserver(function (entries) {
        entries.forEach(function (entry) { if (entry.isIntersecting) reveal(entry.target); });
      });
      pending.forEach(function (item) {
        item.setAttribute('data-reveal', 'pending');
        item.addEventListener('focusin', revealOnFocus);
        observer.observe(item);
      });
      motion.addEventListener('change', function (event) {
        if (event.matches) pending.forEach(reveal);
      });
    }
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

  window.LO = { get RM() { return motion.matches; }, $: $, $$: $$ };
})();
