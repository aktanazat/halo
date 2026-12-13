/* Lab OS home: control-loop schematic player. All instruments, data and replays are simulated. No real hardware was used. */
(function () {
  'use strict';
  var LO = window.LO, fig = LO && LO.$('.cl');
  if (!fig) return;
  var $ = LO.$, $$ = LO.$$, steps = ['read', 'check', 'act', 'verify'];
  var tabs = $$('[role="tab"]', fig), scene = $('.cl-scene', fig), cap = $('.cl-cap', fig), play = $('.cl-play', fig);
  var text = $$('.loop li span').map(function (s) { return s.textContent; });
  var i = 0, auto = false, vis = false, timer = 0;
  function set(n) {
    i = n;
    fig.setAttribute('data-step', steps[n]);
    tabs.forEach(function (t, k) { t.setAttribute('aria-selected', k === n ? 'true' : 'false'); t.tabIndex = k === n ? 0 : -1; });
    scene.setAttribute('aria-labelledby', tabs[n].id);
    cap.textContent = text[n] || '';
  }
  function stop() { clearInterval(timer); timer = 0; }
  function run() {
    stop();
    if (auto && vis) timer = setInterval(function () { set((i + 1) % steps.length); }, 3000);
    play.textContent = auto ? 'Pause' : 'Play';
    play.setAttribute('aria-label', auto ? 'Pause the control loop' : 'Play the control loop');
  }
  tabs.forEach(function (t, k) {
    t.addEventListener('click', function () { auto = false; set(k); run(); });
    t.addEventListener('keydown', function (e) {
      var to = e.key === 'ArrowRight' ? (k + 1) % 4 : e.key === 'ArrowLeft' ? (k + 3) % 4 : e.key === 'Home' ? 0 : e.key === 'End' ? 3 : -1;
      if (to < 0) return;
      e.preventDefault();
      auto = false;
      set(to);
      run();
      tabs[to].focus();
    });
  });
  play.addEventListener('click', function () { auto = !auto; run(); });
  set(0);
  run();
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (es) { vis = es[0].isIntersecting; run(); }).observe(fig);
  } else vis = true;
})();
