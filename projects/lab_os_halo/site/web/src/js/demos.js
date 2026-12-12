/* Lab OS demos page: lazy 3D bench. All instruments, data and replays are simulated. No real hardware was used. */
(function () {
  'use strict';
  var LO = window.LO, host = LO && LO.$('[data-scene-view]');
  if (!host) return;
  var started = false;
  function load() {
    if (started) return;
    started = true;
    import('./bench3d.js')
      .then(function (m) { m.mount(host, { reduced: LO.RM }); })
      .catch(function () { host.setAttribute('data-failed', ''); });
  }
  if ('IntersectionObserver' in window) {
    var io = new IntersectionObserver(function (es) { if (es[0].isIntersecting) { io.disconnect(); load(); } }, { rootMargin: '240px 0px' });
    io.observe(host);
  } else load();
})();
