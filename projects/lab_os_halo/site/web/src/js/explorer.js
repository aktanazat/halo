/* Lab OS results explorer. All instruments, data and replays are simulated. No real hardware was used. */
/* Reads the fixed judge-route figures from the inline JSON block and draws stock against nominee per suite and per run. */
(function () {
  'use strict';
  var box = document.querySelector('.exp');
  var raw = document.getElementById('exp-data');
  if (!box || !raw) return;
  var D = JSON.parse(raw.textContent);
  var LO = window.LO || {};
  var RM = !!LO.RM;
  var rows = [D.all].concat(D.suites);
  var state = { view: 'mean', sel: 'all', stock: true, prev: true };
  var chart = box.querySelector('.exp-chart');
  var detail = box.querySelector('.exp-detail');
  var note = box.querySelector('[data-note]');
  var segBtns = Array.prototype.slice.call(box.querySelectorAll('.seg button'));
  var chips = Array.prototype.slice.call(box.querySelectorAll('[data-toggle]'));

  function f6(v) { return v.toFixed(6); }
  function f3(v) { return v.toFixed(3); }
  function stockFor(r, view) {
    if (view === 'run1' && r.stockRun1 !== undefined) return r.stockRun1;
    if (view === 'run2' && r.stockRun2 !== undefined) return r.stockRun2;
    return r.stock;
  }
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;'); }

  /* chart rows */
  var html = '';
  rows.forEach(function (r, i) {
    html += '<button type="button" class="exp-row' + (r.id === 'all' ? ' all' : '') + '" data-id="' + r.id + '" aria-pressed="' + (r.id === state.sel) + '" style="--i:' + i + '">' +
      '<span class="nm">' + esc(r.name) + (r.full && r.full !== r.name ? '<small>' + esc(r.full) + '</small>' : '') + '</span>' +
      '<span class="tracks" aria-hidden="true">' +
      '<span class="track nom"><i></i><b class="rg"></b></span>' +
      '<span class="track s stock"><i></i></span>' +
      '<span class="track s prev"><i></i></span></span>' +
      '<span class="val tn"></span><span class="sr"></span></button>';
  });
  chart.innerHTML = html;
  var rowEls = {};
  Array.prototype.slice.call(chart.querySelectorAll('.exp-row')).forEach(function (b) {
    rowEls[b.getAttribute('data-id')] = b;
  });

  /* selected-suite panel */
  detail.innerHTML =
    '<h3>Selected</h3><div class="dn"></div>' +
    '<div><div class="big tn" data-big>0.000000</div><p class="exp-note" data-bigsub></p></div>' +
    '<dl class="dl"></dl>' +
    '<p class="exp-note">Gains and differences are calculated from the figures shown. Simulated, team-run, not official judge scores.</p>';
  var dn = detail.querySelector('.dn');
  var big = detail.querySelector('[data-big]');
  var bigsub = detail.querySelector('[data-bigsub]');
  var dl = detail.querySelector('.dl');
  var lastBig = null;

  function viewLabel() { return state.view === 'mean' ? 'Mean of 2 runs' : (state.view === 'run1' ? 'Run 1' : 'Run 2'); }

  function paint(animate) {
    var meanView = state.view === 'mean';
    box.setAttribute('data-view', state.view);
    box.setAttribute('data-show-stock', state.stock ? '1' : '0');
    box.setAttribute('data-show-prev', state.prev && meanView ? '1' : '0');
    rows.forEach(function (r) {
      var el = rowEls[r.id];
      var nom = r[state.view];
      var st = stockFor(r, state.view);
      el.setAttribute('aria-pressed', r.id === state.sel ? 'true' : 'false');
      el.querySelector('.track.nom i').style.setProperty('--v', nom);
      el.querySelector('.track.stock i').style.setProperty('--v', st);
      var pt = el.querySelector('.track.prev');
      pt.style.display = r.prev === undefined ? 'none' : '';
      if (r.prev !== undefined) pt.querySelector('i').style.setProperty('--v', r.prev);
      var rg = el.querySelector('.rg');
      rg.style.setProperty('--a', Math.min(r.run1, r.run2));
      rg.style.setProperty('--b', Math.max(r.run1, r.run2));
      el.querySelector('.val').textContent = f3(nom);
      var lab = ', nominee ' + f6(nom) + ', stock ' + f6(st);
      if (meanView && r.prev !== undefined) lab += ', previous nominee ' + f6(r.prev);
      el.querySelector('.sr').textContent = lab + '. ' + viewLabel() + '.';
    });
    var r = rows.filter(function (x) { return x.id === state.sel; })[0];
    var nom = r[state.view];
    var st = stockFor(r, state.view);
    dn.textContent = r.full;
    var gain = nom - st, signedGain = (gain >= 0 ? '+' : '') + f6(gain);
    bigsub.textContent = 'Nominee, ' + viewLabel().toLowerCase() + '. Gain over stock ' + signedGain + '.';
    if (animate && !RM && LO.count && lastBig !== null) { big.textContent = f6(lastBig); LO.count(big, nom, 6, 700); } else big.textContent = f6(nom);
    lastBig = nom;
    var stockLbl = (r.id === 'all') ? (meanView ? 'Stock, mean of 2 paired arms' : 'Stock, paired arm of ' + viewLabel().toLowerCase()) : 'Stock, mean of 2 runs';
    var spread = Math.abs(r.run1 - r.run2);
    var d2 = '<dt>' + stockLbl + '</dt><dd>' + f6(st) + '</dd>' +
      '<dt>Nominee, run 1</dt><dd>' + f6(r.run1) + '</dd>' +
      '<dt>Nominee, run 2</dt><dd>' + f6(r.run2) + '</dd>' +
      '<dt>Nominee, mean of 2</dt><dd>' + f6(r.mean) + '</dd>' +
      '<dt>Gain over stock, ' + viewLabel().toLowerCase() + '</dt><dd' + (gain >= 0 ? ' class="pos"' : '') + '>' + signedGain + '</dd>' +
      '<dt>Run 1 to run 2 spread</dt><dd>' + f6(spread) + '</dd>';
    if (r.prev !== undefined) {
      d2 += '<dt>Previous nominee, mean of 3</dt><dd>' + f6(r.prev) + '</dd>' +
        '<dt>Nominee mean minus previous</dt><dd>' + (r.mean - r.prev >= 0 ? '+' : '') + f6(r.mean - r.prev) + '</dd>';
    }
    dl.innerHTML = d2;
    if (note) {
      note.textContent = meanView
        ? 'Nominee and stock are means of 2 judge-route runs. The previous nominee is a mean of 3 runs of the same command; its equal-weight mean is shown on the All row only. Range marks on the nominee bar show the lower and higher run.'
        : 'Per-suite stock is shown as the mean of 2 runs; stock scores per suite and per run are not recorded separately. The equal-weight row uses the paired stock arm of the selected run. The previous nominee has only a 3-run mean, so it is hidden here.';
    }
    chips.forEach(function (c) {
      var k = c.getAttribute('data-toggle');
      var on = k === 'stock' ? state.stock : state.prev;
      c.setAttribute('aria-pressed', on ? 'true' : 'false');
      if (k === 'prev') { c.disabled = !meanView; c.setAttribute('title', meanView ? '' : 'The previous nominee has only a 3-run mean'); }
    });
    segBtns.forEach(function (b) { b.setAttribute('aria-checked', b.getAttribute('data-view') === state.view ? 'true' : 'false'); b.tabIndex = b.getAttribute('data-view') === state.view ? 0 : -1; });
  }


  segBtns.forEach(function (b, i) {
    b.addEventListener('click', function () { state.view = b.getAttribute('data-view'); paint(true); });
    b.addEventListener('keydown', function (e) {
      var k = i;
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') k = (i + 1) % segBtns.length;
      else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') k = (i + segBtns.length - 1) % segBtns.length;
      else return;
      e.preventDefault();
      state.view = segBtns[k].getAttribute('data-view');
      paint(true);
      segBtns[k].focus();
    });
  });
  chips.forEach(function (c) {
    c.addEventListener('click', function () {
      if (c.disabled) return;
      var k = c.getAttribute('data-toggle');
      state[k] = !state[k];
      paint(false);
    });
  });
  chart.addEventListener('click', function (e) {
    var b = e.target.closest ? e.target.closest('.exp-row') : null;
    if (!b) return;
    state.sel = b.getAttribute('data-id');
    paint(true);
  });
  chart.addEventListener('keydown', function (e) {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    var list = Array.prototype.slice.call(chart.querySelectorAll('.exp-row'));
    var i = list.indexOf(document.activeElement);
    if (i < 0) return;
    e.preventDefault();
    var n = list[(i + (e.key === 'ArrowDown' ? 1 : list.length - 1)) % list.length];
    n.focus();
  });

  paint(false);

  /* draw bars when the explorer scrolls into view */
  if (RM || !('IntersectionObserver' in window)) box.classList.add('live');
  else {
    var io = new IntersectionObserver(function (ents) {
      if (ents[0].isIntersecting) {
        io.disconnect();
        box.classList.add('live');
      }
    }, { threshold: 0.2 });
    io.observe(box);
  }
})();
