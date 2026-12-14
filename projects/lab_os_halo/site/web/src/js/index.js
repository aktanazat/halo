/* Home recorded PPMS replay. All instruments, data and replays are simulated. No real hardware was used. */
(function () {
  'use strict';

  var root = document.querySelector('[data-ppms-replay]');
  if (!root) return;

  var $ = function (selector) { return root.querySelector(selector); };
  var slider = $('[data-call-slider]');
  var previous = $('[data-previous]');
  var next = $('[data-next]');
  var play = $('[data-play]');
  var callLabel = $('[data-call-label]');
  var callSummary = $('[data-call-summary]');
  var sampleOutput = $('[data-current-sample]');
  var setpointOutput = $('[data-current-setpoint]');
  var settledOutput = $('[data-current-settled]');
  var status = $('[data-replay-status]');
  var callCount = $('[data-call-count]');
  var heroChart = document.getElementById('home-ppms-chart');
  var replayChart = document.getElementById('home-replay-chart');
  var chartFrame = replayChart.parentElement;
  var traceHint = $('#home-trace-hint');
  var grid = heroChart.querySelector('[data-chart-grid]');
  var setpointPath = heroChart.querySelector('[data-setpoint]');
  var sampleGroup = heroChart.querySelector('[data-samples]');
  var cursor = heroChart.querySelector('[data-cursor]');
  var steps = [];
  var samples = [];
  var setpoints = [];
  var currentCall = 1;
  var timer = 0;
  var ready = false;
  var motion = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : { matches: false };
  var bounds = { left: 82, right: 976, top: 22, bottom: 280, min: 0, max: 1 };

  function number(value) {
    return typeof value === 'number' && Number.isFinite(value) ? value : null;
  }

  function formatKelvin(value) {
    var text = String(value);
    return (text.indexOf('.') === -1 ? text + '.0' : text) + ' K';
  }

  function makeSamples(rows) {
    return rows.reduce(function (points, row, index) {
      var sample = row && row.panel ? number(row.panel.T_sample) : null;
      if (sample !== null) points.push({ index: index, value: sample });
      return points;
    }, []);
  }

  function makeSetpoints(rows) {
    var events = [];
    var previousValue = null;
    rows.forEach(function (row, index) {
      var requested = row && row.args ? number(row.args.temperature_K) : null;
      var telemetry = row && row.panel ? number(row.panel.T_setpoint_K) : null;
      var value = null;
      if (row && row.tool === 'set_temperature' && row.ok === true && requested !== null) value = requested;
      else if (row && row.tool === 'read_telemetry' && telemetry !== null) value = telemetry;
      if (value !== null && value !== previousValue) {
        events.push({ index: index, value: value });
        previousValue = value;
      }
    });
    return events;
  }

  function svgElement(name, attributes, text) {
    var element = document.createElementNS('http://www.w3.org/2000/svg', name);
    Object.keys(attributes || {}).forEach(function (key) { element.setAttribute(key, attributes[key]); });
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function chartX(index) {
    var span = Math.max(steps.length - 1, 1);
    return bounds.left + index / span * (bounds.right - bounds.left);
  }

  function chartY(value) {
    return bounds.bottom - (value - bounds.min) / (bounds.max - bounds.min) * (bounds.bottom - bounds.top);
  }

  function drawGrid() {
    grid.replaceChildren();
    var tickCount = 5;
    for (var i = 0; i < tickCount; i += 1) {
      var fraction = i / (tickCount - 1);
      var value = bounds.max - fraction * (bounds.max - bounds.min);
      var y = bounds.top + fraction * (bounds.bottom - bounds.top);
      grid.appendChild(svgElement('line', { x1: bounds.left, x2: bounds.right, y1: y, y2: y, class: i === tickCount - 1 ? 'home-chart-axis' : '' }));
      grid.appendChild(svgElement('text', { x: bounds.left - 12, y: y, 'dominant-baseline': 'middle', 'text-anchor': 'end', class: i % 2 ? 'home-chart-minor-tick' : '' }, value.toFixed(1)));
    }
    var tickIndexes = [0, Math.round((steps.length - 1) / 4), Math.round((steps.length - 1) / 2), Math.round((steps.length - 1) * 3 / 4), steps.length - 1];
    tickIndexes.forEach(function (index, tick) {
      var x = chartX(index);
      grid.appendChild(svgElement('line', { x1: x, x2: x, y1: bounds.top, y2: bounds.bottom }));
      grid.appendChild(svgElement('text', { x: x, y: bounds.bottom + 19, 'text-anchor': tick === 0 ? 'start' : 'middle', class: 'home-chart-x-tick' + (tick % 2 ? ' home-chart-minor-tick' : '') }, String(index + 1)));
    });
    var temperatureTitle = svgElement('g', { class: 'home-chart-y-title' });
    temperatureTitle.appendChild(svgElement('text', { x: 17, y: 151, transform: 'rotate(-90 17 151)', 'text-anchor': 'middle', class: 'home-chart-title' }, 'Temperature (K)'));
    grid.appendChild(temperatureTitle);
    grid.appendChild(svgElement('text', { x: (bounds.left + bounds.right) / 2, y: 328, 'text-anchor': 'middle', class: 'home-chart-title home-chart-x-title' }, 'Recorded call'));
  }

  function drawChart() {
    var values = samples.map(function (point) { return point.value; }).concat(setpoints.map(function (point) { return point.value; }));
    var low = values.length ? Math.min.apply(Math, values) : 0;
    var high = values.length ? Math.max.apply(Math, values) : 1;
    var padding = Math.max((high - low) * 0.12, 0.5);
    bounds.min = low - padding;
    bounds.max = high + padding;
    drawGrid();

    var path = '';
    setpoints.forEach(function (point, index) {
      var x = chartX(point.index);
      var y = chartY(point.value);
      if (index === 0) path = 'M' + x + ' ' + y;
      else {
        var priorY = chartY(setpoints[index - 1].value);
        path += ' L' + x + ' ' + priorY + ' L' + x + ' ' + y;
      }
    });
    if (setpoints.length) path += ' L' + bounds.right + ' ' + chartY(setpoints[setpoints.length - 1].value);
    setpointPath.setAttribute('d', path);

    sampleGroup.replaceChildren();
    samples.forEach(function (point) {
      sampleGroup.appendChild(svgElement('circle', { cx: chartX(point.index), cy: chartY(point.value), r: 4 }));
    });
    cursor.setAttribute('y1', bounds.top);
    cursor.setAttribute('y2', bounds.bottom);
  }

  function updateCursor() {
    var x = chartX(currentCall - 1);
    cursor.setAttribute('x1', x);
    cursor.setAttribute('x2', x);
    keepCursorInView(x);
  }

  function keepCursorInView(x) {
    var width = chartFrame.clientWidth;
    if (!width || chartFrame.scrollWidth <= width) return;
    var position = x * replayChart.clientWidth / replayChart.viewBox.baseVal.width;
    var left = chartFrame.scrollLeft;
    if (position < left + 12 || position > left + width - 12) {
      chartFrame.scrollLeft = position - width / 2;
    }
  }

  function updateControls() {
    previous.disabled = !ready || currentCall <= 1;
    next.disabled = !ready || currentCall >= steps.length;
    slider.disabled = !ready;
    play.disabled = !ready || motion.matches;
    play.textContent = timer ? 'Pause' : 'Play';
    document.getElementById('home-motion-note').hidden = !motion.matches;
    play.setAttribute('aria-label', timer ? 'Pause the recorded replay' : 'Play the recorded replay');
  }

  function setCall(call) {
    if (!steps.length) return;
    currentCall = Math.max(1, Math.min(steps.length, call));
    var row = steps[currentCall - 1] || {};
    var panel = row.panel && typeof row.panel === 'object' ? row.panel : null;
    var sample = panel ? number(panel.T_sample) : null;
    var telemetrySetpoint = panel ? number(panel.T_setpoint_K) : null;
    var requestedSetpoint = row.args ? number(row.args.temperature_K) : null;
    var setpoint = row.tool === 'set_temperature' && row.ok === true && requestedSetpoint !== null ? requestedSetpoint : telemetrySetpoint;
    var tool = typeof row.tool === 'string' && row.tool ? row.tool : 'recorded action';

    callLabel.textContent = 'Call ' + currentCall + ' / ' + tool;
    sampleOutput.textContent = sample === null ? 'Not reported on this call' : formatKelvin(sample);
    setpointOutput.textContent = setpoint === null ? 'Not reported on this call' : formatKelvin(setpoint);
    settledOutput.textContent = panel && typeof panel.settled === 'boolean' ? String(panel.settled) : 'Not reported on this call';

    if (row.tool === 'read_telemetry' && panel && typeof panel.settled === 'boolean') {
      callSummary.textContent = panel.settled ? 'Sample settled.' : 'Sample not settled.';
    } else if (row.tool === 'set_temperature') {
      callSummary.textContent = row.ok === true ? 'The simulator accepted the temperature request. Sample readback is not reported on this call.' : 'The simulator did not accept the temperature request. Sample readback is not reported on this call.';
    } else if (typeof row.message === 'string' && row.message) {
      callSummary.textContent = row.message;
    } else if (row.ok === false) {
      callSummary.textContent = 'The recorded action was unsuccessful. Sample readback is not reported on this call.';
    } else {
      callSummary.textContent = 'No sample readback was recorded on this call.';
    }

    slider.value = String(currentCall);
    callCount.textContent = currentCall + ' / ' + steps.length;
    updateCursor();
    updateControls();
  }

  function stopPlayback() {
    window.clearInterval(timer);
    timer = 0;
    updateControls();
  }

  function startPlayback() {
    if (!ready || motion.matches || timer) return;
    if (currentCall >= steps.length) setCall(1);
    timer = window.setInterval(function () {
      if (currentCall >= steps.length) {
        stopPlayback();
        status.textContent = 'Recorded replay complete.';
        return;
      }
      setCall(currentCall + 1);
    }, 1800);
    status.textContent = 'Playing the recorded PPMS sequence.';
    updateControls();
  }

  function initialize(rows) {
    steps = rows;
    samples = makeSamples(rows);
    setpoints = makeSetpoints(rows);
    currentCall = Math.min(26, steps.length);
    drawChart();
    setpointPath.parentElement.classList.add('is-drawn');
    ready = true;
    slider.min = '1';
    slider.max = String(steps.length);
    setCall(currentCall);
    status.textContent = 'Replay ready.';
  }

  previous.addEventListener('click', function () { stopPlayback(); setCall(currentCall - 1); });
  next.addEventListener('click', function () { stopPlayback(); setCall(currentCall + 1); });
  slider.addEventListener('input', function () { stopPlayback(); setCall(Number(slider.value)); });
  play.addEventListener('click', function () {
    if (timer) {
      stopPlayback();
      status.textContent = 'Replay paused.';
    } else startPlayback();
  });
  if (motion.addEventListener) motion.addEventListener('change', function () { if (motion.matches) stopPlayback(); else updateControls(); });
  else if (motion.addListener) motion.addListener(function () { if (motion.matches) stopPlayback(); else updateControls(); });

  new ResizeObserver(function () {
    var scrollable = chartFrame.scrollWidth > chartFrame.clientWidth;
    chartFrame.tabIndex = scrollable ? 0 : -1;
    traceHint.hidden = !scrollable;
    if (scrollable) chartFrame.setAttribute('aria-describedby', traceHint.id);
    else chartFrame.removeAttribute('aria-describedby');
    if (ready) keepCursorInView(chartX(currentCall - 1));
  }).observe(chartFrame);

  fetch('./demos/ppms.json', { credentials: 'same-origin' })
    .then(function (response) {
      if (!response.ok) throw new Error('HTTP ' + response.status);
      return response.json();
    })
    .then(function (payload) {
      var rows = payload && payload.arms && payload.arms.tuned && payload.arms.tuned.steps;
      if (!Array.isArray(rows) || !rows.length) throw new Error('Recorded tuned steps are unavailable.');
      initialize(rows);
    })
    .catch(function () {
      status.textContent = 'The recorded PPMS replay could not be loaded. Open the complete replay on the demos page.';
      updateControls();
    });
  updateControls();
})();
