// All instruments, data and replays are simulated. No real hardware was used.
import { limits } from './ppms-core.js';

function domain(values, step) {
  const min = Math.min(...values);
  const max = Math.max(...values);
  const lo = Math.floor(min / step) * step;
  const hi = Math.ceil(max / step) * step;
  return [lo < min ? lo : lo - step, hi > max ? hi : hi + step];
}

export function plot(canvas, kind) {
  const ctx = canvas.getContext('2d');
  const traces = document.createElement('canvas');
  const base = document.createElement('canvas');
  const ink = traces.getContext('2d');
  const grid = base.getContext('2d');
  const style = getComputedStyle(canvas);
  const token = name => style.getPropertyValue(name).trim();
  const tuned = token('--tuned');
  const stock = token('--stock');
  const lineColor = token('--line');
  const muted = token('--muted');
  const bg = token('--bg');
  const labelFont = `600 ${token('--t-label')} ${token('--font-sans')}`;
  let x, y, a, b, top, bottom, width, height, dpr;
  let overlay = [];
  let path;

  function compose(run, replay) {
    if (!ctx || !ink || !grid) return;
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    if (!width || !height) return;
    dpr = Math.min(2, devicePixelRatio || 1);
    for (const node of [canvas, traces, base]) {
      node.width = Math.round(width * dpr);
      node.height = Math.round(height * dpr);
    }
    for (const layer of [ctx, ink, grid]) layer.setTransform(dpr, 0, 0, dpr, 0, 0);
    a = 44;
    b = width - 20;
    top = 12;
    bottom = height - 24;
    if (b <= a || bottom <= top) return;
    path = run.points;
    overlay = replay;
    const temp = kind === 'sample';
    const keys = temp ? ['sample', 'chamber', 'target'] : ['field'];
    const values = path.flatMap(p => keys.map(key => p[key]));
    for (const p of replay) values.push(p[kind]);
    const [low, high] = domain(values, temp ? 2 : (Math.max(...values) - Math.min(...values) > 5 ? 2 : 1));
    const end = Math.max(1, run.horizon ?? run.time, replay.at(-1)?.time ?? 0);
    const tick = end < 60 ? 10 : end < 240 ? 60 : end < 600 ? 120 : 300;
    const tMax = Math.ceil(end / tick) * tick;
    x = t => a + (b - a) * t / tMax;
    y = v => bottom - (bottom - top) * (v - low) / (high - low);
    grid.font = labelFont;
    grid.lineWidth = 1;
    grid.strokeStyle = lineColor;
    grid.fillStyle = muted;
    grid.textAlign = 'right';
    grid.textBaseline = 'middle';
    const dy = (high - low) / 4;
    for (let i = 0; i <= 4; i++) {
      const value = low + i * dy;
      const axis = Math.round(y(value)) + .5;
      grid.beginPath(); grid.moveTo(a, axis); grid.lineTo(b, axis); grid.stroke();
      grid.fillText(Number(value.toFixed(2)).toString(), a - 7, axis);
    }
    grid.textAlign = 'center';
    grid.textBaseline = 'top';
    for (let t = 0; t <= tMax; t += tick) {
      const axis = Math.round(x(t)) + .5;
      grid.beginPath(); grid.moveTo(axis, top); grid.lineTo(axis, bottom); grid.stroke();
      if (width > 420 || (t / tick) % 2 === 0 || (t === tMax && tMax / tick < 4)) {
        grid.fillText(`${t}`, axis, bottom + 5);
      }
    }
    if (temp) {
      ink.fillStyle = lineColor;
      band('target', limits.chamberBand);
      band('chamber', limits.sampleBand);
      line('target', muted, 1, [4, 5]);
      line('chamber', stock, 1.25);
    }
    line(kind, tuned, 2);
    if (temp && run.overshoot) {
      const p = run.overshoot;
      const px = x(p.time);
      const py = y(p.sample);
      ink.fillStyle = bg;
      ink.strokeStyle = tuned;
      ink.lineWidth = 1;
      ink.beginPath(); ink.arc(px, py, 3.5, 0, 2 * Math.PI); ink.fill(); ink.stroke();
    }
  }

  function band(key, radius) {
    ink.beginPath();
    for (const p of path) ink.lineTo(x(p.time), y(p[key] + radius));
    for (let i = path.length - 1; i >= 0; i--) {
      const p = path[i];
      ink.lineTo(x(p.time), y(p[key] - radius));
    }
    ink.closePath(); ink.fill();
  }

  function line(key, color, weight, dash = []) {
    ink.strokeStyle = color; ink.lineWidth = weight;
    ink.setLineDash(dash); ink.beginPath();
    for (const p of path) ink.lineTo(x(p.time), y(p[key]));
    ink.stroke(); ink.setLineDash([]);
  }

  function draw(time, state) {
    if (!ctx || !x) return;
    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(base, 0, 0, width, height);
    const cursor = x(time);
    const drawnPx = Math.min(traces.width, Math.ceil((cursor + 1) * dpr));
    if (drawnPx > 0) ctx.drawImage(traces, 0, 0, drawnPx, traces.height, 0, 0, drawnPx / dpr, height);
    if (overlay.length) {
      ctx.strokeStyle = muted;
      ctx.fillStyle = bg;
      ctx.lineWidth = 1.25;
      for (const point of overlay) {
        ctx.beginPath(); ctx.arc(x(point.time), y(point[kind]), 3, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
      }
    }
    const py = y(state[kind]);
    ctx.strokeStyle = muted; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(cursor, top); ctx.lineTo(cursor, bottom); ctx.stroke();
    ctx.fillStyle = tuned;
    ctx.beginPath(); ctx.arc(cursor, py, 2.8, 0, 2 * Math.PI); ctx.fill();
  }

  return { compose, draw };
}
