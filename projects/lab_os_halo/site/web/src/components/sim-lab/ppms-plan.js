// All instruments, data and replays are simulated. No real hardware was used.
import { PPMS, thermal } from './ppms-core.js';

function point(sim, phase) {
  return { time: sim.used, chamber: sim.chamber, sample: sim.sample, target: sim.target, field: sim.field, phase };
}

export function startTrace(sim = new PPMS()) {
  return { sim, points: [point(sim, 'Ready')], time: 0 };
}

export function traceAction(run, tool, args, phase) {
  const { sim, points } = run;
  const before = point(sim, phase);
  const error = sim.execute(tool, args);
  if (error) return error;
  const length = sim.used - before.time;
  if (length > 0) {
    points.push(before);
    for (let dt = 1; dt < length; dt++) {
      const [chamber, sample] = thermal(before.chamber, before.sample, sim.target, dt, sim.heating);
      const field = before.field + (sim.field - before.field) * dt / length;
      points.push({ time: before.time + dt, chamber, sample, target: sim.target, field, phase });
    }
  }
  points.push(point(sim, phase));
  run.time = sim.used;
  return sim.quenched ? 'Magnet quenched.' : null;
}

export function plan(settings) {
  const run = startTrace();
  const { sim, points } = run;
  const commands = [];
  let error = null;
  let phase = 'Ready';
  let turn = null;
  const sweep = settings.mode === 'sweep';
  const now = () => point(sim, phase);

  function act(tool, args, label) {
    if (error) return;
    if (label) phase = label;
    const start = sim.used;
    error = traceAction(run, tool, args, phase);
    const result = error ?? (tool === 'read_telemetry' ? (sim.settled ? 'Settled' : 'Not settled') : 'Accepted');
    commands.push({ start, end: sim.used, tool, args, result });
  }

  const temperature = value => act('set_temperature', { temperature_K: value }, 'Thermal settling');
  const wait = seconds => act('quench_recovery_or_stabilize', { seconds }, 'Thermal settling');
  function verify() { act('read_telemetry'); }

  temperature(settings.targetK);
  if (sweep) {
    wait(settings.hold);
    turn = { time: sim.used, sample: sim.sample, target: settings.returnK };
    temperature(settings.returnK);
  }
  while (!error && !sim.settled) wait(1);
  verify();
  const thermalReadback = sim.used;
  const fieldTargets = sweep ? [settings.targetT, settings.returnT] : [settings.targetT];
  if (!error && fieldTargets.some(value => value !== sim.field)) {
    act('set_switch_heater', { enabled: true }, 'Switch heater');
    verify();
    for (const target of fieldTargets) {
      if (sim.field !== target) act('set_field', { field_T: target, rate_T_s: settings.rate }, 'Field ramp');
      verify();
    }
  }
  const telemetry = sim.snapshot();
  const verified = !error && telemetry.settled && !telemetry.quenched && !sim.pending.size &&
    telemetry.B_field === fieldTargets.at(-1);
  if (verified) {
    phase = 'Readback verified';
    points.push(now());
  }

  let overshoot = null;
  if (turn) {
    const direction = Math.sign(turn.target - turn.sample);
    for (const sample of points) {
      if (sample.time < turn.time || sample.time > thermalReadback) continue;
      const amount = (sample.sample - turn.target) * direction;
      if (amount > 0 && (!overshoot || amount > overshoot.amount)) overshoot = { ...sample, amount };
    }
  }
  return { points, time: sim.used, verified, telemetry, error, overshoot, commands };
}
