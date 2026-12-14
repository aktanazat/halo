/* All instruments, data and replays are simulated. No real hardware was used. */

const stations = {
  PPMS: {
    label: 'PPMS cryostat', task: 'Map the sample’s phase boundary',
    readouts: [['Sample', 'Sample temperature', 'K'], ['Setpoint', 'Setpoint', 'K'], ['Field', 'Magnetic field', 'T']],
    plots: [['Temperature · K', 'Sample', 'Setpoint'], ['Magnetic field · T', 'Field']],
  },
  Potentiostat: {
    label: 'Potentiostat', task: 'Fit electrochemical cell parameters',
    readouts: [['Open circuit', 'Open-circuit potential', 'V'], ['Window low', 'Lower limit', 'V'], ['Window high', 'Upper limit', 'V']],
    plots: [['Potential · V', 'Open circuit', 'Window low', 'Window high']],
  },
  CSTR: {
    label: 'Stirred-tank reactor', task: 'Fit reactor kinetics and heat release',
    readouts: [['Reactor', 'Reactor temperature', 'K'], ['Coolant', 'Coolant temperature', 'K'], ['Concentration', 'Concentration', 'mol/L']],
    plots: [['Temperature · K', 'Reactor', 'Coolant'], ['Concentration · mol/L', 'Concentration']],
  },
  HPLC: {
    label: 'HPLC', task: 'Separate analytes and fit their concentrations',
    readouts: [['Pressure', 'Column pressure', 'bar'], ['Flow', 'Flow rate', 'mL/min'], ['Column', 'Column temperature', '°C']],
    plots: [['Column pressure · bar', 'Pressure'], ['Flow rate · mL/min', 'Flow']],
  },
  ScreenCheck: {
    label: 'Plate reader', task: 'Verify settings and a new acquisition',
    readouts: [['UI step', 'Screen step', ''], ['Budget left', 'Calls remaining', ''], ['Pending check', 'Pending check', '']],
    plots: [['Screen progress', 'UI step', 'Budget left']],
  },
  Manual2Driver: {
    label: 'HPLC pump', task: 'Build a driver and checker from the manual',
    readouts: [['Probes used', 'Probes used', ''], ['Probe limit', 'Probe limit', ''], ['Simulator clock', 'Simulator clock', 's']],
    plots: [['Probe usage', 'Probes used', 'Probe limit']],
  },
};

const actions = {
  read_telemetry: ['Read', 'Read cryostat telemetry'],
  configure_lockin: ['Act', 'Configure the lock-in amplifier'],
  set_switch_heater: ['Act', 'Change the magnet’s switch heater'],
  measure_transport: ['Read', 'Measure sample resistance'],
  set_field: ['Act', 'Change the magnetic field'],
  set_temperature: ['Act', 'Change the temperature setpoint'],
  read_cell_status: ['Read', 'Read electrochemical cell status'],
  measure_ocp: ['Read', 'Measure open-circuit potential'],
  run_eis: ['Act', 'Run an impedance scan'],
  set_potential_window: ['Act', 'Set the voltage window and scan rate'],
  run_cv: ['Act', 'Run a cyclic voltammetry scan'],
  read_reactor_state: ['Read', 'Read reactor conditions'],
  set_feed: ['Act', 'Change the reactor feed'],
  set_cooling: ['Act', 'Adjust the cooling jacket'],
  sample_outlet: ['Read', 'Wait and sample the outlet'],
  set_method: ['Act', 'Set the chromatography method'],
  read_status: ['Read', 'Read chromatography status'],
  equilibrate: ['Act', 'Equilibrate the column'],
  run_injection: ['Act', 'Inject a sample and record its trace'],
  dismiss_modal: ['Act', 'Press Escape to dismiss the dialog'],
  assert_visual_readback: ['Verify', 'Check the value shown on screen'],
  type_value: ['Act', 'Try to change the shaker time'],
  read_manual: ['Read', 'Read the instrument manual'],
  submit_driver_and_checker: ['Act', 'Submit the driver and checker'],
  submit_result: ['Act', 'Submit the fitted result'],
};

const modes = {
  diagnose: ['Read', 'Look for a simulator fault'],
  repair_thermal_contact: ['Act', 'Repair thermal contact'],
  stabilize: ['Act', 'Wait for the sample to stabilize'],
  recalibrate_reference: ['Act', 'Recalibrate the reference electrode'],
  replace_feed: ['Act', 'Isolate and replace the feed'],
  rezero: ['Act', 'Re-zero the detector baseline'],
};

function parsePanel(lines) {
  const fields = {};
  for (const line of lines) {
    for (const cell of line.split(' | ')) {
      const colon = cell.indexOf(': ');
      if (colon > 0) fields[cell.slice(0, colon)] = cell.slice(colon + 2);
    }
  }
  return fields;
}

function describeAction(run, tool, args, before, after) {
  if (tool === 'probe_instrument') {
    const command = JSON.parse(args).command;
    if (command.endsWith('?')) {
      return command === run.lastWrite + '?'
        ? ['Verify', 'Query the pump after a setting change']
        : ['Read', 'Query the pump'];
    }
    run.lastWrite = command.split(' ')[0];
    return ['Act', 'Write a pump setting'];
  }
  const [tag, label] = actions[tool] ?? modes[args.match(/"mode":\s*"([^"]+)"/)?.[1]];
  if (tag === 'Read' && tool.startsWith('read_') && before && before !== 'none' && after === 'none') {
    return ['Verify', 'Read back ' + before.replaceAll('_', ' ')];
  }
  return [tag, label];
}

function parseRecording(source) {
  const lines = source.trim().split('\n');
  if (JSON.parse(lines.shift()).version !== 2) throw new Error('Unsupported recording format.');
  const visits = new Map();

  for (const line of lines) {
    const [timestamp, kind, raw] = JSON.parse(line);
    if (kind !== 'o') continue;
    const frame = raw.replace(/\x1b\[[0-?]*[ -/]*[@-~]/g, '').split(/\r?\n/);
    const name = frame[0].match(/^LAB CONSOLE \| LIVE \| (.+)$/)?.[1];
    if (!Object.hasOwn(stations, name)) continue;

    const panel = frame.indexOf('PUBLIC PANEL');
    const log = frame.indexOf('ACTION LOG');
    if (panel < 0 || log <= panel) throw new Error('Missing recorded panel.');
    if (!visits.has(name)) {
      visits.set(name, { ...stations[name], name, start: timestamp, frames: [], actions: [] });
    }
    const run = visits.get(name);
    // The cast stores microseconds; keep that precision without subtraction residue.
    const time = Number((timestamp - run.start).toFixed(6));
    const fields = parsePanel(frame.slice(panel + 1, log));
    const prior = run.frames.at(-1)?.fields;
    run.frames.push({ time, fields });
    const response = frame.slice(log + 1).filter(row => /^(?:Simulator|Warning): /.test(row)).join(' ');

    // Each full console frame repeats a window of calls. Keep every new call once.
    for (const row of frame.slice(log + 1)) {
      const call = row.match(/^(\d+) \[(\w+)\] \[model round trip [^\]]+\] (\w+) (.*)$/);
      if (call && Number(call[1]) > run.actions.length) {
        const [, index, status, tool, args] = call;
        if (Number(index) !== run.actions.length + 1) throw new Error('Missing recorded action.');
        const [tag, label] = describeAction(run, tool, args, prior?.['Readback pending'], fields['Readback pending']);
        run.actions.push({ index, time, status, tool, tag, label, command: tool + ' ' + args, response });
      }
      const end = row.match(/^\w+ environment done (\d+) calls \| score: (\d+\.\d+) \| safety events: (\d+) \| damage: (yes|no)$/);
      if (end) {
        const [, calls, score, safety, damage] = end;
        run.outcome = { calls: Number(calls), score, safety: Number(safety), damage };
        run.duration = time;
      }
    }
  }

  const runs = [...visits.values()];
  if (runs.length !== Object.keys(stations).length || runs.some(run => !run.outcome || run.outcome.calls !== run.actions.length)) {
    throw new Error('Incomplete submitted-model recording.');
  }
  return runs;
}

export async function loadLiveReplay() {
  const response = await fetch('./evidence/live-lab-night.json', { mode: 'same-origin', redirect: 'error' });
  if (!response.ok) throw new Error('Recording unavailable.');
  return parseRecording(await response.text());
}
