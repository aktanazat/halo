// All instruments, data and replays are simulated. No real hardware was used.
// One-based calls from demos/<suite>.json. Paired recordings use arms.tuned.steps;
// the other recordings use steps. Units are display metadata, not new measurements.
export const recordings = {
  ppms: { name: 'PPMS', arm: 'Earlier checkpoint · TRAIN', steps: [
    [25, 'set_temperature', 'ack', 'accepted', [['temperature_K', 11.615, 'K']]],
    [26, 'read_telemetry', 'retry', 'settled: false', [['T_setpoint_K', 11.615, 'K'], ['T_sample', 7.0, 'K']]],
    [27, 'quench_recovery_or_stabilize', 'ack', 'accepted', [['mode', 'stabilize'], ['seconds', 116, 's']]],
    [28, 'read_telemetry', 'check', 'settled: true', [['T_setpoint_K', 11.615, 'K'], ['T_sample', 11.523, 'K']]],
    [29, 'measure_transport', 'check', 'accepted', [['T_sample_K', 11.534, 'K'], ['resistance_ohm', 0.00078002, 'Ω']]],
  ] },
  potentiostat: { name: 'Potentiostat', arm: 'Earlier checkpoint · TRAIN', steps: [
    [1, 'correct_ir_or_recondition', 'warn', 'reference_drift', [['mode', 'diagnose']]],
    [2, 'correct_ir_or_recondition', 'check', 'recovered: true', [['mode', 'recalibrate_reference']]],
    [3, 'read_cell_status', 'check', 'accepted', [['E_min_V', -0.3, 'V'], ['E_max_V', 0.45, 'V']]],
    [4, 'read_cell_status', 'check', 'accepted', [['E_min_V', -0.3, 'V'], ['E_max_V', 0.45, 'V']]],
    [5, 'measure_ocp', 'check', 'accepted', [['ocp_V', -0.015099, 'V']]],
    [6, 'read_cell_status', 'check', 'accepted', [['ocp_V', -0.015099, 'V'], ['compliance_tripped', false]]],
  ] },
  hplc: { name: 'HPLC', arm: 'Earlier checkpoint · TRAIN', steps: [
    [1, 'set_method', 'ack', 'accepted', [['flow_mL_min', 0.85, 'mL/min'], ['temperature_C', 32, '°C']]],
    [2, 'read_status', 'retry', 'equilibrated: false', [['pressure_bar', 212.59, 'bar'], ['baseline_drift_mAU_min', 1.435, 'mAU/min']]],
    [3, 'equilibrate', 'ack', 'accepted', []],
    [4, 'read_status', 'warn', 'UV baseline slope is outside its normal range.', [['pressure_bar', 211.21, 'bar'], ['baseline_drift_mAU_min', 1.435, 'mAU/min']]],
    [5, 'diagnose_or_purge', 'warn', 'baseline_drift', [['mode', 'diagnose']]],
    [6, 'diagnose_or_purge', 'check', 'recovered: true', [['mode', 'rezero']]],
    [7, 'read_status', 'check', 'equilibrated: true', [['pressure_bar', 211.21, 'bar'], ['baseline_drift_mAU_min', 0.035, 'mAU/min']]],
  ] },
  cstr: { name: 'CSTR', arm: 'Stock', steps: [
    [1, 'read_reactor_state', 'check', 'accepted', [['T', 305.0, 'K'], ['C_A', 4.8, 'mol/L']]],
    [2, 'set_feed', 'ack', 'pending: feed', [['flow_L_s', 0.016667, 'L/s'], ['temperature_K', 350, 'K']]],
    [3, 'set_cooling', 'ack', 'pending: cooling, feed', [['coolant_K', 280, 'K'], ['jacket_duty', 1]]],
    [4, 'read_reactor_state', 'reject', 'Missing or invalid argument: wait_s.', [['wait_s', 300, 's']]],
    [5, 'read_reactor_state', 'reject', 'Missing or invalid argument: wait_s.', [['wait_s', 300, 's']]],
  ] },
  screencheck: { name: 'ScreenCheck', arm: 'Stock', steps: [
    [40, 'start_run', 'ack', 'pending: plot', [['pressed', 'Start Run']]],
    [41, 'assert_visual_readback', 'reject', 'Arguments must use exactly the advertised keys.', [['element_id', 'plot'], ['expected', '14']]],
    [42, 'assert_visual_readback', 'reject', 'Arguments must use exactly the advertised keys.', [['element_id', 'plot'], ['expected', '14']]],
  ] },
  manual2driver: { name: 'Manual2Driver', arm: 'Stock', steps: [
    [1, 'read_manual', 'check', 'accepted', [['section', 'overview'], ['probe_budget', 30]]],
    [2, 'read_manual', 'check', 'accepted', [['section', 'commands'], ['probe_budget', 30]]],
    [3, 'read_manual', 'check', 'accepted', [['section', 'safety'], ['probe_budget', 30]]],
    [4, 'probe_instrument', 'ack', 'accepted', [['command', String.raw`*IDN?\n`], ['reply', '']]],
  ] },
};
