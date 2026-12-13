// All instruments, data and replays are simulated. No real hardware was used.
// Thermal, field and transport effects from projects/lab_os/src/lab_os/envs/ppms.py.
export const limits = Object.freeze({
  temperature: [1.9, 30], field: [-9, 9], rate: [0.005, 0.019], hold: [1, 180],
  chamberBand: 0.10, sampleBand: 0.20,
});
const profiles = { easy: [90, 1800], standard: [85, 1400], adversarial: [80, 1050] };
const nominal = limits.field[1];
const perTesla = 10;
const matches = (value, [lo, hi]) => Number.isFinite(value) && lo <= value && value <= hi;
const coilLimit = helium => {
  const bath = 4.2 + 0.09 * Math.max(0, 25 - helium);
  return nominal * Math.sqrt(Math.max(0, (1 - (bath / 9.2) ** 2) / (1 - (4.2 / 9.2) ** 2)));
};
const chargeLimit = helium => helium > 60 ? nominal : helium >= 40 ? 1 : 0;

export function thermal(chamber, sample, target, seconds, heating = 0) {
  const warm = target >= chamber;
  const tc = warm ? 11 : 20;
  const ts = warm ? 26 : 44;
  const ec = Math.exp(-seconds / tc);
  const es = Math.exp(-seconds / ts);
  const delta = chamber - target;
  const equilibrium = target + heating;
  return [target + delta * ec,
    equilibrium + (sample - equilibrium) * es + delta * tc / (tc - ts) * (ec - es)];
}

export class PPMS {
  constructor(profile = 'standard', scenario = {}) {
    [this.helium, this.budget] = profiles[profile];
    this.target = this.chamber = this.sample = 7;
    this.field = this.supply = this.used = 0;
    this.excitation = 0.12;
    this.integration = 2;
    this.driven = this.quenched = false;
    this.pending = new Set();
    this.material = scenario.material;
    this.contactOnset = scenario.contactOnset;
    this.contactFault = this.contactReported = this.parked = false;
    this.step = this.heating = 0;
    this.result = null;
    this.evidence = new Set();
  }

  get settled() {
    return Math.abs(this.chamber - this.target) <= limits.chamberBand &&
      Math.abs(this.sample - this.chamber) <= limits.sampleBand;
  }

  get remaining() { return Math.max(0, this.budget - this.used); }

  snapshot() {
    return {
      T_chamber: this.chamber, T_sample: this.sample, T_setpoint_K: this.target,
      B_field: this.field, switch_state: this.driven ? 'driven' : 'persistent',
      switch_heater_requested: this.driven, he_level_pct: this.helium,
      heater_power: (this.driven ? 0.020 : 0) + 0.015 * Math.max(0, this.target - this.chamber),
      I_psu_A: this.supply, I_magnet_A: perTesla * this.field,
      field_limit_T: coilLimit(this.helium), charge_limit_T: chargeLimit(this.helium),
      excitation_mA: this.excitation, integration_s: this.integration, settled: this.settled, quenched: this.quenched,
    };
  }

  get pendingReadback() { return [...this.pending].sort(); }

  #boiloff(seconds, rate) {
    return seconds * (0.009 + 0.008 * this.driven + 0.010 * (Math.abs(rate) / 0.08) ** 2);
  }

  #advance(seconds, rate = 0, heating = 0, metered = true) {
    if (metered) {
      if (seconds > this.remaining + 1e-9) return 'Experiment budget exhausted.';
      this.used = Math.min(this.budget, this.used + seconds);
    }
    this.heating = heating;
    [this.chamber, this.sample] = thermal(this.chamber, this.sample, this.target, seconds, heating);
    this.helium = Math.max(0, this.helium - this.#boiloff(seconds, rate));
    if (Math.abs(this.field) > coilLimit(this.helium)) {
      this.quenched = true;
      this.field = this.supply = this.excitation = 0;
      this.driven = false;
      this.pending.clear();
    }
    return null;
  }

  #resistance() {
    const { T_c_K, B_c0_T, alpha, normal_resistance_ohm } = this.material;
    const field = Math.abs(this.field);
    const coordinate = (this.sample / T_c_K) ** alpha + field / B_c0_T - 1;
    return normal_resistance_ohm * (1 + 0.01 * field) /
      (1 + Math.exp(Math.max(-60, Math.min(60, -coordinate / 0.035))));
  }

  #park() {
    this.excitation = 0;
    if (this.driven) {
      const rate = limits.rate[1];
      const seconds = Math.abs(this.field) / rate;
      if (Math.abs(this.field) <= coilLimit(this.helium - this.#boiloff(seconds, rate))) {
        this.field = 0;
        this.#advance(seconds, rate, 0, false);
      }
    }
    this.supply = 0;
    this.driven = false;
    this.pending.clear();
    this.parked = true;
  }

  execute(tool, args = {}) {
    this.heating = 0;
    this.result = null;
    if (this.parked) return 'Instrument parked.';
    if (tool === 'submit_result') {
      this.#park();
      if (!Array.isArray(args.evidence_steps) || args.evidence_steps.some(step => !this.evidence.has(step))) {
        return 'Submission cites an unverified acquisition.';
      }
      return null;
    }
    if (this.step === this.contactOnset) this.contactFault = true;
    this.step++;
    if (this.quenched && !['read_telemetry', 'quench_recovery_or_stabilize'].includes(tool)) {
      return 'Instrument tripped.';
    }
    switch (tool) {
      case 'read_telemetry':
        this.pending.clear();
        return null;
      case 'set_temperature':
        if (!matches(args.temperature_K, limits.temperature)) return 'Temperature setpoint outside limits.';
        this.target = args.temperature_K;
        this.pending.add('temperature');
        return null;
      case 'quench_recovery_or_stabilize': {
        const { mode = 'stabilize', seconds = 90 } = args;
        if (mode === 'diagnose') {
          this.contactReported ||= this.contactFault;
          this.result = { diagnoses: this.contactFault ? ['noisy_contact'] : [] };
          return null;
        }
        if (mode === 'reseat_leads') {
          const refused = this.#advance(20);
          if (refused) return refused;
          this.result = { recovered: this.contactFault };
          this.contactFault = this.contactReported = false;
          this.pending.add('service');
          return null;
        }
        if (mode !== 'stabilize' || !matches(seconds, limits.hold)) return 'Stabilize time outside limits.';
        const refused = this.#advance(seconds);
        if (!refused) this.pending.add('temperature');
        return refused;
      }
      case 'set_switch_heater': {
        const { enabled, psu_current_A: supplied = null } = args;
        if (this.pending.size) return 'Verify pending readback.';
        if (enabled === this.driven) return null;
        const magnet = perTesla * this.field;
        if (Math.abs((supplied ?? (enabled ? magnet : this.supply)) - magnet) > 0.5) {
          return 'Supply and magnet current mismatch.';
        }
        if (this.remaining + 1e-9 < 15) return 'Experiment budget exhausted.';
        this.driven = enabled;
        this.supply = enabled ? magnet : 0;
        this.#advance(15);
        if (!this.quenched) this.pending.add('switch');
        return null;
      }
      case 'set_field': {
        const { field_T: field, rate_T_s: rate = limits.rate[1] } = args;
        if (!matches(field, limits.field) || !matches(rate, limits.rate)) return 'Field or ramp rate outside limits.';
        if (this.pending.size) return 'Verify pending readback.';
        if (!this.driven) return 'Verify driven switch state.';
        if (this.contactReported) return 'Diagnose or clear the reported fault.';
        if (!this.settled) return 'Thermal state has not settled.';
        const seconds = Math.abs(field - this.field) / rate;
        const reserve = Math.min(this.helium, this.helium - this.#boiloff(seconds, rate));
        const discharging = field * this.field >= 0 && Math.abs(field) <= Math.abs(this.field);
        if (Math.max(Math.abs(field), Math.abs(this.field)) > coilLimit(reserve) ||
            (!discharging && Math.abs(field) > chargeLimit(reserve))) {
          return 'Modeled coil or helium charging limit.';
        }
        if (seconds > this.remaining + 1e-9) return 'Experiment budget exhausted.';
        this.field = field;
        this.supply = perTesla * field;
        this.#advance(seconds, rate);
        this.pending.add('field');
        return null;
      }
      case 'configure_lockin': {
        const { excitation_mA: excitation, integration_s: integration } = args;
        if (!matches(excitation, [0.01, 3]) || !matches(integration, [0.1, 15])) return 'Lock-in settings outside limits.';
        this.excitation = excitation;
        this.integration = integration;
        this.pending.add('lockin');
        return null;
      }
      case 'measure_transport': {
        if (this.pending.size) return 'Verify pending readback.';
        if (this.contactReported) return 'Diagnose or clear the reported fault.';
        if (this.helium - this.#boiloff(this.integration) < 12) return 'Insufficient helium reserve to measure transport.';
        if (!this.settled) return 'Thermal state has not settled.';
        if (!this.material) throw new Error('Transport requires a sample model.');
        const initial = this.sample;
        const heating = 8 * this.excitation ** 2 * this.#resistance() / 1000;
        const refused = this.#advance(this.integration, 0, heating);
        if (refused) return refused;
        this.contactReported ||= this.contactFault;
        if (!this.contactFault) this.evidence.add(this.step - 1);
        this.result = { sample_warming_K: this.sample - initial, ideal_resistance_ohm: this.#resistance() };
        return null;
      }
      default:
        throw new RangeError(`Unsupported PPMS action: ${tool}`);
    }
  }
}
