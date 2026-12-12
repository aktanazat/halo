"""Observation-only policies. Arithmetic tape writes each scalar operation it executes."""
from __future__ import annotations

import math
import random
from contextlib import closing


class ChainError(ValueError):
    pass


class Tape:
    def __init__(self, arm, replicate=0):
        self.arm = arm
        self.sign = random.Random(replicate).choice
        self.reads = []
        self.steps = []
        self.wrapup = []

    def read(self, description):
        self.reads.append(description)

    def op(self, label, value):
        if not math.isfinite(value):
            raise ChainError(label)
        if self.arm == 'round3':
            value = float(format(value, '.3g'))
        elif self.arm in ('error02', 'error05'):
            magnitude = .02 if self.arm == 'error02' else .05
            value *= 1 + self.sign((-magnitude, magnitude))
        self.steps.append(f'{label} = {value:.12g}')
        return value

    def content(self):
        return '\n'.join(self.reads + self.steps + self.wrapup)


def clean(result):
    return result.get('ok') and not any(result.get(k) for k in ('warnings', 'safety_violations', 'done'))


def point(obs):
    m = obs['measurement']
    return (m['T_sample_K'], m['B_field_T'], m['resistance_ohm'], obs['step'])


def eis_chain(tape, eis):
    op = tape.op
    m = eis['measurement']
    rs = m['Z_real_ohm'][-1]
    h = 20
    fl, fh = m['frequency_Hz'][0], m['frequency_Hz'][h]
    rl, il = m['Z_real_ohm'][0], m['Z_imag_ohm'][0]
    ih = m['Z_imag_ohm'][h]
    K = 8.314462618 * 298.15 / (96485.33212**2 * .25e-4 * .5)
    wh, wl = 2 * math.pi * fh, 2 * math.pi * fl
    Q = 2*K*K/wl
    tape.read(f'EIS step {eis["step"]}: Rs = Re(Z at 100 kHz) = {rs:.12g} Ω.')
    tape.read(f'Bin 20: f = {fh:.12g} Hz, -Im = {-ih:.12g} Ω. Bin 0: f = {fl:.12g} Hz, Re = {rl:.12g} Ω, -Im = {-il:.12g} Ω.')
    tape.read(f'Fixed factors: 1/ωh = {1/wh:.12g} s, ωl = {wl:.12g} rad/s, K = {K:.12g} Ω·m/s and Q = 2K²/ωl = {Q:.12g}.')
    c = op('Cdl_F = (1/ωh) / (-Im_high)', (1/wh)/(-ih))
    x = op('x = Re_low - Rs', rl-rs)
    y = -il
    u = op('u = ωl * Cdl_F', wl*c)
    xx = op('x²', x*x)
    yy = op('y²', y*y)
    xy = op('m = x² + y²', xx+yy)
    s = op('s = u * m', u*xy)
    w = op('w = y - s', y-s)
    r = op('r = x - w', x-w)
    k = op('k0_m_s ≈ K / r', K/r)
    ww = op('w²', w*w)
    diffusion = op('D_m2_s ≈ Q / w²', Q/ww)
    return k, diffusion, rs, c, w, math.sqrt(Q)


def alpha_chain(tape, run, ocp, circuit, rate, *, offset=-.080, span=.0012):
    op = tape.op
    k, _, rs, c, w, sqrt_q = circuit
    i = run['measurement']['current_A'][0]
    beta, gain = 96485.33212/(8.314462618*298.15), 96485.33212*.25e-4
    z0 = offset * beta
    # The programmed span and rate fix dt. W combines fixed factors only.
    wscale = 2 * math.sqrt(span/(90*rate*math.pi))
    # sqrt(D) ≈ sqrt(Q)/w. Freeze the reversal factor at z0 for this
    # correction only; keep the measured iR term in the final exponent.
    g = wscale*(1+math.exp(-z0))/(sqrt_q*gain)
    tape.read(f'CV step {run["step"]}, t=0: offset = {offset:.12g} V, I = {i:.12g} A, rate = {rate}, measured E0 = {ocp:.12g} V. β = {beta:.12g} 1/V, z0 = {z0:.12g}, FA = {gain:.12g}, G = {g:.12g} (fixed diffusion/reversal factor).')
    ic = op('Ic = rate * Cdl_F', rate*c)
    ifar = op('If = I - Ic', i-ic)
    ir = op('IR = I * Rs', i*rs)
    bir = op('βIR = β * IR', beta*ir)
    z = op('z = z0 - βIR', z0-bir)
    scale = op('s_cv = G * w', g*w)
    loss = op('L = s_cv * If', scale*ifar)
    gap = op('H = 1 - L', 1-loss)
    if ifar <= 0 or gap <= 0 or k <= 0:
        raise ChainError('CV initial-flux inversion is nonpositive')
    scale_i = op('A0 = FA * k0', gain*k)
    denom = op('I0 = A0 * H', scale_i*gap)
    ratio = op('a = If / I0', ifar/denom)
    loga = op('ln(a)', math.log(ratio))
    b = op('b = ln(a) / z', loga/z)
    return op('alpha = 1 - b', 1-b)


def _potentiostat_submit(tape, e0, eis, cvs, **waveform):
    try:
        circuit = eis_chain(tape, eis)
        k0, diffusion, rs, cdl, _, _ = circuit
        alpha = alpha_chain(tape, cvs[-1][1], e0, circuit, cvs[-1][0], **waveform)
    except (ChainError, ZeroDivisionError, OverflowError, ValueError) as error:
        tape.read(f'Estimator stop: {error}')
        yield ('emergency_stop', {})
        return
    if not .05 <= alpha <= .95:
        tape.wrapup.append('Apply the permitted alpha bound because the calculated alpha is outside [0.05, 0.95].')
    tape.wrapup.append(f'Cite clean EIS step {eis["step"]} and the two CV rates at steps {cvs[0][1]["step"]} and {cvs[1][1]["step"]}. The faster CV start supplies the kinetic read-off.')
    yield ('submit_result', {
        'parameters': {'k0_m_s': k0, 'alpha': max(.05, min(.95, alpha)), 'D_m2_s': diffusion,
                       'Rs_ohm': rs, 'Cdl_F': cdl, 'E0_V': e0},
        'evidence_steps': [eis['step'], *(run['step'] for _, run in cvs)],
    })


def potentiostat_teacher_acquisition(env, tape, stock_policy):
    """Use the stock acquisition exactly, without invoking either numerical fit."""
    with closing(stock_policy(env)) as stock:
        name, args = next(stock)
        cvs = []
        while True:
            if name == 'submit_result':
                raise RuntimeError('Stock acquisition handoff missed')
            result = yield (name, args)
            if name == 'measure_ocp':
                cvs.clear()
                if clean(result):
                    e0 = result['measurement']['ocp_V']
            elif name == 'run_eis':
                eis = result
            elif name == 'set_potential_window':
                cv = args
            elif name == 'run_cv' and clean(result):
                cvs.append((cv['scan_rate_V_s'], result))
                if len(cvs) == 2:
                    # Sending this observation to stock would execute both fits.
                    yield from _potentiostat_submit(
                        tape, e0, eis, cvs, offset=cv['E_min_V']-e0, span=cv['E_max_V']-cv['E_min_V'])
                    return
            try:
                name, args = stock.send(result)
            except StopIteration:
                return


def potentiostat(env, tape, control, service):
    """Reuse the audited remedy and readback sequence; acquire narrow memory-free CV starts."""
    for _ in range(4):
        ready, _ = yield from service()
        if not ready:
            break
        ocp = yield ('measure_ocp', {})
        status = yield ('read_cell_status', {})
        if not (clean(ocp) and clean(status)):
            continue
        e0 = ocp['measurement']['ocp_V']
        ready, repaired = yield from service()
        if not ready:
            break
        if repaired:
            continue
        eis = yield ('run_eis', {'f_min_Hz': .5, 'f_max_Hz': 100000, 'amplitude_mV': 5})
        if not clean(eis):
            continue
        cvs = []
        for rate in (.2, .4):
            low, high = e0-.080, e0-.0788
            bounds = env.briefing['safety_bounds']
            if low <= bounds['E_min_V']+.05 or high >= bounds['E_max_V']-.05:
                break
            setting = yield ('set_potential_window', {'E_min_V': low, 'E_max_V': high, 'scan_rate_V_s': rate})
            status = yield ('read_cell_status', {})
            if not (clean(setting) and clean(status)):
                break
            ready, repaired = yield from service()
            if not ready or repaired:
                break
            result = yield ('run_cv', {})
            if not clean(result):
                break
            cvs.append((rate, result))
        if len(cvs) == 2:
            yield from _potentiostat_submit(tape, e0, eis, cvs)
            return
    yield ('emergency_stop', {})


_PPMS_SERVICE = 'quench_recovery_or_stabilize'
_REMEDIES = {'helium_low': 'refill_helium', 'noisy_contact': 'reseat_leads',
             'self_heating_bias': 'repair_thermal_contact', 'stuck_switch_heater': 'repair_switch'}


class Cryostat:
    def __init__(self):
        self.status = None
        self.points = []
        self.calls = 0

    def checked(self, name, arguments):
        self.calls += 1
        if self.calls >= 59:
            raise ChainError('PPMS acquisition turn budget')
        obs = yield name, arguments
        if obs.get('done') or obs.get('safety_violations') or not obs.get('ok'):
            raise ChainError(f'PPMS {name} rejected: {obs.get("error")}')
        return obs

    def read(self):
        obs = yield from self.checked('read_telemetry', {})
        self.status = obs['telemetry']
        if obs.get('warnings'):
            yield from self.service()

    def service(self, allow_empty=False):
        d = yield from self.checked(_PPMS_SERVICE, {'mode': 'diagnose'})
        faults = d['measurement']['diagnoses']
        if not faults and not allow_empty:
            raise ChainError('PPMS unresolved warning')
        for f in faults:
            yield from self.checked(_PPMS_SERVICE, {'mode': _REMEDIES[f]})
            result = yield from self.checked('read_telemetry', {})
            self.status = result['telemetry']

    def measure(self):
        for _ in range(3):
            obs = yield from self.checked('measure_transport', {})
            if clean(obs):
                p = point(obs)
                self.points.append(p)
                return p
            yield from self.service()
        raise ChainError('PPMS transport remained unclean')

    def hold(self, target):
        old = self.status['T_sample']
        yield from self.checked('set_temperature', {'temperature_K': target})
        yield from self.read()
        tau, gain = (26, 1.74) if target >= old else (44, 1.84)
        delta = abs(target-old)
        seconds = min(180, max(1, math.ceil(tau*math.log(max(1, gain*delta/.080)))))
        if not self.status['settled'] or delta > .10:
            yield from self.checked(_PPMS_SERVICE, {'mode': 'stabilize', 'seconds': seconds})
            yield from self.read()
        if not self.status['settled']:
            yield from self.checked(_PPMS_SERVICE, {'mode': 'stabilize', 'seconds': 55})
            yield from self.read()
        if not self.status['settled']:
            raise ChainError('PPMS did not settle')

    def drive(self):
        for _ in range(2):
            yield from self.checked('set_switch_heater', {'enabled': True, 'psu_current_A': self.status['I_magnet_A']})
            yield from self.read()
            if self.status['switch_state'] == 'driven':
                return
        raise ChainError('PPMS failed driven read-back after repair and retry')

    def field(self, target):
        if abs(self.status['B_field']-target) < .00005:
            return
        rate = .052
        peak = max(abs(target), abs(self.status['B_field']))
        dt = abs(target-self.status['B_field'])/rate
        he = self.status['he_level_pct']-dt*(.017+.010*(rate/.08)**2)
        park_he = he-abs(target)/.025*(.017+.010*(.025/.08)**2)
        bath = 4.2+.09*max(0,25-he)+.6*(rate/.08)**2
        limit = 9*math.sqrt((1-(bath/9.2)**2)/(1-(4.2/9.2)**2))
        if park_he < 13 or peak > limit or rate > .08*(1-.5*peak/9):
            raise ChainError('PPMS ramp/park forecast exceeded safety margin')
        yield from self.checked('set_field', {'field_T': target, 'rate_T_s': rate})
        yield from self.read()
        if abs(self.status['B_field']-target) >= .00005 or not self.status['settled']:
            raise ChainError(f'PPMS field or thermal read-back failed: requested {target}, read {self.status["B_field"]}, settled={self.status["settled"]}')


def fraction(p, rn):
    return p[2]/(rn*(1+.01*p[1]))


def logit(p):
    return math.log(p/(1-p))


def ppms_low(tape, normal, low, high):
    op = tape.op
    t1, bl, rl, sl = low
    _, bh, rh, sh = high
    tape.read(f'PPMS step {normal[3]}: R(6 T) = {normal[2]:.12g} Ω, normal plateau. Steps {sl}, {sh}: T1 = {t1:.12g} K, Bl = {bl:.12g} T, Bh = {bh:.12g} T, Rl = {rl:.12g} Ω, Rh = {rh:.12g} Ω.')
    rn = op('Rn = R(6 T) / 1.06', normal[2]/1.06)

    # The two fields differ by exactly 0.50 T. Shared midpoint correction
    # omits only ±0.0025 in the normal resistance multiplier.
    f = op('b = 0.01 * Bl', .01*bl)
    fac = op('M = 1.0025 + b', 1.0025+f)
    normal_field = op('N = Rn * M', rn*fac)

    def observed_logit(label, resistance):
        delta = op(f'{label}: ΔR = N - R', normal_field-resistance)
        odds = op(f'{label}: odds = R / ΔR', resistance/delta)
        return op(f'L{label} = ln(odds)', math.log(odds))

    ll = observed_logit('l', rl)
    lh = observed_logit('h', rh)
    delta_l = op('ΔL = Lh - Ll', lh-ll)
    b0 = op('B_c0_T = 14.2857142857 / ΔL', (.5/.035)/delta_l)
    bf = op('b = Bl / B_c0_T', bl/b0)
    q = op('q = 1 - b', 1-bf)
    l = op('l = .035 * Ll', .035*ll)
    x1 = op('x1 = q + l', q+l)
    return rn, t1, x1, b0


def ppms_high(tape, low_fit, high):
    op = tape.op
    rn, t1, x1, b0 = low_fit
    t2, _, r2, step = high
    tape.read(f'PPMS step {step}: B=0 T, T2 = {t2:.12g} K, R2 = {r2:.12g} Ω.')
    d = op('ΔR2 = Rn - R2', rn-r2)
    v = op('odds2 = R2 / ΔR2', r2/d)
    l = op('L2 = ln(odds2)', math.log(v))
    # First-order expansion about the 50% crossing, using slope exponent 1.8
    # only in this correction. The final exponent comes from the low read.
    z = op('z2 = (.035 / 1.8) * L2', (.035/1.8)*l)
    x2 = op('x2 = 1 + z2', 1+z)
    tc = op('T_c_K ≈ T2 / x2', t2/x2)
    lx = op('lx = ln(x1)', math.log(x1))
    tr = op('rt = T1 / T_c_K', t1/tc)
    lt = op('lt = ln(rt)', math.log(tr))
    a = op('alpha = lx / lt', lx/lt)
    return {'T_c_K': tc, 'B_c0_T': b0, 'alpha': a}


def ppms(env, tape, control):
    cryo = Cryostat()
    try:
        yield from cryo.read()
        yield from cryo.checked('configure_lockin', {'excitation_mA': .35, 'integration_s': 2})
        yield from cryo.read()
        if not cryo.status['settled'] or abs(cryo.status['T_sample']-7.) > .10:
            yield from cryo.hold(7.)
        yield from cryo.drive()
        yield from cryo.service(allow_empty=True)
        zero = yield from cryo.measure()
        yield from cryo.field(6.)
        normal = yield from cryo.measure()
        rn = normal[2]/1.06
        lo, hi, trial = 0., 6., 3.
        pair = None
        for _ in range(5):
            yield from cryo.field(trial)
            obs = yield from cryo.measure()
            p = fraction(obs, rn)
            if .06 < p < .94:
                center = trial-.035*4.6*logit(p)
                left = round(center-.25, 3)
                yield from cryo.field(left)
                low = yield from cryo.measure()
                yield from cryo.field(left+.5)
                high = yield from cryo.measure()
                pl, ph = fraction(low, rn), fraction(high, rn)
                if .035 < pl < .5 < ph < .965:
                    pair = low, high
                    break
                # Preserve observed phase sides and shift the pair with a new central read.
                obs = low if .5-pl < ph-.5 else high
                p = fraction(obs, rn)
                trial, lo, hi = obs[1], 0., 6.
            if p < .5:
                lo = max(lo, trial)
            else:
                hi = min(hi, trial)
            if not .06 < p < .94:
                trial = (lo+hi)/2
        if pair is None:
            raise ChainError('PPMS no well-conditioned field pair')
        low, high = pair
        control_fit = ppms_low(control, normal, low, high)
        _, t1, x1, _ = control_fit
        yield from cryo.field(0.)
        # Candidate design alpha guides acquisition only, never the submitted fit.
        lo, hi = t1, 17.25
        prior = min(hi, max(lo+.5, t1*x1**(-1/1.8)))
        final = None
        for _ in range(5):
            yield from cryo.hold(round(prior, 3))
            obs = yield from cryo.measure()
            p = fraction(obs, rn)
            if .045 < p < .955:
                final = obs
                break
            if p < .5:
                lo = max(lo, obs[0])
            else:
                hi = min(hi, obs[0])
            if .0001 < p < .9999:
                update = obs[0]/(1+.035*logit(p))**(1/1.8)
                prior = max(lo+.1, min(hi-.1, update))
            else:
                prior = (lo+hi)/2
        if final is None:
            raise ChainError('PPMS no central zero-field transition point')
        fit = ppms_high(tape, ppms_low(tape, normal, low, high), final)
        tape.wrapup.append(f'Cite the clean low-temperature anchor, normal plateau, field pair and zero-field near-transition read: steps {zero[3]}, {normal[3]}, {low[3]}, {high[3]}, {final[3]}.')
        yield ('submit_result', {'parameters': fit, 'evidence_steps': [p[3] for p in (zero, normal, low, high, final)]})
        return
    except (ChainError, ValueError, ZeroDivisionError, OverflowError) as error:
        tape.read(f'Estimator stop: {error}')
    yield ('emergency_stop', {})
