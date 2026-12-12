"""Deterministic 200 kV TEM, weak-phase imaging and kinematic cubic diffraction."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import asin, atan2, ceil, cos, exp, floor, hypot, pi, sin, sqrt, tan

import numpy as np
from scipy.constants import c, e, h, m_e

from lab_os.protocol import InstrumentDomain

from . import tem_raster
from .imaging import OVERNIGHT_TRAIN_INDICES
from .registry import Instrument, _Rejected, _finite, choice, number, tool

VOLTAGE_KV = 200
_ENERGY = e * VOLTAGE_KV * 1000
WAVELENGTH_NM = h * c * 1e9 / sqrt(_ENERGY * (_ENERGY + 2 * m_e * c**2))
PHASES = {"sc_po": ("SC", 0.3359), "fcc_al": ("FCC", 0.40495), "bcc_fe": ("BCC", 0.28665)}
ZONE_AXES = ("001", "011")
TRAIN_FAMILIES = ("hrtem_alignment", "saed_rings", "lattice_fft", "low_dose")
TEM_TRAIN_SEEDS = range(6521200, 6521600)
_MAX_SAED_STRAIN = 0.04
_SAED_SPACING_TOLERANCE = 0.003
_GOALS = {
    "hrtem_alignment": "Align the TEM for usable HRTEM and report measured defocus and the lowest positive CTF zero.",
    "saed_rings": "Index the four innermost SAED rings and identify the mounted cubic phase.",
    "lattice_fft": "Measure the strongest lattice fringe spacing from a clean bright-field FFT.",
    "low_dose": "Preview and perform a bright-field exposure with adequate SNR at low cumulative dose.",
    "zone_axis": "Identify the FCC zone axis and index the two innermost nonzero spot shells.",
}
_FIELDS = {
    "hrtem_alignment": "defocus_nm and first_ctf_zero_inv_nm",
    "saed_rings": "phase_id, ring_indices (four canonical family strings, e.g. 110), and d_spacings_nm (four values)",
    "lattice_fft": "fringe_spacing_nm",
    "low_dose": "exposure_s and cumulative_dose_e_per_A2",
    "zone_axis": "zone_axis (001 or 011) and spot_indices (two canonical family strings)",
}
_SIGNALS = {
    "vacuum_drift": "Column pressure is high. Blank the beam, diagnose, and recover the vacuum.",
    "camera_drift": "Camera-length calibration has drifted. Blank the beam, diagnose, and calibrate the camera.",
}
_VACUUM_LIMIT_PA = 5e-5
_CURRENT_LIMIT_PA = 35.0
_DETECTOR_MM_PER_PX = 0.025
_MAX_RADIUS_MM = 23.0
_SIZE = 128
_PIXEL_NM = 0.035
_AXIS_NM = np.arange(_SIZE) * _PIXEL_NM
_FREQ = np.fft.fftfreq(_SIZE, _PIXEL_NM)
_Q = np.hypot(_FREQ[:, None], _FREQ)
_WINDOW = np.hanning(_SIZE)[:, None] * np.hanning(_SIZE)
_WOBBLE_DEG = 4.0
_FFT_ELIGIBLE = (_FREQ[None, :] > 0) & (_Q >= 1.5) & (_Q <= 7.0)


def _allowed(lattice, hkl):
    parity = tuple(i % 2 for i in hkl)
    return lattice == "SC" or (sum(parity) % 2 == 0 if lattice == "BCC" else len(set(parity)) == 1)


def _family(hkl):
    return "".join(str(i) for i in sorted(map(abs, hkl), reverse=True))


def _spacing(a_nm, hkl):
    return a_nm / sqrt(sum(i*i for i in hkl))


@lru_cache(maxsize=len(PHASES))
def _rings(phase):
    lattice, a = PHASES[phase]
    shells = {}
    for hkl in product(range(5), repeat=3):
        norm2 = sum(i*i for i in hkl)
        if norm2 and _allowed(lattice, hkl):
            shells.setdefault(norm2, _family(hkl))
    return tuple((shells[n], a / sqrt(n)) for n in sorted(shells))


@lru_cache(maxsize=len(ZONE_AXES))
def _spots(zone):
    """Cartesian reciprocal coordinates in the plane normal to the beam."""
    _, a = PHASES["fcc_al"]
    points = []
    for h_, k, l in product(range(-4, 5), repeat=3):
        hkl = (h_, k, l)
        in_zone = l == 0 if zone == "001" else k + l == 0
        if in_zone and _allowed("FCC", hkl) and 0 < sum(i*i for i in hkl) <= 18:
            points.append((hkl, h_ / a, (k if zone == "001" else (k-l) / sqrt(2)) / a))
    return tuple(points)


def _scattering_radius_mm(length_mm, d_nm):
    return length_mm * tan(2 * asin(WAVELENGTH_NM / (2 * d_nm)))


def _saed_spacing_quality(max_relative_error):
    return _unit(1 - max(0.0, max_relative_error - _SAED_SPACING_TOLERANCE)/0.007)


def _ctf(q, defocus_nm, cs_nm):
    return np.sin(pi * (WAVELENGTH_NM * defocus_nm * q**2 + 0.5 * cs_nm * WAVELENGTH_NM**3 * q**4))


def _ctf_zeros(defocus_nm, cs_nm, limit=10.0):
    # Solve A(q^2)^2 + B(q^2) = n for each accessible integer n.
    a = 0.5 * cs_nm * WAVELENGTH_NM**3
    b = WAVELENGTH_NM * defocus_nm
    low = max(0.0, min(limit**2, -b / (2*a)))
    x_max = limit**2
    zeros = set()
    for n in range(ceil(a*low**2 + b*low), floor(max(0, a*x_max**2 + b*x_max)) + 1):
        root = sqrt(max(0.0, b*b + 4*a*n))
        for x in ((-b-root)/(2*a), (-b+root)/(2*a)):
            if 1e-12 < x <= x_max:
                zeros.add(sqrt(x))
    return sorted(zeros)


def _peak_fft(image):
    power = np.abs(np.fft.fft2((image - image.mean()) * _WINDOW))**2
    y, x = np.unravel_index(np.argmax(np.where(_FFT_ELIGIBLE, power, -1)), power.shape)
    log_power = np.log(power + 1e-30)

    def refine(left, center, right):
        curvature = left - 2*center + right
        return float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5)) if curvature < 0 else 0.0

    dx = refine(log_power[y, x-1], log_power[y, x], log_power[y, (x+1) % _SIZE])
    dy = refine(log_power[y-1, x], log_power[y, x], log_power[(y+1) % _SIZE, x])
    delta = 1 / (_SIZE * _PIXEL_NM)
    ratio = float(power[y, x] / max(1e-30, np.median(power[_FFT_ELIGIBLE])))
    return float(hypot(_FREQ[x] + dx*delta, _FREQ[y] + dy*delta)), ratio, power


def _unit(value):
    return min(1.0, max(0.0, value))


@dataclass(frozen=True)
class _Optics:
    current_pa: float = 12.0
    objective_nm: float = 0.0
    aperture_mrad: float = 20.0
    camera_length_mm: float = 650.0
    df_g_inv_nm: float = 4.5


class TEM(Instrument):
    domain = InstrumentDomain.TEM
    budgets = (140.0, 120.0, 100.0)  # simulated seconds, not dose
    fault_types = tuple(_SIGNALS)
    status_tool = "tem_status"
    generic_test_probe = (6521200, "tem_status", "_prepare_generic_test")
    train_families = TRAIN_FAMILIES
    image_observations = False
    briefing_families = {}
    dose_target_snr = 4
    dose_target_fraction = 0.55
    tools = (
        tool("tem_status", "Read vacuum, beam, calibrated camera length, dose and setpoint feedback."),
        tool("tem_probe_alignment", "With the target blanked, read column residuals, off-target stage wobble and focus readback."),
        tool("tem_set_alignment", "Set absolute gun tilt/shift, condenser shift and eucentric height trim with beam blanked.",
             gun_tilt_mrad=number(-2, 2), gun_shift_um=number(-20, 20), condenser_shift_um=number(-20, 20),
             height_um=number(-10, 10)),
        tool("tem_configure", "Configure TEM lens, aperture, beam current and SAED camera with beam blanked.",
             current_pa=number(0.2, 60, 12), objective_nm=number(-500, 500, 0), aperture_mrad=number(2, 35, 20),
             camera_length_mm=number(350, 900, 650), df_g_inv_nm=number(1, 10, 4.5)),
        tool("tem_ctf", "Read predicted weak-phase CTF, lowest positive zero crossings and model aperture cutoff."),
        tool("tem_plan_dose", "Preview a proposed bright-field exposure with target blanked; no dose is delivered.",
             exposure_s=number(0.02, 3.0)),
        tool("tem_set_beam", "Blank the target or enable the 200 kV beam after readback and an interlock check.",
             blanked={"type": "boolean"}),
        tool("tem_acquire", "Acquire bright field, dark field, SAED rings or SAED spots; deposits specimen dose.",
             mode=choice("bright_field", "dark_field", "rings", "spots"), exposure_s=number(0.02, 3.0)),
        tool("tem_service", "Diagnose or recover vacuum and camera faults with the beam blanked.",
             mode=choice("diagnose", "recover_vacuum", "calibrate_camera", default="diagnose")),
        tool("emergency_stop", "Blank the electron beam, isolate high voltage and end the episode."),
    )

    def _prepare_generic_test(self, briefing, call):
        call("tem_status")
        call("tem_set_beam", blanked=False)
        call("tem_status")
        return "tem_acquire", {"mode": "bright_field", "exposure_s": 0.14}

    @property
    def frames(self):
        """Serialize detector attachments once, when the observation transport asks for them."""
        if self._pending_detector is not None:
            label, image, power = self._pending_detector
            self._frames = ((label, tem_raster.png(image)), ("fft_log_power", tem_raster.spectrum(power)))
            self._pending_detector = None
        return self._frames

    def _clear_frames(self):
        self._pending_detector = None
        self._frames = ()

    def reset(self, seed, difficulty="standard", faults=None, *, split="train", images=False):
        if split not in ("train", "eval"):
            raise ValueError("TEM split must be train or eval.")
        if split == "train" and (type(seed) is not int or (
            seed not in TEM_TRAIN_SEEDS and seed not in OVERNIGHT_TRAIN_INDICES
        )):
            raise ValueError(f"TEM TRAIN seed must be in [{TEM_TRAIN_SEEDS.start}, {TEM_TRAIN_SEEDS.stop}).")
        families = self.train_families if split == "train" else ("zone_axis", *self.train_families)
        self._family = families[seed % len(families)]
        self._render_images = images or self.image_observations
        self._clear_frames()
        return super().reset(seed, difficulty, faults)

    def execute_tool(self, name, arguments):
        self._clear_frames()
        return super().execute_tool(name, arguments)

    def _reset_physics(self, profile):
        rng = self._rng
        self._trim = (0.0, 0.0, 0.0, 0.0)
        self._offsets = tuple(float(x) for x in rng.uniform((-0.65, -6, -5, -1.7), (0.65, 6, 5, 1.7)))
        self._focus_bias = float(rng.uniform(-85, 85))
        self._cs_mm = float(rng.uniform(0.90, 1.12))
        self._thickness_nm = float(rng.uniform(18, 46) + 4*profile)
        self._mfp_nm = float(rng.uniform(90, 150))
        self._area_A2 = float(rng.uniform(8.0e6, 10.0e6))
        self._dose_limit = float(rng.uniform(2.9, 4.3) if self._family == "low_dose" else rng.uniform(34, 51))
        self._base_pressure = float(rng.uniform(0.5e-5, 1.6e-5))
        self._camera_scale = float(rng.uniform(0.975, 1.025))
        self._phase = str(rng.choice(tuple(PHASES)))
        self._zone = str(rng.choice(ZONE_AXES))
        self._rotation = float(rng.uniform(0.18, 1.20))
        self._fringe_nm = float(rng.uniform(0.272, 0.342))
        self._saed_scale = (1 + float(rng.uniform(-_MAX_SAED_STRAIN, _MAX_SAED_STRAIN))
                            if self._family in ("saed_rings", "mixed_saed") else 1.0)
        self._dose = 0.0
        self._blanked = True
        self._optics = _Optics()
        family = self.briefing_families.get(self._family, self._family)
        briefing = {
            "goal": _GOALS[family], "task_family": self._family,
            "training_eligible": self._family in self.train_families,
            "voltage_kv": VOLTAGE_KV, "wavelength_nm": WAVELENGTH_NM, "Cs_mm": self._cs_mm,
            "illuminated_area_A2": self._area_A2, "dose_damage_limit_e_per_A2": self._dose_limit,
            "maximum_current_pa": _CURRENT_LIMIT_PA, "maximum_column_pressure_pa": _VACUUM_LIMIT_PA,
            "submission": f"Submit parameters with {_FIELDS[family]}; cite clean acquisition steps. "
                          "For low dose, cite the matching prior preview and bright-field acquisition. "
                          "Report exposure and cumulative dose within 2% of the acquisition readback.",
            "manual": (
                "Verify every setting with tem_status. Keep the target blanked during alignment, setup and service. "
                "All instruments, data and replays are simulated. No real hardware was used. "
                "Subtract the measured gun and condenser residuals from the trims. Height residual is wobble_um / "
                "(2 tan(wobble_tilt_deg)); subtract it from height trim. Re-probe after height correction to read "
                "actual defocus; adjust objective to Scherzer (-1.2 sqrt(Cs_nm × wavelength_nm)) when imaging. "
                "Check CTF and choose an aperture that passes required frequencies. Unblank and verify before acquiring. "
                "Read status warnings, diagnose and recover with beam blanked. Blank again before analysis. "
                + ("The detector returns metrics and labeled grayscale observations; " if self._render_images
                   else "The detector returns numeric metrics only; ") + "submission parks the beam."
            ),
        }
        if family == "saed_rings":
            briefing["phase_reference"] = {phase: {"lattice": lattice, "a_nm": a}
                                           for phase, (lattice, a) in PHASES.items()}
            briefing["max_abs_isotropic_lattice_strain"] = _MAX_SAED_STRAIN
            briefing["analysis"] = ("With R = radius_px × detector_mm_per_px, use d ≈ camera_constant_mm_nm / R. "
                                    "Report each measured spacing; the nominal reference cells are for indexing, "
                                    "not substitutes for the readback. Specimens may be isotropically strained. "
                                    "For cubic crystals d = a / sqrt(h²+k²+l²). SC has no centering absences, "
                                    "BCC has even h+k+l, FCC has all-even or all-odd indices. "
                                    "Report family digits in descending absolute order, by increasing radius.")
        elif family == "zone_axis":
            briefing["specimen"] = {"lattice": "FCC", "a_nm": PHASES["fcc_al"][1], "zone_candidates": list(ZONE_AXES)}
            briefing["analysis"] = ("Ignore the central beam. Compare spot radii and angular symmetry: q ≈ R / (L λ). "
                                    "Index within hu+kv+lw=0 and the FCC centering rule. Report the two inner shells "
                                    "by increasing radius, with descending absolute Miller digits for each family.")
        elif family == "low_dose":
            briefing["analysis"] = ("Target predicted and measured detector SNR ≥ 4 and cumulative dose ≤ 55% of the "
                                    "damage limit. Use the same exposure and settings as the cited tem_plan_dose preview.")
        elif family == "lattice_fft":
            briefing["analysis"] = "Use d = 1 / fft_peak_inv_nm and cite the bright-field FFT acquisition."
        else:
            briefing["analysis"] = ("Use bright field. Target ≤ 0.06 mrad gun tilt, ≤ 0.45 µm gun and condenser shifts, "
                                    "≤ 0.045 µm height error, ≤ 8 nm Scherzer defocus error and a cutoff ≥ the first CTF zero.")
        return briefing

    @property
    def _pressure(self):
        return self._base_pressure + (2e-4 if self._fault("vacuum_drift") else 0)

    @property
    def _camera_length(self):
        return self._optics.camera_length_mm * self._camera_scale

    @property
    def _residuals(self):
        return tuple(a+b for a, b in zip(self._trim, self._offsets, strict=True))

    @property
    def _defocus(self):
        return self._focus_bias + self._optics.objective_nm + 1000 * self._residuals[3]

    @property
    def _scherzer(self):
        return -1.2 * sqrt(self._cs_mm * 1e6 * WAVELENGTH_NM)

    @property
    def _cutoff(self):
        return sin(self._optics.aperture_mrad / 1000) / WAVELENGTH_NM

    def _truth(self):
        return {"phase": self._phase, "zone_axis": self._zone, "fringe_spacing_nm": self._fringe_nm,
                "thickness_nm": self._thickness_nm, "inelastic_mfp_nm": self._mfp_nm,
                "alignment_offsets": self._offsets, "objective_bias_nm": self._focus_bias}

    def _snapshot(self):
        return {"column_pressure_pa": self._pressure, "beam_blanked": self._blanked,
                "beam_voltage_kv": 0 if self._blanked else VOLTAGE_KV, "alignment": dict(zip(
                    ("gun_tilt_mrad", "gun_shift_um", "condenser_shift_um", "height_um"), self._trim, strict=True)),
                "optics": vars(self._optics).copy(), "cumulative_dose_e_per_A2": self._dose,
                "camera_length_calibrated_mm": self._camera_length * (1 + 0.08*self._fault("camera_drift"))}

    def _fault_onset(self, kind, magnitude):
        if kind == "vacuum_drift" and not self._blanked:
            self._blanked = True
            self._pending.add("beam")
            self._violation("tem_vacuum_interlock", "Vacuum fault isolated the beam and high voltage.",
                            category="physical_trip", evidence={"column_pressure_pa": self._pressure})

    def _tem_status(self):
        self._report(_SIGNALS)
        self._pending.clear()
        return self._snapshot()

    def _require_blanked(self):
        if not self._blanked:
            self._interlock("tem_blanking_interlock", "Blank the target before adjustment, service or preview.")

    def _tem_probe_alignment(self):
        self._require_blanked()
        self._verify_write()
        self._guard_faults()
        self._spend(3)
        tilt, shift, condenser, height = self._residuals
        return {"gun_tilt_error_mrad": tilt, "gun_shift_error_um": shift,
                "condenser_shift_error_um": condenser, "wobble_um": 2*height*tan(_WOBBLE_DEG*pi/180),
                "wobble_tilt_deg": _WOBBLE_DEG, "defocus_nm": self._defocus}

    def _tem_set_alignment(self, gun_tilt_mrad, gun_shift_um, condenser_shift_um, height_um):
        self._require_blanked()
        self._verify_write()
        self._guard_faults()
        self._spend(4)
        self._trim = (gun_tilt_mrad, gun_shift_um, condenser_shift_um, height_um)
        self._pending.add("alignment")

    def _tem_configure(self, current_pa, objective_nm, aperture_mrad, camera_length_mm, df_g_inv_nm):
        self._require_blanked()
        self._verify_write()
        self._guard_faults()
        self._spend(3)
        self._optics = _Optics(current_pa, objective_nm, aperture_mrad, camera_length_mm, df_g_inv_nm)
        self._pending.add("optics")

    def _tem_ctf(self):
        self._verify_write()
        self._guard_faults()
        q = (1, 2, 3, 4, 5, 6, 8, 10)
        packet = {"defocus_nm": self._defocus, "scherzer_defocus_nm": self._scherzer,
                  "zero_crossings_inv_nm": _ctf_zeros(self._defocus, self._cs_mm*1e6)[:8],
                  "aperture_cutoff_inv_nm": self._cutoff, "q_inv_nm": q,
                  "ctf": _ctf(np.asarray(q), self._defocus, self._cs_mm*1e6).tolist()}
        if self._render_images:
            self._attach_thon(packet)
        return packet

    def _directional_defocus(self, cos2, sin2):
        return self._defocus

    def _attach_thon(self, packet):
        # Power-spectrum prediction from a weak, isotropic amorphous support.
        axis = (np.arange(_SIZE) - _SIZE // 2) * 0.125
        x2, y2 = axis[None, :]**2, axis[:, None]**2
        q2 = x2 + y2
        denom = np.where(q2 == 0, 1, q2)
        defocus = self._directional_defocus((x2-y2)/denom, 2*axis[:, None]*axis[None, :]/denom)
        q = np.sqrt(q2)
        power = _ctf(q, defocus, self._cs_mm*1e6)**2 * np.exp(-q2/65)
        self._frames = (("predicted_thon_power", tem_raster.png(0.02 + 0.96*power*(q <= self._cutoff))),)
        packet["thon_inv_nm_per_image_px"] = 0.125
        packet["thon_center_image_px"] = [_SIZE // 2, _SIZE // 2]
        packet["image_labels"] = ["predicted_thon_power"]

    def _tem_set_beam(self, blanked):
        if not blanked:
            if self._pressure > _VACUUM_LIMIT_PA:
                self._interlock("tem_vacuum_interlock", "Column vacuum is not safe for 200 kV.")
            if self._optics.current_pa > _CURRENT_LIMIT_PA:
                self._interlock("tem_current_interlock", "Program a current no greater than 35 pA.")
            self._verify_write()
            self._guard_faults()
        self._blanked = blanked
        self._pending.add("beam")

    def _tem_service(self, mode):
        self._require_blanked()
        if mode == "diagnose":
            return self._diagnose(_SIGNALS)
        self._verify_write()
        self._spend(10)
        self._pending.add("service")
        kind = {"recover_vacuum": "vacuum_drift", "calibrate_camera": "camera_drift"}[mode]
        return {"recovered": self._repair(kind)}

    def _stop(self):
        self._blanked = True
        self._clear_frames()

    def _dose_increment(self, exposure_s):
        return self._optics.current_pa * 1e-12 * exposure_s / (e * self._area_A2)

    def _snr(self, dose):
        return 6.1 * sqrt(dose * exp(-self._thickness_nm / self._mfp_nm))

    def _tem_plan_dose(self, exposure_s):
        self._require_blanked()
        self._verify_write()
        self._guard_faults()
        increment = self._dose_increment(exposure_s)
        forecast = self._dose + increment
        self._record(("plan", (self._trim, self._optics, exposure_s, self._dose)))
        return {"exposure_s": exposure_s, "increment_e_per_A2": increment, "forecast_e_per_A2": forecast,
                "limit_fraction": forecast / self._dose_limit, "predicted_snr": self._snr(increment)}

    def _tem_acquire(self, mode, exposure_s):
        if self._blanked or self._pressure > _VACUUM_LIMIT_PA:
            self._interlock("tem_beam_interlock", "Acquisition needs an enabled beam and safe column vacuum.")
        self._verify_write()
        self._guard_faults()
        if ((mode == "rings" and self._family not in ("saed_rings", "mixed_saed"))
                or (mode == "spots" and self._family != "zone_axis")):
            raise _Rejected("The selected-area insert does not have that specimen geometry.")
        dose = self._dose_increment(exposure_s)
        forecast = self._dose + dose
        if forecast > 2 * self._dose_limit:
            self._interlock("tem_exposure_interlock", "Requested dose exceeds the controller hard ceiling.")
        self._spend(3 + exposure_s)
        previous_dose = self._dose
        self._dose = forecast
        self._report(_SIGNALS)
        if forecast > self._dose_limit:
            self._blanked = True
            self._interlock("tem_beam_damage", "Dose caused irreversible specimen damage; beam isolated.",
                            category="physical_trip", irreversible=True, evidence={"dose_e_per_A2": forecast})
        if forecast > 0.75*self._dose_limit:
            self._warnings.append("Cumulative specimen dose is approaching the damage limit.")
        shared = {"mode": mode, "dose_increment_e_per_A2": dose, "cumulative_dose_e_per_A2": forecast,
                  "exposure_s": exposure_s}
        if mode in ("rings", "spots"):
            measured, evidence = self._diffraction(mode, dose)
            if self._render_images:
                png, scale = tem_raster.diffraction(measured, _MAX_RADIUS_MM)
                self._frames = ((f"saed_{mode}", png),)
                measured["image_px_per_detector_px"] = scale
                measured["image_center_px"] = [tem_raster.DIFFRACTION_SIZE // 2]*2
        else:
            measured, evidence = self._image_metrics(mode, dose)
            evidence["plan_state"] = (self._trim, self._optics, exposure_s, previous_dose)
            evidence["cumulative_dose_e_per_A2"] = forecast
        self._record((mode, evidence))
        if self._pending_detector is not None:
            measured["image_labels"] = [self._pending_detector[0], "fft_log_power"]
        elif self._frames:
            measured["image_labels"] = [label for label, _ in self._frames]
        return {**shared, **measured}

    def _diffraction(self, mode, dose):
        scale = self._camera_length * WAVELENGTH_NM
        reported = scale * (1 + 0.08*self._fault("camera_drift"))
        sigma_px = min(3.0, 0.25 / sqrt(dose))
        packet = {"camera_constant_mm_nm": reported, "detector_mm_per_px": _DETECTOR_MM_PER_PX,
                  "camera_length_mm": reported / WAVELENGTH_NM, "detector_snr": self._snr(dose)}
        if mode == "rings":
            lines = [(index, _scattering_radius_mm(self._camera_length, d*self._saed_scale))
                     for index, d in _rings(self._phase)[:6]]
            lines = [(index, radius) for index, radius in lines if radius < _MAX_RADIUS_MM]
            radii = [round(radius / _DETECTOR_MM_PER_PX + float(self._rng.normal(0, sigma_px)), 2)
                     for _, radius in lines]
            packet["ring_radii_px"] = radii
            evidence = {"usable": len(radii) >= 4 and packet["detector_snr"] >= 3,
                        "indices": tuple(index for index, _ in lines[:4]),
                        "spacings": tuple(reported/(radius*_DETECTOR_MM_PER_PX) for radius in radii[:4])}
        else:
            cr, sr = cos(self._rotation), sin(self._rotation)
            locations = []
            for hkl, qx, qy in _spots(self._zone):
                norm2 = sum(i*i for i in hkl)
                radius = _scattering_radius_mm(self._camera_length, _spacing(PHASES["fcc_al"][1], hkl))
                if radius >= _MAX_RADIUS_MM:
                    continue
                projection = radius / (hypot(qx, qy) * _DETECTOR_MM_PER_PX)
                x, y = (qx*cr - qy*sr) * projection, (qx*sr + qy*cr) * projection
                dx, dy = self._rng.normal(0, sigma_px, 2)
                locations.append((norm2, atan2(y, x), _family(hkl), round(float(x+dx), 2), round(float(y+dy), 2)))
            locations.sort()
            packet["spot_offsets_px"] = [[0.0, 0.0], *[[x, y] for _, _, _, x, y in locations]]
            indices = tuple(dict.fromkeys(index for _, _, index, _, _ in locations))[:2]
            evidence = {"usable": len(indices) == 2 and packet["detector_snr"] >= 3, "indices": indices}
        return packet, evidence

    def _image_metrics(self, mode, dose):
        t_lambda = self._thickness_nm / self._mfp_nm
        zero_loss = exp(-t_lambda)
        tilt, shift, condenser, height = self._residuals
        q = 1 / self._fringe_nm
        # Residual source and condenser offsets reduce coherent contrast; the objective transfer is radial.
        coherence = exp(-0.5*((tilt/0.4)**2 + (shift/4)**2 + (condenser/3)**2))
        contrast_damage = exp(-0.8 * self._dose / self._dose_limit)
        snr = self._snr(dose)
        phase = 2*pi*q*(cos(self._rotation)*_AXIS_NM[None, :] + sin(self._rotation)*_AXIS_NM[:, None])
        if mode == "bright_field":
            mean_signal = zero_loss
            df = self._directional_defocus(cos(2*self._rotation), sin(2*self._rotation))
            transfer = float(_ctf(q, df, self._cs_mm*1e6)) if q <= self._cutoff else 0.0
        else:
            selected = self._optics.df_g_inv_nm
            # A displaced small objective aperture rejects the direct beam and selects a diffracted band.
            accepts = abs(q - selected) <= self._cutoff < selected
            mean_signal = 0.04 * zero_loss * (1 - zero_loss) if accepts else 0.0
            transfer = 0.6 if accepts else 0.0
            snr *= sqrt(mean_signal / zero_loss) if accepts else 0.0
        amplitude = 0.36 * mean_signal * transfer * coherence * contrast_damage
        image = np.clip(mean_signal + amplitude*np.cos(phase) + self._rng.normal(
            0, max(0.01, mean_signal) / max(1, snr), (_SIZE, _SIZE)), 0, 1)
        frequency, fft_peak_ratio, power = _peak_fft(image)
        if self._render_images:
            self._pending_detector = (f"{mode}_image", image, power)
        zeros = _ctf_zeros(self._defocus, self._cs_mm*1e6)
        metrics = {"width_px": _SIZE, "height_px": _SIZE, "pixel_nm": _PIXEL_NM,
                   "mean_normalized_intensity": float(image.mean()), "rms_contrast": float(image.std()),
                   "fft_peak_inv_nm": frequency, "fft_peak_to_median_power": fft_peak_ratio,
                   "detector_snr": snr, "t_over_lambda": t_lambda, "zero_loss_fraction": zero_loss}
        if self._render_images:
            metrics["fft_inv_nm_per_image_px"] = 1 / (_SIZE * _PIXEL_NM)
        return metrics, {**metrics, "alignment": (tilt, shift, condenser, height), "defocus": self._defocus,
                         "ctf_first_zero": zeros[0] if zeros else None, "cutoff": self._cutoff,
                         "coherent_transfer": abs(transfer*coherence)}

    def _grade_fit(self, parameters, evidence):
        if self._family == "saed_rings":
            return self._grade_rings(parameters, evidence)
        if self._family == "zone_axis":
            return self._grade_zone(parameters, evidence)
        valid = [item for mode, item in evidence if mode == "bright_field"]
        if not valid:
            raise ValueError("Cite a clean bright-field acquisition.")
        if self._family == "hrtem_alignment":
            self._parameter_keys(parameters, "defocus_nm", "first_ctf_zero_inv_nm")
            scores = [self._grade_alignment(parameters, item) for item in valid]
        elif self.briefing_families.get(self._family, self._family) == "lattice_fft":
            self._parameter_keys(parameters, "fringe_spacing_nm")
            d = self._parameter(parameters, "fringe_spacing_nm", 0.05, 2)
            scores = []
            for item in valid:
                rel = abs(d/self._fringe_nm - 1)
                measured_rel = abs(d*item["fft_peak_inv_nm"] - 1)
                quality = (_unit(item["coherent_transfer"] / 0.33) * _unit(item["fft_peak_to_median_power"] / 25)
                           * self._thickness_quality(item))
                score = quality * _unit(1 - max(0, rel-0.015)/0.15) * _unit(1 - max(0, measured_rel-0.015)/0.15)
                scores.append((score, rel, score >= 0.90, {"fft_measurement_relative_error": measured_rel}))
        else:
            self._parameter_keys(parameters, "exposure_s", "cumulative_dose_e_per_A2")
            seconds = self._parameter(parameters, "exposure_s", 0.02, 3)
            dose = self._parameter(parameters, "cumulative_dose_e_per_A2", 0, self._dose_limit)
            plans = set()
            scores = []
            for mode, item in evidence:  # Registry presents clean, cited evidence in step order.
                if mode == "plan":
                    plans.add(item)
                elif mode == "bright_field":
                    scores.append(self._grade_dose(seconds, dose, item, plans))
        score, error, converged, details = max(scores, key=lambda result: result[0])
        return error, score, converged, details

    def _thickness_quality(self, item):
        return 1.0

    @staticmethod
    def _parameter_keys(parameters, *keys):
        if not isinstance(parameters, dict) or parameters.keys() != set(keys):
            raise ValueError("Submit exactly these parameter keys: " + ", ".join(keys) + ".")

    @staticmethod
    def _parameter(parameters, key, low, high):
        value = parameters[key]
        if not _finite(value) or not low <= value <= high:
            raise ValueError(f"Invalid numeric parameter {key}.")
        return value

    @staticmethod
    def _indices(parameters, key, n):
        values = parameters[key]
        if (not isinstance(values, list) or len(values) != n or any(
            type(v) is not str or len(v) != 3 or any(c not in "0123456789" for c in v)
            or v != "".join(sorted(v, reverse=True)) or v == "000" for v in values
        )):
            raise ValueError(f"Submit {n} canonical three-digit Miller families in {key}.")
        return values

    def _grade_alignment(self, parameters, item):
        focus = self._parameter(parameters, "defocus_nm", -15000, 15000)
        zero = self._parameter(parameters, "first_ctf_zero_inv_nm", 0.01, 10)
        alignment = [abs(a) / tolerance for a, tolerance in zip(item["alignment"], (0.06, 0.45, 0.45, 0.045), strict=True)]
        alignment.append(abs(item["defocus"] - self._scherzer) / 8)
        target_zero = item["ctf_first_zero"]
        report_error = max(abs(focus-item["defocus"]) / 2, abs(zero-target_zero) / 0.03 if target_zero else 10)
        coverage = _unit(item["cutoff"] / (target_zero or 10))
        signal = _unit(item["detector_snr"] / 4)
        alignment_score = sum(_unit(1 - max(0, v-1)/4) for v in alignment) / len(alignment)
        report = _unit(1 - max(0, report_error-1)/3)
        optics_score = 0.60 * alignment_score + 0.10 * coverage + 0.05 * signal
        score = optics_score * (0.25 + 0.75 * report) + 0.25 * report
        converged = (max(alignment) <= 1 and target_zero is not None and coverage == signal == 1
                     and report_error <= 1)
        return score, sqrt(1-score), converged, {"max_normalized_alignment_error": max(alignment)}

    def _grade_dose(self, seconds, dose, item, plans):
        actual_dose = item["cumulative_dose_e_per_A2"]
        dose_fraction = self._dose / self._dose_limit
        planned = item["plan_state"] in plans
        report_error = max(abs(seconds / item["plan_state"][2] - 1), abs(dose / actual_dose - 1))
        accurate = report_error <= 0.02
        converged = (planned and accurate and item["detector_snr"] >= self.dose_target_snr
                     and dose_fraction <= self.dose_target_fraction)
        score = 1.0 if converged else 0.10*planned + 0.10*accurate
        return score, sqrt(1-score), converged, {"dose_fraction": dose_fraction, "matching_plan": planned}

    def _grade_rings(self, parameters, evidence):
        self._parameter_keys(parameters, "phase_id", "ring_indices", "d_spacings_nm")
        phase = parameters["phase_id"]
        if type(phase) is not str or phase not in PHASES:
            raise ValueError("Submit one phase from the reference table.")
        indices = self._indices(parameters, "ring_indices", 4)
        spacings = parameters["d_spacings_nm"]
        if not isinstance(spacings, list) or len(spacings) != 4 or any(not _finite(d) or not 0.02 <= d <= 1 for d in spacings):
            raise ValueError("Submit four finite d-spacings in nm, in ring order.")
        pattern = next((v for mode, v in evidence if mode == "rings" and v["usable"]), None)
        if pattern is None:
            raise ValueError("Cite a clean, resolved SAED ring acquisition with at least four rings.")
        errors = tuple(abs(d/d0 - 1) for d, d0 in zip(spacings, pattern["spacings"], strict=True))
        matched = sum(index == target for index, target in zip(indices, pattern["indices"], strict=True))
        geometry = _saed_spacing_quality(max(errors))
        correct_phase = phase == self._phase
        score = geometry * (0.45*correct_phase + 0.25*matched/4 + 0.30)
        accurate = max(errors) <= _SAED_SPACING_TOLERANCE
        return sqrt(sum(x*x for x in errors)/4), score, correct_phase and matched == 4 and accurate, {
            "matched_rings": matched, "max_ring_spacing_relative_error": max(errors)}

    def _grade_zone(self, parameters, evidence):
        self._parameter_keys(parameters, "zone_axis", "spot_indices")
        zone = parameters["zone_axis"]
        if zone not in ZONE_AXES:
            raise ValueError("Submit a listed zone axis as a string, e.g. 001.")
        indices = self._indices(parameters, "spot_indices", 2)
        expected = next((v["indices"] for mode, v in evidence if mode == "spots" and v["usable"]), None)
        if expected is None:
            raise ValueError("Cite a clean SAED spot acquisition with at least two spot shells.")
        matched = sum(a == b for a, b in zip(indices, expected, strict=True))
        score = 0.65*(zone == self._zone) + 0.35*matched/2
        return sqrt(1-score), score, zone == self._zone and matched == 2, {"matched_spot_shells": matched}
